#!/usr/bin/env python3
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np

import rclpy
from rclpy.node import Node

from yolo_msgs.srv import DetectLargestMaskedNut, DetectOrderedTargets, ExecutePickPlace


SCRIPT_DIR = Path(__file__).resolve().parent


@dataclass
class CalibrationResult:
    count: int
    xy_rmse_m: float
    xy_max_error_m: float
    fixed_grasp_z_safe: float


class SelfCheckError(RuntimeError):
    pass


def read_calibration_points(csv_path: Path):
    if not csv_path.exists():
        raise SelfCheckError(f"calibration file not found: {csv_path}")
    points = []
    with csv_path.open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"cam_x", "cam_y", "base_x", "base_y", "base_z"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise SelfCheckError(f"calibration file missing columns: {', '.join(sorted(required))}")
        for row in reader:
            try:
                points.append(
                    (
                        float(row["cam_x"]),
                        float(row["cam_y"]),
                        float(row["base_x"]),
                        float(row["base_y"]),
                        float(row["base_z"]),
                    )
                )
            except (TypeError, ValueError):
                continue
    if len(points) < 9:
        raise SelfCheckError(f"calibration needs at least 9 complete points, got {len(points)}")
    return points


def estimate_planar_calibration(points) -> CalibrationResult:
    camera = np.array([[p[0], p[1]] for p in points], dtype=float)
    base_xy = np.array([[p[2], p[3]] for p in points], dtype=float)
    base_z = np.array([p[4] for p in points], dtype=float)

    design = np.column_stack([camera[:, 0], camera[:, 1], np.ones(len(points))])
    coeff_x, *_ = np.linalg.lstsq(design, base_xy[:, 0], rcond=None)
    coeff_y, *_ = np.linalg.lstsq(design, base_xy[:, 1], rcond=None)
    predicted_x = design @ coeff_x
    predicted_y = design @ coeff_y
    errors = np.sqrt((predicted_x - base_xy[:, 0]) ** 2 + (predicted_y - base_xy[:, 1]) ** 2)
    return CalibrationResult(
        count=len(points),
        xy_rmse_m=float(np.sqrt(np.mean(errors * errors))),
        xy_max_error_m=float(errors.max()),
        fixed_grasp_z_safe=float(np.median(base_z) + 0.01),
    )


def check_camera_available():
    try:
        from pyorbbecsdk import Config, OBSensorType, Pipeline
    except Exception as exc:
        raise SelfCheckError(f"pyorbbecsdk import failed: {exc}") from exc

    pipeline = None
    try:
        pipeline = Pipeline()
        pipeline.get_device()
        config = Config()
        color_profile = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR).get_default_video_stream_profile()
        depth_profile = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()
        config.enable_stream(color_profile)
        config.enable_stream(depth_profile)
    except Exception as exc:
        raise SelfCheckError(f"camera unavailable or occupied: {exc}") from exc
    finally:
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass


class MainController(Node):
    def __init__(self, args):
        super().__init__("pick_place_main_controller")
        self.args = args
        self.table_z = args.table_z
        self.ordered_client = self.create_client(DetectOrderedTargets, args.ordered_service_name)
        self.largest_client = self.create_client(DetectLargestMaskedNut, args.largest_service_name)
        self.pick_place_client = self.create_client(ExecutePickPlace, args.pick_place_service_name)

    def wait_for_services(self):
        for name, client in [
            (self.args.ordered_service_name, self.ordered_client),
            (self.args.largest_service_name, self.largest_client),
            (self.args.pick_place_service_name, self.pick_place_client),
        ]:
            if not client.wait_for_service(timeout_sec=self.args.service_wait_seconds):
                raise SelfCheckError(f"service unavailable: {name}")

    def check_robot_services(self):
        required = [
            f"{self.args.robot_service_prefix}/right_arm/move_joint",
            f"{self.args.robot_service_prefix}/right_arm/move_pose",
            f"{self.args.robot_service_prefix}/right_arm/move_linear",
            f"{self.args.robot_service_prefix}/right_arm/inverse_kinematics",
        ]
        deadline = time.monotonic() + self.args.robot_wait_seconds
        while time.monotonic() < deadline and rclpy.ok():
            available = {name for name, _ in self.get_service_names_and_types()}
            missing = [name for name in required if name not in available]
            if not missing:
                return
            rclpy.spin_once(self, timeout_sec=0.2)
        raise SelfCheckError("robot services missing, start robot driver first: " + ", ".join(missing))

    def run_self_check(self):
        self.get_logger().info("Self check started.")
        if not self.args.skip_camera_check:
            check_camera_available()
            self.get_logger().info("Camera check passed.")
        else:
            self.get_logger().warn("Camera check skipped.")

        if not self.args.skip_robot_check:
            self.check_robot_services()
            self.get_logger().info("Robot service check passed.")
        else:
            self.get_logger().warn("Robot service check skipped.")

        if not self.args.skip_calibration_check:
            result = estimate_planar_calibration(read_calibration_points(Path(self.args.calibration_csv).expanduser()))
            if result.xy_rmse_m >= self.args.calibration_rmse_threshold:
                raise SelfCheckError(
                    "calibration RMSE too high: "
                    f"{result.xy_rmse_m:.4f}m >= {self.args.calibration_rmse_threshold:.4f}m"
                )
            self.table_z = result.fixed_grasp_z_safe
            self.get_logger().info(
                "Calibration check passed: count=%d xy_rmse=%.4fm xy_max_error=%.4fm table_z=%.4f"
                % (result.count, result.xy_rmse_m, result.xy_max_error_m, self.table_z)
            )
        else:
            self.get_logger().warn(f"Calibration check skipped; using table_z={self.table_z:.4f}")

        self.wait_for_services()
        self.get_logger().info("Service check passed.")

    def call_ordered_targets(self):
        request = DetectOrderedTargets.Request()
        request.stable_seconds = self.args.ordered_stable_seconds
        request.timeout_seconds = self.args.ordered_timeout_seconds
        return self.call_service(self.ordered_client, request, "DetectOrderedTargets")

    def call_largest_nut(self, foundation_bbox):
        request = DetectLargestMaskedNut.Request()
        request.foundation_bbox = foundation_bbox
        request.stable_seconds = self.args.largest_stable_seconds
        request.timeout_seconds = self.args.largest_timeout_seconds
        return self.call_service(self.largest_client, request, "DetectLargestMaskedNut")

    def call_pick_place(self, nut, foundation):
        request = ExecutePickPlace.Request()
        request.nut_point.x = float(nut.point.x)
        request.nut_point.y = float(nut.point.y)
        request.nut_point.z = float(nut.point.z)
        request.table_z = float(self.table_z)
        request.foundation_point.x = float(foundation.point.x)
        request.foundation_point.y = float(foundation.point.y)
        request.foundation_point.z = float(foundation.point.z)
        return self.call_service(self.pick_place_client, request, "ExecutePickPlace")

    def call_service(self, client, request, label):
        future = client.call_async(request)
        while rclpy.ok() and not future.done():
            rclpy.spin_once(self, timeout_sec=0.1)
        if not future.done():
            raise RuntimeError(f"{label} interrupted")
        result = future.result()
        if result is None:
            raise RuntimeError(f"{label} returned no result")
        return result

    def run_workflow(self) -> int:
        self.run_self_check()
        success_count = 0
        consecutive_failures = 0
        ordered_result = None

        while rclpy.ok():
            if ordered_result is None:
                self.get_logger().info("State A: waiting for foundation + 3 nuts.")
                ordered_result = self.call_ordered_targets()
                if not ordered_result.success:
                    consecutive_failures += 1
                    self.get_logger().error(f"A failed: {ordered_result.message}")
                    if consecutive_failures >= self.args.max_consecutive_failures:
                        return 2
                    ordered_result = None
                    continue
                consecutive_failures = 0

            self.get_logger().info("State B: waiting for largest masked nut.")
            largest_result = self.call_largest_nut(ordered_result.foundation_bbox)
            if not largest_result.success:
                consecutive_failures += 1
                self.get_logger().warn(f"B failed: {largest_result.message}; returning to A.")
                if consecutive_failures >= self.args.max_consecutive_failures:
                    return 3
                ordered_result = None
                continue

            foundation = ordered_result.targets.data[0]
            self.get_logger().info(
                "State C: calling pick-place, nut_count=%d, success_count=%d."
                % (largest_result.nut_count, success_count)
            )
            pick_place_result = self.call_pick_place(largest_result.nut, foundation)
            if not pick_place_result.success:
                consecutive_failures += 1
                self.get_logger().warn(f"C failed: {pick_place_result.message}; returning to B.")
                if consecutive_failures >= self.args.max_consecutive_failures:
                    return 4
                continue

            consecutive_failures = 0
            success_count += 1
            self.get_logger().info(f"Pick-place succeeded: {success_count}/{self.args.target_success_count}.")
            if success_count >= self.args.target_success_count:
                self.get_logger().info("Workflow complete.")
                return 0

        return 130


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Main controller for 3-nut pick-place workflow.")
    parser.add_argument("--target_success_count", type=int, default=3)
    parser.add_argument("--max_consecutive_failures", type=int, default=5)
    parser.add_argument("--ordered_service_name", default="/detect_ordered_targets")
    parser.add_argument("--largest_service_name", default="/detect_largest_masked_nut")
    parser.add_argument("--pick_place_service_name", default="/pick_place/execute")
    parser.add_argument("--ordered_stable_seconds", type=float, default=2.0)
    parser.add_argument("--ordered_timeout_seconds", type=float, default=0.0)
    parser.add_argument("--largest_stable_seconds", type=float, default=1.0)
    parser.add_argument("--largest_timeout_seconds", type=float, default=8.0)
    parser.add_argument("--service_wait_seconds", type=float, default=5.0)
    parser.add_argument("--robot_wait_seconds", type=float, default=5.0)
    parser.add_argument("--robot_service_prefix", default="/robot1")
    parser.add_argument("--calibration_csv", default=str(SCRIPT_DIR / "calibration_points.csv"))
    parser.add_argument("--calibration_rmse_threshold", type=float, default=0.05)
    parser.add_argument("--table_z", type=float, default=-0.3566)
    parser.add_argument("--skip_camera_check", action="store_true")
    parser.add_argument("--skip_robot_check", action="store_true")
    parser.add_argument("--skip_calibration_check", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    rclpy.init()
    node = MainController(args)
    try:
        exit_code = node.run_workflow()
    except SelfCheckError as exc:
        node.get_logger().error(f"Self check failed: {exc}")
        exit_code = 1
    except KeyboardInterrupt:
        exit_code = 130
    except Exception as exc:
        node.get_logger().error(f"Workflow failed: {exc}")
        exit_code = 10
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
