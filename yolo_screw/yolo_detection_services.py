#!/usr/bin/env python3
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from pyorbbecsdk import *
from ultralytics import YOLO
from utils import frame_to_bgr_image

import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

from yolo_msgs.msg import KeyPoint2D, KeyPoint2DArray
from yolo_msgs.srv import DetectLargestMaskedNut, DetectOrderedTargets


SCRIPT_DIR = Path(__file__).resolve().parent
ORDERED_TARGETS = [
    (0, "foundation"),
    (1, "big_nut"),
    (2, "medium_nut"),
    (3, "small_nut"),
]


@dataclass
class Detection3D:
    class_id: int
    score: float
    bbox: Tuple[int, int, int, int]
    area: float
    point_m: Optional[Tuple[float, float, float]]


def depth_to_meters(depth_value: float) -> float:
    return depth_value / 1000.0 if depth_value > 20.0 else depth_value


def bbox_center_3d(bbox, depth_values, depth_intrinsics, depth_roi_half_size: int):
    x1, y1, x2, y2 = bbox
    height, width = depth_values.shape[:2]
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    half_size = max(1, int(depth_roi_half_size))

    x_start = max(0, int(center_x) - half_size)
    y_start = max(0, int(center_y) - half_size)
    x_end = min(width, int(center_x) + half_size + 1)
    y_end = min(height, int(center_y) + half_size + 1)

    roi = depth_values[y_start:y_end, x_start:x_end]
    valid_depths = roi[roi > 0]
    if valid_depths.size == 0:
        return None

    depth_m = depth_to_meters(float(np.median(valid_depths)))
    if depth_intrinsics is None:
        return 0.0, 0.0, depth_m

    x_m = (center_x - depth_intrinsics.cx) / depth_intrinsics.fx * depth_m
    y_m = (center_y - depth_intrinsics.cy) / depth_intrinsics.fy * depth_m
    return float(x_m), float(y_m), float(depth_m)


def make_missing_keypoint(target_id: int) -> KeyPoint2D:
    msg = KeyPoint2D()
    msg.id = target_id
    msg.point.x = -1.0
    msg.point.y = -1.0
    msg.point.z = -1.0
    msg.score = 0.0
    return msg


def make_keypoint(target_id: int, detection: Detection3D) -> KeyPoint2D:
    if detection.point_m is None:
        return make_missing_keypoint(target_id)
    msg = KeyPoint2D()
    msg.id = target_id
    msg.point.x = float(detection.point_m[0])
    msg.point.y = float(detection.point_m[1])
    msg.point.z = float(detection.point_m[2])
    msg.score = float(detection.score)
    return msg


def keypoint_is_present(point: KeyPoint2D) -> bool:
    return point.point.z > 0.0 and point.score > 0.0


def select_ordered_targets(detections: List[Detection3D], nut_class_id: int, foundation_class_id: int):
    foundations = [det for det in detections if det.class_id == foundation_class_id and det.point_m is not None]
    nuts = [det for det in detections if det.class_id == nut_class_id and det.point_m is not None]

    foundation = max(foundations, key=lambda det: det.score, default=None)
    sorted_nuts = sorted(nuts, key=lambda det: det.area, reverse=True)

    return {
        "foundation": foundation,
        "big_nut": sorted_nuts[0] if len(sorted_nuts) > 0 else None,
        "medium_nut": sorted_nuts[1] if len(sorted_nuts) > 1 else None,
        "small_nut": sorted_nuts[2] if len(sorted_nuts) > 2 else None,
    }


def make_ordered_msg(targets) -> KeyPoint2DArray:
    msg = KeyPoint2DArray()
    for target_id, target_name in ORDERED_TARGETS:
        detection = targets[target_name]
        msg.data.append(make_missing_keypoint(target_id) if detection is None else make_keypoint(target_id, detection))
    return msg


def make_foundation_bbox_msg(targets) -> Int32MultiArray:
    msg = Int32MultiArray()
    foundation = targets["foundation"]
    msg.data = [-1, -1, -1, -1] if foundation is None else [int(v) for v in foundation.bbox]
    return msg


def parse_bbox_msg(msg: Int32MultiArray):
    if len(msg.data) < 4:
        return None
    x1, y1, x2, y2 = [int(v) for v in msg.data[:4]]
    if min(x1, y1, x2, y2) < 0 or x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def clamp_bbox(bbox, width: int, height: int, padding: int):
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, x1 - padding))
    y1 = max(0, min(height - 1, y1 - padding))
    x2 = max(0, min(width, x2 + padding))
    y2 = max(0, min(height, y2 + padding))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def apply_white_mask(image: np.ndarray, bbox, padding: int):
    if bbox is None:
        return image.copy(), None
    height, width = image.shape[:2]
    clipped = clamp_bbox(bbox, width, height, padding)
    masked = image.copy()
    if clipped is not None:
        x1, y1, x2, y2 = clipped
        masked[y1:y2, x1:x2] = (255, 255, 255)
    return masked, clipped


class CameraYoloSession:
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.model = YOLO(str(Path(args.yolo_model).expanduser()))
        self.pipeline = None
        self.depth_intrinsics = None

    def __enter__(self):
        self.pipeline = Pipeline()
        device = self.pipeline.get_device()
        device_pid = device.get_device_info().get_pid()
        config = Config()

        color_profile = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR).get_default_video_stream_profile()
        depth_profile = self.pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()
        config.enable_stream(color_profile)
        config.enable_stream(depth_profile)

        if self.args.mode == "HW":
            config.set_align_mode(OBAlignMode.SW_MODE if device_pid == 0x066B else OBAlignMode.HW_MODE)
        elif self.args.mode == "SW":
            config.set_align_mode(OBAlignMode.SW_MODE)
        else:
            config.set_align_mode(OBAlignMode.DISABLE)

        if self.args.enable_sync:
            self.pipeline.enable_frame_sync()

        self.pipeline.start(config)
        try:
            self.depth_intrinsics = self.pipeline.get_camera_param().depth_intrinsic
        except Exception as exc:
            self.logger.warn(f"Failed to get camera intrinsics, depth-only z will be used: {exc}")
            self.depth_intrinsics = None
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.pipeline is not None:
            self.pipeline.stop()
        cv2.destroyAllWindows()

    def read_frame(self):
        frames: FrameSet = self.pipeline.wait_for_frames(100)
        if frames is None:
            return None
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if color_frame is None or depth_frame is None:
            return None
        color_image = frame_to_bgr_image(color_frame)
        if color_image is None:
            return None
        depth_width = depth_frame.get_width()
        depth_height = depth_frame.get_height()
        depth_scale = depth_frame.get_depth_scale()
        depth_values = (
            np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
            .reshape((depth_height, depth_width))
            .astype(np.float32)
            * depth_scale
        )
        return color_image, depth_values, depth_width, depth_height

    def detect(self, image, depth_values, depth_width, depth_height, class_ids):
        results = self.model(image, conf=self.args.conf_threshold, verbose=False)
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            detected_class_ids = result.boxes.cls.cpu().numpy().astype(int)
            for box, conf, class_id in zip(boxes, confs, detected_class_ids):
                if int(class_id) not in class_ids:
                    continue
                x1, y1, x2, y2 = [int(v) for v in box]
                x1 = max(0, min(x1, depth_width - 1))
                y1 = max(0, min(y1, depth_height - 1))
                x2 = max(0, min(x2, depth_width - 1))
                y2 = max(0, min(y2, depth_height - 1))
                if x2 <= x1 or y2 <= y1:
                    continue
                bbox = (x1, y1, x2, y2)
                detections.append(
                    Detection3D(
                        class_id=int(class_id),
                        score=float(conf),
                        bbox=bbox,
                        area=float((x2 - x1) * (y2 - y1)),
                        point_m=bbox_center_3d(bbox, depth_values, self.depth_intrinsics, self.args.depth_roi_half_size),
                    )
                )
        return detections


class DetectionServiceNode(Node):
    def __init__(self, args):
        super().__init__("yolo_detection_services")
        self.args = args
        self.ordered_service = self.create_service(
            DetectOrderedTargets,
            args.ordered_service_name,
            self.handle_detect_ordered_targets,
        )
        self.largest_service = self.create_service(
            DetectLargestMaskedNut,
            args.largest_service_name,
            self.handle_detect_largest_masked_nut,
        )
        self.get_logger().info(f"DetectOrderedTargets ready: {args.ordered_service_name}")
        self.get_logger().info(f"DetectLargestMaskedNut ready: {args.largest_service_name}")

    def handle_detect_ordered_targets(self, request, response):
        stable_seconds = max(0.0, float(request.stable_seconds or self.args.default_ordered_stable_seconds))
        timeout_seconds = max(0.0, float(request.timeout_seconds))
        stable_since = None
        last_msg = None
        last_bbox = None

        try:
            with CameraYoloSession(self.args, self.get_logger()) as session:
                start = time.monotonic()
                self.get_logger().info("Ordered target camera session started.")
                while rclpy.ok():
                    if timeout_seconds > 0 and time.monotonic() - start >= timeout_seconds:
                        response.success = False
                        response.message = "ordered targets timeout"
                        return response

                    frame = session.read_frame()
                    if frame is None:
                        stable_since = None
                        continue

                    color_image, depth_values, depth_width, depth_height = frame
                    detections = session.detect(
                        color_image,
                        depth_values,
                        depth_width,
                        depth_height,
                        {self.args.nut_class_id, self.args.foundation_class_id},
                    )
                    targets = select_ordered_targets(detections, self.args.nut_class_id, self.args.foundation_class_id)
                    msg = make_ordered_msg(targets)
                    bbox = make_foundation_bbox_msg(targets)
                    present = len(msg.data) >= 4 and all(keypoint_is_present(point) for point in msg.data[:4])

                    if present:
                        if stable_since is None:
                            stable_since = time.monotonic()
                        last_msg = msg
                        last_bbox = bbox
                        if time.monotonic() - stable_since >= stable_seconds:
                            response.success = True
                            response.message = "ordered targets stable"
                            response.targets = last_msg
                            response.foundation_bbox = last_bbox
                            return response
                    else:
                        stable_since = None
        except Exception as exc:
            response.success = False
            response.message = f"ordered target detection failed: {exc}"
            return response

        response.success = False
        response.message = "ordered target detection interrupted"
        return response

    def handle_detect_largest_masked_nut(self, request, response):
        stable_seconds = max(0.0, float(request.stable_seconds or self.args.default_largest_stable_seconds))
        timeout_seconds = max(0.0, float(request.timeout_seconds or self.args.default_largest_timeout_seconds))
        bbox = parse_bbox_msg(request.foundation_bbox)
        if bbox is None:
            response.success = False
            response.message = "invalid foundation bbox"
            return response

        stable_since = None
        last_nut = None
        last_count = 0
        frame_count = 0

        try:
            with CameraYoloSession(self.args, self.get_logger()) as session:
                start = time.monotonic()
                self.get_logger().info(f"Largest masked nut camera session started with bbox={bbox}.")
                while rclpy.ok():
                    if timeout_seconds > 0 and time.monotonic() - start >= timeout_seconds:
                        response.success = False
                        response.message = (
                            "largest masked nut timeout: "
                            f"frames={frame_count}, last_nut_count={last_count}, "
                            f"stable_started={stable_since is not None}"
                        )
                        response.nut_count = int(last_count)
                        return response

                    frame = session.read_frame()
                    if frame is None:
                        stable_since = None
                        continue

                    color_image, depth_values, depth_width, depth_height = frame
                    frame_count += 1
                    masked_image, _ = apply_white_mask(color_image, bbox, self.args.mask_padding)
                    detections = session.detect(
                        masked_image,
                        depth_values,
                        depth_width,
                        depth_height,
                        {self.args.nut_class_id},
                    )
                    nuts = [det for det in detections if det.point_m is not None]
                    last_count = len(nuts)
                    largest = max(nuts, key=lambda det: det.area, default=None)
                    if frame_count % self.args.debug_interval == 0:
                        if largest is None:
                            self.get_logger().info(f"Largest masked nut debug: nut_count={last_count}, largest=missing")
                        else:
                            self.get_logger().info(
                                "Largest masked nut debug: nut_count=%d, largest=(%.3f, %.3f, %.3f), score=%.2f"
                                % (
                                    last_count,
                                    largest.point_m[0],
                                    largest.point_m[1],
                                    largest.point_m[2],
                                    largest.score,
                                )
                            )

                    if largest is not None:
                        if stable_since is None:
                            stable_since = time.monotonic()
                        last_nut = make_keypoint(0, largest)
                        if time.monotonic() - stable_since >= stable_seconds:
                            response.success = True
                            response.message = "largest masked nut stable"
                            response.nut = last_nut
                            response.nut_count = int(last_count)
                            return response
                    else:
                        stable_since = None
        except Exception as exc:
            response.success = False
            response.message = f"largest masked nut detection failed: {exc}"
            response.nut_count = int(last_count)
            return response

        response.success = False
        response.message = "largest masked nut detection interrupted"
        response.nut_count = int(last_count)
        return response


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Service wrappers for ordered target and largest masked nut detection.")
    parser.add_argument("-m", "--mode", type=str, default="HW", choices=["HW", "SW", "NONE"])
    parser.add_argument("-s", "--enable_sync", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("-y", "--yolo_model", type=str, default=str(SCRIPT_DIR / "best.pt"))
    parser.add_argument("-c", "--conf_threshold", type=float, default=0.20)
    parser.add_argument("--ordered_service_name", default="/detect_ordered_targets")
    parser.add_argument("--largest_service_name", default="/detect_largest_masked_nut")
    parser.add_argument("--nut_class_id", type=int, default=0)
    parser.add_argument("--foundation_class_id", type=int, default=2)
    parser.add_argument("--depth_roi_half_size", type=int, default=5)
    parser.add_argument("--mask_padding", type=int, default=0)
    parser.add_argument("--default_ordered_stable_seconds", type=float, default=2.0)
    parser.add_argument("--default_largest_stable_seconds", type=float, default=1.0)
    parser.add_argument("--default_largest_timeout_seconds", type=float, default=8.0)
    parser.add_argument("--debug_interval", type=int, default=10)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    rclpy.init()
    node = DetectionServiceNode(args)
    executor = MultiThreadedExecutor()
    try:
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
