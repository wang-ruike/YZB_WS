#!/usr/bin/env python3
"""
Detect black nuts on a bright table cloth using Gemini2 + OpenCV thresholds.

This node is intentionally separated from robot execution:
  - This file only detects targets and optionally publishes /yolo_data.
  - right_arm_grasp_from_yolo.py decides whether to dry-run or execute motion.

Output topic is compatible with the existing grasp script:
  /yolo_data: yolo_msgs/msg/KeyPoint2DArray

已经基于文档实现了独立的 OpenCV 阈值识别节点：
[black_nut_detect_ros.py (line 1)](/home/wang/my_projects/YZB_ws/yolo_screw/black_nut_detect_ros.py:1)
它和机械臂执行完全分离：
black_nut_detect_ros.py：只负责 Gemini2 取图、黑色阈值识别、发布 /yolo_data
right_arm_grasp_from_yolo.py：只负责订阅 /yolo_data，干跑或 --execute 控制右臂
也更新了文档：
[black_nut_threshold_grasp_plan.md (line 1)](/home/wang/my_projects/YZB_ws/yolo_screw/black_nut_threshold_grasp_plan.md:1)
先做纯视觉测试，不发布话题：
cd /home/wang/my_projects/YZB_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

python3 yolo_screw/black_nut_detect_ros.py \
  --no_publish \
  --debug_interval 10
发布 /yolo_data，但不动机械臂：
python3 yolo_screw/black_nut_detect_ros.py \
  --debug_interval 10
另一个终端看话题：
source /opt/ros/humble/setup.bash
source /home/wang/my_projects/YZB_ws/install/setup.bash
ros2 topic echo /yolo_data
常用调参：
python3 yolo_screw/black_nut_detect_ros.py \
  --black_threshold 60 \
  --min_area 80 \
  --max_area 8000 \
  --kernel_size 5 \
  --debug_interval 10
之后确认 /yolo_data 的坐标稳定，再单独运行右臂脚本。语法检查和 --help 都通过了。
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
from typing import List, Optional, Tuple

import cv2
import numpy as np

from pyorbbecsdk import *
from utils import frame_to_bgr_image

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from yolo_msgs.msg import KeyPoint2D, KeyPoint2DArray


ESC_KEY = 27
NUT_CLASS_ID = 0


@dataclass
class Candidate:
    """One black-region candidate after contour filtering."""

    center_x: int
    center_y: int
    bbox: Tuple[int, int, int, int]
    area: float
    circularity: float
    score: float
    point_m: Optional[Tuple[float, float, float]] = None


class BlackNutPubNode(Node):
    def __init__(self, topic_name: str):
        super().__init__("black_nut_detector")
        self.publisher = self.create_publisher(KeyPoint2DArray, topic_name, 10)


def ros_spin(node: Node, executor: MultiThreadedExecutor):
    executor.add_node(node)
    try:
        executor.spin()
    except rclpy.executors.ExternalShutdownException:
        pass


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    # Camera alignment. Keep alignment enabled so color-pixel centers map to
    # depth pixels as closely as possible.
    parser.add_argument("-m", "--mode", type=str, default="HW", choices=["HW", "SW", "NONE"])
    parser.add_argument("-s", "--enable_sync", action=argparse.BooleanOptionalAction, default=True)

    # Thresholding parameters. A white table cloth + black nut normally works
    # with black_threshold around 40-80.
    parser.add_argument("--black_threshold", type=int, default=60)
    parser.add_argument("--kernel_size", type=int, default=5)

    # Contour filtering. Tune these with the mask/debug window before robot use.
    parser.add_argument("--min_area", type=float, default=80.0)
    parser.add_argument("--max_area", type=float, default=8000.0)
    parser.add_argument("--min_width", type=int, default=8)
    parser.add_argument("--min_height", type=int, default=8)
    parser.add_argument("--max_width", type=int, default=200)
    parser.add_argument("--max_height", type=int, default=200)
    parser.add_argument("--min_aspect", type=float, default=0.4)
    parser.add_argument("--max_aspect", type=float, default=2.5)
    parser.add_argument("--min_circularity", type=float, default=0.0)

    # Optional image ROI. Values < 0 mean "use image boundary".
    parser.add_argument("--roi_x_min", type=int, default=-1)
    parser.add_argument("--roi_x_max", type=int, default=-1)
    parser.add_argument("--roi_y_min", type=int, default=-1)
    parser.add_argument("--roi_y_max", type=int, default=-1)

    # Depth filtering and 3D point extraction.
    parser.add_argument("--depth_roi_half_size", type=int, default=5)
    parser.add_argument("--min_depth_m", type=float, default=0.20)
    parser.add_argument("--max_depth_m", type=float, default=1.50)

    # Visual test and ROS publishing controls. For pure vision testing, run
    # with --no_publish and keep --display enabled.
    parser.add_argument("--topic", type=str, default="yolo_data")
    parser.add_argument("--no_publish", action="store_true")
    parser.add_argument("--no_display", action="store_true")
    parser.add_argument("--debug_interval", type=int, default=30)

    return parser


def clamp_roi(args, width: int, height: int) -> Tuple[int, int, int, int]:
    x_min = 0 if args.roi_x_min < 0 else max(0, min(args.roi_x_min, width - 1))
    y_min = 0 if args.roi_y_min < 0 else max(0, min(args.roi_y_min, height - 1))
    x_max = width if args.roi_x_max < 0 else max(x_min + 1, min(args.roi_x_max, width))
    y_max = height if args.roi_y_max < 0 else max(y_min + 1, min(args.roi_y_max, height))
    return x_min, y_min, x_max, y_max


def make_black_mask(color_image: np.ndarray, args) -> np.ndarray:
    """Create a binary mask for dark regions inside the configured ROI."""
    height, width = color_image.shape[:2]
    gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 0, int(args.black_threshold))

    x_min, y_min, x_max, y_max = clamp_roi(args, width, height)
    roi_mask = np.zeros_like(mask)
    roi_mask[y_min:y_max, x_min:x_max] = 255
    mask = cv2.bitwise_and(mask, roi_mask)

    kernel_size = max(1, int(args.kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def contour_circularity(contour) -> float:
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 1e-6:
        return 0.0
    return float(4.0 * np.pi * area / (perimeter * perimeter))


def contour_center(contour, bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
    moments = cv2.moments(contour)
    if abs(moments["m00"]) > 1e-6:
        return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
    x, y, w, h = bbox
    return x + w // 2, y + h // 2


def find_candidates(mask: np.ndarray, args) -> List[Candidate]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: List[Candidate] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < args.min_area or area > args.max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if w < args.min_width or h < args.min_height:
            continue
        if w > args.max_width or h > args.max_height:
            continue

        aspect = w / float(h)
        if aspect < args.min_aspect or aspect > args.max_aspect:
            continue

        circularity = contour_circularity(contour)
        if circularity < args.min_circularity:
            continue

        center_x, center_y = contour_center(contour, (x, y, w, h))

        # A simple quality score: area score and circularity score. It only
        # needs to rank multiple black blobs; the grasp script uses the highest.
        area_score = min(1.0, area / max(args.min_area * 5.0, 1.0))
        circ_score = min(1.0, max(0.0, circularity))
        score = float(0.7 * area_score + 0.3 * circ_score)

        candidates.append(
            Candidate(
                center_x=center_x,
                center_y=center_y,
                bbox=(x, y, w, h),
                area=area,
                circularity=circularity,
                score=score,
            )
        )

    return candidates


def depth_to_meters(depth_value: float) -> float:
    # pyorbbecsdk examples sometimes yield meters after scaling, sometimes
    # millimeter-like values. Keep the output in meters for the grasp script.
    return depth_value / 1000.0 if depth_value > 20.0 else depth_value


def attach_3d_points(
    candidates: List[Candidate],
    depth_values: np.ndarray,
    depth_intrinsics,
    args,
) -> List[Candidate]:
    height, width = depth_values.shape[:2]
    valid_candidates: List[Candidate] = []
    half_size = max(1, int(args.depth_roi_half_size))

    for candidate in candidates:
        cx = max(0, min(candidate.center_x, width - 1))
        cy = max(0, min(candidate.center_y, height - 1))

        x_start = max(0, cx - half_size)
        y_start = max(0, cy - half_size)
        x_end = min(width, cx + half_size + 1)
        y_end = min(height, cy + half_size + 1)

        roi = depth_values[y_start:y_end, x_start:x_end]
        valid_depths = roi[roi > 0]
        if valid_depths.size == 0:
            continue

        depth_m = depth_to_meters(float(np.median(valid_depths)))
        if depth_m < args.min_depth_m or depth_m > args.max_depth_m:
            continue

        if depth_intrinsics is None:
            candidate.point_m = (0.0, 0.0, depth_m)
        else:
            x_m = (candidate.center_x - depth_intrinsics.cx) / depth_intrinsics.fx * depth_m
            y_m = (candidate.center_y - depth_intrinsics.cy) / depth_intrinsics.fy * depth_m
            candidate.point_m = (float(x_m), float(y_m), float(depth_m))

        valid_candidates.append(candidate)

    return valid_candidates


def make_msg(candidates: List[Candidate]) -> KeyPoint2DArray:
    msg_array = KeyPoint2DArray()
    for candidate in candidates:
        if candidate.point_m is None:
            continue

        x_m, y_m, z_m = candidate.point_m
        msg = KeyPoint2D()
        msg.id = NUT_CLASS_ID
        msg.point.x = x_m
        msg.point.y = y_m
        msg.point.z = z_m
        msg.score = float(candidate.score)
        msg_array.data.append(msg)

    return msg_array


def draw_debug(color_image: np.ndarray, mask: np.ndarray, candidates: List[Candidate], fps: float):
    display = color_image.copy()
    for candidate in candidates:
        x, y, w, h = candidate.bbox
        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(display, (candidate.center_x, candidate.center_y), 5, (0, 0, 255), -1)

        if candidate.point_m is None:
            label = f"area={candidate.area:.0f} score={candidate.score:.2f}"
        else:
            px, py, pz = candidate.point_m
            label = f"{candidate.score:.2f} ({px:.3f},{py:.3f},{pz:.3f})m"

        cv2.putText(display, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    cv2.putText(display, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(display, f"Candidates: {len(candidates)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Black Nut Detection", display)
    cv2.imshow("Black Nut Mask", mask)


def start_camera(args):
    pipeline = Pipeline()
    device = pipeline.get_device()
    device_info = device.get_device_info()
    device_pid = device_info.get_pid()
    config = Config()

    profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    color_profile = profile_list.get_default_video_stream_profile()
    config.enable_stream(color_profile)

    profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    depth_profile = profile_list.get_default_video_stream_profile()
    config.enable_stream(depth_profile)

    print(
        "color profile : {}x{}@{}_{}".format(
            color_profile.get_width(),
            color_profile.get_height(),
            color_profile.get_fps(),
            color_profile.get_format(),
        )
    )
    print(
        "depth profile : {}x{}@{}_{}".format(
            depth_profile.get_width(),
            depth_profile.get_height(),
            depth_profile.get_fps(),
            depth_profile.get_format(),
        )
    )

    if args.mode == "HW":
        if device_pid == 0x066B:
            config.set_align_mode(OBAlignMode.SW_MODE)
        else:
            config.set_align_mode(OBAlignMode.HW_MODE)
    elif args.mode == "SW":
        config.set_align_mode(OBAlignMode.SW_MODE)
    else:
        config.set_align_mode(OBAlignMode.DISABLE)

    if args.enable_sync:
        try:
            pipeline.enable_frame_sync()
        except Exception as exc:
            print(f"Failed to enable frame sync: {exc}")

    pipeline.start(config)
    return pipeline


def main(argv):
    args = build_arg_parser().parse_args(argv)

    rclpy.init()
    node = BlackNutPubNode(args.topic)
    executor = MultiThreadedExecutor()
    ros_thread = threading.Thread(target=ros_spin, args=(node, executor), daemon=True)
    ros_thread.start()

    try:
        pipeline = start_camera(args)
    except Exception as exc:
        print(f"Failed to start Gemini2 pipeline: {exc}")
        rclpy.shutdown()
        return

    try:
        camera_param = pipeline.get_camera_param()
        depth_intrinsics = camera_param.depth_intrinsic
        print(
            f"Depth intrinsics: fx={depth_intrinsics.fx}, fy={depth_intrinsics.fy}, "
            f"cx={depth_intrinsics.cx}, cy={depth_intrinsics.cy}"
        )
    except Exception as exc:
        print(f"Failed to get camera intrinsics: {exc}")
        depth_intrinsics = None

    print("Starting black nut threshold detection.")
    print("Press q or ESC to quit display window.")
    if args.no_publish:
        print("Publish disabled: visual test only.")

    frame_count = 0
    start_time = cv2.getTickCount()
    fps = 0.0
    missed_frame_count = 0

    try:
        while rclpy.ok():
            frames: FrameSet = pipeline.wait_for_frames(100)
            if frames is None:
                missed_frame_count += 1
                if missed_frame_count % 50 == 0:
                    print("Waiting for synchronized color/depth frames...")
                continue
            missed_frame_count = 0

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if color_frame is None or depth_frame is None:
                continue

            color_image = frame_to_bgr_image(color_frame)
            if color_image is None:
                print("failed to convert frame to image")
                continue

            depth_width = depth_frame.get_width()
            depth_height = depth_frame.get_height()
            depth_scale = depth_frame.get_depth_scale()
            depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
            depth_data = depth_data.reshape((depth_height, depth_width))
            depth_values = depth_data.astype(np.float32) * depth_scale

            mask = make_black_mask(color_image, args)
            candidates = find_candidates(mask, args)
            candidates = attach_3d_points(candidates, depth_values, depth_intrinsics, args)

            # Highest-score first makes terminal output and grasp-script target
            # selection deterministic when multiple black objects are present.
            candidates.sort(key=lambda candidate: candidate.score, reverse=True)
            msg_array = make_msg(candidates)

            if not args.no_publish:
                node.publisher.publish(msg_array)

            frame_count += 1
            if frame_count % 30 == 0:
                elapsed_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
                fps = frame_count / max(elapsed_time, 1e-6)

            if frame_count % max(1, args.debug_interval) == 0:
                if msg_array.data:
                    points_text = "; ".join(
                        f"score={p.score:.2f} xyz=({p.point.x:.3f}, {p.point.y:.3f}, {p.point.z:.3f})m"
                        for p in msg_array.data[:5]
                    )
                    print(f"Candidates: {len(msg_array.data)} | {points_text}")
                else:
                    print("Candidates: 0")

            if not args.no_display:
                draw_debug(color_image, mask, candidates, fps)
                key = cv2.waitKey(1)
                if key == ord("q") or key == ESC_KEY:
                    break

    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        if rclpy.ok():
            rclpy.shutdown()
        print("Black nut detector terminated.")


if __name__ == "__main__":
    print("=" * 60)
    print("Gemini2 + OpenCV Black Nut Threshold Detector")
    print("=" * 60)
    main(sys.argv[1:])
