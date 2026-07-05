#!/usr/bin/env python3
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
from typing import Optional, Tuple

import cv2
import numpy as np

from pyorbbecsdk import *
from utils import frame_to_bgr_image
from ultralytics import YOLO

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray
from yolo_msgs.msg import KeyPoint2D, KeyPoint2DArray


ESC_KEY = 27
SCRIPT_DIR = Path(__file__).resolve().parent


@dataclass
class NutDetection:
    score: float
    bbox: Tuple[int, int, int, int]
    area: float
    point_m: Optional[Tuple[float, float, float]]


class LargestNutNode(Node):
    def __init__(self, output_topic: str, bbox_topic: str, use_bbox_topic: bool):
        super().__init__("largest_masked_nut_node")
        self.publisher = self.create_publisher(KeyPoint2DArray, output_topic, 10)
        self.latest_bbox: Optional[Tuple[int, int, int, int]] = None
        if use_bbox_topic:
            self.create_subscription(Int32MultiArray, bbox_topic, self.bbox_callback, 10)

    def bbox_callback(self, msg: Int32MultiArray):
        if len(msg.data) < 4:
            return
        x1, y1, x2, y2 = [int(v) for v in msg.data[:4]]
        if min(x1, y1, x2, y2) < 0 or x2 <= x1 or y2 <= y1:
            self.latest_bbox = None
        else:
            self.latest_bbox = (x1, y1, x2, y2)


def ros_spin(node, executor):
    executor.add_node(node)
    try:
        executor.spin()
    except rclpy.executors.ExternalShutdownException:
        pass


def parse_bbox(values):
    if values is None:
        return None
    x1, y1, x2, y2 = [int(v) for v in values]
    if min(x1, y1, x2, y2) < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError("--foundation_bbox must be x1 y1 x2 y2 with x2>x1 and y2>y1")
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


def make_missing_msg() -> KeyPoint2DArray:
    msg_array = KeyPoint2DArray()
    msg = KeyPoint2D()
    msg.id = 0
    msg.point.x = -1.0
    msg.point.y = -1.0
    msg.point.z = -1.0
    msg.score = 0.0
    msg_array.data.append(msg)
    return msg_array


def make_nut_msg(detection: NutDetection) -> KeyPoint2DArray:
    if detection.point_m is None:
        return make_missing_msg()
    x_m, y_m, z_m = detection.point_m
    msg_array = KeyPoint2DArray()
    msg = KeyPoint2D()
    msg.id = 0
    msg.point.x = float(x_m)
    msg.point.y = float(y_m)
    msg.point.z = float(z_m)
    msg.score = float(detection.score)
    msg_array.data.append(msg)
    return msg_array


def main(argv):
    rclpy.init()
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--mode", type=str, default="HW", choices=["HW", "SW", "NONE"])
    parser.add_argument("-s", "--enable_sync", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("-y", "--yolo_model", type=str, default=str(SCRIPT_DIR / "best.pt"))
    parser.add_argument("-c", "--conf_threshold", type=float, default=0.20)
    parser.add_argument("--output_topic", type=str, default="largest_masked_nut")
    parser.add_argument("--bbox_topic", type=str, default="foundation_bbox")
    parser.add_argument("--use_bbox_topic", action="store_true")
    parser.add_argument("--foundation_bbox", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--mask_padding", type=int, default=0)
    parser.add_argument("--nut_class_id", type=int, default=0)
    parser.add_argument("--depth_roi_half_size", type=int, default=5)
    parser.add_argument("--no_display", action="store_true")
    parser.add_argument("--debug_interval", type=int, default=30)
    args = parser.parse_args(argv)

    static_bbox = parse_bbox(args.foundation_bbox)
    node = LargestNutNode(args.output_topic, args.bbox_topic, args.use_bbox_topic)
    executor = MultiThreadedExecutor()
    ros_thread = threading.Thread(target=ros_spin, args=(node, executor), daemon=True)
    ros_thread.start()

    yolo_model_path = Path(args.yolo_model).expanduser()
    print(f"Loading YOLO model from: {yolo_model_path}")
    try:
        model = YOLO(yolo_model_path)
        print("YOLO model loaded successfully")
        print(f"YOLO class names: {getattr(model, 'names', {})}")
        if static_bbox is not None:
            print(f"Using static foundation bbox: {static_bbox}")
        elif args.use_bbox_topic:
            print(f"Waiting for foundation bbox from /{args.bbox_topic}")
        else:
            print("No foundation bbox configured; mask is disabled")
    except Exception as exc:
        print(f"Failed to load YOLO model: {exc}")
        return

    pipeline = Pipeline()
    device = pipeline.get_device()
    device_info = device.get_device_info()
    device_pid = device_info.get_pid()
    config = Config()

    try:
        color_profile = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR).get_default_video_stream_profile()
        config.enable_stream(color_profile)
        depth_profile = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile()
        config.enable_stream(depth_profile)
        print("color profile : {}x{}@{}_{}".format(color_profile.get_width(), color_profile.get_height(), color_profile.get_fps(), color_profile.get_format()))
        print("depth profile : {}x{}@{}_{}".format(depth_profile.get_width(), depth_profile.get_height(), depth_profile.get_fps(), depth_profile.get_format()))
    except Exception as exc:
        print(exc)
        return

    if args.mode == "HW":
        config.set_align_mode(OBAlignMode.SW_MODE if device_pid == 0x066B else OBAlignMode.HW_MODE)
    elif args.mode == "SW":
        config.set_align_mode(OBAlignMode.SW_MODE)
    else:
        config.set_align_mode(OBAlignMode.DISABLE)

    if args.enable_sync:
        try:
            pipeline.enable_frame_sync()
        except Exception as exc:
            print(exc)

    try:
        pipeline.start(config)
        print("Pipeline started successfully")
    except Exception as exc:
        print(exc)
        return

    try:
        camera_param = pipeline.get_camera_param()
        depth_intrinsics = camera_param.depth_intrinsic
        print(f"Depth intrinsics: fx={depth_intrinsics.fx}, fy={depth_intrinsics.fy}, cx={depth_intrinsics.cx}, cy={depth_intrinsics.cy}")
    except Exception as exc:
        print(f"Failed to get camera intrinsics: {exc}")
        depth_intrinsics = None

    print("Starting largest masked nut detection loop...")
    print("Press 'q' to quit")

    frame_count = 0
    missed_frame_count = 0
    start_time = cv2.getTickCount()
    fps = 0.0
    show_display = not args.no_display
    debug_interval = max(1, args.debug_interval)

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
            depth_values = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((depth_height, depth_width)).astype(np.float32) * depth_scale

            active_bbox = static_bbox if static_bbox is not None else node.latest_bbox
            masked_image, clipped_bbox = apply_white_mask(color_image, active_bbox, args.mask_padding)

            results = model(masked_image, conf=args.conf_threshold, verbose=False)
            nuts = []
            for result in results:
                if result.boxes is None:
                    continue
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)

                for box, conf, class_id in zip(boxes, confs, class_ids):
                    if class_id != args.nut_class_id:
                        continue
                    x1, y1, x2, y2 = [int(v) for v in box]
                    x1 = max(0, min(x1, depth_width - 1))
                    y1 = max(0, min(y1, depth_height - 1))
                    x2 = max(0, min(x2, depth_width - 1))
                    y2 = max(0, min(y2, depth_height - 1))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    bbox = (x1, y1, x2, y2)
                    area = float((x2 - x1) * (y2 - y1))
                    point_m = bbox_center_3d(bbox, depth_values, depth_intrinsics, args.depth_roi_half_size)
                    nuts.append(NutDetection(score=float(conf), bbox=bbox, area=area, point_m=point_m))

            largest = max(nuts, key=lambda det: det.area, default=None)
            node.publisher.publish(make_missing_msg() if largest is None else make_nut_msg(largest))

            frame_count += 1
            if frame_count % 30 == 0:
                elapsed_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
                fps = frame_count / max(elapsed_time, 1e-6)

            if frame_count % debug_interval == 0:
                if largest is None or largest.point_m is None:
                    print(f"largest_nut=missing mask_bbox={clipped_bbox}")
                else:
                    x_m, y_m, z_m = largest.point_m
                    print(
                        f"largest_nut=({x_m:.3f},{y_m:.3f},{z_m:.3f}) "
                        f"score={largest.score:.2f} bbox={largest.bbox} area={largest.area:.0f} mask_bbox={clipped_bbox}"
                    )

            if show_display:
                display_image = masked_image.copy()
                if clipped_bbox is not None:
                    cv2.rectangle(display_image, (clipped_bbox[0], clipped_bbox[1]), (clipped_bbox[2], clipped_bbox[3]), (255, 255, 255), 2)
                if largest is not None:
                    x1, y1, x2, y2 = largest.bbox
                    cv2.rectangle(display_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(display_image, "largest_nut", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(display_image, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Largest Masked Nut", display_image)
                key = cv2.waitKey(1)
                if key == ord("q") or key == ESC_KEY:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print("Largest masked nut detector terminated")


if __name__ == "__main__":
    main(sys.argv[1:])
