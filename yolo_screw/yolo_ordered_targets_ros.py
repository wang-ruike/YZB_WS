#!/usr/bin/env python3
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
from ultralytics import YOLO

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Int32MultiArray

from yolo_msgs.msg import KeyPoint2D, KeyPoint2DArray


ESC_KEY = 27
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
    class_name: str
    score: float
    bbox: Tuple[int, int, int, int]
    area: float
    point_m: Optional[Tuple[float, float, float]]


class OrderedTargetPubNode(Node):
    def __init__(self, topic_name: str, foundation_bbox_topic: str):
        super().__init__("ordered_yolo_node")
        self.publisher = self.create_publisher(KeyPoint2DArray, topic_name, 10)
        self.foundation_bbox_publisher = self.create_publisher(Int32MultiArray, foundation_bbox_topic, 10)


def ros_spin(node, executor):
    executor.add_node(node)
    try:
        executor.spin()
    except rclpy.executors.ExternalShutdownException:
        pass


def get_class_name(model, class_id: int) -> str:
    try:
        names = getattr(model, "names", {})
        if isinstance(names, dict):
            return str(names.get(int(class_id), f"class_{class_id}"))
        return str(names[int(class_id)])
    except Exception:
        return f"class_{class_id}"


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


def make_missing_msg(target_id: int) -> KeyPoint2D:
    msg = KeyPoint2D()
    msg.id = target_id
    msg.point.x = -1.0
    msg.point.y = -1.0
    msg.point.z = -1.0
    msg.score = 0.0
    return msg


def make_target_msg(target_id: int, detection: Detection3D) -> KeyPoint2D:
    if detection.point_m is None:
        return make_missing_msg(target_id)
    x_m, y_m, z_m = detection.point_m
    msg = KeyPoint2D()
    msg.id = target_id
    msg.point.x = float(x_m)
    msg.point.y = float(y_m)
    msg.point.z = float(z_m)
    msg.score = float(detection.score)
    return msg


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


def make_msg(targets) -> KeyPoint2DArray:
    msg_array = KeyPoint2DArray()
    for target_id, target_name in ORDERED_TARGETS:
        detection = targets[target_name]
        msg_array.data.append(make_missing_msg(target_id) if detection is None else make_target_msg(target_id, detection))
    return msg_array


def make_foundation_bbox_msg(targets) -> Int32MultiArray:
    msg = Int32MultiArray()
    foundation = targets["foundation"]
    if foundation is None:
        msg.data = [-1, -1, -1, -1]
    else:
        msg.data = [int(v) for v in foundation.bbox]
    return msg


def draw_targets(display_image, targets):
    colors = {
        "foundation": (255, 180, 0),
        "big_nut": (0, 255, 0),
        "medium_nut": (0, 220, 255),
        "small_nut": (255, 0, 255),
    }
    for _, target_name in ORDERED_TARGETS:
        detection = targets[target_name]
        if detection is None:
            continue
        x1, y1, x2, y2 = detection.bbox
        color = colors[target_name]
        cv2.rectangle(display_image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(display_image, target_name, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main(argv):
    rclpy.init()
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--mode", type=str, default="HW", choices=["HW", "SW", "NONE"])
    parser.add_argument("-s", "--enable_sync", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("-y", "--yolo_model", type=str, default=str(SCRIPT_DIR / "best.pt"))
    parser.add_argument("-c", "--conf_threshold", type=float, default=0.20)
    parser.add_argument("--topic", type=str, default="ordered_yolo_data")
    parser.add_argument("--foundation_bbox_topic", type=str, default="foundation_bbox")
    parser.add_argument("--nut_class_id", type=int, default=0)
    parser.add_argument("--foundation_class_id", type=int, default=2)
    parser.add_argument("--depth_roi_half_size", type=int, default=5)
    parser.add_argument("--no_display", action="store_true")
    parser.add_argument("--debug_interval", type=int, default=30)
    args = parser.parse_args(argv)

    node = OrderedTargetPubNode(args.topic, args.foundation_bbox_topic)
    executor = MultiThreadedExecutor()
    ros_thread = threading.Thread(target=ros_spin, args=(node, executor), daemon=True)
    ros_thread.start()

    yolo_model_path = Path(args.yolo_model).expanduser()
    print(f"Loading YOLO model from: {yolo_model_path}")
    try:
        model = YOLO(yolo_model_path)
        print("YOLO model loaded successfully")
        print(f"YOLO class names: {getattr(model, 'names', {})}")
        print(f"Publishing ordered targets to /{args.topic}: foundation, big_nut, medium_nut, small_nut")
        print(f"Publishing foundation bbox to /{args.foundation_bbox_topic}: [x1, y1, x2, y2]")
    except Exception as exc:
        print(f"Failed to load YOLO model: {exc}")
        return

    pipeline = Pipeline()
    device = pipeline.get_device()
    device_info = device.get_device_info()
    device_pid = device_info.get_pid()
    config = Config()

    try:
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
    except Exception as exc:
        print(exc)
        return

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
        print(
            f"Depth intrinsics: fx={depth_intrinsics.fx}, fy={depth_intrinsics.fy}, "
            f"cx={depth_intrinsics.cx}, cy={depth_intrinsics.cy}"
        )
    except Exception as exc:
        print(f"Failed to get camera intrinsics: {exc}")
        depth_intrinsics = None

    print("Starting ordered target detection loop...")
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
            depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((depth_height, depth_width))
            depth_values = depth_data.astype(np.float32) * depth_scale

            results = model(color_image, conf=args.conf_threshold, verbose=False)
            detections: List[Detection3D] = []

            for result in results:
                if result.boxes is None:
                    continue
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)

                for box, conf, class_id in zip(boxes, confs, class_ids):
                    if class_id not in (args.nut_class_id, args.foundation_class_id):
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
                    detections.append(
                        Detection3D(
                            class_id=int(class_id),
                            class_name=get_class_name(model, int(class_id)),
                            score=float(conf),
                            bbox=bbox,
                            area=area,
                            point_m=point_m,
                        )
                    )

            targets = select_ordered_targets(detections, args.nut_class_id, args.foundation_class_id)
            msg_array = make_msg(targets)
            node.publisher.publish(msg_array)
            node.foundation_bbox_publisher.publish(make_foundation_bbox_msg(targets))

            frame_count += 1
            if frame_count % 30 == 0:
                elapsed_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
                fps = frame_count / max(elapsed_time, 1e-6)

            if frame_count % debug_interval == 0:
                parts = []
                for target_id, target_name in ORDERED_TARGETS:
                    point = msg_array.data[target_id]
                    if point.point.x < 0:
                        parts.append(f"{target_name}=missing")
                    else:
                        parts.append(
                            f"{target_name}=({point.point.x:.3f},{point.point.y:.3f},{point.point.z:.3f}) score={point.score:.2f}"
                        )
                foundation = targets["foundation"]
                if foundation is None:
                    parts.append("foundation_bbox=missing")
                else:
                    parts.append(f"foundation_bbox={foundation.bbox}")
                print("Ordered targets: " + "; ".join(parts))

            if show_display:
                display_image = color_image.copy()
                draw_targets(display_image, targets)
                cv2.putText(display_image, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Ordered YOLO Targets", display_image)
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
        print("Ordered target detector terminated")


if __name__ == "__main__":
    main(sys.argv[1:])
