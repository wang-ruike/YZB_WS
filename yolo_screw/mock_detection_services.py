#!/usr/bin/env python3
import argparse
import time

import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node

from yolo_msgs.msg import KeyPoint2D
from yolo_msgs.srv import DetectLargestMaskedNut, DetectOrderedTargets


def make_point(target_id: int, x: float, y: float, z: float, score: float = 0.9) -> KeyPoint2D:
    point = KeyPoint2D()
    point.id = target_id
    point.point.x = x
    point.point.y = y
    point.point.z = z
    point.score = score
    return point


class MockDetectionServices(Node):
    def __init__(self, args):
        super().__init__("mock_detection_services")
        self.args = args
        self.largest_calls = 0
        self.create_service(DetectOrderedTargets, args.ordered_service_name, self.handle_ordered)
        self.create_service(DetectLargestMaskedNut, args.largest_service_name, self.handle_largest)
        self.get_logger().info(f"Mock ordered service ready: {args.ordered_service_name}")
        self.get_logger().info(f"Mock largest service ready: {args.largest_service_name}")

    def handle_ordered(self, request, response):
        time.sleep(min(max(request.stable_seconds, 0.0), self.args.max_delay))
        response.success = True
        response.message = "mock ordered targets stable"
        response.targets.data = [
            make_point(0, 0.35, -0.20, 0.80),
            make_point(1, 0.30, -0.20, 0.80),
            make_point(2, 0.28, -0.18, 0.80),
            make_point(3, 0.25, -0.16, 0.80),
        ]
        response.foundation_bbox.data = [100, 100, 240, 220]
        self.get_logger().info(response.message)
        return response

    def handle_largest(self, request, response):
        self.largest_calls += 1
        time.sleep(min(max(request.stable_seconds, 0.0), self.args.max_delay))
        if self.largest_calls <= self.args.fail_largest_attempts:
            response.success = False
            response.message = "mock largest masked nut failed"
            response.nut_count = 0
            self.get_logger().warn(response.message)
            return response
        response.success = True
        response.message = "mock largest masked nut stable"
        response.nut = make_point(0, 0.30, -0.20, 0.80)
        response.nut_count = max(0, 4 - self.largest_calls)
        self.get_logger().info(response.message)
        return response


def parse_args():
    parser = argparse.ArgumentParser(description="Mock A/B detection services for main controller testing.")
    parser.add_argument("--ordered_service_name", default="/detect_ordered_targets")
    parser.add_argument("--largest_service_name", default="/detect_largest_masked_nut")
    parser.add_argument("--max_delay", type=float, default=0.1)
    parser.add_argument("--fail_largest_attempts", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = MockDetectionServices(args)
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
