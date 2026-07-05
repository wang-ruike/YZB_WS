#!/usr/bin/env python3
import argparse
import time

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException

from yolo_msgs.srv import ExecutePickPlace


class MockPickPlaceService(Node):
    def __init__(self, args):
        super().__init__("mock_pick_place_service")
        self.args = args
        self.service = self.create_service(
            ExecutePickPlace,
            args.service_name,
            self.handle_execute_pick_place,
        )
        self.get_logger().info(f"Mock pick-place service ready: {args.service_name}, delay={args.delay:.2f}s")

    def handle_execute_pick_place(self, request, response):
        self.get_logger().info(
            "Mock request: nut=(%.3f, %.3f, %.3f), table_z=%.3f, foundation=(%.3f, %.3f, %.3f)"
            % (
                request.nut_point.x,
                request.nut_point.y,
                request.nut_point.z,
                request.table_z,
                request.foundation_point.x,
                request.foundation_point.y,
                request.foundation_point.z,
            )
        )
        time.sleep(self.args.delay)
        response.success = True
        response.message = "mock pick-place finished"
        self.get_logger().info(response.message)
        return response


def parse_args():
    parser = argparse.ArgumentParser(description="Mock black-box pick-place service for main controller development.")
    parser.add_argument(
        "--service_name",
        default="/pick_place/execute",
        help="ROS service name exposed by this mock",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="seconds to wait before returning success",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = MockPickPlaceService(args)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
