#!/usr/bin/env python3
import argparse

import rclpy
from rclpy.node import Node

from yolo_msgs.srv import ExecutePickPlace


class PickPlaceClient(Node):
    def __init__(self, service_name):
        super().__init__("pick_place_client")
        self.client = self.create_client(ExecutePickPlace, service_name)

    def call(self, args):
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for pick-place service...")

        request = ExecutePickPlace.Request()
        request.nut_point.x = args.nut_x
        request.nut_point.y = args.nut_y
        request.nut_point.z = args.nut_z
        request.table_z = args.table_z
        request.foundation_point.x = args.foundation_x
        request.foundation_point.y = args.foundation_y
        request.foundation_point.z = args.foundation_z

        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        return future.result()


def parse_args():
    parser = argparse.ArgumentParser(description="Call the mock pick-place service once.")
    parser.add_argument("--service_name", default="/pick_place/execute")
    parser.add_argument("--nut_x", type=float, required=True)
    parser.add_argument("--nut_y", type=float, required=True)
    parser.add_argument("--nut_z", type=float, default=0.0)
    parser.add_argument("--table_z", type=float, required=True)
    parser.add_argument("--foundation_x", type=float, required=True)
    parser.add_argument("--foundation_y", type=float, required=True)
    parser.add_argument("--foundation_z", type=float, default=0.0)
    return parser.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = PickPlaceClient(args.service_name)
    try:
        result = node.call(args)
        if result is None:
            raise RuntimeError("service call failed")
        node.get_logger().info(f"success={result.success} message={result.message}")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
