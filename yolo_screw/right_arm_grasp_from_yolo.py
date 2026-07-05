#!/usr/bin/env python3
"""
Subscribe to /yolo_data, transform the selected nut point from the head camera
frame to the robot base frame, then optionally run a simple right-arm grasp.

Default mode is DRY RUN: it only prints the planned poses. The default mapping
uses calibrated tabletop x/y coefficients and a fixed safe grasp z. Add
--execute only after the printed target coordinates are verified.
"""
'''
它现在的行为是：
订阅 /yolo_data
从一帧里选择 score 最高、id == 0、超过 --min_score 的目标
默认用 9 点桌面标定，把相机 x/y 映射成机器人 base/control x/y
z 轴使用固定抓取高度，不依赖相机深度
生成 pre_grasp 和 grasp 两个点
默认只打印，不动机器人
加 --execute 才会调用：right_arm/move_pose
right_arm/move_linear
right_hand/set_l6_joint

先干跑验证：
cd /home/wang/my_projects/YZB_ws
source yolo_screw/.venv/bin/activate
source /opt/ros/humble/setup.bash
source install/setup.bash

python3 yolo_screw/right_arm_grasp_from_yolo.py
它会打印类似：
score=0.407 camera=(0.218, -0.012, 0.827) base=(...) pre=(...) grasp=(...)
如需回退到 3D 外参模式，可以显式指定 --mapping_mode rigid 并传入头部相机外参，例如：
python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --camera_x 0.10 --camera_y 0.00 --camera_z 0.45 \
  --camera_roll 0.0 --camera_pitch 0.0 --camera_yaw 0.0
真正执行前还需要 source LBot 子工作区，并确认右臂 driver 已启动：
source lbot_arm_api/lbot_ws/install/setup.bash

python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --camera_x ... --camera_y ... --camera_z ... \
  --camera_roll ... --camera_pitch ... --camera_yaw ... \
  --execute
默认 planar 参数来自 9 个相机螺母坐标和最适合抓取状态下末端坐标的标定结果。
'''
import argparse
import math
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import UInt8MultiArray

from yolo_msgs.msg import KeyPoint2D, KeyPoint2DArray

MoveJ = None
MoveJP = None
MoveL = None
InverseKinematics = None


@dataclass
class GraspPlan:
    """A compact record of all important points for one grasp attempt."""

    camera_point: np.ndarray
    base_point: np.ndarray
    pre_grasp: np.ndarray
    final_grasp: np.ndarray
    grasp: np.ndarray
    score: float


def rotation_matrix_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return R = Rz(yaw) * Ry(pitch) * Rx(roll), using radians."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cr, -sr],
            [0.0, sr, cr],
        ]
    )
    ry = np.array(
        [
            [cp, 0.0, sp],
            [0.0, 1.0, 0.0],
            [-sp, 0.0, cp],
        ]
    )
    rz = np.array(
        [
            [cy, -sy, 0.0],
            [sy, cy, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return rz @ ry @ rx


def make_transform(translation, rpy) -> np.ndarray:
    """
    Build base_T_camera.

    The incoming YOLO point is in the camera frame:
      x: camera right, y: camera down, z: camera forward, unit m.

    base_T_camera maps that point into the robot base/control frame:
      p_base = base_T_camera * p_camera

    The translation and rpy values must be calibrated for the head-mounted
    Gemini2. The defaults are deliberately identity-ish placeholders.
    """
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix_from_rpy(*rpy)
    transform[:3, 3] = np.array(translation, dtype=float)
    return transform


class RightArmGraspFromYolo(Node):
    def __init__(self, args):
        super().__init__("right_arm_grasp_from_yolo")
        self.args = args
        self.executing = False
        self.task_started = False
        self.last_plan: Optional[GraspPlan] = None

        self.base_t_camera = make_transform(
            (args.camera_x, args.camera_y, args.camera_z),
            (args.camera_roll, args.camera_pitch, args.camera_yaw),
        )
        if args.mapping_mode == "planar" and args.fixed_grasp_z is None:
            raise RuntimeError("--fixed_grasp_z is required when --mapping_mode planar is used")

        self.move_joint_client = None
        self.ik_client = None
        self.move_pose_client = None
        self.move_linear_client = None
        self.hand_joint_pub = None
        self.hand_speed_pub = None
        self.hand_force_pub = None
        if args.execute:
            self.load_lbot_interfaces()
            self.move_joint_service = self.resolve_service_name("right_arm/move_joint")
            self.ik_service = self.resolve_service_name("right_arm/inverse_kinematics")
            self.move_pose_service = self.resolve_service_name("right_arm/move_pose")
            self.move_linear_service = self.resolve_service_name("right_arm/move_linear")
            self.move_joint_client = self.create_client(MoveJ, self.move_joint_service)
            self.ik_client = self.create_client(InverseKinematics, self.ik_service)
            self.move_pose_client = self.create_client(MoveJP, self.move_pose_service)
            self.move_linear_client = self.create_client(MoveL, self.move_linear_service)
            self.hand_joint_pub = self.create_publisher(UInt8MultiArray, "right_hand/set_l6_joint", 10)
            self.hand_speed_pub = self.create_publisher(UInt8MultiArray, "right_hand/set_l6_speed", 10)
            self.hand_force_pub = self.create_publisher(UInt8MultiArray, "right_hand/set_l6_force", 10)

        self.subscription = self.create_subscription(
            KeyPoint2DArray,
            "yolo_data",
            self.yolo_callback,
            10,
        )

        mode = "EXECUTE" if args.execute else "DRY RUN"
        self.get_logger().warn(f"Mode: {mode}")
        self.get_logger().info("Listening to /yolo_data")
        if args.mapping_mode == "planar":
            self.get_logger().info(
                "planar mapping: base_x=%.6f*cam_x + %.6f*cam_y + %.6f, "
                "base_y=%.6f*cam_x + %.6f*cam_y + %.6f, fixed_z=%.3f"
                % (
                    args.plane_a1,
                    args.plane_a2,
                    args.plane_a3,
                    args.plane_b1,
                    args.plane_b2,
                    args.plane_b3,
                    args.fixed_grasp_z,
                )
            )
            #用当前 planar 标定把相机坐标映射成机械臂坐标：base_x = -0.0065 * cam_x + -1.0020 * cam_y + 0.4536
            #base_y = -0.8749 * cam_x + -0.0158 * cam_y + 0.0042
            #base_z = -0.3566
        else:
            self.get_logger().info(
                "base_T_camera translation=(%.3f, %.3f, %.3f), rpy=(%.3f, %.3f, %.3f)"
                % (
                    args.camera_x,
                    args.camera_y,
                    args.camera_z,
                    args.camera_roll,
                    args.camera_pitch,
                    args.camera_yaw,
                )
            )

        if args.prepare_only:
            if not args.execute:
                raise RuntimeError("--prepare_only must be used together with --execute")
            self.get_logger().warn("Prepare-only mode: running the safe joint sequence once, then exiting.")
            self.prepare_only_timer = self.create_timer(0.5, self.prepare_only_timer_callback)

    def resolve_service_name(self, relative_name: str) -> str:
        """Resolve LBot service names, allowing driver namespaces such as /robot1."""
        prefix = self.args.service_prefix.strip()
        if not prefix or prefix == "/":
            return "/" + relative_name
        return prefix.rstrip("/") + "/" + relative_name

    def prepare_only_timer_callback(self):
        if self.executing:
            return
        self.executing = True
        self.prepare_only_timer.cancel()
        threading.Thread(target=self.prepare_only_worker, daemon=True).start()

    def prepare_only_worker(self):
        try:
            self.wait_for_prepare_service()
            self.run_prepare_sequence()
            self.get_logger().warn("Prepare-only sequence finished. Shutting down.")
        except Exception as exc:
            self.get_logger().error(f"Prepare-only sequence failed: {exc}")
        finally:
            rclpy.shutdown()

    def load_lbot_interfaces(self):
        """Import LBot services only when execute mode is explicitly requested."""
        global MoveJ, MoveJP, MoveL, InverseKinematics
        try:
            from lbot_arm_interfaces.srv import MoveJ as MoveJType
            from lbot_arm_interfaces.srv import MoveJP as MoveJPType
            from lbot_arm_interfaces.srv import MoveL as MoveLType
            from lbot_arm_interfaces.srv import InverseKinematics as InverseKinematicsType
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Cannot import lbot_arm_interfaces. Build/source lbot_arm_api/lbot_ws before "
                "running with --execute:\n"
                "  cd /home/wang/my_projects/YZB_ws/lbot_arm_api/lbot_ws\n"
                "  source /opt/ros/humble/setup.bash\n"
                "  colcon build\n"
                "  source install/setup.bash"
            ) from exc
        MoveJ = MoveJType
        MoveJP = MoveJPType
        MoveL = MoveLType
        InverseKinematics = InverseKinematicsType

    def yolo_callback(self, msg: KeyPoint2DArray):
        if self.executing:
            return
        if self.args.execute and self.task_started and not self.args.continuous:
            return
        if not msg.data:
            return

        plan = self.select_grasp_plan(msg.data)
        if plan is None:
            return

        self.last_plan = plan
        self.print_plan(plan)

        if not self.args.execute:
            return

        self.executing = True
        self.task_started = True
        threading.Thread(target=self.execute_plan_worker, args=(plan,), daemon=True).start()

    def execute_plan_worker(self, plan: GraspPlan):
        try:
            self.execute_plan(plan)
        except Exception as exc:
            self.get_logger().error(f"Grasp sequence failed: {exc}")
        finally:
            self.executing = False

    def select_grasp_plan(self, points) -> Optional[GraspPlan]:
        """Select the highest-confidence nut point inside the calibrated table area."""
        valid_plans = []
        for point in points:
            if point.id != self.args.class_id:
                continue
            if point.score < self.args.min_score:
                continue
            if point.point.z <= 0.0:
                continue
            if not self.point_is_inside_camera_roi(point):
                self.get_logger().warn(
                    "Reject target outside calibrated camera ROI: score=%.3f camera=(%.3f, %.3f, %.3f)"
                    % (point.score, point.point.x, point.point.y, point.point.z)
                )
                continue
            plan = self.make_grasp_plan(point)
            if not self.plan_is_inside_workspace(plan):
                self.get_logger().warn(
                    "Reject target outside workspace: score=%.3f base=(%.3f, %.3f, %.3f) final=(%.3f, %.3f, %.3f)"
                    % (plan.score, *plan.base_point, *plan.final_grasp)
                )
                continue
            valid_plans.append(plan)

        if not valid_plans:
            self.get_logger().warn("No detected nut is inside the configured workspace.")
            return None

        return max(valid_plans, key=lambda plan: plan.score)

    def point_is_inside_camera_roi(self, point: KeyPoint2D) -> bool:
        return (
            self.args.min_cam_x <= point.point.x <= self.args.max_cam_x
            and self.args.min_cam_y <= point.point.y <= self.args.max_cam_y
            and self.args.min_cam_z <= point.point.z <= self.args.max_cam_z
        )

    def make_grasp_plan(self, target: KeyPoint2D) -> GraspPlan:
        camera_point = np.array([target.point.x, target.point.y, target.point.z, 1.0], dtype=float)
        if self.args.mapping_mode == "planar":
            base_point = np.array(
                [
                    self.args.plane_a1 * camera_point[0] + self.args.plane_a2 * camera_point[1] + self.args.plane_a3,
                    self.args.plane_b1 * camera_point[0] + self.args.plane_b2 * camera_point[1] + self.args.plane_b3,
                    self.args.fixed_grasp_z,
                ],
                dtype=float,
            )
        else:
            base_point = (self.base_t_camera @ camera_point)[:3]

        # Approach from above in the robot base/control frame. If your base Z
        # direction is opposite, change --approach-axis or the sign convention.
        approach = np.zeros(3)
        approach[self.args.approach_axis] = self.args.pre_grasp_height

        grasp_offset = np.zeros(3)
        grasp_offset[self.args.approach_axis] = self.args.grasp_offset

        pre_grasp = base_point + approach
        grasp = base_point + grasp_offset
        final_offset = np.zeros(3)
        final_offset[self.args.approach_axis] = self.args.final_grasp_descent
        final_grasp = pre_grasp + final_offset

        return GraspPlan(
            camera_point=camera_point[:3],
            base_point=base_point,
            pre_grasp=pre_grasp,
            final_grasp=final_grasp,
            grasp=grasp,
            score=target.score,
        )

    def print_plan(self, plan: GraspPlan):
        self.get_logger().info(
            "score=%.3f camera=(%.3f, %.3f, %.3f) base=(%.3f, %.3f, %.3f) "
            "pre=(%.3f, %.3f, %.3f) final=(%.3f, %.3f, %.3f) grasp_ref=(%.3f, %.3f, %.3f)"
            % (
                plan.score,
                *plan.camera_point,
                *plan.base_point,
                *plan.pre_grasp,
                *plan.final_grasp,
                *plan.grasp,
            )
        )

    def plan_is_inside_workspace(self, plan: GraspPlan) -> bool:
        x, y, z = plan.final_grasp
        return (
            self.args.min_x <= x <= self.args.max_x
            and self.args.min_y <= y <= self.args.max_y
            and self.args.min_z <= z <= self.args.max_z
        )

    def execute_plan(self, plan: GraspPlan):
        self.wait_for_motion_services()

        self.get_logger().warn("Running right-arm safe prepare joint sequence.")
        self.run_prepare_sequence()
        if self.args.stop_after == "prepare":
            self.get_logger().warn("Stopped after prepare sequence by --stop_after prepare.")
            return

        # L6 hand values follow the existing demo:
        #   open:  near 128
        #   close: near 250
        self.publish_hand(self.args.hand_speed)
        time.sleep(0.2)
        self.publish_hand(self.args.hand_force, topic="force")
        time.sleep(0.2)
        self.publish_hand(self.args.hand_open)
        time.sleep(self.args.hand_wait)

        self.get_logger().warn("Moving right arm to pre-grasp pose.")
        pre_grasp_joints = self.move_to_pre_grasp(plan.pre_grasp)
        if self.args.stop_after == "pre_grasp":
            self.get_logger().warn("Stopped after pre-grasp pose by --stop_after pre_grasp.")
            return

        self.get_logger().warn(
            "Moving to final-grasp pose: %.3fm along approach axis, J%d offset %.3frad."
            % (self.args.final_grasp_descent, self.args.final_grasp_j5_index + 1, self.args.final_grasp_j5_offset)
        )
        self.move_to_final_grasp(plan.final_grasp, pre_grasp_joints)
        if self.args.stop_after in ("final_grasp", "grasp"):
            self.get_logger().warn(f"Stopped after final-grasp pose by --stop_after {self.args.stop_after}.")
            return

        self.get_logger().warn("Closing right hand.")
        self.publish_hand(self.args.hand_close)
        time.sleep(self.args.hand_wait)
        if self.args.stop_after == "close":
            self.get_logger().warn("Stopped after hand close by --stop_after close.")
            return

        self.get_logger().warn("Lifting object.")
        self.send_move_linear(plan.pre_grasp)

        if self.args.return_prepare:
            self.get_logger().warn("Returning with reverse prepare joint sequence.")
            self.run_prepare_sequence(reverse=True)

        self.get_logger().warn("Grasp sequence finished.")

    def wait_for_motion_services(self):
        for name, client in [
            (self.move_joint_service, self.move_joint_client),
            (self.ik_service, self.ik_client),
            (self.move_pose_service, self.move_pose_client),
            (self.move_linear_service, self.move_linear_client),
        ]:
            while not client.wait_for_service(timeout_sec=1.0):
                self.get_logger().info(f"Waiting for {name} service...")

    def wait_for_prepare_service(self):
        while not self.move_joint_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info(f"Waiting for {self.move_joint_service} service...")

    def prepare_waypoints(self):
        return [
            ("backward_avoid_table", [-1.054, -0.335, -0.000, -1.171, -0.000, 0.003, -0.001]),
            ("raise_upper_arm", [-0.940, -0.358, 0.018, -1.073, -0.002, -0.826, 0.003]),
            ("raise_forearm", [-0.979, -0.376, 0.134, -1.569, 0.180, -1.006, -0.046]),
            ("palm_parallel_ready", [-0.663, -0.434, 0.166, -1.816, -1.047, -0.136, -0.277]),
        ]

    def ready_joints(self):
        return self.prepare_waypoints()[-1][1]

    def run_prepare_sequence(self, reverse: bool = False):
        """
        Move through the four tested right-arm joint waypoints before grasping.

        These joint angles are in radians from the real-robot test notes:
          1. move backward to avoid lifting/hitting the table
          2. raise upper arm
          3. raise forearm
          4. palm roughly parallel, ready for visual target approach
        """
        if self.args.skip_prepare:
            self.get_logger().warn("Skipping prepare sequence because --skip_prepare is set.")
            return

        waypoints = self.prepare_waypoints()
        if reverse:
            waypoints = list(reversed(waypoints))

        for name, joints in waypoints:
            label = "Return waypoint" if reverse else "Prepare waypoint"
            self.get_logger().warn(f"{label}: {name}")
            try:
                self.send_move_joint(joints)
            except Exception as exc:
                raise RuntimeError(f"{label} '{name}' failed with joints={joints}: {exc}") from exc
            time.sleep(self.args.prepare_wait)

    def move_to_pre_grasp(self, position: np.ndarray):
        if self.args.use_ik_pre_grasp:
            try:
                joints = self.solve_ik(position, self.ready_joints())
                self.get_logger().warn(
                    "IK pre-grasp joints: " + ", ".join(f"{value:.3f}" for value in joints)
                )
                self.send_move_joint(joints)
                return joints
            except Exception as exc:
                if not self.args.fallback_move_pose:
                    raise
                self.get_logger().error(f"IK pre-grasp failed, falling back to MoveJP: {exc}")
        self.send_move_pose(position)
        return None

    def move_to_final_grasp(self, position: np.ndarray, pre_grasp_joints):
        if pre_grasp_joints is None:
            self.get_logger().warn("No pre-grasp joint seed available; using ready joints for final-grasp IK.")
            seed_joints = self.ready_joints()
        else:
            seed_joints = list(pre_grasp_joints)

        if not 0 <= self.args.final_grasp_j5_index < len(seed_joints):
            raise RuntimeError("--final_grasp_j5_index is outside the joint seed length")

        seed_joints[self.args.final_grasp_j5_index] += self.args.final_grasp_j5_offset
        joints = self.solve_ik(position, seed_joints)
        self.get_logger().warn(
            "IK final-grasp joints: " + ", ".join(f"{value:.3f}" for value in joints)
        )
        self.send_move_joint(joints)

    def solve_ik(self, position: np.ndarray, seed_joints):
        req = InverseKinematics.Request()
        req.joints = [float(v) for v in seed_joints]
        req.position.x = float(position[0])
        req.position.y = float(position[1])
        req.position.z = float(position[2])
        req.euler.x = self.args.ee_roll
        req.euler.y = self.args.ee_pitch
        req.euler.z = self.args.ee_yaw

        future = self.ik_client.call_async(req)
        self.wait_for_future(future)
        self.check_service_result(self.ik_service, future)
        return [float(v) for v in future.result().joints]

    def send_move_joint(self, joints):
        req = MoveJ.Request()
        req.joints = [float(v) for v in joints]
        req.speed = self.args.prepare_speed
        req.acce = self.args.prepare_accel
        req.block = True

        future = self.move_joint_client.call_async(req)
        self.wait_for_future(future)
        self.check_service_result(self.move_joint_service, future)

    def send_move_pose(self, position: np.ndarray):
        req = MoveJP.Request()
        self.fill_motion_request(req, position)
        future = self.move_pose_client.call_async(req)
        self.wait_for_future(future)
        self.check_service_result(self.move_pose_service, future)

    def send_move_linear(self, position: np.ndarray):
        req = MoveL.Request()
        self.fill_motion_request(req, position)
        future = self.move_linear_client.call_async(req)
        self.wait_for_future(future)
        self.check_service_result(self.move_linear_service, future)

    def fill_motion_request(self, req, position: np.ndarray):
        req.position.x = float(position[0])
        req.position.y = float(position[1])
        req.position.z = float(position[2])

        # Fixed right-arm grasp orientation. Tune this after confirming the
        # tool frame and palm direction on the real robot.
        req.euler.x = self.args.ee_roll
        req.euler.y = self.args.ee_pitch
        req.euler.z = self.args.ee_yaw

        req.speed = self.args.speed
        req.acce = self.args.accel
        req.block = True

    def check_service_result(self, name: str, future):
        if future.result() is None:
            raise RuntimeError(f"{name} failed: no service response")
        if not future.result().success:
            raise RuntimeError(f"{name} returned success=false")

    def wait_for_future(self, future, timeout_sec: Optional[float] = None):
        start_time = time.monotonic()
        while rclpy.ok() and not future.done():
            if timeout_sec is not None and time.monotonic() - start_time > timeout_sec:
                raise TimeoutError("service call timed out")
            time.sleep(0.02)

    def publish_hand(self, values, topic: str = "joint"):
        msg = UInt8MultiArray()
        msg.data = [int(v) for v in values]
        if topic == "force":
            self.hand_force_pub.publish(msg)
        elif topic == "speed":
            self.hand_speed_pub.publish(msg)
        else:
            self.hand_joint_pub.publish(msg)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--execute", action="store_true", help="actually move the robot")
    parser.add_argument(
        "--service_prefix",
        type=str,
        default="/robot1",
        help="namespace prefix for LBot services, e.g. /robot1 or /",
    )
    parser.add_argument(
        "--prepare_only",
        action="store_true",
        help="with --execute, run only the four tested right-arm prepare joint waypoints and exit",
    )
    parser.add_argument("--class_id", type=int, default=0, help="YOLO class id for nut/screw")
    parser.add_argument("--min_score", type=float, default=0.50, help="minimum YOLO confidence")
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="allow repeated grasp attempts from continuous /yolo_data; default is one-shot",
    )

    # Camera-to-base extrinsic, base_T_camera.
    #
    # Current rough initial guess:
    #   - Gemini2 is near the midpoint of the two shoulder/arm-1 motor centers.
    #   - Camera is about 20 cm above that point.
    #   - Camera looks forward and downward by about 45 deg.
    #
    # Assumed robot control frame for this guess:
    #   x forward, y left, z upward. Therefore the right arm is usually y < 0,
    #   and the tabletop is usually below the shoulder frame, z < 0.
    #
    # Assumed camera optical frame:
    #   x camera right, y camera down, z camera forward.
    #
    # The resulting rough RPY is roll=-135 deg, pitch=0 deg, yaw=-90 deg.
    # Treat these as calibration starting values only.
    parser.add_argument("--camera_x", type=float, default=0.0, help="camera origin x in robot base frame, m")
    parser.add_argument("--camera_y", type=float, default=0.0, help="camera origin y in robot base frame, m")
    parser.add_argument("--camera_z", type=float, default=0.20, help="camera origin z in robot base frame, m")
    parser.add_argument("--camera_roll", type=float, default=-2.35619449, help="camera roll in base frame, rad")
    parser.add_argument("--camera_pitch", type=float, default=0.0, help="camera pitch in base frame, rad")
    parser.add_argument("--camera_yaw", type=float, default=-1.57079633, help="camera yaw in base frame, rad")

    # Mapping mode. The default planar mode comes from the 9-point tabletop
    # calibration on 2026-07-05. It maps camera x/y to robot base x/y and uses
    # a fixed safe grasp z, so camera depth is only used to reject invalid
    # detections. Rigid mode remains available for future full 3D extrinsics.
    parser.add_argument(
        "--mapping_mode",
        choices=["rigid", "planar"],
        default="planar",
        help="coordinate mapping mode: rigid uses base_T_camera, planar uses 2D table mapping",
    )
    parser.add_argument("--plane_a1", type=float, default=-0.0065, help="planar base_x coefficient for cam_x")
    parser.add_argument("--plane_a2", type=float, default=-1.0020, help="planar base_x coefficient for cam_y")
    parser.add_argument("--plane_a3", type=float, default=0.4536, help="planar base_x offset")
    parser.add_argument("--plane_b1", type=float, default=-0.8749, help="planar base_y coefficient for cam_x")
    parser.add_argument("--plane_b2", type=float, default=-0.0158, help="planar base_y coefficient for cam_y")
    parser.add_argument("--plane_b3", type=float, default=0.0042, help="planar base_y offset")
    parser.add_argument(
        "--fixed_grasp_z",
        type=float,
        default=-0.3566,
        help="fixed robot base z for planar grasp target, m",
    )

    # Approach axis in robot base/control frame: 0=x, 1=y, 2=z.
    parser.add_argument("--approach_axis", type=int, default=2, help="approach axis in base frame: 0=x, 1=y, 2=z")
    parser.add_argument("--pre_grasp_height", type=float, default=0.08, help="height offset above target before descent, m")
    parser.add_argument("--grasp_offset", type=float, default=0.0, help="final grasp offset along approach axis, m")
    parser.add_argument(
        "--final_grasp_descent",
        type=float,
        default=-0.10,
        help="offset from pre-grasp to final-grasp along approach axis, m; negative lowers along +Z-up frames",
    )
    parser.add_argument(
        "--final_grasp_j5_index",
        type=int,
        default=4,
        help="0-based joint index for the J5 wrist bias used as final-grasp IK seed",
    )
    parser.add_argument(
        "--final_grasp_j5_offset",
        type=float,
        default=-math.pi / 2.0,
        help="joint offset added to J5 seed before final-grasp IK, rad",
    )

    # Camera ROI from the 9 calibration points, widened slightly for normal
    # placement error. This rejects YOLO false positives outside the calibrated
    # tabletop patch before score-based target selection.
    parser.add_argument("--min_cam_x", type=float, default=0.16, help="minimum allowed camera x for target selection, m")
    parser.add_argument("--max_cam_x", type=float, default=0.48, help="maximum allowed camera x for target selection, m")
    parser.add_argument("--min_cam_y", type=float, default=0.02, help="minimum allowed camera y for target selection, m")
    parser.add_argument("--max_cam_y", type=float, default=0.33, help="maximum allowed camera y for target selection, m")
    parser.add_argument("--min_cam_z", type=float, default=0.65, help="minimum allowed camera z for target selection, m")
    parser.add_argument("--max_cam_z", type=float, default=0.90, help="maximum allowed camera z for target selection, m")

    # End-effector orientation, copied from the current right-arm demos.
    parser.add_argument("--ee_roll", type=float, default=0.0, help="right hand/tool target roll for MoveJP/MoveL, rad")
    parser.add_argument("--ee_pitch", type=float, default=-1.57, help="right hand/tool target pitch for MoveJP/MoveL, rad")
    parser.add_argument("--ee_yaw", type=float, default=0.0, help="right hand/tool target yaw for MoveJP/MoveL, rad")
    parser.add_argument("--speed", type=float, default=0.3, help="MoveJP/MoveL speed")
    parser.add_argument("--accel", type=float, default=0.3, help="MoveJP/MoveL acceleration")
    parser.add_argument(
        "--use_ik_pre_grasp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use IK seeded by the ready joint posture for pre-grasp, to reduce wrist changes",
    )
    parser.add_argument(
        "--fallback_move_pose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="if IK pre-grasp fails, try MoveJP for the same pre-grasp pose",
    )
    parser.add_argument(
        "--return_prepare",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="after lifting, return through the prepare waypoints in reverse order",
    )
    parser.add_argument(
        "--stop_after",
        choices=["none", "prepare", "pre_grasp", "final_grasp", "grasp", "close"],
        default="none",
        help="in execute mode, stop after a selected stage for step-by-step testing",
    )

    # Right-arm joint-space prepare sequence. These controls affect only the
    # four tested safety waypoints before the visual grasp motion starts.
    parser.add_argument("--skip_prepare", action="store_true", help="skip the four prepare joint waypoints in full grasp mode")
    parser.add_argument("--prepare_speed", type=float, default=0.5, help="MoveJ speed for the prepare waypoints")
    parser.add_argument("--prepare_accel", type=float, default=0.5, help="MoveJ acceleration for the prepare waypoints")
    parser.add_argument("--prepare_wait", type=float, default=0.2, help="wait time after each prepare waypoint, s")

    # Conservative workspace bounds from the current 9-point calibration area.
    parser.add_argument("--min_x", type=float, default=0.12, help="minimum allowed grasp x in execute mode, m")
    parser.add_argument("--max_x", type=float, default=0.45, help="maximum allowed grasp x in execute mode, m")
    parser.add_argument("--min_y", type=float, default=-0.42, help="minimum allowed grasp y in execute mode, m")
    parser.add_argument("--max_y", type=float, default=-0.14, help="maximum allowed grasp y in execute mode, m")
    parser.add_argument("--min_z", type=float, default=-0.60, help="minimum allowed grasp z in execute mode, m")
    parser.add_argument("--max_z", type=float, default=0.20, help="maximum allowed grasp z in execute mode, m")

    parser.add_argument("--hand_open", type=int, nargs=6, default=[128, 128, 128, 128, 128, 128], help="L6 open joint values")
    parser.add_argument("--hand_close", type=int, nargs=6, default=[250, 250, 250, 250, 250, 250], help="L6 close joint values")
    parser.add_argument("--hand_speed", type=int, nargs=6, default=[200, 200, 200, 200, 200, 200], help="L6 speed values")
    parser.add_argument("--hand_force", type=int, nargs=6, default=[200, 200, 200, 200, 200, 200], help="L6 force/torque values")
    parser.add_argument("--hand_wait", type=float, default=1.0, help="wait time after opening/closing hand, s")

    return parser.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    node = RightArmGraspFromYolo(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
