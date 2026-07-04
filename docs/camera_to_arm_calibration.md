# Camera to Arm Calibration Guide

This guide records the current calibration workflow on `shiyou`.

Goal:

```text
/yolo_data camera point + /robot1/right_arm/pose_states robot pose
-> collect 9 paired points
-> estimate camera-to-base parameters for right_arm_grasp_from_yolo.py
```

## Prerequisites

Run all commands on `shiyou`:

```bash
ssh shiyou
```

The current workspace is:

```bash
cd ~/yizhi-cup/YZB_WS
```

This machine uses ROS2 Jazzy:

```bash
source /opt/ros/jazzy/setup.bash
```

The Python virtual environment is:

```bash
source ~/yizhi-cup/venv/bin/activate
```

## Terminal 1: Start YOLO Detection

This terminal starts Orbbec + YOLO and publishes nut coordinates to `/yolo_data`.

```bash
cd ~/yizhi-cup/YZB_WS
source ~/yizhi-cup/venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash

python3 yolo_screw/yolo_detect_ros.py --debug_interval 10 --no_display
```

Expected output:

```text
Detections: 1 | id=0 score=... xyz=(..., ..., ...)m
```

## Terminal 2: Start Robot Driver

This terminal starts the LBot driver and publishes right-arm pose states.

```bash
cd ~/yizhi-cup/YZB_WS/lbot_arm_api/lbot_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 launch lbot_driver lbot_start_driver.launch.py
```

Keep this terminal running.

To confirm right-arm services in another shell:

```bash
cd ~/yizhi-cup/YZB_WS
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source lbot_arm_api/lbot_ws/install/setup.bash

ros2 service list | grep right_arm
```

Expected namespace:

```text
/robot1/right_arm/move_joint
/robot1/right_arm/move_pose
/robot1/right_arm/move_linear
/robot1/right_arm/inverse_kinematics
```

## Terminal 3: Start Calibration Web UI

This terminal starts a small web page that subscribes to:

```text
/yolo_data
/robot1/right_arm/pose_states
```

```bash
cd ~/yizhi-cup/YZB_WS
source ~/yizhi-cup/venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source lbot_arm_api/lbot_ws/install/setup.bash

python3 yolo_screw/calibration_web.py --port 8080
```

Open from the Mac browser:

```text
http://shiyou:8080
```

If `shiyou` does not resolve, get the server IP:

```bash
hostname -I
```

Then open:

```text
http://<server-ip>:8080
```

## How to Collect 9 Points

Use a 3x3 layout on the table:

```text
left_front    center_front    right_front
left_middle   center          right_middle
left_back     center_back     right_back
```

For each point:

1. Put the nut at the target table position.
2. Wait until the web UI shows a stable YOLO coordinate.
3. Click the left button in the matching card to save the current nut camera coordinate.
4. Move the right-arm end effector to the same physical nut center.
5. Keep the same TCP convention for all points, usually the gripper center.
6. Click the right button in the same card to save the current right-arm coordinate.
7. Repeat until all 9 cards are complete.

Each card has two independent captures:

```text
left side:  nut coordinate from /yolo_data
right side: right-arm coordinate from /robot1/right_arm/pose_states
```

The point is considered complete only after both sides are captured.

Captured data is saved to:

```text
~/yizhi-cup/YZB_WS/yolo_screw/calibration_points.csv
```

The web UI estimates these parameters after at least 3 points:

```text
--camera_x
--camera_y
--camera_z
--camera_roll
--camera_pitch
--camera_yaw
```

Use the full 9 points before trusting the result.

For tabletop nut grasping, prefer the web UI's `planar` result:

```text
base_x = plane_a1 * cam_x + plane_a2 * cam_y + plane_a3
base_y = plane_b1 * cam_x + plane_b2 * cam_y + plane_b3
base_z = fixed_grasp_z
```

This avoids using the Orbbec depth value as the final grasp height. It is more
stable when all nuts are on the same table plane.

The web UI also shows:

```text
xy_rmse
xy_max_error
fixed_grasp_z_mean
fixed_grasp_z_median
fixed_grasp_z_safe
z_std
```

Use `fixed_grasp_z_mean` as the initial `--fixed_grasp_z`, then tune it manually
in small steps during low-speed testing. A safer first test is to stop at
`pre_grasp` before descending.

The web UI prints three fixed-Z candidates:

```text
fixed_grasp_z_mean    average robot z from all calibration points
fixed_grasp_z_median  median robot z from all calibration points
fixed_grasp_z_safe    median + 0.01m, 1 cm higher for first low-speed tests
```

Use `fixed_grasp_z_safe` first when testing `--stop_after pre_grasp` or before
the first descent. After XY is confirmed, lower it gradually if the gripper is
too high.

## Start Grasp Script With 2D Table Mapping

After the web UI shows the planar result, copy the `--mapping_mode planar`
parameters into `right_arm_grasp_from_yolo.py`.

Current calibrated parameters:

```bash
--mapping_mode planar \
--plane_a1 -0.17866361 \
--plane_a2 -0.82442344 \
--plane_a3 0.32813642 \
--plane_b1 -0.65309037 \
--plane_b2 -0.12570690 \
--plane_b3 -0.18070778 \
--fixed_grasp_z -0.41163245
```

First run without `--execute` to check the printed `base`, `pre`, and `grasp`
coordinates:

```bash
cd ~/yizhi-cup/YZB_WS
source ~/yizhi-cup/venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source lbot_arm_api/lbot_ws/install/setup.bash

python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --service_prefix /robot1 \
  --mapping_mode planar \
  --plane_a1 -0.17866361 \
  --plane_a2 -0.82442344 \
  --plane_a3 0.32813642 \
  --plane_b1 -0.65309037 \
  --plane_b2 -0.12570690 \
  --plane_b3 -0.18070778 \
  --fixed_grasp_z -0.41163245
```

Then run a low-speed pre-grasp test. This moves to the target point above the
nut and stops before descending:

```bash
python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --execute \
  --service_prefix /robot1 \
  --mapping_mode planar \
  --plane_a1 -0.17866361 \
  --plane_a2 -0.82442344 \
  --plane_a3 0.32813642 \
  --plane_b1 -0.65309037 \
  --plane_b2 -0.12570690 \
  --plane_b3 -0.18070778 \
  --fixed_grasp_z -0.41163245 \
  --stop_after pre_grasp \
  --speed 0.1 \
  --accel 0.1 \
  --prepare_speed 0.15 \
  --prepare_accel 0.15
```

Tune `--fixed_grasp_z` manually after the pre-grasp position is correct. More
negative values move lower in the current robot base frame; less negative
values move higher. Start with small steps:

```text
-0.4052  median calibrated table value
-0.3952  safe first test, 1 cm higher
-0.4152  1 cm lower than median
```

Do not test descent until the pre-grasp XY position is visually correct.

## What the Robot Coordinate Means

The robot coordinate saved by the web UI comes from:

```text
/robot1/right_arm/pose_states
```

This is the current right-arm pose reported by the LBot driver in `base_link`.
It should be treated as the right arm tool/end-effector pose.

It is not automatically guaranteed to be the fingertip position. Whether it is
the palm center, flange center, or configured TCP depends on the robot driver's
current tool frame. For calibration, use one physical convention consistently:

```text
recommended: gripper center / intended grasp center
```

If the driver pose is actually the flange or palm frame, the final automatic
grasp may still need a fixed TCP offset before descending to the nut.

## Verification Commands

Check YOLO topic:

```bash
cd ~/yizhi-cup/YZB_WS
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 topic echo /yolo_data --once
```

Check right-arm pose:

```bash
cd ~/yizhi-cup/YZB_WS
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source lbot_arm_api/lbot_ws/install/setup.bash

ros2 topic echo /robot1/right_arm/pose_states --once
```

Check web backend state:

```bash
curl -s http://127.0.0.1:8080/api/state | python3 -m json.tool
```

## Safety Notes

Do not run full automatic grasp before calibration is verified.

Recommended sequence:

```text
1. Confirm /yolo_data is stable.
2. Confirm /robot1/right_arm/pose_states is updating.
3. Run prepare_only once at low speed.
4. Collect 9 calibration points.
5. Review estimated RMSE and max error.
6. Dry-run right_arm_grasp_from_yolo.py without --execute.
7. Execute with --stop_after pre_grasp at low speed.
8. Only then test descent and grasp.
```

Prepare-only test:

```bash
cd ~/yizhi-cup/YZB_WS
source ~/yizhi-cup/venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source lbot_arm_api/lbot_ws/install/setup.bash

python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --execute \
  --prepare_only \
  --service_prefix /robot1 \
  --prepare_speed 0.15 \
  --prepare_accel 0.15 \
  --prepare_wait 1.0
```

Dry-run after calibration with planar mapping:

```bash
cd ~/yizhi-cup/YZB_WS
source ~/yizhi-cup/venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source lbot_arm_api/lbot_ws/install/setup.bash

python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --service_prefix /robot1 \
  --mapping_mode planar \
  --plane_a1 <value> \
  --plane_a2 <value> \
  --plane_a3 <value> \
  --plane_b1 <value> \
  --plane_b2 <value> \
  --plane_b3 <value> \
  --fixed_grasp_z <value>
```

First low-speed execution should stop before descent:

```bash
python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --execute \
  --service_prefix /robot1 \
  --mapping_mode planar \
  --plane_a1 <value> \
  --plane_a2 <value> \
  --plane_a3 <value> \
  --plane_b1 <value> \
  --plane_b2 <value> \
  --plane_b3 <value> \
  --fixed_grasp_z <value> \
  --stop_after pre_grasp \
  --speed 0.1 \
  --accel 0.1 \
  --prepare_speed 0.15 \
  --prepare_accel 0.15
```
