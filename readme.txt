1.#################
执行之前是一定要colcon build环境的，然后再进入env环境；
首先编译ros包；然后再运行python 识别代码
deactivate

cd /home/wang/my_projects/YZB_ws/lbot_arm_api/lbot_ws
source /opt/ros/humble/setup.bash

rm -rf build install log
colcon build
source install/setup.bash

运行Python Yolo抓取脚本时候再进入env
cd /home/wang/my_projects/YZB_ws

source yolo_screw/.venv/bin/activate
source /opt/ros/humble/setup.bash
source install/setup.bash
source lbot_arm_api/lbot_ws/install/setup.bash

编译 ROS2 消息/接口包：不要开 venv
运行 YOLO Python：可以开 venv

python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --execute \
  --prepare_only \
  --prepare_speed 0.2 \
  --prepare_accel 0.2 \
  --prepare_wait 0.5

2.######################


然后开始跑之前还需要launch driver
先开一个终端启动 driver：
cd /home/wang/my_projects/YZB_ws/lbot_arm_api/lbot_ws

source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch lbot_driver lbot_start_driver.launch.py
再开第二个终端确认服务是否存在：
cd /home/wang/my_projects/YZB_ws/lbot_arm_api/lbot_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 service list | grep right_arm
你应该能看到类似：
/right_arm/move_joint
/right_arm/move_pose
/right_arm/move_linear
/right_arm/set_enable
/right_arm/set_emergency_stop
然后第三个终端再运行你的测试脚本：
cd /home/wang/my_projects/YZB_ws

source yolo_screw/.venv/bin/activate
source /opt/ros/humble/setup.bash
source install/setup.bash
source lbot_arm_api/lbot_ws/install/setup.bash

python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --execute \
  --prepare_only \
  --prepare_speed 0.3 \
  --prepare_accel 0.3 \
  --prepare_wait 0.5

############################

api：https://gitee.com/meng_fan_ji/lbot_arm_api.git

Orbbec + YOLO 检测目标 → /yolo_data → 坐标转换到机器人基坐标 → 选择左臂/右臂或双臂协同 
→ 调 IK 或 MoveL/MoveJP → 控制灵巧手闭合 → 抬起/放置。

yolo识别所需要的msgs是需要ros的，因为它是话题的类型和接口

向后第一个点位 避免掀桌 
-1.054, -0.335, -0.000, -1.171, -0.000, 0.003, -0.001
-60.37, -19.19, -0.01, -67.10, -0.01, 0.21, -0.03


第二个点位 向上抬胳膊 
-0.940, -0.358, 0.018, -1.073, -0.002, -0.826, 0.003
-53.88, -20.50, 1.01, -61.47, -0.10, -47.27, 0.10


第三个 向上小臂
-0.979, -0.376, 0.134, -1.569, 0.180, -1.006, -0.046
-56.15, -21.57, 7.65, -89.88, 10.31, -57.98, -2.63


第四个点位 手部平行准备抓取 
-0.663, -0.434, 0.166, -1.816, -1.047, -0.136, -0.277
-37.69, -24.89, 9.56, -104.17, -59.98, -8.01, -15.92


速度慢一些
然后移动到目标的上方

相机在双臂中间上方20、25cm处


可以，现在已经加好了一个专门测试预设点位的模式：--prepare_only。
只执行四个预备关节点，不依赖 YOLO、不抓取、不合掌：
cd /home/wang/my_projects/YZB_ws

source yolo_screw/.venv/bin/activate
source /opt/ros/humble/setup.bash
source install/setup.bash
source lbot_arm_api/lbot_ws/install/setup.bash

python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --execute \
  --prepare_only
如果想慢一点：
python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --execute \
  --prepare_only \
  --prepare_speed 0.3 \
  --prepare_accel 0.3 \
  --prepare_wait 0.5
主要参数含义：
--execute
真正控制机器人。不加时只打印，不动。

--prepare_only
只执行你给的 4 个右臂预备 MoveJ 点位，然后退出。必须和 --execute 一起用。

--prepare_speed / --prepare_accel
四个预备关节点的 MoveJ 速度和加速度。

--prepare_wait
每个预备点到达后等待多久，单位秒。

--skip_prepare
完整抓取模式里跳过这 4 个预备点。prepare_only 模式不用它。

--camera_x/y/z
头部相机原点在机器人 base/control 坐标下的位置，单位米。

--camera_roll/pitch/yaw
头部相机相对机器人 base/control 坐标的姿态，单位弧度。

--min_score
YOLO 目标最低置信度。

--pre_grasp_height
抓取前先到目标正上方多少米，默认 0.08。

--grasp_offset
最终抓取点相对目标点的偏移，默认 0.01。

--ee_roll/pitch/yaw
MoveJP/MoveL 时右手末端姿态，当前默认参考 demo：`0, -1.57, 0`。

--speed / --accel
视觉抓取阶段 MoveJP/MoveL 的速度和加速度。

--min_x/max_x/min_y/max_y/min_z/max_z
执行抓取前的工作空间保护范围，防止转换错坐标后乱跑。

--hand_open / --hand_close / --hand_speed / --hand_force
L6 灵巧手 6 个关节的开合、速度、力矩参数。

[INFO] [1783167456.072504363] [right_arm_grasp_from_yolo]: score=0.857 camera=(-0.040, -0.007, 0.852) base=(0.608, 0.040, -0.397) pre=(0.608, 0.040, -0.317) grasp=(0.608, 0.040, -0.387)
[INFO] [1783167456.173549694] [right_arm_grasp_from_yolo]: score=0.843 camera=(-0.040, -0.007, 0.853) base=(0.608, 0.040, -0.398) pre=(0.608, 0.040, -0.318) grasp=(0.608, 0.040, -0.388)