# 双臂抓取项目今日工作总结

日期：2026-07-04

## 当前目标

使用头部 Gemini2 相机识别桌面上的黑色螺母，并控制右臂完成抓取。

当前总体链路设计为：

```text
Gemini2 相机
-> YOLO 识别螺母
-> 输出目标相对于 camera 的 3D 坐标
-> camera 坐标转换到机器人 base/control 坐标
-> 右臂执行预备抓取姿态
-> 右臂移动到目标上方
-> 右臂下降
-> 灵巧手合掌抓取
```

## 已完成内容

### 1. YOLO 视觉识别链路

已确认 `yolo_screw/yolo_detect_ros.py` 可以使用 Gemini2 相机进行目标识别。

新训练的模型文件：

```text
yolo_screw/best.pt
```

旧模型已改名：

```text
yolo_screw/best1.pt
```

新模型类别：

```text
0: nut
1: iron_rod
```

当前脚本只保留 `class_id == 0` 的目标，因此会识别并发布螺母目标。

测试结果：

```text
可以稳定识别螺母
可以输出目标相对于 camera 的 x/y/z
FPS 大约 25-27
```

输出话题：

```text
/yolo_data
```

消息类型：

```text
yolo_msgs/msg/KeyPoint2DArray
```

坐标含义：

```text
x: 相机画面向右为正，单位 m
y: 相机画面向下为正，单位 m
z: 相机正前方深度为正，单位 m
```

示例输出：

```text
id=0 score=0.89 xyz=(0.215, 0.077, 0.811)m
```

表示目标在相机右侧约 21.5 cm、下方约 7.7 cm、前方约 81.1 cm。

### 2. YOLO 脚本修正

对 `yolo_screw/yolo_detect_ros.py` 做了以下修正：

```text
去掉旧的硬编码相机内参
统一使用 Gemini2 实时返回的相机内参
统一发布单位为 m
增加 --no_display
增加 --debug_interval
增加模型类别表打印
优化退出清理逻辑
```

当前推荐视觉测试命令：

```bash
cd /home/wang/my_projects/YZB_ws
source yolo_screw/.venv/bin/activate
source /opt/ros/humble/setup.bash
source install/setup.bash

python3 yolo_screw/yolo_detect_ros.py \
  --no_display \
  --debug_interval 10
```

### 3. 右臂抓取脚本

新增并持续完善了：

```text
yolo_screw/right_arm_grasp_from_yolo.py
```

该脚本功能：

```text
订阅 /yolo_data
选择目标螺母
将 camera 坐标转换到 base/control 坐标
生成 pre_grasp 和 grasp 点
控制右臂执行预备动作
控制右臂向目标上方移动
控制右臂下降
控制右手合掌
```

当前已经支持：

```text
--prepare_only
--stop_after prepare
--stop_after pre_grasp
--stop_after grasp
--stop_after close
--service_prefix /robot1
--use_ik_pre_grasp / --no-use_ik_pre_grasp
--fallback_move_pose / --no-fallback_move_pose
--return_prepare / --no-return_prepare
```

### 4. 右臂预备抓取动作

已经将实机测试得到的 4 个右臂关节角写入抓取脚本。

这 4 个点用于在抓取前避开桌面，并调整到手掌较适合抓取的姿态。

```text
1. backward_avoid_table
   向后第一个点位，避免掀桌

2. raise_upper_arm
   向上抬胳膊

3. raise_forearm
   向上小臂

4. palm_parallel_ready
   手部平行准备抓取
```

已经实机验证：

```text
可以执行四个预备关节点
可以到达最后一个手掌平行桌面的准备姿态
```

测试命令：

```bash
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
```

### 5. LBot ROS2 driver 编译问题修复

编译 `lbot_driver` 时遇到 Humble API 不兼容问题。

原问题：

```text
create_service() 传入 rclcpp::QoS，Humble 下需要 rmw_qos_profile_t
```

已修复为：

```cpp
auto service_qos = rmw_qos_profile_services_default;
```

修复文件：

```text
lbot_arm_api/lbot_ws/src/lbot_driver/src/lbot_driver.cpp
```

当前 `lbot_driver` 可以编译通过。

### 6. OpenCV 阈值识别备用方案

为了防止神经网络效果不稳定，设计并实现了一个传统视觉备用方案：

```text
yolo_screw/black_nut_detect_ros.py
```

对应文档：

```text
yolo_screw/black_nut_threshold_grasp_plan.md
```

思路：

```text
白色桌布 + 黑色螺母
-> OpenCV 灰度阈值分割
-> 轮廓筛选
-> 中心点深度
-> 发布 /yolo_data
```

该方案与 YOLO 分离，但输出同样的 `/yolo_data`，因此可以复用右臂抓取脚本。

## 当前关键卡点

当前主要卡点是：

```text
camera 坐标到机器人 base/control 坐标的 TF 外参没有精调
```

目前已经可以得到：

```text
目标相对于 camera 的坐标
```

也可以控制：

```text
右臂运动到预设关节角
```

但中间这一步仍然只是粗略估计：

```text
P_base = T_base_camera * P_camera
```

当前默认外参估计：

```text
camera_x = 0.0
camera_y = 0.0
camera_z = 0.20

camera_roll  = -2.35619449
camera_pitch = 0.0
camera_yaw   = -1.57079633
```

该估计基于：

```text
Gemini2 位于左右两个 1 号大臂电机中心点上方约 20 cm
相机朝正前方俯视约 45 度
```

但这还不是严格标定值，因此转换后的 `base/pre/grasp` 坐标可能偏差较大。

## IK 当前状态

目前脚本默认使用：

```text
/robot1/right_arm/inverse_kinematics
```

也就是 LBot driver 提供的 IK 服务。

IK 请求中使用第四个预备姿态作为初值：

```text
palm_parallel_ready
```

目的：

```text
尽量保持手掌平行桌面
尽量减少后几个自由度的大幅变化
```

当前卡在 IK 的原因大概率是：

```text
目标点经 TF 转换后不够准确
目标 pre_grasp 点可能超出右臂可达范围
目标姿态与位置组合不可解
```

脚本中已经增加 fallback：

```text
如果 IK 失败，默认 fallback 到 MoveJP
```

可通过参数关闭：

```bash
--no-fallback_move_pose
```

也可跳过 IK，直接 MoveJP：

```bash
--no-use_ik_pre_grasp
```

## 下一步建议

### 1. 先精调 TF 外参

明天优先任务：

```text
把 camera 坐标转换到机器人 base/control 坐标的外参调准
```

建议流程：

```text
1. 固定螺母位置
2. 读取 /yolo_data 的 camera 坐标
3. 运行 right_arm_grasp_from_yolo.py 干跑
4. 查看打印的 base/pre/grasp
5. 对比实机目标位置
6. 调整 --camera_x/y/z 和 --camera_roll/pitch/yaw
7. 重复直到 pre_grasp 位于螺母正上方
```

干跑命令：

```bash
python3 yolo_screw/right_arm_grasp_from_yolo.py
```

### 2. 分阶段实机测试

不要直接完整抓取，建议按阶段：

```bash
# 只执行预备动作
python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --execute \
  --prepare_only \
  --prepare_speed 0.3 \
  --prepare_accel 0.3 \
  --prepare_wait 0.5
```

```bash
# 到目标上方就停
python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --execute \
  --stop_after pre_grasp \
  --speed 0.05 \
  --accel 0.05 \
  --prepare_speed 0.2 \
  --prepare_accel 0.2 \
  --prepare_wait 0.5
```

```bash
# 下降到抓取点后停
python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --execute \
  --stop_after grasp \
  --speed 0.05 \
  --accel 0.05 \
  --prepare_speed 0.2 \
  --prepare_accel 0.2 \
  --prepare_wait 0.5
```

```bash
# 合掌后停
python3 yolo_screw/right_arm_grasp_from_yolo.py \
  --execute \
  --stop_after close \
  --speed 0.05 \
  --accel 0.05 \
  --prepare_speed 0.2 \
  --prepare_accel 0.2 \
  --prepare_wait 0.5
```

### 3. 完整抓取后返回路径

脚本已经支持：

```text
抓取后按预备动作反序返回
```

默认开启：

```text
--return_prepare
```

作用：

```text
避免抓取后直接走不安全路径撞桌
```

如需关闭：

```bash
--no-return_prepare
```

## 当前结论

今天已经完成：

```text
1. 新 YOLO 模型接入
2. 目标相机坐标输出验证
3. 右臂预备动作实机验证
4. ROS2 driver 编译问题修复
5. 抓取脚本分阶段执行能力
6. OpenCV 阈值备用视觉方案
```

当前未完成：

```text
1. camera -> base/control 的 TF 精调
2. IK 稳定到达目标上方
3. 实际下降并抓取螺母
```

下一步只要 TF 调准，使 `pre_grasp` 确实落在目标螺母正上方，就可以继续测试：

```text
移动到目标上方
下降
灵巧手合掌抓取
抓取后反序返回
```
辑是：
订阅 /yolo_data
从 YOLO 点里选一个目标：id == 0
score >= --min_score，默认 0.25
z > 0
映射后在 workspace 范围内
多个候选时选最高分

用当前 planar 标定把相机坐标映射成机械臂坐标：base_x = -0.0065 * cam_x + -1.0020 * cam_y + 0.4536
base_y = -0.8749 * cam_x + -0.0158 * cam_y + 0.0042
base_z = -0.3566

生成两个位置：grasp = (base_x, base_y, -0.3566)
pre_grasp = (base_x, base_y, -0.2766)，也就是正上方 8cm

如果加了 --execute，机械臂会执行：预设准备动作 4 个关节姿态
张开手
移动到 pre_grasp
下降到 grasp
闭合手
抬回 pre_grasp
回退准备姿态