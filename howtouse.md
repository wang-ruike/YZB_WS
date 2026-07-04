###

### 1.需要编译各种依赖ros的环境
比如启动driver文件需要；
比如python抓取demo需要首先编译好ros依赖，再进入env环境使用yolo的相关内容；

### 2.需要启动的命令都有哪些呢？

一、启动driver服务
cd /home/wang/my_projects/YZB_ws/lbot_arm_api/lbot_ws
deactivate
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch lbot_driver lbot_start_driver.launch.py

二、启动识别物体坐标的py

python3 yolo_screw/yolo_detect_ros.py --debug_interval 10
这一部是为了识别到螺母的坐标，并且发送到指定的话题；

三、运行抓取的demo py

python3 yolo_screw/right_arm_grasp_from_yolo.py