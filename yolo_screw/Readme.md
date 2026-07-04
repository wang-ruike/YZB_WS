文件说明：
该功能包负责启动 Orbbec 相机，运行 YOLO 螺丝检测，并将螺丝中心点坐标发布出去。
启动方式：
cd /home/wang/my_projects/yizhoubei/stage1/take_with_yolo_screw/take_with_yolo
source install/setup.bash
python3 yolo_screw/yolo_detect_ros.py
发布话题：
yolo识别到的螺丝坐标:/yolo_data
