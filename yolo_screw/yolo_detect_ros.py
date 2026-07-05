# ******************************************************************************
#  Copyright (c) 2023 Orbbec 3D Technology, Inc
#  
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.  
#  You may obtain a copy of the License at
#  
#      http:# www.apache.org/licenses/LICENSE-2.0
#  
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
# ******************************************************************************
import argparse
from pathlib import Path
import sys
import threading

import cv2
import numpy as np

from pyorbbecsdk import *
from utils import frame_to_bgr_image
from ultralytics import YOLO

import rclpy 
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor

try:
    from yolo_msgs.msg import KeyPoint2D
    from yolo_msgs.msg import KeyPoint2DArray
except (ModuleNotFoundError, ImportError) as exc:
    missing_yolo_msgs = isinstance(exc, ModuleNotFoundError) and exc.name == "yolo_msgs"
    source_tree_shadowed_msg_pkg = "yolo_msgs.msg" in str(exc) or "KeyPoint2DArray" in str(exc)
    if missing_yolo_msgs or source_tree_shadowed_msg_pkg:
        workspace_dir = Path(__file__).resolve().parents[1]
        raise ImportError(
            "Cannot import 'yolo_msgs'. This is a ROS2 custom message package in "
            "this workspace, so load the workspace before running this script:\n"
            f"  cd {workspace_dir}\n"
            "  source install/setup.bash\n"
            "  python3 yolo_screw/yolo_detect_ros.py\n"
            "If install/yolo_msgs does not exist or is stale, rebuild first:\n"
            "  colcon build --packages-select yolo_msgs\n"
            "  source install/setup.bash"
        ) from exc
    raise

ESC_KEY = 27
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CLASS_IDS = "0,1,2"

class YoloPubNode(Node):
    def __init__(self):
        super().__init__("yolo_node")  # 初始化父类（Node）
        
        # 创建“话题发布者”：参数分别是【消息类型、话题名、历史消息长度】
        self.yolo_publisher_ = self.create_publisher(KeyPoint2DArray, 'yolo_data', 10)

def ros_spin(node, executor):
    """在独立线程中运行 ROS2 spin，避免阻塞相机/YOLO 主循环。"""
    executor.add_node(node)
    try:
        executor.spin()
    except rclpy.executors.ExternalShutdownException:
        pass


def parse_class_ids(value: str):
    """Parse class id list. Empty/all means publish every model class."""
    value = value.strip()
    if not value or value.lower() == "all":
        return None
    class_ids = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        class_ids.add(int(item))
    return class_ids


def get_class_name(model, class_id: int) -> str:
    try:
        names = getattr(model, "names", {})
        if isinstance(names, dict):
            return str(names.get(int(class_id), f"class_{class_id}"))
        return str(names[int(class_id)])
    except Exception:
        return f"class_{class_id}"


def main(argv):
    # 添加 YOLO 模型参数
    rclpy.init()
    node = YoloPubNode()
    executor = MultiThreadedExecutor()
    ros_thread = threading.Thread(target=ros_spin, args=(node, executor), daemon=True)
    ros_thread.start()
    parser = argparse.ArgumentParser()
    # 深度和彩色图对齐模式：
    # HW 使用相机硬件对齐，SW 使用软件对齐，NONE 不对齐。
    # 这里要尽量保持开启对齐，否则 YOLO 彩色图中心点和深度图像素可能对不上。
    parser.add_argument("-m", "--mode",
                        help="align mode, HW=hardware mode,SW=software mode,NONE=disable align",
                        type=str, default='HW')
    # 开启彩色帧和深度帧同步，减少运动或刷新率差异导致的坐标抖动。
    parser.add_argument("-s", "--enable_sync", help="enable sync", type=bool, default=True)
    # YOLO 权重文件。当前 best.pt 的类别表为 {0: 'nut', 1: 'iron_rod', 2: 'foundation'}。
    parser.add_argument("-y", "--yolo_model", 
                        help="YOLO model path or name (e.g., yolov8n.pt, yolov8m.pt, or path to custom model)",
                        type=str, default=str(SCRIPT_DIR / "best.pt"))
    # 置信度阈值：YOLO 只返回置信度高于该值的候选框。
    parser.add_argument("-c", "--conf_threshold", 
                        help="YOLO confidence threshold", 
                        type=float, default=0.20)
    # 发布哪些类别到 /yolo_data。当前 best.pt: {0: 'nut', 1: 'iron_rod', 2: 'foundation'}。
    # 抓取脚本默认只使用 class_id=0，所以发布 iron_rod/foundation 不会让它误抓。
    parser.add_argument(
        "--class_ids",
        type=str,
        default=DEFAULT_CLASS_IDS,
        help="comma-separated YOLO class ids to publish, e.g. '0,1,2'; use 'all' to publish all classes",
    )
    # 无显示模式：用于没有图形界面、窗口弹不出来或只想看 ROS 话题/终端输出时。
    parser.add_argument("--no_display",
                        help="disable OpenCV display window",
                        action="store_true")
    # 终端调试打印间隔。每处理 N 帧打印一次检测数量和前几个目标坐标。
    parser.add_argument("--debug_interval",
                        help="print detection status every N processed frames",
                        type=int, default=30)
    
    args = parser.parse_args()
    align_mode = args.mode
    enable_sync = args.enable_sync
    yolo_model_path = Path(args.yolo_model).expanduser()
    conf_threshold = args.conf_threshold
    publish_class_ids = parse_class_ids(args.class_ids)
    show_display = not args.no_display
    debug_interval = max(1, args.debug_interval)
    
    # 初始化 YOLO 模型
    print(f"Loading YOLO model from: {yolo_model_path}")
    try:
        model = YOLO(yolo_model_path)
        print("YOLO model loaded successfully")
        print(f"YOLO class names: {getattr(model, 'names', {})}")
        print(
            "Publishing class ids: "
            + ("all" if publish_class_ids is None else ",".join(str(v) for v in sorted(publish_class_ids)))
        )
    except Exception as e:
        print(f"Failed to load YOLO model: {e}")
        return
    
    # 初始化相机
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
        assert profile_list is not None
        depth_profile = profile_list.get_default_video_stream_profile()
        assert depth_profile is not None
        print("color profile : {}x{}@{}_{}".format(color_profile.get_width(),
                                                   color_profile.get_height(),
                                                   color_profile.get_fps(),
                                                   color_profile.get_format()))
        print("depth profile : {}x{}@{}_{}".format(depth_profile.get_width(),
                                                   depth_profile.get_height(),
                                                   depth_profile.get_fps(),
                                                   depth_profile.get_format()))
        config.enable_stream(depth_profile)
    except Exception as e:
        print(e)
        return
    
    # 配置对齐模式
    if align_mode == 'HW':
        if device_pid == 0x066B:
            # Femto Mega does not support hardware D2C, and it is changed to software D2C
            config.set_align_mode(OBAlignMode.SW_MODE)
        else:
            config.set_align_mode(OBAlignMode.HW_MODE)
    elif align_mode == 'SW':
        config.set_align_mode(OBAlignMode.SW_MODE)
    else:
        config.set_align_mode(OBAlignMode.DISABLE)
    
    # 启用帧同步
    if enable_sync:
        try:
            pipeline.enable_frame_sync()
        except Exception as e:
            print(e)
    
    # 启动 pipeline
    try:
        pipeline.start(config)
        print("Pipeline started successfully")
    except Exception as e:
        print(e)
        return
    
    # 获取相机内参用于 3D 坐标计算
    try:
        camera_param = pipeline.get_camera_param()
        depth_intrinsics = camera_param.depth_intrinsic
        print(f"Depth intrinsics: fx={depth_intrinsics.fx}, fy={depth_intrinsics.fy}, "
              f"cx={depth_intrinsics.cx}, cy={depth_intrinsics.cy}")
    except Exception as e:
        print(f"Failed to get camera intrinsics: {e}")
        depth_intrinsics = None
    
    print("Starting detection loop...")
    print("Press 'q' to quit")
    
    # FPS 计算变量
    frame_count = 0
    missed_frame_count = 0
    start_time = cv2.getTickCount()
    fps = 0.0
    while rclpy.ok():
        try:
            # 1. 从 Orbbec 相机同步获取一组彩色帧和深度帧。
            frames: FrameSet = pipeline.wait_for_frames(100)
            if frames is None:
                missed_frame_count += 1
                if missed_frame_count % 50 == 0:
                    print("Waiting for synchronized color/depth frames...")
                continue
            missed_frame_count = 0
            
            color_frame = frames.get_color_frame()
            if color_frame is None:
                missed_frame_count += 1
                if missed_frame_count % 50 == 0:
                    print("Waiting for color frame...")
                continue
            
            # 2. YOLO 使用 OpenCV 的 BGR 图像作为输入。
            color_image = frame_to_bgr_image(color_frame)
            if color_image is None:
                print("failed to convert frame to image")
                continue
            
            depth_frame = frames.get_depth_frame()
            if depth_frame is None:
                missed_frame_count += 1
                if missed_frame_count % 50 == 0:
                    print("Waiting for depth frame...")
                continue
            
            # 3. 深度图用于把检测框中心点从二维像素转换成三维坐标。
            width = depth_frame.get_width()
            height = depth_frame.get_height()
            scale = depth_frame.get_depth_scale()
            
            depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
            depth_data = depth_data.reshape((height, width))
            depth_values = depth_data.astype(np.float32) * scale
            
            # ---------- YOLO 检测 ----------
            # Ultralytics 会根据 conf_threshold 过滤低置信度目标，并在内部做 NMS
            # 去除高度重叠的重复框。返回结果可能包含多个目标框。
            results = model(color_image, conf=conf_threshold, verbose=False)
            
            # 4. 只保留要发布的类别。当前 best.pt 的类别表为 {0: 'nut', 1: 'iron_rod', 2: 'foundation'}。
            # 注意：这里 append 的是所有满足条件的检测框，不会只选置信度最高的一个。
            detections = []
            for result in results:
                if result.boxes is None:
                    continue
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                
                for box, conf, class_id in zip(boxes, confs, class_ids):
                    if publish_class_ids is not None and class_id not in publish_class_ids:
                        continue
                    detections.append([*box, conf, class_id])
            
            # 5. 对每个螺丝/螺母框取中心点附近 11x11 像素的有效深度中值。
            # 相比只取中心单点，中值对深度孔洞和单个噪声点更稳。
            positions = []
            for det in detections:
                x1, y1, x2, y2, conf, class_id = det
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # 确保边界框在图像范围内
                x1 = max(0, min(x1, width - 1))
                y1 = max(0, min(y1, height - 1))
                x2 = max(0, min(x2, width - 1))
                y2 = max(0, min(y2, height - 1))
                
                # 计算中心点
                center_x = (x1 + x2) / 2.0
                center_y = (y1 + y2) / 2.0
                
                half_size = 5
                x_start = max(0, int(center_x) - half_size)
                y_start = max(0, int(center_y) - half_size)
                x_end = min(width, int(center_x) + half_size + 1)
                y_end = min(height, int(center_y) + half_size + 1)
                
                roi = depth_values[y_start:y_end, x_start:x_end]
                if roi.size > 0:
                    valid_depths = roi[roi > 0]
                    if valid_depths.size > 0:
                        depth = float(np.median(valid_depths))
                        # 部分 Orbbec 配置经过 scale 后仍近似毫米，部分已经是米。
                        # 这里统一发布米，方便后续做相机坐标系到机器人坐标系的外参变换。
                        depth_m = depth / 1000.0 if depth > 20.0 else depth
                        
                        # 6. 使用相机内参把像素坐标和深度换算为相机坐标系下的 3D 点。
                        # 相机坐标约定：x 向右，y 向下，z 向前，单位 m。
                        if depth_intrinsics is not None:
                            x = (center_x - depth_intrinsics.cx) / depth_intrinsics.fx * depth_m
                            y = (center_y - depth_intrinsics.cy) / depth_intrinsics.fy * depth_m
                            z = depth_m
                            positions.append((x, y, z, conf, class_id, (x1, y1, x2, y2)))
                        else:
                            positions.append((None, None, depth_m, conf, class_id, (x1, y1, x2, y2)))
                    else:
                        positions.append((None, None, None, conf, class_id, (x1, y1, x2, y2)))
                else:
                    positions.append((None, None, None, conf, class_id, (x1, y1, x2, y2)))
            
            # ---------- 可视化 ----------
            # 复制原始图像用于绘制
            display_image = color_image.copy()
            
            # 7. 绘制检测结果，并把每个目标中心点坐标发布到 /yolo_data。
            # 消息类型是 yolo_msgs/KeyPoint2DArray，其中 data 数组可包含多个目标。
            msg_array = KeyPoint2DArray()
            for pos_info in positions:
                x, y, z, conf, class_id, bbox = pos_info
                x1, y1, x2, y2 = bbox
                
                # 获取类别名称
                try:
                    # 尽量从已加载的 model 获取类别名（ultralytics 返回的 model 通常带有 names 字典）
                    class_name = model.names[int(class_id)] if hasattr(model, 'names') else f'class_{class_id}'
                except Exception:
                    class_name = f'class_{class_id}'
                
                # 绘制边界框（绿色）
                cv2.rectangle(display_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # 绘制中心点（红色）
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                cv2.circle(display_image, (center_x, center_y), 5, (0, 0, 255), -1)
                
                # 显示类别和置信度
                label = f'{class_name}: {conf:.2f}'
                cv2.putText(display_image, label, (x1, y1 - 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # 显示 3D 位置
                if z is not None:
                    if x is not None and y is not None:
                        msg = KeyPoint2D()
                        msg.id = int(class_id)
                        msg.point.x = float(x)
                        msg.point.y = float(y)
                        msg.point.z = float(z)
                        msg.score = float(conf)
                        
                        msg_array.data.append(msg)

                        pos_text = f'({x:.2f}, {y:.2f}, {z:.2f})m'
                    else:
                        pos_text = f'(z: {z:.2f}m)'
                    
                    cv2.putText(display_image, pos_text, (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
            if rclpy.ok():
                node.yolo_publisher_.publish(msg_array)
            # 计算 FPS
            frame_count += 1
            if frame_count % 30 == 0:
                elapsed_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
                fps = frame_count / elapsed_time
                print(f"FPS: {fps:.2f}")
            if frame_count % debug_interval == 0:
                if msg_array.data:
                    points_text = "; ".join(
                        f"id={p.id} name={get_class_name(model, p.id)} "
                        f"score={p.score:.2f} xyz=({p.point.x:.3f}, {p.point.y:.3f}, {p.point.z:.3f})m"
                        for p in msg_array.data[:5]
                    )
                    print(f"Detections: {len(msg_array.data)} | {points_text}")
                else:
                    print("Detections: 0")
            
            # 显示 FPS
            cv2.putText(display_image, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # 显示检测数量
            cv2.putText(display_image, f"Detections: {len(positions)}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if show_display:
                cv2.imshow("Orbbec YOLO Detection", display_image)
                key = cv2.waitKey(1)
                if key == ord('q') or key == ESC_KEY:
                    break
            
                
        except KeyboardInterrupt:
            break
        except Exception as e:
            if not rclpy.ok():
                break
            print(f"Error in main loop: {e}")
            continue
    
    # 清理
    pipeline.stop()
    cv2.destroyAllWindows()
    executor.shutdown()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    print("Program terminated")


if __name__ == "__main__":
    print("=" * 60)
    print("Orbbec Camera with YOLOv8 Object Detection")
    print("This example combines depth-color sync/align with YOLO detection")
    print("=" * 60)
    print("Please NOTE: This example is NOT supported by the Gemini 330 series.")
    print("If you want to see the example on Gemini 330 series, please refer to align_filter_viewer.py")
    main(sys.argv[1:])
