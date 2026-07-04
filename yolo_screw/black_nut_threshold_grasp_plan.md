# Gemini2 + OpenCV 黑色螺母阈值识别抓取方案

本文档描述一个不依赖神经网络的螺母识别方案。目标是在白色桌布背景上识别纯黑色螺母中心点，使用 Gemini2 的彩色图和深度图计算三维坐标，再交给右臂抓取逻辑。

该方案与当前 `yolo_screw/right_arm_grasp_from_yolo.py` 分离。建议新建独立视觉节点，例如：

```text
yolo_screw/black_nut_detect_ros.py
```

抓取侧可以继续复用：

```text
yolo_screw/right_arm_grasp_from_yolo.py
```

只要新的视觉节点发布同样格式的话题 `/yolo_data`，右臂抓取脚本就不需要关心目标来自 YOLO 还是 OpenCV 阈值。

## 核心思路

输入：

```text
Gemini2 彩色图
Gemini2 深度图
```

处理：

```text
彩色图转灰度或 HSV
提取黑色区域
形态学去噪
查找轮廓
筛选螺母候选区域
计算候选区域中心点
读取中心附近深度中值
用相机内参转换为相机坐标系 3D 点
发布 /yolo_data
```

输出：

```text
/yolo_data
类型: yolo_msgs/msg/KeyPoint2DArray
```

其中每个目标：

```text
id: 0
point.x: 相机坐标 x，单位 m
point.y: 相机坐标 y，单位 m
point.z: 相机坐标 z，单位 m
score: 传统视觉置信度，可用 1.0 或轮廓质量分数
```

## 为什么适合当前任务

当前目标和背景满足：

```text
螺母: 纯黑色
桌布: 白色
相机: 固定在头部
任务: 找螺母中心点，不需要复杂类别识别
```

这种场景下，传统视觉有几个优点：

```text
不需要 PyTorch
不需要 Ultralytics
不需要训练数据
不需要 GPU
结果可解释
阈值可现场调试
延迟低
```

主要风险：

```text
光照变化会影响阈值
阴影也可能被识别成黑色目标
黑色线缆、孔洞、桌面污渍可能误检
螺母反光时局部可能不够黑
多个黑色物体同时出现时需要筛选规则
```

## 推荐节点结构

已实现：

```text
yolo_screw/black_nut_detect_ros.py
```

功能上保持和 `yolo_detect_ros.py` 类似：

```text
1. 启动 Orbbec/Gemini2 pipeline
2. 获取彩色帧和深度帧
3. 彩色帧转 OpenCV BGR 图
4. 对黑色区域做阈值分割
5. 找轮廓并筛选候选螺母
6. 计算目标中心像素
7. 从深度图取中心附近中值深度
8. 转成相机坐标系 3D 点
9. 发布 /yolo_data
10. 可选显示调试窗口
```

## OpenCV 识别流程

### 1. 转灰度并阈值

黑色目标在灰度图中亮度低，可以先用灰度阈值：

```python
gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
mask = cv2.inRange(gray, 0, black_threshold)
```

初始参数建议：

```text
black_threshold = 60
```

含义：

```text
灰度值 0-60 被认为是黑色
灰度值越小越黑
```

如果桌布阴影较多，可以降低到：

```text
black_threshold = 40
```

如果螺母在画面里偏灰，可以提高到：

```text
black_threshold = 80
```

### 2. 形态学去噪

阈值后可能有零散噪点，建议做开运算和闭运算：

```python
kernel = np.ones((5, 5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
```

作用：

```text
开运算: 去掉小黑点噪声
闭运算: 填补目标内部小空洞
```

### 3. 查找轮廓

```python
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
```

每个轮廓都可能是一个黑色物体，需要进一步筛选。

### 4. 候选螺母筛选

建议至少使用以下条件：

```text
面积范围
外接框宽高范围
宽高比
圆形度
深度有效性
```

初始参数可以这样设：

```text
min_area = 80
max_area = 8000
min_width = 8
min_height = 8
max_width = 200
max_height = 200
min_aspect = 0.4
max_aspect = 2.5
```

面积筛选：

```python
area = cv2.contourArea(contour)
if area < min_area or area > max_area:
    continue
```

外接框和宽高比：

```python
x, y, w, h = cv2.boundingRect(contour)
aspect = w / float(h)
if aspect < min_aspect or aspect > max_aspect:
    continue
```

圆形度可选：

```python
perimeter = cv2.arcLength(contour, True)
circularity = 4 * np.pi * area / (perimeter * perimeter)
```

黑色螺母不一定是标准圆形，但如果视角比较正，可以用：

```text
circularity > 0.2
```

### 5. 中心点计算

优先用轮廓矩：

```python
M = cv2.moments(contour)
if M["m00"] == 0:
    continue
cx = int(M["m10"] / M["m00"])
cy = int(M["m01"] / M["m00"])
```

也可以用外接框中心：

```python
cx = x + w // 2
cy = y + h // 2
```

轮廓矩更接近真实黑色区域中心；外接框中心更稳定但可能偏。

### 6. 深度取值

不要只取中心一个像素，建议取中心附近 ROI 的有效深度中值：

```python
half_size = 5
roi = depth_values[cy-half_size:cy+half_size+1, cx-half_size:cx+half_size+1]
valid_depths = roi[roi > 0]
depth = np.median(valid_depths)
```

然后统一成米：

```python
depth_m = depth / 1000.0 if depth > 20.0 else depth
```

### 7. 像素点转相机坐标

使用 Gemini2 返回的内参：

```python
x = (cx - depth_intrinsics.cx) / depth_intrinsics.fx * depth_m
y = (cy - depth_intrinsics.cy) / depth_intrinsics.fy * depth_m
z = depth_m
```

得到：

```text
x: 相机右方，单位 m
y: 相机下方，单位 m
z: 相机前方，单位 m
```

后续仍然需要由 `right_arm_grasp_from_yolo.py` 做：

```text
相机坐标 -> 机器人 base/control 坐标
```

## 发布话题

为了复用现有抓取脚本，建议仍然发布：

```text
/yolo_data
```

消息格式保持：

```python
msg = KeyPoint2D()
msg.id = 0
msg.point.x = float(x)
msg.point.y = float(y)
msg.point.z = float(z)
msg.score = float(score)
```

其中 `score` 可以先简单设为：

```python
score = 1.0
```

更好的做法是根据面积、圆形度、深度有效性综合计算：

```python
score = min(1.0, area / expected_area)
```

但第一版不必复杂，先能稳定出中心点最重要。

## 多目标时如何选

视觉节点可以发布所有候选目标，让抓取脚本选择。

当前 `right_arm_grasp_from_yolo.py` 会选择：

```text
id == 0
score >= min_score
score 最高的目标
```

如果阈值方案里所有目标 `score = 1.0`，那多目标时选择顺序不一定理想。可以考虑在阈值节点里给目标打分：

```text
目标越接近画面中心，score 越高
目标面积越接近预期，score 越高
深度越稳定，score 越高
```

或者后续在抓取脚本里改为：

```text
选择离右臂最近的目标
选择最靠前的目标
选择指定 ROI 内的目标
```

## 推荐运行方式

终端 1：启动 LBot driver。

```bash
cd /home/wang/my_projects/YZB_ws/lbot_arm_api/lbot_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch lbot_driver lbot_start_driver.launch.py
```

终端 2：启动黑色螺母阈值检测。

```bash
cd /home/wang/my_projects/YZB_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 yolo_screw/black_nut_detect_ros.py
```

纯视觉测试，不发布 `/yolo_data`，只看窗口和终端候选点：

```bash
python3 yolo_screw/black_nut_detect_ros.py \
  --no_publish \
  --debug_interval 10
```

无窗口模式，适合远程或只看话题：

```bash
python3 yolo_screw/black_nut_detect_ros.py \
  --no_display \
  --debug_interval 10
```

现场常用调参示例：

```bash
python3 yolo_screw/black_nut_detect_ros.py \
  --black_threshold 60 \
  --min_area 80 \
  --max_area 8000 \
  --kernel_size 5 \
  --debug_interval 10
```

终端 3：查看检测点。

```bash
source /opt/ros/humble/setup.bash
source /home/wang/my_projects/YZB_ws/install/setup.bash
ros2 topic echo /yolo_data
```

终端 4：右臂抓取或先干跑。

```bash
cd /home/wang/my_projects/YZB_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
source lbot_arm_api/lbot_ws/install/setup.bash

python3 yolo_screw/right_arm_grasp_from_yolo.py
```

确认坐标合理后再加：

```bash
--execute
```

## 推荐调试窗口

阈值节点最好显示 3 个窗口：

```text
1. 原始彩色图，画出候选框和中心点
2. 黑色 mask 图
3. 可选深度可视化图
```

可视化内容：

```text
绿色框: 通过筛选的候选螺母
红点: 目标中心
文字: x/y/z/area/score
```

这样现场调参数会很快。

## 初始参数建议

```text
black_threshold: 60
min_area: 80
max_area: 8000
kernel_size: 5
depth_roi_half_size: 5
min_depth_m: 0.20
max_depth_m: 1.50
```

如果误检阴影：

```text
降低 black_threshold
提高 min_area
增加 ROI 限制，只看桌面区域
增加圆形度筛选
```

如果漏检螺母：

```text
提高 black_threshold
降低 min_area
减小形态学 kernel_size
检查是否有强反光导致螺母不够黑
```

## 建议增加 ROI 限制

如果桌面在图像中位置比较固定，建议只在桌面区域识别，减少误检。

例如只看图像下半部分：

```python
mask[:height // 3, :] = 0
```

或者通过参数设置：

```text
roi_x_min
roi_x_max
roi_y_min
roi_y_max
```

## 与 YOLO 方案的关系

两套方案可以并行保留：

```text
yolo_detect_ros.py          神经网络检测
black_nut_detect_ros.py     黑色阈值检测
right_arm_grasp_from_yolo.py 右臂抓取
```

二者只要都发布 `/yolo_data`，抓取脚本就可以复用。

实际使用时不要同时启动两个视觉节点发布同一个 `/yolo_data`，否则抓取脚本会收到混合目标。

## 第一版实现目标

第一版不要追求复杂，建议只做：

```text
1. Gemini2 彩色/深度同步
2. 灰度黑色阈值
3. 形态学去噪
4. 轮廓筛选
5. 中心深度中值
6. 发布 /yolo_data
7. OpenCV 调试窗口
```

第一版跑通后，再逐步加：

```text
ROI 参数
目标打分
面积自适应
曝光/亮度参数
保存调试图片
```

## 结论

在白色桌布 + 黑色螺母这个受控场景下，OpenCV 阈值方案非常值得做。它可以作为 YOLO 模型未完成或效果不稳定时的备用视觉链路，也可以作为现场调试和快速抓取演示的主方案。

关键是保持输出接口不变：

```text
/yolo_data -> right_arm_grasp_from_yolo.py
```

这样抓取逻辑和右臂控制逻辑不需要重复开发。
