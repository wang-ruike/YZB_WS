# Ordered YOLO Target Workflow

This document describes the two business scripts used after the foundation class was added to the YOLO model.

Current model classes:

```text
0: nut
1: iron_rod
2: foundation
```

The two scripts are related but should usually be run one at a time because both open the Orbbec camera.

## Environment

Run commands on `shiyou`:

```bash
cd ~/yizhi-cup/YZB_WS
source ~/yizhi-cup/venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

## Script 1: Ordered Targets

Script:

```text
yolo_screw/yolo_ordered_targets_ros.py
```

Purpose:

```text
Detect foundation and nuts, then publish a fixed-order 4-point result.
```

Output order:

```text
id=0  foundation
id=1  big_nut
id=2  medium_nut
id=3  small_nut
```

Nut size is decided by YOLO bbox area in the current frame. The largest nut bbox becomes `big_nut`, the second largest becomes `medium_nut`, and the third largest becomes `small_nut`.

If a target is missing, the script outputs:

```text
point.x = -1
point.y = -1
point.z = -1
score = 0
```

### Inputs

Camera input:

```text
Orbbec color + depth stream
```

Model input:

```text
yolo_screw/best.pt
```

Important arguments:

```bash
--yolo_model              YOLO model path, defaults to yolo_screw/best.pt
--conf_threshold          confidence threshold, default 0.20
--topic                   ordered target topic, default ordered_yolo_data
--foundation_bbox_topic   foundation bbox topic, default foundation_bbox
--nut_class_id            nut class id, default 0
--foundation_class_id     foundation class id, default 2
--no_display              disable OpenCV window
--debug_interval          terminal print interval
```

### Outputs

Ordered 4-point topic:

```text
/ordered_yolo_data
```

Message type:

```text
yolo_msgs/msg/KeyPoint2DArray
```

Each `KeyPoint2D` contains:

```text
id       fixed target id: 0 foundation, 1 big_nut, 2 medium_nut, 3 small_nut
point.x  camera-frame x in meters
point.y  camera-frame y in meters
point.z  camera-frame z in meters
score    YOLO confidence
```

Foundation bbox topic:

```text
/foundation_bbox
```

Message type:

```text
std_msgs/msg/Int32MultiArray
```

Format:

```text
[x1, y1, x2, y2]
```

Coordinates are image pixel coordinates. If no foundation is detected:

```text
[-1, -1, -1, -1]
```

### Run

```bash
cd ~/yizhi-cup/YZB_WS
source ~/yizhi-cup/venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash

python3 yolo_screw/yolo_ordered_targets_ros.py \
  --debug_interval 10 \
  --no_display
```

Check ordered points:

```bash
ros2 topic echo /ordered_yolo_data
```

Check foundation bbox:

```bash
ros2 topic echo /foundation_bbox
```

Example terminal output:

```text
Ordered targets: foundation=(...); big_nut=(...); medium_nut=(...); small_nut=missing; foundation_bbox=(100, 120, 300, 260)
```

## Script 2: Largest Nut With Foundation Mask

Script:

```text
yolo_screw/yolo_largest_nut_masked_ros.py
```

Purpose:

```text
Use a foundation bbox to mask the foundation area white, then detect only the largest remaining nut.
```

The mask is applied to the color image before YOLO inference:

```text
foundation bbox area -> pure white pixels
remaining image -> unchanged
```

This helps ignore nuts or visual features inside the foundation region.

### Inputs

Camera input:

```text
Orbbec color + depth stream
```

Model input:

```text
yolo_screw/best.pt
```

Foundation bbox input can be either command-line or topic-based.

Static bbox argument:

```bash
--foundation_bbox X1 Y1 X2 Y2
```

Topic bbox input:

```bash
--use_bbox_topic --bbox_topic foundation_bbox
```

Important arguments:

```bash
--output_topic            output topic, default largest_masked_nut
--foundation_bbox         static bbox: X1 Y1 X2 Y2
--use_bbox_topic          read bbox from /foundation_bbox
--bbox_topic              bbox topic name, default foundation_bbox
--mask_padding            expand mask bbox by N pixels
--nut_class_id            nut class id, default 0
--conf_threshold          confidence threshold, default 0.20
--no_display              disable OpenCV window
--debug_interval          terminal print interval
```

### Output

Largest nut topic:

```text
/largest_masked_nut
```

Message type:

```text
yolo_msgs/msg/KeyPoint2DArray
```

The script publishes one `KeyPoint2D`:

```text
id = 0
point.x = largest nut camera-frame x in meters
point.y = largest nut camera-frame y in meters
point.z = largest nut camera-frame z in meters
score = YOLO confidence
```

If no nut is found:

```text
point.x = -1
point.y = -1
point.z = -1
score = 0
```

### Recommended Workflow

Because both scripts open the Orbbec camera, do not normally run them at the same time.

Step 1: run ordered target script and read foundation bbox.

```bash
python3 yolo_screw/yolo_ordered_targets_ros.py \
  --debug_interval 10 \
  --no_display
```

In another terminal:

```bash
cd ~/yizhi-cup/YZB_WS
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 topic echo /foundation_bbox
```

Record the bbox, for example:

```text
[100, 120, 300, 260]
```

Step 2: stop script 1 with `Ctrl+C`.

Step 3: run masked largest nut script with the recorded bbox.

```bash
cd ~/yizhi-cup/YZB_WS
source ~/yizhi-cup/venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash

python3 yolo_screw/yolo_largest_nut_masked_ros.py \
  --foundation_bbox 100 120 300 260 \
  --debug_interval 10 \
  --no_display
```

Check output:

```bash
ros2 topic echo /largest_masked_nut
```

### Topic-Based Bbox Mode

This mode is available but only works if another process is already publishing `/foundation_bbox` and the camera is not contested.

```bash
python3 yolo_screw/yolo_largest_nut_masked_ros.py \
  --use_bbox_topic \
  --bbox_topic foundation_bbox \
  --debug_interval 10 \
  --no_display
```

For the current Orbbec setup, static `--foundation_bbox` is the safer workflow.

## Notes

The ordered script labels big/medium/small nuts by bbox area only. It does not use separate YOLO classes for nut size.

The bbox output is pixel-space, not robot-space. It is only used for image masking.

The point outputs are camera-frame 3D coordinates in meters, generated from bbox center plus Orbbec depth.
