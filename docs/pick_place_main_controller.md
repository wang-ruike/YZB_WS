# Pick-Place Main Controller

This workflow coordinates ordered target detection, masked largest-nut detection,
and the pick-place service.

## Environment

Run on `shiyou`:

```bash
cd ~/yizhi-cup/YZB_WS
source ~/yizhi-cup/venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

If using the real robot, also start the robot driver in another terminal.

## Real Workflow

Terminal 1: A/B detection services.

```bash
python3 yolo_screw/yolo_detection_services.py
```

Terminal 2: C pick-place service.

For now this can be the mock:

```bash
python3 yolo_screw/mock_pick_place_service.py
```

Later, replace this with the real implementation of `/pick_place/execute`.

Terminal 3: main controller.

```bash
python3 yolo_screw/pick_place_main_controller.py
```

The controller exits `0` after 3 successful pick-place cycles.

The largest masked nut stage keeps the 1 second stability requirement and uses
an 8 second default timeout. On the real Orbbec pipeline this leaves enough time
for camera startup, synchronized frames, and YOLO inference.

## Mock Workflow

Use this to test the state machine without camera or robot hardware.

Terminal 1:

```bash
python3 yolo_screw/mock_detection_services.py
```

Terminal 2:

```bash
python3 yolo_screw/mock_pick_place_service.py
```

Terminal 3:

```bash
python3 yolo_screw/pick_place_main_controller.py \
  --skip_camera_check \
  --skip_robot_check \
  --skip_calibration_check
```

## Services

The controller calls:

```text
/detect_ordered_targets
/detect_largest_masked_nut
/pick_place/execute
```

`/detect_ordered_targets` returns fixed ordered points:

```text
id=0 foundation
id=1 big_nut
id=2 medium_nut
id=3 small_nut
```

`/detect_largest_masked_nut` returns the largest nut after applying the
foundation bbox as a white mask.

`/pick_place/execute` receives the selected nut point, fixed table Z, and
foundation point.
