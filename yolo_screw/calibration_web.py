#!/usr/bin/env python3
"""
Small ROS2 calibration capture web UI.

It subscribes to:
  - /yolo_data
  - /robot1/right_arm/pose_states

Open the page, move the nut/arm to each calibration position, then capture
the current camera point and robot pose into a 9-point CSV.
"""

import argparse
import csv
import json
import math
import threading
import time
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from yolo_msgs.msg import KeyPoint2DArray


POINT_LABELS = [
    "left_front",
    "center_front",
    "right_front",
    "left_middle",
    "center",
    "right_middle",
    "left_back",
    "center_back",
    "right_back",
]


@dataclass
class YoloPoint:
    x: float
    y: float
    z: float
    score: float
    class_id: int
    stamp: float


@dataclass
class RobotPose:
    x: float
    y: float
    z: float
    qx: float
    qy: float
    qz: float
    qw: float
    stamp: float


@dataclass
class CapturePoint:
    slot: int
    label: str
    cam_x: float
    cam_y: float
    cam_z: float
    score: float
    base_x: float
    base_y: float
    base_z: float
    captured_at: float


class CalibrationState:
    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self.lock = threading.Lock()
        self.latest_yolo: Optional[YoloPoint] = None
        self.latest_pose: Optional[RobotPose] = None
        self.points: Dict[int, CapturePoint] = {}
        self.load_csv()

    def load_csv(self):
        if not self.csv_path.exists():
            return
        with self.csv_path.open("r", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                point = CapturePoint(
                    slot=int(row["slot"]),
                    label=row["label"],
                    cam_x=float(row["cam_x"]),
                    cam_y=float(row["cam_y"]),
                    cam_z=float(row["cam_z"]),
                    score=float(row["score"]),
                    base_x=float(row["base_x"]),
                    base_y=float(row["base_y"]),
                    base_z=float(row["base_z"]),
                    captured_at=float(row["captured_at"]),
                )
                self.points[point.slot] = point

    def save_csv(self):
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "slot",
                    "label",
                    "cam_x",
                    "cam_y",
                    "cam_z",
                    "score",
                    "base_x",
                    "base_y",
                    "base_z",
                    "captured_at",
                ],
            )
            writer.writeheader()
            for slot in sorted(self.points):
                writer.writerow(asdict(self.points[slot]))

    def capture(self, slot: int) -> CapturePoint:
        if slot < 0 or slot >= len(POINT_LABELS):
            raise ValueError("slot must be 0..8")
        with self.lock:
            if self.latest_yolo is None:
                raise RuntimeError("No /yolo_data point received yet")
            if self.latest_pose is None:
                raise RuntimeError("No robot pose received yet")
            point = CapturePoint(
                slot=slot,
                label=POINT_LABELS[slot],
                cam_x=self.latest_yolo.x,
                cam_y=self.latest_yolo.y,
                cam_z=self.latest_yolo.z,
                score=self.latest_yolo.score,
                base_x=self.latest_pose.x,
                base_y=self.latest_pose.y,
                base_z=self.latest_pose.z,
                captured_at=time.time(),
            )
            self.points[slot] = point
            self.save_csv()
            return point

    def snapshot(self):
        with self.lock:
            points = [asdict(self.points[slot]) for slot in sorted(self.points)]
            transform = estimate_transform(list(self.points.values()))
            return {
                "latest_yolo": asdict(self.latest_yolo) if self.latest_yolo else None,
                "latest_pose": asdict(self.latest_pose) if self.latest_pose else None,
                "points": points,
                "csv_path": str(self.csv_path),
                "transform": transform,
                "labels": POINT_LABELS,
            }

    def clear(self):
        with self.lock:
            self.points.clear()
            self.save_csv()


class CalibrationNode(Node):
    def __init__(self, state: CalibrationState, yolo_topic: str, pose_topic: str, class_id: int):
        super().__init__("calibration_web")
        self.state = state
        self.class_id = class_id
        self.create_subscription(KeyPoint2DArray, yolo_topic, self.yolo_callback, 10)
        self.create_subscription(PoseStamped, pose_topic, self.pose_callback, 10)
        self.get_logger().info(f"Listening to {yolo_topic} and {pose_topic}")

    def yolo_callback(self, msg: KeyPoint2DArray):
        candidates = [p for p in msg.data if p.id == self.class_id and p.point.z > 0.0]
        if not candidates:
            return
        best = max(candidates, key=lambda p: p.score)
        with self.state.lock:
            self.state.latest_yolo = YoloPoint(
                x=float(best.point.x),
                y=float(best.point.y),
                z=float(best.point.z),
                score=float(best.score),
                class_id=int(best.id),
                stamp=time.time(),
            )

    def pose_callback(self, msg: PoseStamped):
        with self.state.lock:
            self.state.latest_pose = RobotPose(
                x=float(msg.pose.position.x),
                y=float(msg.pose.position.y),
                z=float(msg.pose.position.z),
                qx=float(msg.pose.orientation.x),
                qy=float(msg.pose.orientation.y),
                qz=float(msg.pose.orientation.z),
                qw=float(msg.pose.orientation.w),
                stamp=time.time(),
            )


def rotation_matrix_to_rpy(rotation: np.ndarray):
    sy = math.sqrt(rotation[0, 0] * rotation[0, 0] + rotation[1, 0] * rotation[1, 0])
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        pitch = math.atan2(-rotation[2, 0], sy)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = math.atan2(-rotation[1, 2], rotation[1, 1])
        pitch = math.atan2(-rotation[2, 0], sy)
        yaw = 0.0
    return roll, pitch, yaw


def estimate_transform(points: List[CapturePoint]):
    if len(points) < 3:
        return None
    camera = np.array([[p.cam_x, p.cam_y, p.cam_z] for p in points], dtype=float)
    base = np.array([[p.base_x, p.base_y, p.base_z] for p in points], dtype=float)

    camera_centroid = camera.mean(axis=0)
    base_centroid = base.mean(axis=0)
    camera_centered = camera - camera_centroid
    base_centered = base - base_centroid
    covariance = camera_centered.T @ base_centered
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    translation = base_centroid - rotation @ camera_centroid
    predicted = (rotation @ camera.T).T + translation
    errors = np.linalg.norm(predicted - base, axis=1)
    roll, pitch, yaw = rotation_matrix_to_rpy(rotation)
    return {
        "camera_x": float(translation[0]),
        "camera_y": float(translation[1]),
        "camera_z": float(translation[2]),
        "camera_roll": float(roll),
        "camera_pitch": float(pitch),
        "camera_yaw": float(yaw),
        "rmse_m": float(np.sqrt(np.mean(errors * errors))),
        "max_error_m": float(errors.max()),
        "count": len(points),
    }


HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Camera Calibration</title>
  <style>
    body { margin: 0; font-family: Arial, sans-serif; background: #f6f7f9; color: #1f2937; }
    header { padding: 18px 24px; background: #111827; color: #fff; }
    main { padding: 20px; max-width: 1180px; margin: 0 auto; }
    .row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
    .panel { background: #fff; border: 1px solid #d8dde6; border-radius: 8px; padding: 16px; }
    .title { font-size: 14px; font-weight: 700; margin-bottom: 12px; }
    .value { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 18px; }
    .muted { color: #6b7280; font-size: 13px; }
    .grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-top: 16px; }
    button { border: 1px solid #9ca3af; background: #fff; border-radius: 8px; padding: 12px; cursor: pointer; text-align: left; }
    button.done { background: #e7f7ee; border-color: #34a853; }
    button:hover { border-color: #111827; }
    .danger { color: #b42318; }
    table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }
    th, td { border-bottom: 1px solid #e5e7eb; padding: 8px; text-align: right; }
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
    pre { white-space: pre-wrap; background: #0b1020; color: #e5e7eb; padding: 12px; border-radius: 8px; overflow: auto; }
    @media (max-width: 760px) { .row, .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <div style="font-size:20px;font-weight:700;">Camera to Robot Calibration</div>
    <div class="muted">采 9 个点：YOLO 相机坐标 + 当前右臂末端坐标</div>
  </header>
  <main>
    <div class="row">
      <section class="panel">
        <div class="title">当前 YOLO 螺母坐标</div>
        <div id="yolo" class="value">waiting...</div>
        <div id="yoloAge" class="muted"></div>
      </section>
      <section class="panel">
        <div class="title">当前右臂末端坐标</div>
        <div id="pose" class="value">waiting...</div>
        <div id="poseAge" class="muted"></div>
      </section>
    </div>

    <section class="panel" style="margin-top:16px;">
      <div class="title">9 点采集</div>
      <div class="muted">把螺母放到对应位置，让手臂末端对准同一个物理点，然后点击对应按钮。重复点击会覆盖该点。</div>
      <div id="grid" class="grid"></div>
    </section>

    <section class="panel" style="margin-top:16px;">
      <div class="title">已采集数据</div>
      <div id="csvPath" class="muted"></div>
      <table>
        <thead><tr><th>#</th><th>label</th><th>cam x</th><th>cam y</th><th>cam z</th><th>base x</th><th>base y</th><th>base z</th><th>score</th></tr></thead>
        <tbody id="rows"></tbody>
      </table>
    </section>

    <section class="panel" style="margin-top:16px;">
      <div class="title">外参估计</div>
      <pre id="transform">至少采 3 个点后开始估计；建议采满 9 个点再使用。</pre>
    </section>
  </main>
  <script>
    const labels = __LABELS__;
    let state = {};

    function fmt(n) { return Number.isFinite(n) ? n.toFixed(4) : "-"; }
    function age(stamp) { return stamp ? ((Date.now() / 1000 - stamp).toFixed(1) + "s ago") : ""; }

    async function api(path, options) {
      const res = await fetch(path, options);
      if (!res.ok) throw new Error(await res.text());
      return await res.json();
    }

    async function refresh() {
      try {
        state = await api("/api/state");
        render();
      } catch (err) {
        console.error(err);
      }
    }

    async function capture(slot) {
      try {
        await api("/api/capture", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({slot})
        });
        await refresh();
      } catch (err) {
        alert(err.message);
      }
    }

    function render() {
      const y = state.latest_yolo;
      const p = state.latest_pose;
      document.getElementById("yolo").textContent = y ? `(${fmt(y.x)}, ${fmt(y.y)}, ${fmt(y.z)}) score=${fmt(y.score)}` : "waiting...";
      document.getElementById("pose").textContent = p ? `(${fmt(p.x)}, ${fmt(p.y)}, ${fmt(p.z)})` : "waiting...";
      document.getElementById("yoloAge").textContent = y ? age(y.stamp) : "";
      document.getElementById("poseAge").textContent = p ? age(p.stamp) : "";
      document.getElementById("csvPath").textContent = state.csv_path || "";

      const bySlot = new Map((state.points || []).map(point => [point.slot, point]));
      const grid = document.getElementById("grid");
      grid.innerHTML = "";
      labels.forEach((label, slot) => {
        const point = bySlot.get(slot);
        const btn = document.createElement("button");
        btn.className = point ? "done" : "";
        btn.onclick = () => capture(slot);
        btn.innerHTML = `<strong>${slot + 1}. ${label}</strong><br><span class="muted">${point ? "captured" : "empty"}</span>`;
        grid.appendChild(btn);
      });

      const rows = document.getElementById("rows");
      rows.innerHTML = "";
      (state.points || []).forEach(point => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${point.slot + 1}</td><td>${point.label}</td><td>${fmt(point.cam_x)}</td><td>${fmt(point.cam_y)}</td><td>${fmt(point.cam_z)}</td><td>${fmt(point.base_x)}</td><td>${fmt(point.base_y)}</td><td>${fmt(point.base_z)}</td><td>${fmt(point.score)}</td>`;
        rows.appendChild(tr);
      });

      const t = state.transform;
      document.getElementById("transform").textContent = t ? [
        `count=${t.count} rmse=${fmt(t.rmse_m)}m max_error=${fmt(t.max_error_m)}m`,
        "",
        `--camera_x ${fmt(t.camera_x)}`,
        `--camera_y ${fmt(t.camera_y)}`,
        `--camera_z ${fmt(t.camera_z)}`,
        `--camera_roll ${fmt(t.camera_roll)}`,
        `--camera_pitch ${fmt(t.camera_pitch)}`,
        `--camera_yaw ${fmt(t.camera_yaw)}`
      ].join("\\n") : "至少采 3 个点后开始估计；建议采满 9 个点再使用。";
    }

    refresh();
    setInterval(refresh, 500);
  </script>
</body>
</html>
"""


def make_handler(state: CalibrationState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def send_json(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                body = HTML.replace("__LABELS__", json.dumps(POINT_LABELS)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/state":
                self.send_json(state.snapshot())
                return
            self.send_error(404)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/api/capture":
                    point = state.capture(int(payload["slot"]))
                    self.send_json(asdict(point))
                    return
                if self.path == "/api/clear":
                    state.clear()
                    self.send_json({"ok": True})
                    return
                self.send_error(404)
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=400)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--yolo_topic", default="/yolo_data")
    parser.add_argument("--pose_topic", default="/robot1/right_arm/pose_states")
    parser.add_argument("--class_id", type=int, default=0)
    parser.add_argument("--csv", default=str(Path(__file__).with_name("calibration_points.csv")))
    args = parser.parse_args()

    state = CalibrationState(Path(args.csv).expanduser())

    rclpy.init()
    node = CalibrationNode(state, args.yolo_topic, args.pose_topic, args.class_id)
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Calibration web UI: http://{args.host}:{args.port}")
    print(f"CSV: {state.csv_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
