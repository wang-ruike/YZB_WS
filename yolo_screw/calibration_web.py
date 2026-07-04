#!/usr/bin/env python3
"""
Small ROS2 calibration capture web UI.

It subscribes to:
  - /yolo_data
  - /robot1/right_arm/pose_states

Open the page, move the nut/arm to each calibration position, then capture
the camera point and robot pose separately into a 9-point CSV.
"""

import argparse
import csv
import json
import math
import threading
import time
from collections import deque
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
    cam_x: Optional[float] = None
    cam_y: Optional[float] = None
    cam_z: Optional[float] = None
    score: Optional[float] = None
    base_x: Optional[float] = None
    base_y: Optional[float] = None
    base_z: Optional[float] = None
    cam_captured_at: Optional[float] = None
    base_captured_at: Optional[float] = None

    def is_complete(self) -> bool:
        return all(
            value is not None
            for value in (self.cam_x, self.cam_y, self.cam_z, self.base_x, self.base_y, self.base_z)
        )


class CalibrationState:
    def __init__(self, csv_path: Path, smoothing_window: int):
        self.csv_path = csv_path
        self.lock = threading.Lock()
        self.latest_yolo: Optional[YoloPoint] = None
        self.latest_pose: Optional[RobotPose] = None
        self.yolo_history = deque(maxlen=max(1, smoothing_window))
        self.points: Dict[int, CapturePoint] = {}
        self.load_csv()

    def load_csv(self):
        if not self.csv_path.exists():
            return

        def optional_float(row, key):
            value = row.get(key, "")
            return float(value) if value not in ("", None) else None

        with self.csv_path.open("r", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                point = CapturePoint(
                    slot=int(row["slot"]),
                    label=row["label"],
                    cam_x=optional_float(row, "cam_x"),
                    cam_y=optional_float(row, "cam_y"),
                    cam_z=optional_float(row, "cam_z"),
                    score=optional_float(row, "score"),
                    base_x=optional_float(row, "base_x"),
                    base_y=optional_float(row, "base_y"),
                    base_z=optional_float(row, "base_z"),
                    cam_captured_at=optional_float(row, "cam_captured_at")
                    or optional_float(row, "captured_at"),
                    base_captured_at=optional_float(row, "base_captured_at")
                    or optional_float(row, "captured_at"),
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
                    "cam_captured_at",
                    "base_captured_at",
                ],
            )
            writer.writeheader()
            for slot in sorted(self.points):
                writer.writerow(asdict(self.points[slot]))

    def get_or_create_point(self, slot: int) -> CapturePoint:
        point = self.points.get(slot)
        if point is None:
            point = CapturePoint(slot=slot, label=POINT_LABELS[slot])
            self.points[slot] = point
        return point

    def capture_camera(self, slot: int) -> CapturePoint:
        if slot < 0 or slot >= len(POINT_LABELS):
            raise ValueError("slot must be 0..8")
        with self.lock:
            if self.latest_yolo is None:
                raise RuntimeError("No /yolo_data point received yet")
            point = self.get_or_create_point(slot)
            point.cam_x = self.latest_yolo.x
            point.cam_y = self.latest_yolo.y
            point.cam_z = self.latest_yolo.z
            point.score = self.latest_yolo.score
            point.cam_captured_at = time.time()
            self.save_csv()
            return point

    def capture_robot(self, slot: int) -> CapturePoint:
        if slot < 0 or slot >= len(POINT_LABELS):
            raise ValueError("slot must be 0..8")
        with self.lock:
            if self.latest_pose is None:
                raise RuntimeError("No robot pose received yet")
            point = self.get_or_create_point(slot)
            point.base_x = self.latest_pose.x
            point.base_y = self.latest_pose.y
            point.base_z = self.latest_pose.z
            point.base_captured_at = time.time()
            self.save_csv()
            return point

    def snapshot(self):
        with self.lock:
            points = [asdict(self.points[slot]) for slot in sorted(self.points)]
            complete_points = [point for point in self.points.values() if point.is_complete()]
            transform = estimate_transform(complete_points)
            planar_transform = estimate_planar_transform(complete_points)
            return {
                "latest_yolo": asdict(self.latest_yolo) if self.latest_yolo else None,
                "latest_pose": asdict(self.latest_pose) if self.latest_pose else None,
                "points": points,
                "complete_count": len(complete_points),
                "csv_path": str(self.csv_path),
                "transform": transform,
                "planar_transform": planar_transform,
                "labels": POINT_LABELS,
            }

    def clear(self):
        with self.lock:
            self.points.clear()
            self.save_csv()


class CalibrationNode(Node):
    def __init__(
        self,
        state: CalibrationState,
        yolo_topic: str,
        pose_topic: str,
        class_id: int,
        target_gate_m: float,
    ):
        super().__init__("calibration_web")
        self.state = state
        self.class_id = class_id
        self.target_gate_m = target_gate_m
        self.create_subscription(KeyPoint2DArray, yolo_topic, self.yolo_callback, 10)
        self.create_subscription(PoseStamped, pose_topic, self.pose_callback, 10)
        self.get_logger().info(f"Listening to {yolo_topic} and {pose_topic}")

    def yolo_callback(self, msg: KeyPoint2DArray):
        candidates = [p for p in msg.data if p.id == self.class_id and p.point.z > 0.0]
        if not candidates:
            return
        with self.state.lock:
            previous = self.state.latest_yolo
        if previous is not None:
            previous_xyz = np.array([previous.x, previous.y, previous.z], dtype=float)

            def distance_to_previous(point):
                xyz = np.array([point.point.x, point.point.y, point.point.z], dtype=float)
                return float(np.linalg.norm(xyz - previous_xyz))

            nearest = min(candidates, key=distance_to_previous)
            if distance_to_previous(nearest) <= self.target_gate_m:
                best = nearest
            else:
                best = max(candidates, key=lambda p: p.score)
        else:
            best = max(candidates, key=lambda p: p.score)

        with self.state.lock:
            self.state.yolo_history.append(
                (
                    float(best.point.x),
                    float(best.point.y),
                    float(best.point.z),
                    float(best.score),
                )
            )
            history = np.array(self.state.yolo_history, dtype=float)
            xyz = np.median(history[:, :3], axis=0)
            score = float(np.median(history[:, 3]))
            self.state.latest_yolo = YoloPoint(
                x=float(xyz[0]),
                y=float(xyz[1]),
                z=float(xyz[2]),
                score=score,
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
    points = [point for point in points if point.is_complete()]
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


def estimate_planar_transform(points: List[CapturePoint]):
    points = [point for point in points if point.is_complete()]
    if len(points) < 3:
        return None

    camera = np.array([[p.cam_x, p.cam_y] for p in points], dtype=float)
    base_xy = np.array([[p.base_x, p.base_y] for p in points], dtype=float)
    base_z = np.array([p.base_z for p in points], dtype=float)

    design = np.column_stack([camera[:, 0], camera[:, 1], np.ones(len(points))])
    coeff_x, *_ = np.linalg.lstsq(design, base_xy[:, 0], rcond=None)
    coeff_y, *_ = np.linalg.lstsq(design, base_xy[:, 1], rcond=None)
    predicted_x = design @ coeff_x
    predicted_y = design @ coeff_y
    errors = np.sqrt((predicted_x - base_xy[:, 0]) ** 2 + (predicted_y - base_xy[:, 1]) ** 2)

    return {
        "plane_a1": float(coeff_x[0]),
        "plane_a2": float(coeff_x[1]),
        "plane_a3": float(coeff_x[2]),
        "plane_b1": float(coeff_y[0]),
        "plane_b2": float(coeff_y[1]),
        "plane_b3": float(coeff_y[2]),
        "fixed_grasp_z": float(base_z.mean()),
        "fixed_grasp_z_median": float(np.median(base_z)),
        "fixed_grasp_z_safe": float(np.median(base_z) + 0.01),
        "z_std_m": float(base_z.std()),
        "xy_rmse_m": float(np.sqrt(np.mean(errors * errors))),
        "xy_max_error_m": float(errors.max()),
        "xy_mean_error_m": float(errors.mean()),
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
    .point-card { border: 1px solid #d8dde6; background: #fff; border-radius: 8px; padding: 12px; }
    .point-card.complete { background: #f3fbf6; border-color: #34a853; }
    .point-title { font-size: 14px; font-weight: 700; margin-bottom: 10px; }
    .point-actions { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    button { border: 1px solid #9ca3af; background: #fff; border-radius: 8px; padding: 12px; cursor: pointer; text-align: left; }
    button.done { background: #e7f7ee; border-color: #34a853; }
    button.danger-button { background: #fff7f7; border-color: #d92d20; color: #912018; }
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
    <div class="muted">采 9 个点：每个点分别采 YOLO 螺母坐标和当前右臂末端坐标</div>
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
      <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
        <div class="title" style="margin-bottom:0;">9 点采集</div>
        <button id="clearButton" class="danger-button" style="width:auto;">清空数据</button>
      </div>
      <div class="muted">每个点需要点两次：左边保存当前螺母相机坐标，右边保存当前右臂末端坐标。重复点击会覆盖对应半边数据。</div>
      <div id="grid" class="grid"></div>
    </section>

    <section class="panel" style="margin-top:16px;">
      <div class="title">已采集数据</div>
      <div id="csvPath" class="muted"></div>
      <table>
        <thead><tr><th>#</th><th>label</th><th>cam x</th><th>cam y</th><th>cam z</th><th>base x</th><th>base y</th><th>base z</th><th>score</th><th>status</th></tr></thead>
        <tbody id="rows"></tbody>
      </table>
    </section>

    <section class="panel" style="margin-top:16px;">
      <div class="title">桌面 2D 映射</div>
      <pre id="planarTransform">至少采 3 个完整点后开始估计；建议采满 9 个点再使用。</pre>
    </section>

    <section class="panel" style="margin-top:16px;">
      <div class="title">3D 外参估计</div>
      <pre id="transform">至少采 3 个完整点后开始估计；建议采满 9 个点再使用。</pre>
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

    async function capture(slot, kind) {
      try {
        await api("/api/capture", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({slot, kind})
        });
        await refresh();
      } catch (err) {
        alert(err.message);
      }
    }

    async function clearData() {
      if (!confirm("确定清空所有已采集的标定数据吗？")) return;
      try {
        await api("/api/clear", { method: "POST" });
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
        const hasCamera = point && point.cam_x !== null && point.cam_x !== undefined;
        const hasRobot = point && point.base_x !== null && point.base_x !== undefined;
        const complete = hasCamera && hasRobot;
        const card = document.createElement("div");
        card.className = `point-card${complete ? " complete" : ""}`;
        card.innerHTML = `
          <div class="point-title">${slot + 1}. ${label}</div>
          <div class="point-actions">
            <button class="${hasCamera ? "done" : ""}" data-kind="camera">
              <strong>螺母坐标</strong><br>
              <span class="muted">${hasCamera ? `(${fmt(point.cam_x)}, ${fmt(point.cam_y)}, ${fmt(point.cam_z)})` : "empty"}</span>
            </button>
            <button class="${hasRobot ? "done" : ""}" data-kind="robot">
              <strong>手臂坐标</strong><br>
              <span class="muted">${hasRobot ? `(${fmt(point.base_x)}, ${fmt(point.base_y)}, ${fmt(point.base_z)})` : "empty"}</span>
            </button>
          </div>
          <div class="muted" style="margin-top:8px;">${complete ? "complete" : "waiting for both sides"}</div>
        `;
        card.querySelector('[data-kind="camera"]').onclick = () => capture(slot, "camera");
        card.querySelector('[data-kind="robot"]').onclick = () => capture(slot, "robot");
        grid.appendChild(card);
      });

      const rows = document.getElementById("rows");
      rows.innerHTML = "";
      (state.points || []).forEach(point => {
        const hasCamera = point.cam_x !== null && point.cam_x !== undefined;
        const hasRobot = point.base_x !== null && point.base_x !== undefined;
        const complete = hasCamera && hasRobot;
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${point.slot + 1}</td><td>${point.label}</td><td>${fmt(point.cam_x)}</td><td>${fmt(point.cam_y)}</td><td>${fmt(point.cam_z)}</td><td>${fmt(point.base_x)}</td><td>${fmt(point.base_y)}</td><td>${fmt(point.base_z)}</td><td>${fmt(point.score)}</td><td>${complete ? "complete" : "partial"}</td>`;
        rows.appendChild(tr);
      });

      const p2 = state.planar_transform;
      document.getElementById("planarTransform").textContent = p2 ? [
        `count=${p2.count} xy_rmse=${fmt(p2.xy_rmse_m)}m xy_max_error=${fmt(p2.xy_max_error_m)}m`,
        `fixed_grasp_z_mean=${fmt(p2.fixed_grasp_z)}m fixed_grasp_z_median=${fmt(p2.fixed_grasp_z_median)}m fixed_grasp_z_safe=${fmt(p2.fixed_grasp_z_safe)}m z_std=${fmt(p2.z_std_m)}m`,
        "",
        `--mapping_mode planar`,
        `--plane_a1 ${fmt(p2.plane_a1)}`,
        `--plane_a2 ${fmt(p2.plane_a2)}`,
        `--plane_a3 ${fmt(p2.plane_a3)}`,
        `--plane_b1 ${fmt(p2.plane_b1)}`,
        `--plane_b2 ${fmt(p2.plane_b2)}`,
        `--plane_b3 ${fmt(p2.plane_b3)}`,
        `--fixed_grasp_z ${fmt(p2.fixed_grasp_z_safe)}`
      ].join("\\n") : "至少采 3 个完整点后开始估计；建议采满 9 个点再使用。";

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
      ].join("\\n") : "至少采 3 个完整点后开始估计；建议采满 9 个点再使用。";
    }

    document.getElementById("clearButton").onclick = clearData;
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
                    slot = int(payload["slot"])
                    kind = payload.get("kind")
                    if kind == "camera":
                        point = state.capture_camera(slot)
                    elif kind == "robot":
                        point = state.capture_robot(slot)
                    else:
                        raise ValueError("kind must be 'camera' or 'robot'")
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
    parser.add_argument(
        "--smoothing_window",
        type=int,
        default=7,
        help="number of recent YOLO points used for median smoothing",
    )
    parser.add_argument(
        "--target_gate_m",
        type=float,
        default=0.15,
        help="prefer the candidate nearest to the previous target inside this distance",
    )
    args = parser.parse_args()

    state = CalibrationState(Path(args.csv).expanduser(), args.smoothing_window)

    rclpy.init()
    node = CalibrationNode(state, args.yolo_topic, args.pose_topic, args.class_id, args.target_gate_m)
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
