"""
Traffic intelligence engine:
  YOLOv11 detection + ByteTrack/BoT-SORT tracking (per-camera trackers)
  Road-plane geometry → speed (km/h) and counted flow (veh/h)
  Occupancy / traffic-state (empty ↔ free ↔ moderate ↔ heavy ↔ severe)
  EasyOCR → plates / vehicle-of-interest (on demand)
  30s segment aggregation → congestion colours + alert reports
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from speed_estimator import CountingLine, SimpleIoUTracker, SpeedEstimator, ViewTransformer

ROOT = Path(__file__).resolve().parent
CAMERAS_PATH = ROOT / "config" / "cameras.json"
SEGMENTS_PATH = ROOT / "config" / "segments.json"

# COCO class ids used by YOLOv11 pretrained weights
VEHICLE_CLASS_IDS = {1, 2, 3, 5, 7}  # bicycle, car, motorcycle, bus, truck
CLASS_NAMES = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# nano = fastest live scans; override TRAFFIC_YOLO_MODEL=yolo11s.pt for more recall
YOLO_MODEL = os.getenv("TRAFFIC_YOLO_MODEL", "yolo11n.pt")
TRACKER_CFG = os.getenv("TRAFFIC_TRACKER", "iou")  # iou (fast) | bytetrack.yaml | botsort.yaml
if TRACKER_CFG not in ("iou", "bytetrack.yaml", "botsort.yaml"):
    TRACKER_CFG = "iou"

# Detection defaults — 512 imgsz keeps scans snappy on CPU
DETECT_IMGSZ = int(os.getenv("TRAFFIC_IMGSZ", "512"))
DETECT_IOU = float(os.getenv("TRAFFIC_IOU", "0.45"))
DETECT_MAX_DET = int(os.getenv("TRAFFIC_MAX_DET", "40"))
STOPPED_KMH = 8.0  # below this → treated as stopped / queued

LEVEL_META = {
    "green": {"key": "free", "color": "#2ed573", "label": "GREEN · FREE FLOW"},
    "yellow": {"key": "mod", "color": "#ffd93d", "label": "YELLOW · MODERATE"},
    "orange": {"key": "heavy", "color": "#ffa502", "label": "ORANGE · HEAVY"},
    "red": {"key": "severe", "color": "#ff4757", "label": "RED · SEVERE"},
}

# traffic_state → congestion colour level
STATE_TO_LEVEL = {
    "empty": "green",
    "free": "green",
    "moderate": "yellow",
    "heavy": "orange",
    "severe": "red",
}


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class TrackSample:
    t: float
    x_m: float
    y_m: float
    cls: str
    bbox: List[float]
    conf: float


@dataclass
class CameraRuntime:
    history: Dict[int, Deque[TrackSample]] = field(default_factory=dict)
    speeds: Dict[int, float] = field(default_factory=dict)
    last_counts: Deque[Tuple[float, int]] = field(default_factory=lambda: deque(maxlen=180))
    last_speeds: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=180))
    last_states: Deque[Tuple[float, str]] = field(default_factory=lambda: deque(maxlen=60))
    last_plates: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=40))
    H: Optional[np.ndarray] = None
    view: Optional[ViewTransformer] = None
    speed_est: SpeedEstimator = field(default_factory=lambda: SpeedEstimator(history_s=12.0))
    line: CountingLine = field(default_factory=CountingLine)
    tracker: SimpleIoUTracker = field(default_factory=SimpleIoUTracker)
    seen_tracks: set = field(default_factory=set)
    scanned_ids: set = field(default_factory=set)  # IDs already counted once
    last_seen: float = 0.0
    last_traffic_state: str = "empty"
    consecutive_empty: int = 0
    consecutive_busy: int = 0


class TrafficEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cameras_cfg = _load_json(CAMERAS_PATH, {})
        self.segments = _load_json(SEGMENTS_PATH, [])
        self.runtimes: Dict[str, CameraRuntime] = defaultdict(CameraRuntime)
        self._yolo = None
        self._yolo_by_cam: Dict[str, Any] = {}
        self._ocr = None
        self._yolo_error: Optional[str] = None
        self._ocr_error: Optional[str] = None
        self._alert_cooldown: Dict[str, float] = {}
        self._alert_reports: Deque[Dict[str, Any]] = deque(maxlen=120)
        self._init_homographies()

    def _init_homographies(self) -> None:
        for cam_id, cfg in self.cameras_cfg.items():
            rt = self.runtimes[cam_id]
            rt.view = ViewTransformer.from_camera_config(cfg)
            rt.H = rt.view.matrix if rt.view is not None else None
            rt.line = CountingLine(float(cfg.get("count_line_y", 0.55)))

    def reload_config(self) -> None:
        with self.lock:
            self.cameras_cfg = _load_json(CAMERAS_PATH, {})
            self.segments = _load_json(SEGMENTS_PATH, [])
            self._init_homographies()

    def ensure_yolo(self) -> None:
        if self._yolo is not None or self._yolo_error:
            return
        try:
            from ultralytics import YOLO

            self._yolo = YOLO(YOLO_MODEL)
        except Exception as e:  # noqa: BLE001
            self._yolo_error = str(e)
            self._yolo = None

    def _model_for(self, camera_id: str):
        """Shared YOLO for IoU tracker; per-camera model only when using Ultralytics track."""
        self.ensure_yolo()
        if self._yolo is None:
            return None
        if TRACKER_CFG == "iou":
            return self._yolo
        if camera_id not in self._yolo_by_cam:
            try:
                from ultralytics import YOLO

                self._yolo_by_cam[camera_id] = YOLO(YOLO_MODEL)
            except Exception as e:  # noqa: BLE001
                self._yolo_error = str(e)
                return self._yolo
        return self._yolo_by_cam[camera_id]

    def ensure_ocr(self) -> None:
        if self._ocr is not None or self._ocr_error:
            return
        try:
            import easyocr

            self._ocr = easyocr.Reader(["en"], gpu=False)
        except Exception as e:  # noqa: BLE001
            self._ocr_error = str(e)
            self._ocr = None

    def _to_ground_m(self, cam_id: str, cx: float, cy: float) -> Tuple[float, float]:
        """Project a ground-contact image point onto the road plane, in metres."""
        rt = self.runtimes[cam_id]
        if rt.view is not None:
            return rt.view.transform_point(cx, cy)
        cfg = self.cameras_cfg.get(cam_id, {})
        mpp = float(cfg.get("meters_per_pixel", 0.05))
        return cx * mpp, cy * mpp

    @staticmethod
    def _stable_class(samples: Deque[TrackSample], fallback: str) -> str:
        """Majority vote over a track's history so the label stays steady while it crosses."""
        if not samples:
            return fallback
        votes: Dict[str, float] = defaultdict(float)
        for s in samples:
            votes[s.cls] += max(0.05, s.conf)
        return max(votes.items(), key=lambda kv: kv[1])[0]

    def _plate_from_crop(self, frame_bgr: np.ndarray, bbox: List[float]) -> Optional[str]:
        self.ensure_ocr()
        if self._ocr is None:
            return None
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        # Lower third of vehicle box is a practical plate ROI heuristic
        y1p = y1 + int((y2 - y1) * 0.55)
        x1 = max(0, x1)
        y1p = max(0, y1p)
        x2 = min(w - 1, x2)
        y2 = min(h - 1, y2)
        if x2 <= x1 or y2 <= y1p:
            return None
        crop = frame_bgr[y1p:y2, x1:x2]
        if crop.size == 0:
            return None
        try:
            results = self._ocr.readtext(crop)
        except Exception:  # noqa: BLE001
            return None
        best = None
        best_score = 0.0
        for _box, text, score in results:
            cleaned = "".join(ch for ch in text.upper() if ch.isalnum() or ch.isspace()).strip()
            if len(cleaned) < 4 or score < 0.35:
                continue
            if score > best_score:
                best_score = score
                best = cleaned
        return best

    def _free_flow_for(self, cam_id: str) -> float:
        cfg = self.cameras_cfg.get(cam_id, {})
        seg_id = cfg.get("segment_id")
        for seg in self.segments:
            if seg.get("id") == seg_id:
                return float(seg.get("free_flow_kmh", 60))
        return 60.0

    @staticmethod
    def assess_traffic_state(
        vehicle_count: int,
        avg_speed: Optional[float],
        stopped: int = 0,
        free_flow: float = 60.0,
    ) -> Dict[str, Any]:
        """Binary-clear + graded congestion from occupancy and average km/h."""
        n = max(0, int(vehicle_count))
        stopped = max(0, int(stopped))
        free = max(1.0, float(free_flow))

        if n == 0:
            return {
                "state": "empty",
                "level": "green",
                "has_traffic": False,
                "label": "CLEAR · NO TRAFFIC",
                "color": "#2ed573",
                "detail": "Road clear — no vehicles in view",
            }

        speed_ratio = None if avg_speed is None else max(0.05, min(1.2, avg_speed / free))
        queue = stopped >= max(2, int(round(n * 0.5)))

        # Dense + crawl / queue → severe
        if (avg_speed is not None and avg_speed <= 15 and n >= 3) or (queue and n >= 4 and (avg_speed is None or avg_speed <= 20)):
            return {
                "state": "severe",
                "level": "red",
                "has_traffic": True,
                "label": LEVEL_META["red"]["label"],
                "color": LEVEL_META["red"]["color"],
                "detail": f"{n} vehicles · avg {avg_speed if avg_speed is not None else 'n/a'} km/h · {stopped} stopped",
            }

        # Busy + slow → heavy
        if (avg_speed is not None and avg_speed <= 30 and n >= 3) or (n >= 5 and (avg_speed is None or avg_speed <= 40)) or (queue and n >= 3):
            return {
                "state": "heavy",
                "level": "orange",
                "has_traffic": True,
                "label": LEVEL_META["orange"]["label"],
                "color": LEVEL_META["orange"]["color"],
                "detail": f"{n} vehicles · avg {avg_speed if avg_speed is not None else 'n/a'} km/h",
            }

        # Slowing relative to free-flow → moderate
        if (avg_speed is not None and speed_ratio is not None and speed_ratio < 0.65 and n >= 2) or (
            avg_speed is not None and avg_speed <= 40 and n >= 3
        ):
            return {
                "state": "moderate",
                "level": "yellow",
                "has_traffic": True,
                "label": LEVEL_META["yellow"]["label"],
                "color": LEVEL_META["yellow"]["color"],
                "detail": f"{n} vehicles · avg {avg_speed} km/h (below free-flow)",
            }

        # Vehicles present but flowing
        return {
            "state": "free",
            "level": "green",
            "has_traffic": True,
            "label": LEVEL_META["green"]["label"],
            "color": LEVEL_META["green"]["color"],
            "detail": f"{n} vehicles · flowing" + (f" · avg {avg_speed} km/h" if avg_speed is not None else ""),
        }

    def _push_alert_report(self, report: Dict[str, Any], cool_key: str, cool_s: float) -> Optional[Dict[str, Any]]:
        now = time.time()
        last = self._alert_cooldown.get(cool_key, 0)
        if now - last < cool_s:
            return None
        self._alert_cooldown[cool_key] = now
        out = dict(report)
        out.setdefault("ts", now)
        out.setdefault("id", f"TR-{int(now * 1000)}")
        with self.lock:
            self._alert_reports.appendleft(out)
        return out

    def _emit_traffic_state_alert(
        self,
        cam_id: str,
        state_info: Dict[str, Any],
        avg_speed: Optional[float],
        vehicles: int,
        now: float,
    ) -> Optional[Dict[str, Any]]:
        """Report congestion OR clear-road transitions into the alert queue."""
        rt = self.runtimes[cam_id]
        prev = rt.last_traffic_state
        state = state_info["state"]
        level = state_info["level"]
        cfg = self.cameras_cfg.get(cam_id, {})
        name = cfg.get("label") or cam_id

        congested = state in ("moderate", "heavy", "severe")
        was_congested = prev in ("moderate", "heavy", "severe")
        cleared = state in ("empty", "free") and was_congested
        entered = congested and not was_congested
        worsened = congested and was_congested and (
            ["moderate", "heavy", "severe"].index(state) > ["moderate", "heavy", "severe"].index(prev)
            if prev in ("moderate", "heavy", "severe")
            else False
        )

        # Debounce empty/free flicker: need a couple of clear frames before "road clear"
        if state == "empty":
            rt.consecutive_empty += 1
            rt.consecutive_busy = 0
        elif state == "free":
            rt.consecutive_empty += 1
            rt.consecutive_busy = 0
        else:
            rt.consecutive_busy += 1
            rt.consecutive_empty = 0

        rt.last_states.append((now, state))
        rt.last_traffic_state = state

        if cleared and rt.consecutive_empty >= 2:
            title = f"Road clear — traffic eased · {name}"
            detail = state_info["detail"]
            return self._push_alert_report(
                {
                    "type": "traffic_clear",
                    "camera_id": cam_id,
                    "cameras": [cam_id],
                    "segment_id": cfg.get("segment_id"),
                    "name": name,
                    "level": "green",
                    "state": state,
                    "label": "CLEAR · TRAFFIC EASED",
                    "vehicles_now": vehicles,
                    "avg_speed_kmh": avg_speed,
                    "priority": False,
                    "title": title,
                    "detail": detail,
                    "source": "traffic_state",
                },
                f"clear:{cam_id}",
                60.0,
            )

        if not (entered or worsened):
            # Still re-alert on sustained severe / heavy
            if state == "severe" and rt.consecutive_busy >= 1:
                pass
            elif state == "heavy" and rt.consecutive_busy >= 2:
                pass
            else:
                return None
            if not congested:
                return None

        if not congested:
            return None

        cool_s = 25.0 if state == "severe" else (40.0 if state == "heavy" else 70.0)
        title = (
            f"Severe traffic congestion · {name}"
            if state == "severe"
            else (f"Heavy traffic detected · {name}" if state == "heavy" else f"Traffic slowing · {name}")
        )
        return self._push_alert_report(
            {
                "type": "traffic_congestion",
                "camera_id": cam_id,
                "cameras": [cam_id],
                "segment_id": cfg.get("segment_id"),
                "name": name,
                "level": level,
                "state": state,
                "label": state_info["label"],
                "vehicles_now": vehicles,
                "avg_speed_kmh": avg_speed,
                "priority": state == "severe",
                "title": title,
                "detail": state_info["detail"],
                "source": "traffic_state",
            },
            f"cam:{cam_id}:{state}",
            cool_s,
        )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        camera_id: str = "CH-01",
        read_plates: bool = False,
        conf: float = 0.28,
    ) -> Dict[str, Any]:
        model = self._model_for(camera_id)
        now = time.time()
        h, w = frame_bgr.shape[:2]

        if model is None:
            return {
                "ok": False,
                "error": self._yolo_error or "YOLOv11 not available",
                "camera_id": camera_id,
                "detections": [],
                "summary": {"vehicles": 0, "avg_speed_kmh": None, "new_vehicles": 0, "scanned_total": 0},
                "traffic": self.assess_traffic_state(0, None),
            }

        conf_clamped = max(0.15, min(0.6, conf))
        rt = self.runtimes[camera_id]

        # Fast path: predict + per-camera IoU IDs (default). Optional Ultralytics track.
        if TRACKER_CFG == "iou":
            results = model.predict(
                frame_bgr,
                conf=conf_clamped,
                iou=DETECT_IOU,
                imgsz=DETECT_IMGSZ,
                max_det=DETECT_MAX_DET,
                classes=list(VEHICLE_CLASS_IDS),
                verbose=False,
            )
            boxes = results[0].boxes if results else None
            raw_dets: List[Dict[str, Any]] = []
            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                for i in range(len(xyxy)):
                    x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
                    raw_dets.append(
                        {
                            "bbox": [x1, y1, x2, y2],
                            "cls": CLASS_NAMES.get(int(clss[i]), "vehicle"),
                            "conf": float(confs[i]),
                        }
                    )
            matched = rt.tracker.update(raw_dets, now)
        else:
            results = model.track(
                frame_bgr,
                persist=True,
                conf=conf_clamped,
                iou=DETECT_IOU,
                imgsz=DETECT_IMGSZ,
                max_det=DETECT_MAX_DET,
                classes=list(VEHICLE_CLASS_IDS),
                verbose=False,
                tracker=TRACKER_CFG,
            )
            boxes = results[0].boxes if results else None
            matched = []
            if boxes is not None and getattr(boxes, "id", None) is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                ids = boxes.id.cpu().numpy().astype(int)
                for i in range(len(ids)):
                    tid = int(ids[i])
                    is_new = tid not in rt.seen_tracks
                    x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
                    matched.append(
                        {
                            "bbox": [x1, y1, x2, y2],
                            "cls": CLASS_NAMES.get(int(clss[i]), "vehicle"),
                            "conf": float(confs[i]),
                            "track_id": tid,
                            "is_new": is_new,
                        }
                    )

        detections: List[Dict[str, Any]] = []
        speeds: List[float] = []
        stopped = 0
        new_vehicles = 0

        for det in matched:
            tid = int(det["track_id"])
            cls_name = det["cls"]
            x1, y1, x2, y2 = det["bbox"]
            cx = (x1 + x2) / 2.0
            anchor_y = y2
            x_m, y_m = self._to_ground_m(camera_id, cx, anchor_y)

            if tid not in rt.history:
                rt.history[tid] = deque(maxlen=45)
            rt.history[tid].append(
                TrackSample(now, x_m, y_m, cls_name, [x1, y1, x2, y2], float(det["conf"]))
            )
            speed = rt.speed_est.update(tid, now, x_m, y_m)
            if speed is not None:
                rt.speeds[tid] = speed
                speeds.append(speed)
                if speed <= STOPPED_KMH:
                    stopped += 1

            stable_cls = self._stable_class(rt.history[tid], cls_name)

            # Count each car exactly once
            is_new = bool(det.get("is_new")) and tid not in rt.scanned_ids
            if is_new:
                rt.scanned_ids.add(tid)
                new_vehicles += 1
            rt.seen_tracks.add(tid)

            crossed = rt.line.update(tid, anchor_y, h, now, stable_cls, speed)

            plate = None
            if read_plates:
                plate = self._plate_from_crop(frame_bgr, [x1, y1, x2, y2])
                if plate:
                    rt.last_plates.append(
                        {
                            "plate": plate,
                            "track_id": tid,
                            "class": stable_cls,
                            "speed_kmh": speed,
                            "camera_id": camera_id,
                            "ts": now,
                        }
                    )

            detections.append(
                {
                    "track_id": tid,
                    "class": stable_cls,
                    "frame_class": cls_name,
                    "vehicle_type": stable_cls.upper(),
                    "confidence": round(float(det["conf"]), 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
                    "speed_kmh": speed,
                    "stopped": bool(speed is not None and speed <= STOPPED_KMH),
                    "plate": plate,
                    "crossed": crossed,
                    "is_new": is_new,
                    "already_scanned": not is_new,
                }
            )

        avg_speed = round(sum(speeds) / len(speeds), 1) if speeds else None
        free_flow = self._free_flow_for(camera_id)
        traffic = self.assess_traffic_state(len(detections), avg_speed, stopped, free_flow)
        alert = self._emit_traffic_state_alert(camera_id, traffic, avg_speed, len(detections), now)

        with self.lock:
            rt.last_counts.append((now, len(detections)))
            if avg_speed is not None:
                rt.last_speeds.append((now, avg_speed))
            rt.last_seen = now
        rt.speed_est.prune(now)

        # Drop stale track histories so memory stays bounded
        stale = [tid for tid, hist in rt.history.items() if hist and now - hist[-1].t > 25]
        for tid in stale:
            rt.history.pop(tid, None)
            rt.speeds.pop(tid, None)

        model_tag = Path(YOLO_MODEL).stem
        tracker_tag = "iou" if TRACKER_CFG == "iou" else TRACKER_CFG.replace(".yaml", "")
        return {
            "ok": True,
            "camera_id": camera_id,
            "width": w,
            "height": h,
            "engine": f"{model_tag}+{tracker_tag}",
            "tracker": TRACKER_CFG,
            "model": YOLO_MODEL,
            "detections": detections,
            "traffic": traffic,
            "alert": alert,
            "summary": {
                "vehicles": len(detections),
                "new_vehicles": new_vehicles,
                "scanned_total": len(rt.scanned_ids),
                "avg_speed_kmh": avg_speed,
                "stopped": stopped,
                "moving": max(0, len(detections) - stopped),
                "classes": self._class_counts(detections),
                "has_traffic": traffic["has_traffic"],
                "traffic_state": traffic["state"],
                "traffic_label": traffic["label"],
                "counted_in": rt.line.in_count,
                "counted_out": rt.line.out_count,
                "counted_total": rt.line.total(),
                "vph_measured": rt.line.vph(60.0, now),
                "unique_tracks": len(rt.scanned_ids),
            },
            "count_line_y": rt.line.line_y,
            "calibration": {
                "mode": "road_plane" if rt.view is not None else "meters_per_pixel",
                "meters_per_pixel": self.cameras_cfg.get(camera_id, {}).get("meters_per_pixel"),
            },
        }

    @staticmethod
    def _class_counts(detections: List[Dict[str, Any]]) -> Dict[str, int]:
        out: Dict[str, int] = defaultdict(int)
        for d in detections:
            out[d["class"]] += 1
        return dict(out)

    def read_plates_image(self, frame_bgr: np.ndarray, query: str = "") -> Dict[str, Any]:
        """ANPR / VOI path — YOLO vehicles then EasyOCR on plate ROIs."""
        result = self.process_frame(frame_bgr, camera_id="VOI", read_plates=True, conf=0.25)
        plates = [d for d in result.get("detections", []) if d.get("plate")]
        query_u = (query or "").strip().upper()
        matches = []
        if query_u:
            for d in plates:
                if query_u in (d.get("plate") or ""):
                    matches.append(d)
        return {
            "ok": result.get("ok", False),
            "error": result.get("error"),
            "query": query,
            "vehicles": result.get("summary", {}).get("vehicles", 0),
            "plates": plates,
            "matches": matches,
            "ocr_ready": self._ocr is not None,
            "ocr_error": self._ocr_error,
        }

    def _window_stats(self, cam_id: str, window_s: float = 30.0) -> Dict[str, Any]:
        rt = self.runtimes[cam_id]
        now = time.time()
        counts = [c for t, c in rt.last_counts if now - t <= window_s]
        speeds = [s for t, s in rt.last_speeds if now - t <= window_s]
        counted = rt.line.vph(max(30.0, window_s), now)
        states = [s for t, s in rt.last_states if now - t <= window_s]
        if not counts:
            return {
                "samples": 0,
                "vehicles_now": 0,
                "est_vph": 0,
                "avg_speed_kmh": None,
                "counted_total": rt.line.total(),
                "counted_in": rt.line.in_count,
                "counted_out": rt.line.out_count,
                "measured": False,
                "traffic_state": rt.last_traffic_state,
                "occupancy": 0.0,
            }
        vehicles_now = counts[-1]
        avg_speed = round(sum(speeds) / len(speeds), 1) if speeds else None
        if counted:
            est_vph = counted
            measured = True
        else:
            mean_count = sum(counts) / len(counts)
            # Presence → hourly stand-in; denser frames = higher estimate
            est_vph = int(round(mean_count * (3600 / 6.0)))
            measured = False
        occupancy = round(sum(1 for c in counts if c > 0) / max(1, len(counts)), 3)
        # Dominant recent state
        if states:
            traffic_state = max(set(states), key=states.count)
        else:
            traffic_state = rt.last_traffic_state
        return {
            "samples": len(counts),
            "vehicles_now": vehicles_now,
            "est_vph": est_vph,
            "avg_speed_kmh": avg_speed,
            "counted_total": rt.line.total(),
            "counted_in": rt.line.in_count,
            "counted_out": rt.line.out_count,
            "measured": measured,
            "traffic_state": traffic_state,
            "occupancy": occupancy,
            "mean_vehicles": round(sum(counts) / len(counts), 2),
        }

    def congestion_level(self, volume: int, speed: Optional[float], capacity: int, free_flow: float) -> str:
        """Map to GREEN / YELLOW / ORANGE / RED using density + speed."""
        ratio = volume / max(1, capacity)
        if speed is None:
            speed_ratio = 1.0
        else:
            speed_ratio = max(0.05, min(1.2, speed / max(1.0, free_flow)))

        if speed is not None and speed <= 15 and ratio >= 0.45:
            return "red"
        if (speed is not None and speed <= 30 and ratio >= 0.55) or ratio >= 0.9:
            return "orange"
        if (speed is not None and speed_ratio < 0.7) or ratio >= 0.45:
            return "yellow"
        return "green"

    def _camera_congestion_alert(
        self,
        cam_id: str,
        window_s: float,
        now: float,
    ) -> Optional[Dict[str, Any]]:
        """Alert from average km/h of cars currently tracked on this camera + count."""
        rt = self.runtimes.get(cam_id)
        if not rt:
            return None
        cfg = self.cameras_cfg.get(cam_id, {})
        stats = self._window_stats(cam_id, window_s)
        vehicles_now = stats.get("vehicles_now") or 0
        live_speeds = list(rt.speeds.values())
        if live_speeds:
            avg_speed = round(sum(live_speeds) / len(live_speeds), 1)
            vehicles_now = max(vehicles_now, len(live_speeds))
        else:
            avg_speed = stats.get("avg_speed_kmh")

        stopped = sum(1 for s in live_speeds if s <= STOPPED_KMH)
        free_flow = self._free_flow_for(cam_id)
        traffic = self.assess_traffic_state(vehicles_now, avg_speed, stopped, free_flow)

        if traffic["state"] in ("empty", "free"):
            return None

        cool_key = f"cam:{cam_id}:{traffic['state']}"
        last = self._alert_cooldown.get(cool_key, 0)
        cool_s = 30 if traffic["state"] == "severe" else (45 if traffic["state"] == "heavy" else 90)
        if now - last < cool_s:
            return None
        self._alert_cooldown[cool_key] = now
        return {
            "type": "traffic_congestion",
            "camera_id": cam_id,
            "cameras": [cam_id],
            "segment_id": cfg.get("segment_id"),
            "name": cfg.get("label") or cam_id,
            "level": traffic["level"],
            "state": traffic["state"],
            "label": traffic["label"],
            "vehicles_now": vehicles_now,
            "avg_speed_kmh": avg_speed,
            "volume_vph": stats.get("est_vph") or 0,
            "priority": traffic["state"] == "severe",
            "title": f"{'Severe' if traffic['state'] == 'severe' else 'Traffic'} congestion · {cfg.get('label') or cam_id}",
            "detail": traffic["detail"],
            "source": "road_avg_speed",
        }

    def get_alerts(self, limit: int = 40) -> Dict[str, Any]:
        with self.lock:
            items = list(self._alert_reports)[: max(1, min(100, limit))]
        return {"ok": True, "alerts": items, "count": len(items)}

    def get_congestion(self, window_s: float = 30.0) -> Dict[str, Any]:
        segments_out = []
        alerts = []
        now = time.time()
        hotspots = 0
        speed_acc = 0.0
        speed_n = 0
        clear_roads = 0
        busy_roads = 0

        for seg in self.segments:
            cam_ids = seg.get("cameras") or []
            stats_list = [self._window_stats(c, window_s) for c in cam_ids]
            if stats_list:
                est_vph = int(round(sum(s["est_vph"] for s in stats_list) / len(stats_list)))
                speeds = [s["avg_speed_kmh"] for s in stats_list if s["avg_speed_kmh"] is not None]
                avg_speed = round(sum(speeds) / len(speeds), 1) if speeds else None
                samples = sum(s["samples"] for s in stats_list)
                counted = sum(s["counted_total"] for s in stats_list)
                measured = any(s["measured"] for s in stats_list)
                vehicles_now = sum(s.get("vehicles_now", 0) for s in stats_list)
                occupancy = max((s.get("occupancy") or 0) for s in stats_list) if stats_list else 0
            else:
                est_vph, avg_speed, samples, counted, measured = 0, None, 0, 0, False
                vehicles_now, occupancy = 0, 0.0

            level = self.congestion_level(
                est_vph,
                avg_speed,
                int(seg.get("capacity_vph", 1000)),
                float(seg.get("free_flow_kmh", 60)),
            )
            # Blend occupancy-based traffic state when live vehicles are present
            cam_state = self.assess_traffic_state(
                vehicles_now,
                avg_speed,
                0,
                float(seg.get("free_flow_kmh", 60)),
            )
            if samples > 0 and STATE_TO_LEVEL.get(cam_state["state"], "green") != "green":
                # Prefer the stricter of volume table vs occupancy state
                order = ["green", "yellow", "orange", "red"]
                if order.index(cam_state["level"]) > order.index(level):
                    level = cam_state["level"]

            meta = LEVEL_META[level]
            if samples == 0:
                level = "green"
                meta = LEVEL_META[level]
                est_vph = 0
                cam_state = self.assess_traffic_state(0, None)

            if cam_state["state"] == "empty" or (vehicles_now == 0 and samples > 0):
                clear_roads += 1
            if level in ("yellow", "orange", "red"):
                busy_roads += 1

            if level in ("orange", "red"):
                hotspots += 1
                last = self._alert_cooldown.get(seg["id"], 0)
                if now - last > 60:
                    self._alert_cooldown[seg["id"]] = now
                    alert = {
                        "type": "traffic_congestion",
                        "segment_id": seg["id"],
                        "name": seg["name"],
                        "level": level,
                        "state": cam_state["state"],
                        "label": meta["label"],
                        "volume_vph": est_vph,
                        "vehicles_now": vehicles_now,
                        "avg_speed_kmh": avg_speed,
                        "cameras": cam_ids,
                        "from": seg.get("from"),
                        "to": seg.get("to"),
                        "priority": level == "red",
                        "title": f"{'Severe' if level == 'red' else 'Heavy'} traffic · {seg['name']}",
                        "detail": f"{est_vph} veh/h · avg {avg_speed if avg_speed is not None else 'n/a'} km/h · {vehicles_now} in view",
                        "source": "segment",
                    }
                    alerts.append(alert)
                    with self.lock:
                        self._alert_reports.appendleft({**alert, "ts": now, "id": f"TR-{int(now * 1000)}"})

            if avg_speed is not None:
                speed_acc += avg_speed
                speed_n += 1

            segments_out.append(
                {
                    "id": seg["id"],
                    "name": seg["name"],
                    "from": seg["from"],
                    "to": seg["to"],
                    "capacity_vph": seg.get("capacity_vph"),
                    "free_flow_kmh": seg.get("free_flow_kmh"),
                    "cameras": cam_ids,
                    "volume_vph": est_vph,
                    "avg_speed_kmh": avg_speed,
                    "vehicles_now": vehicles_now,
                    "occupancy": occupancy,
                    "traffic_state": cam_state["state"],
                    "has_traffic": cam_state["has_traffic"] and vehicles_now > 0,
                    "samples": samples,
                    "counted": counted,
                    "level": level,
                    "key": meta["key"],
                    "color": meta["color"],
                    "label": meta["label"],
                    "source": ("counted" if measured else "yolo11") if samples else "idle",
                }
            )

        for cam_id in list(self.runtimes.keys()):
            if cam_id == "VOI":
                continue
            cam_alert = self._camera_congestion_alert(cam_id, window_s, now)
            if cam_alert:
                alerts.append(cam_alert)
                if cam_alert["level"] in ("orange", "red"):
                    hotspots += 1

        # Merge recent state-change reports so the UI always sees them
        with self.lock:
            recent = [a for a in self._alert_reports if now - a.get("ts", 0) <= 90]
        seen_ids = {(a.get("camera_id"), a.get("level"), a.get("type")) for a in alerts}
        for a in recent:
            key = (a.get("camera_id"), a.get("level"), a.get("type"))
            if key not in seen_ids:
                alerts.append(a)
                seen_ids.add(key)

        model_tag = Path(YOLO_MODEL).stem
        return {
            "ok": True,
            "window_s": window_s,
            "engine": f"{model_tag}+tracking+traffic-state",
            "model": YOLO_MODEL,
            "yolo_ready": self._yolo is not None,
            "yolo_error": self._yolo_error,
            "ocr_ready": self._ocr is not None,
            "segments": segments_out,
            "alerts": alerts,
            "summary": {
                "segments": len(segments_out),
                "hotspots": hotspots,
                "clear_roads": clear_roads,
                "busy_roads": busy_roads,
                "avg_speed_kmh": round(speed_acc / speed_n, 1) if speed_n else None,
            },
        }

    def analysis_report(self, window_s: float = 60.0) -> Dict[str, Any]:
        """Per-camera scan results: what was seen, counted, and how fast it was moving."""
        now = time.time()
        cameras: List[Dict[str, Any]] = []
        totals_mix: Dict[str, int] = defaultdict(int)
        counted_total = 0
        speed_acc = 0.0
        speed_n = 0
        fastest: Optional[Dict[str, Any]] = None

        for cam_id, rt in self.runtimes.items():
            if cam_id == "VOI" or (not rt.line.total() and not rt.last_counts):
                continue
            cfg = self.cameras_cfg.get(cam_id, {})
            stats = self._window_stats(cam_id, window_s)
            mix = rt.line.class_mix(600.0, now)
            # Fall back to live class mix from history if no crossings yet
            if not mix and rt.history:
                for tid, hist in rt.history.items():
                    if hist and now - hist[-1].t <= 15:
                        cls = self._stable_class(hist, hist[-1].cls)
                        mix[cls] = mix.get(cls, 0) + 1
            for k, v in mix.items():
                totals_mix[k] += v
            counted_total += rt.line.total()
            crossing_speed = rt.line.avg_crossing_speed(600.0, now)
            speed = stats["avg_speed_kmh"] if stats["avg_speed_kmh"] is not None else crossing_speed
            if speed is not None:
                speed_acc += speed
                speed_n += 1
            top = max(rt.speeds.items(), key=lambda kv: kv[1], default=None)
            if top and (fastest is None or top[1] > fastest["speed_kmh"]):
                fastest = {"camera_id": cam_id, "track_id": top[0], "speed_kmh": top[1]}

            cameras.append(
                {
                    "camera_id": cam_id,
                    "label": cfg.get("label") or cam_id,
                    "segment_id": cfg.get("segment_id"),
                    "vehicles_now": stats["vehicles_now"],
                    "counted_in": rt.line.in_count,
                    "counted_out": rt.line.out_count,
                    "counted_total": rt.line.total(),
                    "vph": stats["est_vph"],
                    "vph_measured": stats["measured"],
                    "avg_speed_kmh": speed,
                    "classes": mix,
                    "unique_tracks": len(rt.scanned_ids),
                    "scanned_total": len(rt.scanned_ids),
                    "traffic_state": stats.get("traffic_state") or rt.last_traffic_state,
                    "has_traffic": (stats.get("vehicles_now") or 0) > 0,
                    "occupancy": stats.get("occupancy") or 0,
                    "calibration": "road_plane" if rt.view is not None else "meters_per_pixel",
                    "age_s": round(now - rt.last_seen, 1) if rt.last_seen else None,
                }
            )

        cameras.sort(key=lambda c: c["counted_total"], reverse=True)
        congestion = self.get_congestion(30.0)
        model_tag = Path(YOLO_MODEL).stem
        return {
            "ok": True,
            "window_s": window_s,
            "engine": f"{model_tag}+{TRACKER_CFG.replace('.yaml', '')}+road-plane-speed",
            "model": YOLO_MODEL,
            "yolo_ready": self._yolo is not None,
            "yolo_error": self._yolo_error,
            "cameras": cameras,
            "totals": {
                "cameras_active": len(cameras),
                "counted_total": counted_total,
                "classes": dict(totals_mix),
                "avg_speed_kmh": round(speed_acc / speed_n, 1) if speed_n else None,
                "fastest": fastest,
            },
            "segments": congestion["segments"],
            "summary": congestion["summary"],
            "alerts": congestion["alerts"],
        }

    def reset_counts(self) -> None:
        for rt in self.runtimes.values():
            rt.line.reset()
            rt.tracker.reset()
            rt.seen_tracks.clear()
            rt.scanned_ids.clear()
            rt.speeds.clear()
            rt.last_counts.clear()
            rt.last_speeds.clear()
            rt.last_states.clear()
            rt.history.clear()
            rt.last_traffic_state = "empty"
            rt.consecutive_empty = 0
            rt.consecutive_busy = 0

    def recent_plates(self, limit: int = 20) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for rt in self.runtimes.values():
            items.extend(list(rt.last_plates))
        items.sort(key=lambda x: x.get("ts", 0), reverse=True)
        return items[:limit]


engine = TrafficEngine()
