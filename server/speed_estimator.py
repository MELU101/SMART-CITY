"""Road-plane speed estimation and vehicle counting.

Ported from the Supervision reference pipeline in ``avgspeed/`` (ViewTransformer,
SpeedEstimator, LineZone). Two deliberate changes for live camera feeds:

* positions are timestamped with the wall clock instead of counted in frames, so
  dropped/late RTSP frames do not bias the speed;
* vehicles are anchored at the bottom-centre of the box (where the tyres meet the
  road), which is the only point a ground-plane homography is valid for.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np


class ViewTransformer:
    """Maps image points onto a metric top-down view of the road surface."""

    def __init__(self, source: np.ndarray, target: np.ndarray) -> None:
        self.source = np.asarray(source, dtype=np.float32)
        self.target = np.asarray(target, dtype=np.float32)
        self.matrix = cv2.getPerspectiveTransform(self.source, self.target)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32)
        if points.size == 0:
            return points
        out = cv2.perspectiveTransform(points.reshape(-1, 1, 2), self.matrix)
        return out.reshape(-1, 2)

    def transform_point(self, x: float, y: float) -> Tuple[float, float]:
        out = self.transform_points(np.array([[x, y]]))[0]
        return float(out[0]), float(out[1])

    @classmethod
    def from_camera_config(cls, cfg: Dict[str, Any]) -> Optional["ViewTransformer"]:
        """Build from either a ``road_view`` block or an explicit ``homography``."""
        road = cfg.get("road_view") or {}
        pts = road.get("image_points")
        if pts and len(pts) == 4:
            width_m = float(road.get("width_m", 25))
            length_m = float(road.get("length_m", 100))
            target = [[0, 0], [width_m, 0], [width_m, length_m], [0, length_m]]
            return cls(np.array(pts, dtype=np.float32), np.array(target, dtype=np.float32))

        homo = cfg.get("homography") or {}
        img_pts = homo.get("image_points")
        world_pts = homo.get("world_points")
        if img_pts and world_pts and len(img_pts) == 4 and len(world_pts) == 4:
            return cls(np.array(img_pts, dtype=np.float32), np.array(world_pts, dtype=np.float32))
        return None


class SpeedEstimator:
    """Speed in km/h from displacement across the metric road plane.

    Default history is long enough for sparse VMS snapshots (~1s/camera round-robin)
    so consecutive samples still share a baseline.
    """

    def __init__(
        self,
        history_s: float = 12.0,
        max_kmh: float = 200.0,
        min_dt_s: float = 0.4,
    ) -> None:
        self.history_s = history_s
        self.max_kmh = max_kmh
        self.min_dt_s = min_dt_s
        self.tracks: Dict[int, Deque[Tuple[float, float, float]]] = {}
        self.last: Dict[int, float] = {}

    def update(self, track_id: int, t: float, x_m: float, y_m: float) -> Optional[float]:
        hist = self.tracks.setdefault(track_id, deque(maxlen=90))
        # Ignore duplicate / near-identical timestamps from double-posts
        if hist and abs(t - hist[-1][0]) < 0.05:
            return self.last.get(track_id)
        hist.append((t, x_m, y_m))
        while len(hist) > 2 and t - hist[0][0] > self.history_s:
            hist.popleft()
        if len(hist) < 2:
            return None

        # Prefer a mid-window baseline when many samples exist (smoother under jitter)
        t1, x1, y1 = hist[-1]
        if len(hist) >= 4:
            mid = hist[len(hist) // 2]
            t0, x0, y0 = mid
        else:
            t0, x0, y0 = hist[0]
        dt = t1 - t0
        if dt < self.min_dt_s:
            return self.last.get(track_id)

        kmh = (math.hypot(x1 - x0, y1 - y0) / dt) * 3.6
        if kmh > self.max_kmh:
            return None
        # Soft EMA with previous estimate when available (cuts frame-to-frame spikes)
        prev = self.last.get(track_id)
        if prev is not None:
            kmh = 0.55 * kmh + 0.45 * prev
        kmh = round(kmh, 1)
        self.last[track_id] = kmh
        return kmh

    def speed_of(self, track_id: int) -> Optional[float]:
        return self.last.get(track_id)

    def prune(self, now: float, ttl_s: float = 20.0) -> None:
        for tid in [t for t, h in self.tracks.items() if h and now - h[-1][0] > ttl_s]:
            self.tracks.pop(tid, None)
            self.last.pop(tid, None)


class SimpleIoUTracker:
    """Fast per-camera tracker: stable IDs via IoU matching (no ByteTrack overhead).

    Each physical vehicle keeps one ID for its lifetime in view. Callers should
    treat a brand-new ID as a single scan event — never re-count that ID.
    """

    def __init__(self, iou_thresh: float = 0.28, max_age_s: float = 2.5) -> None:
        self.iou_thresh = iou_thresh
        self.max_age_s = max_age_s
        self.next_id = 1
        self.tracks: Dict[int, Dict[str, Any]] = {}

    @staticmethod
    def _iou(a: List[float], b: List[float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def update(
        self,
        dets: List[Dict[str, Any]],
        now: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Match detections to existing tracks. Each item gains ``track_id`` + ``is_new``."""
        now = now if now is not None else time.time()
        # Drop stale tracks
        stale = [tid for tid, tr in self.tracks.items() if now - tr["t"] > self.max_age_s]
        for tid in stale:
            self.tracks.pop(tid, None)

        track_ids = list(self.tracks.keys())
        used_tracks: set = set()
        used_dets: set = set()
        pairs: List[Tuple[float, int, int]] = []

        for di, det in enumerate(dets):
            bbox = det["bbox"]
            for ti, tid in enumerate(track_ids):
                iou = self._iou(bbox, self.tracks[tid]["bbox"])
                if iou >= self.iou_thresh:
                    pairs.append((iou, di, ti))

        pairs.sort(key=lambda x: x[0], reverse=True)
        out: List[Dict[str, Any]] = [dict(d) for d in dets]

        for iou, di, ti in pairs:
            if di in used_dets or ti in used_tracks:
                continue
            tid = track_ids[ti]
            used_dets.add(di)
            used_tracks.add(ti)
            self.tracks[tid] = {
                "bbox": dets[di]["bbox"],
                "t": now,
                "cls": dets[di].get("cls", "vehicle"),
                "conf": dets[di].get("conf", 0.0),
            }
            out[di]["track_id"] = tid
            out[di]["is_new"] = False

        for di, det in enumerate(dets):
            if di in used_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {
                "bbox": det["bbox"],
                "t": now,
                "cls": det.get("cls", "vehicle"),
                "conf": det.get("conf", 0.0),
            }
            out[di]["track_id"] = tid
            out[di]["is_new"] = True

        return out

    def reset(self) -> None:
        self.tracks.clear()
        self.next_id = 1


class CountingLine:
    """Counts tracked vehicles crossing a horizontal line, and measures true flow.

    ``line_y`` is a fraction of frame height so it survives resolution changes.
    Direction is taken from the sign of the crossing: downwards in the image is
    treated as ``in`` (approaching the camera).
    """

    def __init__(self, line_y: float = 0.55) -> None:
        self.line_y = line_y
        self.in_count = 0
        self.out_count = 0
        self._side: Dict[int, int] = {}
        self._crossings: Deque[Tuple[float, str, str, Optional[float]]] = deque(maxlen=2000)

    def update(
        self,
        track_id: int,
        y_px: float,
        frame_h: int,
        t: float,
        cls_name: str = "vehicle",
        speed_kmh: Optional[float] = None,
    ) -> Optional[str]:
        if frame_h <= 0:
            return None
        threshold = self.line_y * frame_h
        side = 1 if y_px >= threshold else -1
        prev = self._side.get(track_id)
        self._side[track_id] = side
        if prev is None or prev == side:
            return None

        direction = "in" if side == 1 else "out"
        if direction == "in":
            self.in_count += 1
        else:
            self.out_count += 1
        self._crossings.append((t, direction, cls_name, speed_kmh))
        return direction

    def total(self) -> int:
        return self.in_count + self.out_count

    def window(self, window_s: float, now: Optional[float] = None) -> List[Tuple[float, str, str, Optional[float]]]:
        now = now or time.time()
        return [c for c in self._crossings if now - c[0] <= window_s]

    def vph(self, window_s: float = 60.0, now: Optional[float] = None) -> int:
        """Measured vehicles per hour — actual crossings scaled to an hour."""
        if window_s <= 0:
            return 0
        crossed = self.window(window_s, now)
        if not crossed:
            return 0
        return int(round(len(crossed) * (3600.0 / window_s)))

    def class_mix(self, window_s: float = 300.0, now: Optional[float] = None) -> Dict[str, int]:
        mix: Dict[str, int] = {}
        for _t, _d, cls_name, _s in self.window(window_s, now):
            mix[cls_name] = mix.get(cls_name, 0) + 1
        return mix

    def avg_crossing_speed(self, window_s: float = 300.0, now: Optional[float] = None) -> Optional[float]:
        speeds = [s for _t, _d, _c, s in self.window(window_s, now) if s]
        if not speeds:
            return None
        return round(sum(speeds) / len(speeds), 1)

    def reset(self) -> None:
        self.in_count = 0
        self.out_count = 0
        self._side.clear()
        self._crossings.clear()
