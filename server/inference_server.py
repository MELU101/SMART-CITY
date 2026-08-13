"""
Smart City traffic inference API
  POST /detect          — YOLOv11 + tracking + road-plane speed + traffic state
  POST /anpr            — EasyOCR plates / vehicle-of-interest
  GET  /congestion      — 30s road-segment colours + priority alerts
  GET  /analysis        — per-camera scan report: counted vehicles, class mix, speeds
  GET  /alerts          — recent traffic / clear-road alert reports
  GET  /config/cameras  — camera geo registry for ops map
  POST /analysis/reset  — clear counters
  GET  /health          — model readiness
  GET  /plates/recent   — recent plate reads
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, Optional

import cv2
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image

from traffic_engine import TRACKER_CFG, YOLO_MODEL, engine

app = Flask(__name__)
CORS(app)


def _decode_image(payload: Dict[str, Any]) -> Optional[np.ndarray]:
    data = payload.get("image")
    if not data:
        return None
    if isinstance(data, str):
        b64 = data.split(",", 1)[1] if "," in data else data
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        rgb = np.array(img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return None


@app.get("/health")
def health():
    engine.ensure_yolo()
    return jsonify(
        {
            "ok": True,
            "service": "smart-city-traffic-inference",
            "yolo": YOLO_MODEL,
            "yolo_ready": engine._yolo is not None,
            "yolo_error": engine._yolo_error,
            "ocr_ready": engine._ocr is not None,
            "ocr_error": engine._ocr_error,
            "tracking": TRACKER_CFG,
            "features": [
                "vehicle_id",
                "tracking",
                "scan_once",
                "road_plane_speed",
                "line_counting",
                "traffic_state",
                "alert_reports",
                "anpr_easyocr",
                "congestion_30s",
            ],
        }
    )


@app.post("/detect")
def detect():
    payload = request.get_json(force=True, silent=True) or {}
    frame = _decode_image(payload)
    if frame is None:
        return jsonify({"ok": False, "error": "no image provided"}), 400

    camera_id = str(payload.get("camera_id") or payload.get("channel") or "CH-01")
    read_plates = bool(payload.get("read_plates") or payload.get("anpr"))
    conf = float(payload.get("conf") or 0.28)

    result = engine.process_frame(
        frame,
        camera_id=camera_id,
        read_plates=read_plates,
        conf=conf,
    )
    status = 200 if result.get("ok") else 503
    return jsonify(result), status


@app.post("/anpr")
def anpr():
    payload = request.get_json(force=True, silent=True) or {}
    frame = _decode_image(payload)
    if frame is None:
        return jsonify({"ok": False, "error": "no image provided"}), 400
    query = str(payload.get("query") or payload.get("plate") or "")
    engine.ensure_ocr()
    result = engine.read_plates_image(frame, query=query)
    status = 200 if result.get("ok") else 503
    return jsonify(result), status


@app.get("/congestion")
def congestion():
    window_s = float(request.args.get("window_s") or 30)
    return jsonify(engine.get_congestion(window_s=window_s))


@app.get("/analysis")
def analysis():
    window_s = float(request.args.get("window_s") or 60)
    return jsonify(engine.analysis_report(window_s=window_s))


@app.get("/alerts")
def alerts():
    limit = int(request.args.get("limit") or 40)
    return jsonify(engine.get_alerts(limit=limit))


@app.post("/analysis/reset")
def analysis_reset():
    engine.reset_counts()
    return jsonify({"ok": True})


@app.get("/plates/recent")
def plates_recent():
    limit = int(request.args.get("limit") or 20)
    return jsonify({"ok": True, "plates": engine.recent_plates(limit=limit)})


@app.get("/config/cameras")
def config_cameras():
    """Camera geo + calibration registry for the ops map / VMS tiles."""
    out = {}
    for cam_id, cfg in (engine.cameras_cfg or {}).items():
        out[cam_id] = {
            "id": cam_id,
            "label": cfg.get("label") or cam_id,
            "segment_id": cfg.get("segment_id"),
            "lat": cfg.get("lat"),
            "lng": cfg.get("lng"),
            "count_line_y": cfg.get("count_line_y"),
            "meters_per_pixel": cfg.get("meters_per_pixel"),
            "calibration": "road_plane" if cfg.get("road_view") or cfg.get("homography") else "meters_per_pixel",
        }
    return jsonify({"ok": True, "cameras": out})


@app.post("/config/reload")
def reload_config():
    engine.reload_config()
    return jsonify({"ok": True, "cameras": list(engine.cameras_cfg.keys()), "segments": len(engine.segments)})


if __name__ == "__main__":
    # Warm YOLO on boot (download weights on first run)
    try:
        engine.ensure_yolo()
        print(f"YOLO ready ({YOLO_MODEL})" if engine._yolo else f"YOLO deferred: {engine._yolo_error}")
    except Exception as e:  # noqa: BLE001
        print("YOLO warm-up skipped:", e)
    app.run(host="0.0.0.0", port=5000, threaded=True)
