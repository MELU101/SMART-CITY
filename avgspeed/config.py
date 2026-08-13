# config.py

# ===== INPUT / OUTPUT =====
IN_VIDEO_PATH = "data/input_video.mp4"
OUT_VIDEO_PATH = "data/output_annotated.mp4"
YOLO_MODEL_PATH = "yolo11n.pt"  # Options: yolo11n.pt, yolo11s.pt, yolo11m.pt

# ===== LIVE VIDEO SETTINGS =====
USE_WEBCAM = False  # Set True to use webcam instead of video file
WEBCAM_ID = 0  # Webcam device ID (0 for default webcam)
IP_CAMERA_URL = ""  # For IP cameras: "rtsp://username:password@ip:port/stream"

# ===== DETECTION PARAMETERS =====
CONFIDENCE_THRESHOLD = 0.4
LINE_Y = 500
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck

# ===== PERSPECTIVE TRANSFORM =====
SOURCE_POINTS = [
    [800, 410],
    [1125, 410],
    [1920, 850],
    [0, 850]
]
TARGET_POINTS = [
    [0, 0],
    [32, 0],
    [32, 140],
    [0, 140]
]

# ===== SPEED SETTINGS =====
SPEED_LIMIT = 80  # km/h
SPEED_UNIT = "km/h"  # or "mph"

# ===== GOOGLE MAPS =====
GOOGLE_MAPS_API_KEY = ""  # Your Google Maps API key
MAP_CENTER_LAT = 53.306230
MAP_CENTER_LNG = -2.406044

# ===== DISPLAY =====
WINDOW_NAME = "Vehicle Detection & Traffic Monitoring"
MAX_SPEED_HISTORY = 100

# ===== OUTPUT =====
SAVE_JSON_DATA = True
JSON_OUTPUT_PATH = "traffic_data.json"
