# Traffic Intelligence — inference stack

## Frontend
```bash
npm install
npm run dev
```
Open http://localhost:8080/ → **Control Room** (`/vms`).

| URL | Purpose |
|---|---|
| `/vms` or `/traffic.html` | Full Control Room (cameras + AI + **Traffic Operations Map** + alerts) |
| `/map` or `/map.html` | Standalone geographical ops map (corridors, cameras, incidents) |
| `/traffic` | Simple single-camera browser AI demo |

## Python inference (YOLO + tracking + speed + traffic state + EasyOCR)
```bash
cd server
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
python inference_server.py
```

Service: `http://127.0.0.1:5000`

On first boot the server uses `yolo11n.pt` (fast). For more recall set
`TRAFFIC_YOLO_MODEL=yolo11s.pt`. Default tracker is a fast per-camera IoU matcher
(`TRAFFIC_TRACKER=iou`) so each car is assigned one ID and **scanned once**.

| Endpoint | Purpose |
|---|---|
| `POST /detect` | YOLO vehicle ID + tracking + speed + traffic state (`is_new` / scan-once) |
| `POST /anpr` | EasyOCR plates / vehicle-of-interest |
| `GET /congestion?window_s=30` | Segment colours GREEN→RED + priority alerts |
| `GET /analysis?window_s=60` | Scan report per camera: counted in/out, veh/h, class mix, speeds, traffic state |
| `GET /alerts?limit=40` | Recent congestion / road-clear alert reports |
| `GET /config/cameras` | Camera geo registry (`lat`/`lng`/`label`/`segment_id`) for the ops map |
| `POST /analysis/reset` | Clear counters |
| `GET /health` | Model readiness |
| `GET /plates/recent` | Recent plate reads |

### Tracker
Default is a lightweight **IoU tracker** per camera (`TRAFFIC_TRACKER=iou`): each vehicle
gets one ID and is counted **once** (`is_new` / `scanned_total`). Set
`TRAFFIC_TRACKER=bytetrack.yaml` or `botsort.yaml` for Ultralytics trackers instead.
Class labels are confidence-weighted majority votes over track history.

### Traffic state (traffic vs clear)
Every `/detect` response includes a `traffic` block:

| State | Meaning |
|---|---|
| `empty` | No vehicles — road clear |
| `free` | Vehicles present, flowing near free-flow speed |
| `moderate` | Slowing / yellow |
| `heavy` | Orange congestion |
| `severe` | Red — crawl / queue |

State transitions push alert reports (congestion **and** “road clear”) that the VMS shows in **Live Alerts**.

### Traffic Operations Map (SA-style TMC)
Control Room **MAP** view and `/map.html` share the same idea:

- **Basemap**: dark Carto ops tiles (OSM street as alternate)
- **Layers**: Cameras · Congestion corridors · Live vehicles · Scanned tracks · Incidents
- **Camera badges**: click → select channel / open feed; live LED from stream status
- **Corridor polylines**: colour by congestion; popup with volume, speed, linked cameras
- **Incident pins**: accident, fire, congestion, collision sound — click alert or pin to fly the map

Camera positions come from `server/config/cameras.json` (`lat`/`lng`) via `GET /config/cameras`
and sync onto VMS tiles.

### Incidents: fire, collision (vision + sound)
| Rule | How it works |
|---|---|
| Fire / smoke | Pixel heat + flicker heuristic → Live Alert + map pin |
| Accident (visual) | Motion spike / sudden stop with vehicles (optional person) |
| Collision sound | Web Audio impulse/bang detector on mic (device camera) |
| Audio+visual fuse | Bang within ~2.5s of a visual event → “Collision confirmed” |

**Honest limit:** collision sound is an **impulse/bang heuristic**, not a certified acoustic crash classifier. Allow the microphone when prompted (CH-01 device camera). Remote HLS/brand feeds without audio tracks skip the mic path.

Toggles: **Accident alerts**, **Collision sound**, **Fire / smoke** in Monitoring rules.

### Calibration
Edit `server/config/cameras.json`, best option first:
- `lat` / `lng` — map marker position
- `road_view` — four image points tracing the road quadrilateral plus its real `width_m` / `length_m`
  (see `CH-03`). Most accurate for speed.
- `homography.image_points` + `homography.world_points` (4 pts → metres)
- `meters_per_pixel` — quick ground scale, only sound for near-overhead views

`count_line_y` places the counting line as a fraction of frame height.
Vehicles are measured at the bottom-centre of their box. Speed history is long enough for
sparse VMS snapshots so km/h still resolves between frames.

### Dashboard
With the inference server running, the VMS:
1. Snapshots live cameras to `/detect` about every 400ms (round-robin, 512px) — each car once
2. Updates congestion map from `/congestion` every 30s
3. Polls `/alerts` and `/analysis` and posts congestion / clear reports into Live Alerts
4. Syncs camera geo from `/config/cameras`
5. Runs locator/ANPR via `/anpr`
6. Listens for collision bangs when device-camera mic is available

If the server is offline, the UI keeps browser AI and simulated congestion as fallback.
