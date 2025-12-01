# Drone Radar Simulation

Live demos for radar-style visualization and security tracking. Each script enriches webcam frames with overlays, tracking, and telemetry so you can prototype drone/radar-inspired UIs before wiring real sensors.

This repository hosts two related tools:

1. `radar_sim.py`: Overlays a radar-style UI on your webcam feed with sweeping arms, rings, fading pings, human/artifact classification, threat scoring, optional recording, and JSON logging.
2. `security_track.py`: Runs a basic security tracker that detects motion, assigns track IDs, monitors a configurable alarm zone, ignores stationary noise, and logs zone entries.

## Requirements

- Python 3.8+
- `pip` or another package manager
- Grant camera access to your terminal via macOS `System Settings → Security & Privacy → Camera`

## Setup

```bash
python3 -m pip install -r requirements.txt
```

`opencv-python` is the only runtime dependency; it handles camera access, GUI windows, and drawing primitives.

---

## Radar Simulation Usage

```bash
python3 radar_sim.py
```

To tweak the demo:

```bash
python3 radar_sim.py --camera 0 --speed 90 --threshold 40 --min-area 600 --rings 5
```

- `--camera`: OpenCV camera index (internal camera is usually `0`).
- `--speed`: Sweep degrees per second.
- `--rings`: Radar rings count.
- `--threshold`: Motion threshold in pixel difference.
- `--min-area`: Ignore contours smaller than this area.
- `--range`: Label distance in meters (default 100 m).
- `--record path.mp4`: Save annotated video.
- `--show-fps`: Display FPS in the top-left overlay.
- `--max-trails`: How many fading trails per detection.
- `--tracking-radius`: Match traces to prior detections within this pixel radius.
- `--threat-speed`: Threat scoring reference speed (m/s).
- `--threat-distance`: Normalized radius that increases threat when crossed.
- `--log-events file.json`: Write detection events (kind, distance, speed) as JSON.
- `--person-scale`: Resize frame for HOG person detection (lower values reduce CPU cost).
- `--no-human-detect`: Disable the person detector so every ping is treated as artificial.

Yellow boxes highlight confirmed people, every ping labels `Human` or `Artificial` plus its simulated distance, and the overlay reports totals, max speed, FPS, and threat (`Low/Medium/High`). Press `q` or `Esc` to quit.

---

## Security Tracker Usage

```bash
python3 security_track.py --zone 0.3,0.1,0.7,0.7 --show-status --log-events events.json
```

- `--min-area`: Minimum contour area in pixels.
- `--tracking-radius`: Max pixel distance for matching to existing tracks.
- `--max-disappeared`: Remove tracks if missing for this many frames.
- `--movement-threshold`: Pixel speed per second below which an object is treated as still.
- `--max-still`: Frames of stillness before a track is discarded.
- `--alert-threshold`: Number of tracks inside the zone required to raise an alert.
- `--zone`: Normalized `(x1,y1,x2,y2)` defining the alarm area.
- `--record path.mp4`: Save annotated frames to MP4.
- `--log-events file.json`: Log track creation and zone entry events.
- `--show-status`: Draw stats, FPS, and alert text on-screen.
- `--person-scale` / `--no-human-detect`: Enable or disable optional HOG person detection.

Logs contain entries such as `{ "timestamp": 169..., "event": "track_created", "id": 3, "kind": "Human", "distance_px": 0.4, "speed_px_s": 0.0 }` and `zone_entry` records whenever a tracked object enters the alarm zone.

Press `q` or `Esc` to exit the viewer.

---

## Suggestions

1. Add sound cues or a web dashboard for alerts.
2. Fuse frame dimension metadata to improve distance estimation and overlay accuracy.
