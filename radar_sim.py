#!/usr/bin/env python3
"""
Simulates a radar overlay on a live webcam feed.

The script draws a rotating sweep, concentric rings, and marks motion events
detected via frame differencing. The overlay is semi-transparent so the camera
scene remains visible while giving a live radar aesthetic.
"""

import argparse
import json
import math
import sys
import time

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Display a simulated radar overlay on your webcam feed."
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=30,
        help="Pixel difference threshold for motion (default: 30).",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=300,
        help="Minimum contour area to report a detection (default: 300).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV camera index (default: 0).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=60.0,
        help="Sweep degrees per second (default: 60).",
    )
    parser.add_argument(
        "--rings",
        type=int,
        default=4,
        help="How many concentric radar rings to draw.",
    )
    parser.add_argument(
        "--range",
        type=float,
        default=100.0,
        help="Maximum simulated distance (for labeling) in meters (default: 100).",
    )
    parser.add_argument(
        "--record",
        type=str,
        help="Optional path to save the annotated video (MP4 container).",
    )
    parser.add_argument(
        "--show-fps",
        action="store_true",
        help="Draw the current FPS in the status overlay.",
    )
    parser.add_argument(
        "--max-trails",
        type=int,
        default=25,
        help="How many recent detections to keep for fading trails (default: 25).",
    )
    parser.add_argument(
        "--tracking-radius",
        type=int,
        default=60,
        help="Max pixel distance to match previously tracked pings.",
    )
    parser.add_argument(
        "--threat-speed",
        type=float,
        default=2.0,
        help="Speed threshold (m/s) used when scoring threat level.",
    )
    parser.add_argument(
        "--threat-distance",
        type=float,
        default=0.3,
        help="Normalized distance (0-1) below which a track increases threat.",
    )
    parser.add_argument(
        "--person-scale",
        type=float,
        default=0.5,
        help="Resize factor for people detection (default: 0.5).",
    )
    parser.add_argument(
        "--no-human-detect",
        action="store_true",
        help="Skip the person-shape detector and label every ping as 'Yapay'.",
    )
    parser.add_argument(
        "--log-events",
        type=str,
        help="Optional path to dump detection events when the program exits.",
    )
    return parser.parse_args()


def init_person_detector():
    """Prepare HOG descriptor for pedestrian detection."""
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog


def detect_people(frame, hog, scale):
    scaled = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
    rects, _ = hog.detectMultiScale(
        scaled, winStride=(8, 8), padding=(8, 8), scale=1.05
    )
    if scale == 0:
        return []
    factor = 1.0 / scale
    return [
        (
            int(x * factor),
            int(y * factor),
            int(w * factor),
            int(h * factor),
        )
        for x, y, w, h in rects
    ]


def draw_people(overlay, boxes):
    """Draw bounding boxes around human detections."""
    for (x, y, w, h) in boxes:
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(
            overlay,
            "İnsan",
            (x, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (240, 255, 180),
            1,
            lineType=cv2.LINE_AA,
        )


def classify_kind(pos, people_boxes):
    for (x, y, w, h) in people_boxes:
        if x <= pos[0] <= x + w and y <= pos[1] <= y + h:
            return "İnsan"
    return "Yapay"


def compute_threat_level(tracks, threat_speed, threat_distance):
    """Return an overall threat level string based on speed and proximity."""
    score = 0.0
    for track in tracks:
        if track["life"] <= 0:
            continue
        dist = track["distance"]
        dist_component = 0.0
        if threat_distance > 0 and dist < threat_distance:
            dist_component = (threat_distance - dist) / threat_distance
        speed_component = min(track["speed"] / max(threat_speed, 1e-3), 1.0)
        combined = 0.6 * dist_component + 0.4 * speed_component
        score = max(score, combined)
    if score > 0.7:
        return "Yüksek"
    if score > 0.35:
        return "Orta"
    return "Düşük"


def update_tracks(
    tracks,
    candidates,
    people_boxes,
    center,
    radius,
    now,
    max_life,
    args,
    event_log,
    next_id,
):
    for track in tracks:
        track["life"] -= 1
    tracks[:] = [t for t in tracks if t["life"] > 0]
    for candidate in candidates:
        pos = candidate["pos"]
        distance = candidate["distance"]
        match = None
        best_dist = args.tracking_radius + 1
        for track in tracks:
            d = math.hypot(pos[0] - track["pos"][0], pos[1] - track["pos"][1])
            if d < best_dist and d <= args.tracking_radius:
                best_dist = d
                match = track
        kind = classify_kind(pos, people_boxes)
        if match:
            dx = pos[0] - match["pos"][0]
            dy = pos[1] - match["pos"][1]
            dt = max(now - match["last_time"], 1e-3)
            distance_m = math.hypot(dx, dy) / radius * args.range
            speed = distance_m / dt
            match["pos"] = pos
            match["distance"] = distance
            match["life"] = max_life
            match["kind"] = kind
            match["speed"] = speed
            match.setdefault("history", []).append(pos)
            match["last_time"] = now
        else:
            track = {
                "id": next_id,
                "pos": pos,
                "distance": distance,
                "life": max_life,
                "max_life": max_life,
                "kind": kind,
                "speed": 0.0,
                "last_time": now,
                "history": [pos],
            }
            tracks.append(track)
            if event_log is not None:
                event_log.append(
                    {
                        "timestamp": now,
                        "id": next_id,
                        "kind": kind,
                        "distance_m": distance * args.range,
                        "speed_m_s": 0.0,
                    }
                )
            next_id += 1
    return next_id


def draw_grid(overlay, center, radius, rings):
    """Draw concentric circles and radial spokes to give a radar grid."""
    thickness = 1
    for i in range(1, rings + 1):
        cv2.circle(
            overlay,
            center,
            int(radius * i / rings),
            (25, 255, 25),
            thickness,
            lineType=cv2.LINE_AA,
        )

    for angle in range(0, 360, 45):
        rad = math.radians(angle)
        end = (
            int(center[0] + radius * math.cos(rad)),
            int(center[1] + radius * math.sin(rad)),
        )
        cv2.line(
            overlay,
            center,
            end,
            (25, 255, 25),
            thickness,
            lineType=cv2.LINE_AA,
        )


def draw_sweep(overlay, center, radius, angle):
    """Draw the sweeping radar arm."""
    rad = math.radians(angle)
    end = (
        int(center[0] + radius * math.cos(rad)),
        int(center[1] + radius * math.sin(rad)),
    )
    cv2.ellipse(
        overlay,
        center,
        (radius, radius),
        0,
        angle - 2,
        angle,
        (25, 255, 25),
        2,
        lineType=cv2.LINE_AA,
    )
    cv2.line(
        overlay,
        center,
        end,
        (200, 255, 120),
        2,
        lineType=cv2.LINE_AA,
    )


def add_detections(overlay, tracks, center, radius, max_range):
    """Draw fading pings and distance labels for each detection."""
    for det in tracks:
        alpha = det["life"] / det["max_life"]
        dist = det["distance"]
        kind = det.get("kind", "Yapay")
        base = (0, 255, 0) if kind == "İnsan" else (0, 120, 255)
        color = tuple(min(255, int(c * (0.4 + 0.6 * alpha))) for c in base)
        cv2.circle(
            overlay,
            det["pos"],
            6,
            color,
            -1,
            lineType=cv2.LINE_AA,
        )
        text = f"{kind} {dist * max_range:.0f}m"
        cv2.putText(
            overlay,
            text,
            (det["pos"][0] + 8, det["pos"][1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 255, 200),
            1,
            lineType=cv2.LINE_AA,
        )



def draw_status(overlay, tracks, fps, show_fps, threat):
    """Render the textual status overlay."""
    human_count = sum(1 for det in tracks if det.get("kind") == "İnsan")
    artificial_count = len(tracks) - human_count
    max_speed = max((det.get("speed", 0.0) for det in tracks), default=0.0)
    lines = [
        f"Detections: {len(tracks)}",
        f"İnsan: {human_count}",
        f"Yapay: {artificial_count}",
        f"Hız: {max_speed:.1f}m/s",
    ]
    if show_fps and fps is not None:
        lines.append(f"FPS: {fps:.1f}")
    y = 25
    for line in lines:
        cv2.putText(
            overlay,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 255, 200),
            1,
            lineType=cv2.LINE_AA,
        )
        y += 22
    if threat:
        cv2.putText(
            overlay,
            f"Tehdit: {threat}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (50, 180, 255),
            1,
            lineType=cv2.LINE_AA,
        )


def main():
    args = parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Unable to open camera index {args.camera}", file=sys.stderr)
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    center = (width // 2, height // 2)
    radius = min(width, height) // 3

    prev_gray = None
    tracks = []
    max_detection_life = 25
    track_id = 1
    event_log = [] if args.log_events else None
    fps_history = []

    writer = None
    if args.record:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.record, fourcc, 20.0, (width, height))
    human_detector = None
    if not args.no_human_detect:
        human_detector = init_person_detector()

    last_time = time.time()
    angle = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now = time.time()
            elapsed = now - last_time
            last_time = now
            angle = (angle + args.speed * elapsed) % 360
            current_fps = 1.0 / elapsed if elapsed > 0 else 0.0
            fps_history.append(current_fps)
            if len(fps_history) > 30:
                fps_history.pop(0)
            avg_fps = sum(fps_history) / len(fps_history) if fps_history else 0.0

            people_boxes = []
            if human_detector is not None:
                people_boxes = detect_people(frame, human_detector, args.person_scale)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (7, 7), 0)

            candidates = []
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                _, thresh = cv2.threshold(diff, args.threshold, 255, cv2.THRESH_BINARY)
                thresh = cv2.dilate(thresh, None, iterations=2)
                contours, _ = cv2.findContours(
                    thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < args.min_area:
                        continue
                    M = cv2.moments(cnt)
                    if not M["m00"]:
                        continue
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    dx = cx - center[0]
                    dy = cy - center[1]
                    distance = min(math.hypot(dx, dy) / radius, 1.0)
                    candidates.append({"pos": (cx, cy), "distance": distance})
            track_id = update_tracks(
                tracks,
                candidates,
                people_boxes,
                center,
                radius,
                now,
                max_detection_life,
                args,
                event_log,
                track_id,
            )
            if len(tracks) > args.max_trails:
                tracks[:] = tracks[-args.max_trails:]
            prev_gray = gray

            alpha = 0.6
            overlay = frame.copy()
            draw_grid(overlay, center, radius, args.rings)
            draw_sweep(overlay, center, radius, angle)
            if people_boxes:
                draw_people(overlay, people_boxes)
            add_detections(overlay, tracks, center, radius, args.range)
            threat = compute_threat_level(
                tracks, args.threat_speed, args.threat_distance
            )
            draw_status(overlay, tracks, avg_fps, args.show_fps, threat)

            cv2.putText(
                overlay,
                "Live Radar Simulation",
                (10, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 255, 200),
                1,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                overlay,
                f"Sweep {angle:.1f}°",
                (width - 150, 30),
                cv2.FONT_HERSHEY_DUPLEX,
                0.6,
                (200, 255, 200),
                1,
                lineType=cv2.LINE_AA,
            )
            combined = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

            cv2.imshow("Radar Simulation", combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            if writer is not None:
                writer.write(combined)

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.log_events and event_log:
            with open(args.log_events, "w", encoding="utf-8") as handle:
                json.dump(event_log, handle, ensure_ascii=False, indent=2)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
