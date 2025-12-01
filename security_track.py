#!/usr/bin/env python3
"""
Security camera tracking console.

Bu betik, hareketli nesneleri OpenCV arka plan çıkarımıyla tespit eder, basit bir centrallik
izleyiciyle ID’ler atar ve kritik alanlara (alarm bölgesi) girişleri vurgular. Log dosyasına
olayları yazar, kayıt yapabilir ve ekranı escort paneliyle açıklayıcı bilgilerle boyar.
"""

import argparse
import json
import math
import sys
import time

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Güvenlik kamerası için hareket tracking sistemi."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV kamera indeksi (varsayılan 0).",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=500,
        help="Tespit için minimum kontur alanı (piksel).",
    )
    parser.add_argument(
        "--max-trails",
        type=int,
        default=30,
        help="Her iz için geçmişte tutulan merkez sayısı.",
    )
    parser.add_argument(
        "--tracking-radius",
        type=int,
        default=75,
        help="Mevcut izle eşleşme için maksimum piksel uzaklık.",
    )
    parser.add_argument(
        "--max-disappeared",
        type=int,
        default=20,
        help="Bir iz kaç kare boyunca görünmezse temizlenir.",
    )
    parser.add_argument(
        "--alert-threshold",
        type=int,
        default=2,
        help="Alarm bölgesinde aynı anda olması gereken iz sayısı.",
    )
    parser.add_argument(
        "--zone",
        type=str,
        default="0.25,0.2,0.75,0.8",
        help="Alarm bölgesi normalleştirilmiş `x1,y1,x2,y2` (0-1).",
    )
    parser.add_argument(
        "--record",
        type=str,
        help="Kamera görüntüsünü üzerine grafiklerle birlikte MP4 olarak kaydet.",
    )
    parser.add_argument(
        "--log-events",
        type=str,
        help="Program kapandığında JSON formatlı olay günlüğü dosyası.",
    )
    parser.add_argument(
        "--show-status",
        action="store_true",
        help="Sol üstte durum bilgilerini gösterir.",
    )
    parser.add_argument(
        "--person-scale",
        type=float,
        default=0.5,
        help="İnsan algılayıcı için yeniden boyutlandırma.",
    )
    parser.add_argument(
        "--no-human-detect",
        action="store_true",
        help="İnsan tespiti atlanır, herkesi 'Yapay' kabul eder.",
    )
    parser.add_argument(
        "--movement-threshold",
        type=float,
        default=5.0,
        help="Pkt/s cinsinden hareket eşiği; altında kalan izler temizlenir (varsayılan 5).",
    )
    parser.add_argument(
        "--max-still",
        type=int,
        default=5,
        help="Hareket eşiği altında kalan iz kaç kare sonra silinir.",
    )
    return parser.parse_args()


def parse_zone(zone_str):
    coords = [float(coord.strip()) for coord in zone_str.split(",")]
    if len(coords) != 4:
        raise ValueError("Zone string must have 4 comma-separated values.")
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("Zone values must be between 0 and 1 with x1<x2 and y1<y2.")
    return x1, y1, x2, y2


def init_person_detector():
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog


def detect_people(frame, hog, scale):
    if scale <= 0:
        return []
    scaled = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
    rects, _ = hog.detectMultiScale(
        scaled, winStride=(8, 8), padding=(8, 8), scale=1.05
    )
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


def classify_kind(pos, people_boxes):
    for (x, y, w, h) in people_boxes:
        if x <= pos[0] <= x + w and y <= pos[1] <= y + h:
            return "İnsan"
    return "Yapay"


def is_inside_zone(pos, zone_rect):
    if not zone_rect:
        return False
    x, y = pos
    x1, y1, x2, y2 = zone_rect
    return x1 <= x <= x2 and y1 <= y <= y2


def draw_zone(frame, zone_rect, alert):
    if not zone_rect:
        return
    x1, y1, x2, y2 = zone_rect
    color = (0, 0, 255) if alert else (0, 200, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)
    label = "ALARM" if alert else "Gözetim Alanı"
    cv2.putText(
        frame,
        label,
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_DUPLEX,
        0.6,
        color,
        2,
        lineType=cv2.LINE_AA,
    )


def draw_tracks(frame, tracks):
    for track in tracks:
        box = track.get("box")
        if not box:
            continue
        x, y, w, h = box
        kind = track.get("kind", "Yapay")
        color = (0, 255, 0) if kind == "İnsan" else (0, 160, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2, lineType=cv2.LINE_AA)
        cv2.putText(
            frame,
            f"#{track['id']} {kind}",
            (x, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            lineType=cv2.LINE_AA,
        )
        history = track.get("history", [])
        for i in range(1, len(history)):
            cv2.line(frame, history[i - 1], history[i], color, 2, lineType=cv2.LINE_AA)


def draw_status_overlay(
    frame,
    tracks,
    zone_count,
    fps,
    show_status,
    alert,
):
    if not show_status:
        return
    lines = [
        f"Takip: {len(tracks)}",
        f"İnsan: {sum(1 for track in tracks if track.get('kind') == 'İnsan')}",
        f"Yapay: {sum(1 for track in tracks if track.get('kind') != 'İnsan')}",
        f"Zone: {zone_count}",
        f"Hız: {max((t.get('speed', 0.0) for t in tracks), default=0.0):.0f}px/s",
    ]
    if fps:
        lines.append(f"FPS: {fps:.1f}")
    y = 25
    for line in lines:
        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 255, 200),
            1,
            lineType=cv2.LINE_AA,
        )
        y += 22
    if alert:
        cv2.putText(
            frame,
            "ALARM!",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            lineType=cv2.LINE_AA,
        )


def update_tracks(
    tracks,
    candidates,
    people_boxes,
    zone_rect,
    now,
    args,
    event_log,
    next_id,
):
    for track in tracks:
        track["disappeared"] = track.get("disappeared", 0) + 1
    unmatched = set()
    for candidate in candidates:
        best_track = None
        best_dist = args.tracking_radius + 1
        for track in tracks:
            if track["id"] in unmatched:
                continue
            dist = math.hypot(
                candidate["pos"][0] - track["pos"][0],
                candidate["pos"][1] - track["pos"][1],
            )
            if dist < best_dist and dist <= args.tracking_radius:
                best_dist = dist
                best_track = track
        kind = classify_kind(candidate["pos"], people_boxes)
        zone_hit = is_inside_zone(candidate["pos"], zone_rect)
        if best_track:
            was_in_zone = best_track.get("in_zone", False)
            dt = max(now - best_track["last_time"], 1e-3)
            dx = candidate["pos"][0] - best_track["pos"][0]
            dy = candidate["pos"][1] - best_track["pos"][1]
            speed = math.hypot(dx, dy) / dt
            best_track.update(
                {
                    "pos": candidate["pos"],
                    "box": candidate["box"],
                    "distance": candidate["distance"],
                    "distance_px": candidate["distance_px"],
                    "kind": kind,
                    "speed": speed,
                    "last_time": now,
                    "disappeared": 0,
                    "in_zone": zone_hit,
                }
            )
            if speed >= args.movement_threshold:
                best_track["still_frames"] = 0
            else:
                best_track["still_frames"] = best_track.get("still_frames", 0) + 1
            history = best_track.setdefault("history", [])
            history.append(candidate["pos"])
            if len(history) > args.max_trails:
                best_track["history"] = history[-args.max_trails :]
            unmatched.add(best_track["id"])
            if zone_hit and not was_in_zone and event_log is not None:
                event_log.append(
                    {
                        "timestamp": now,
                        "event": "zone_entry",
                        "id": best_track["id"],
                        "kind": kind,
                    }
                )
        else:
            track = {
                "id": next_id,
                "pos": candidate["pos"],
                "box": candidate["box"],
                "distance": candidate["distance"],
                "distance_px": candidate["distance_px"],
                "kind": kind,
                "speed": 0.0,
                "last_time": now,
                "disappeared": 0,
                "history": [candidate["pos"]],
                "in_zone": zone_hit,
                "still_frames": 0,
            }
            tracks.append(track)
            if event_log is not None:
                event_log.append(
                    {
                        "timestamp": now,
                        "event": "track_created",
                        "id": next_id,
                        "kind": kind,
                        "distance_px": candidate["distance_px"],
                        "speed_px_s": 0.0,
                    }
                )
            next_id += 1
    tracks[:] = [
        track
        for track in tracks
        if track.get("disappeared", args.max_disappeared + 1) <= args.max_disappeared
        and track.get("still_frames", 0) <= args.max_still
    ]
    return next_id


def main():
    args = parse_args()
    zone_ratios = parse_zone(args.zone)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Kamera {args.camera} açılamadı.", file=sys.stderr)
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    zone_rect = (
        int(zone_ratios[0] * width),
        int(zone_ratios[1] * height),
        int(zone_ratios[2] * width),
        int(zone_ratios[3] * height),
    )

    subtractor = cv2.createBackgroundSubtractorMOG2(history=500, detectShadows=False)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    tracks = []
    next_track_id = 1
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

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            now = time.time()
            elapsed = now - last_time
            last_time = now
            current_fps = 1.0 / elapsed if elapsed > 0 else 0.0
            fps_history.append(current_fps)
            if len(fps_history) > 30:
                fps_history.pop(0)
            avg_fps = sum(fps_history) / len(fps_history)

            people_boxes = []
            if human_detector is not None:
                people_boxes = detect_people(frame, human_detector, args.person_scale)

            mask = subtractor.apply(frame)
            _, mask = cv2.threshold(mask, 244, 255, cv2.THRESH_BINARY)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.dilate(mask, kernel, iterations=2)

            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            candidates = []
            for cnt in contours:
                if cv2.contourArea(cnt) < args.min_area:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                cx = x + w // 2
                cy = y + h // 2
                dx = cx - width // 2
                dy = cy - height // 2
                distance_px = math.hypot(dx, dy)
                distance = distance_px / math.hypot(width, height)
                candidates.append(
                    {
                        "pos": (cx, cy),
                        "distance": distance,
                        "distance_px": distance_px,
                        "box": (x, y, w, h),
                    }
                )

            next_track_id = update_tracks(
                tracks,
                candidates,
                people_boxes,
                zone_rect,
                now,
                args,
                event_log,
                next_track_id,
            )

            zone_count = sum(
                1 for track in tracks if track.get("in_zone") and is_inside_zone(track["pos"], zone_rect)
            )
            alert = zone_count >= args.alert_threshold

            add_frame = frame.copy()
            draw_zone(add_frame, zone_rect, alert)
            draw_tracks(add_frame, tracks)
            draw_status_overlay(
                add_frame, tracks, zone_count, avg_fps, args.show_status, alert
            )

            cv2.imshow("Security Tracker", add_frame)
            if writer is not None:
                writer.write(add_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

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
