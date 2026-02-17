import os
import time
import json
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from ultralytics import YOLO

# =======================
# CONFIG (edit these)
# =======================
SOURCE = "test.mp4"   # "test.mp4" or 0 (webcam) or RTSP URL
MODEL = "yolov8s.pt"  # upgrade from yolov8n -> yolov8s for better accuracy

CONF = 0.35           # raise to reduce false positives (try 0.30–0.45)
IOU = 0.50            # NMS IoU (try 0.45–0.60)
MIN_AREA = 6000       # ignore tiny boxes that are usually noise (tune up/down)
ALPHA = 1.15          # contrast boost (1.0 = none)
BETA = 10             # brightness boost (0 = none)

VEHICLE_CLASSES = {2, 3, 5, 7}  # COCO: car=2, motorcycle=3, bus=5, truck=7

# Occupancy logic
STATIONARY_SECONDS = 3.0
MOVEMENT_THRESHOLD_PX = 12
EVENT_COOLDOWN_SEC = 60

SAVE_DIR = "snapshots"
os.makedirs(SAVE_DIR, exist_ok=True)
# =======================


@dataclass
class TrackState:
    last_point: Optional[Tuple[int, int]] = None
    stable_since: float = 0.0
    current_spot: Optional[int] = None
    last_event_ts: float = 0.0


def load_zones(path: str = "zones.json"):
    with open(path, "r") as f:
        raw = f.read()
    if not raw.strip():
        raise ValueError(f"{path} is empty. Add parking spots with 'spot_id', 'name', and 'polygon' (list of [x,y] points).")
    data = json.loads(raw)

    zones = []
    for s in data["spots"]:
        zones.append({
            "spot_id": int(s["spot_id"]),
            "name": s.get("name", f"Spot {s['spot_id']}"),
            "poly": Polygon(s["polygon"]),
            "pts": s["polygon"],
        })
    return zones


def draw_zones(frame: np.ndarray, zones):
    for z in zones:
        pts = np.array(z["pts"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], True, (255, 255, 255), 2)
        x, y = z["pts"][0]
        cv2.putText(frame, z["name"], (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def find_spot(point_xy: Tuple[int, int], zones) -> Optional[int]:
    p = Point(point_xy[0], point_xy[1])
    for z in zones:
        if z["poly"].contains(p):
            return z["spot_id"]
    return None


def save_snapshot(frame: np.ndarray, spot_id: int, track_id: int) -> str:
    path = os.path.join(SAVE_DIR, f"spot{spot_id}_track{track_id}_{int(time.time())}.jpg")
    cv2.imwrite(path, frame)
    return path


def main():
    print("Starting parking detection + tracking... (press 'q' to quit)")
    zones = load_zones("zones.json")

    model = YOLO(MODEL)

    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open SOURCE={SOURCE}. Make sure test.mp4 exists or RTSP is correct.")

    track_states: Dict[int, TrackState] = {}

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Failed to read frame (end of file or stream issue). Exiting.")
            break

        # Mild low-light improvement (helps night footage)
        if ALPHA != 1.0 or BETA != 0:
            frame = cv2.convertScaleAbs(frame, alpha=ALPHA, beta=BETA)

        now = time.time()

        # YOLO + tracking with tuned thresholds
        results = model.track(
            frame,
            persist=True,
            conf=CONF,
            iou=IOU,
            verbose=False
        )
        r = results[0]

        # Draw zones
        draw_zones(frame, zones)

        if r.boxes is not None and r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(int)
            clss = r.boxes.cls.cpu().numpy().astype(int)
            xyxys = r.boxes.xyxy.cpu().numpy()

            for track_id, cls, xyxy in zip(ids, clss, xyxys):
                if cls not in VEHICLE_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, xyxy)
                w, h = (x2 - x1), (y2 - y1)
                if w * h < MIN_AREA:
                    continue

                # Use bottom-center point (more stable for parking/spot logic)
                px = int((x1 + x2) / 2)
                py = int(y2)

                spot_id = find_spot((px, py), zones)

                # Visualize bbox + track id + point
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
                cv2.putText(frame, f"id:{track_id}", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.circle(frame, (px, py), 5, (255, 255, 255), -1)

                st = track_states.get(track_id, TrackState(stable_since=now))

                # reset stability timer if spot changed
                if st.current_spot != spot_id:
                    st.current_spot = spot_id
                    st.stable_since = now

                # reset stability timer if moved too much
                if st.last_point is not None:
                    dx = px - st.last_point[0]
                    dy = py - st.last_point[1]
                    dist = (dx * dx + dy * dy) ** 0.5
                    if dist > MOVEMENT_THRESHOLD_PX:
                        st.stable_since = now

                st.last_point = (px, py)

                # occupancy event
                if spot_id is not None:
                    stable_for = now - st.stable_since
                    if stable_for >= STATIONARY_SECONDS and (now - st.last_event_ts) >= EVENT_COOLDOWN_SEC:
                        st.last_event_ts = now
                        snap = save_snapshot(frame, spot_id, track_id)
                        print(f"[EVENT] Spot {spot_id} occupied by track {track_id} | snapshot={snap}")
                        cv2.putText(frame, f"OCCUPIED SPOT {spot_id}", (40, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

                track_states[track_id] = st

        cv2.imshow("Parking Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()