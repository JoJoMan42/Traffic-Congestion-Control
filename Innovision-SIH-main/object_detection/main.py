"""
main.py — YOLOv8 Edge Vehicle Detection & Counting

Processes traffic camera footage using YOLOv8 object detection with
real-time tracking to count vehicles by class at a junction.

In the full system architecture:
  1. This script acts as the EDGE PERCEPTION layer
  2. It processes live/recorded video and counts vehicles crossing a tripwire
  3. Output (vehicle_counts.json + data.csv) provides per-class vehicle
     density data that feeds the LightGBM congestion controller

Detected vehicle classes (COCO IDs):
  - bicycle (1), car (2), motorcycle (3), bus (5), truck (7)

Usage:
    python main.py
"""

import cv2
import os
import csv
import json
from ultralytics import YOLO
from collections import defaultdict

HOME = os.getcwd()
VIDEO = f"{HOME}/kiit2.mp4"

# ── Load YOLOv8 Model ──
model = YOLO('yolov8n.pt')
class_list = model.names
cap = cv2.VideoCapture(VIDEO)

# ── Counting Configuration ──
line_y = 310                    # Tripwire Y-coordinate for counting
class_counts = defaultdict(int) # Per-class vehicle counts
crossed_ids = set()             # Track IDs already counted (prevents double-counting)

# ── Process Video Frames ──
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Track vehicles across frames with persistent IDs
    # Filter to vehicle classes only: bicycle, car, motorcycle, bus, truck
    results = model.track(frame, persist=True, classes=[1, 2, 3, 5, 7])

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        class_indices = results[0].boxes.cls.int().cpu().tolist()

        for box, track_id, class_idx in zip(boxes, track_ids, class_indices):
            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            class_name = class_list[class_idx]

            # Draw tripwire line, bounding box, and centroid
            cv2.line(frame, (280, line_y), (700, line_y), (255, 255, 0), 3)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
            label = f"ID:{track_id} {class_name}"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Count vehicle when its centroid crosses the tripwire line
            if cy > line_y and track_id not in crossed_ids:
                crossed_ids.add(track_id)
                class_counts[class_name] += 1

    # Display running counts on frame
    y_offset = 30
    for class_name, count in class_counts.items():
        count_text = f"{class_name}: {count}"
        cv2.putText(frame, count_text, (50, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        y_offset += 30

    cv2.imshow('YOLO Object Counting', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ── Export Results ──

# CSV output (per-class breakdown)
csv_file = "data.csv"
with open(csv_file, "w", newline="") as csvfile:
    csv_writer = csv.writer(csvfile)
    csv_writer.writerow(["class_name", "count"])
    for class_name, count in class_counts.items():
        csv_writer.writerow([class_name, count])
print(f"[OK] Class counts saved to '{csv_file}'")

# JSON output (structured for downstream pipeline consumption)
total_vehicles = sum(class_counts.values())
json_output = {
    "total_vehicles": total_vehicles,
    "class_breakdown": dict(class_counts),
}
json_file = "vehicle_counts.json"
with open(json_file, "w") as f:
    json.dump(json_output, f, indent=2)
print(f"[OK] Vehicle counts saved to '{json_file}'")
print(f"  Total vehicles detected: {total_vehicles}")
