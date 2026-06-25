import cv2
import numpy as np
from ultralytics import YOLO
from threading import Thread
import time
import csv
from datetime import datetime
import os

# --- 1. Asynchronous Camera Class ---
class ThreadedCamera:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.success, self.frame = self.cap.read()
        self.stopped = False

    def start(self):
        Thread(target=self.update, args=(), daemon=True).start()
        return self

    def update(self):
        while True:
            if self.stopped:
                self.cap.release()
                return
            self.success, self.frame = self.cap.read()

    def read(self):
        return self.success, self.frame

    def stop(self):
        self.stopped = True
        
    def isOpened(self):
        return self.cap.isOpened()

# --- 2. Initialize Model and Logs ---
model = YOLO("best.onnx", task="detect")
cap = ThreadedCamera(0).start()

# Create the CSV file and write headers if it doesn't exist yet
csv_file = "compliance_logs.csv"
if not os.path.exists(csv_file):
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp", "Zone", "Violation", "Status"])

# --- 3. Define Geofences and Cooldowns ---
zones = {
    "Reactor_Area": {
        "polygon": np.array([[120, 150], [320, 150], [320, 350], [120, 350]], np.int32).reshape((-1, 1, 2)),
        "color": (0, 0, 255), 
        "critical_classes": ["NO-Hardhat", "head"] 
    },
    "Loading_Bay": {
        "polygon": np.array([[420, 120], [580, 120], [580, 400], [420, 400]], np.int32).reshape((-1, 1, 2)),
        "color": (0, 165, 255), 
        "critical_classes": [] # Not currently tracking anything critical here to prevent false positives
    }
}

# This dictionary tracks the last time a zone was logged to prevent CSV spam
last_logged_time = {}
LOG_COOLDOWN_SECONDS = 5.0 

prev_frame_time = 0 
print("Starting Asynchronous Edge Monitor... Press 'q' to quit.")

# --- 4. Main Inference Loop ---
while cap.isOpened():
    new_frame_time = time.time()
    
    success, frame = cap.read()
    if not success: 
        break

    for zone_name, zone_data in zones.items():
        cv2.polylines(frame, [zone_data["polygon"]], isClosed=True, color=zone_data["color"], thickness=2)

    # THE UPGRADE: Added conf=0.3 to help the tracker lock onto objects faster
    results = model.track(frame, persist=True, tracker="custom_tracker.yaml", stream=True, verbose=False, conf=0.3)

    for r in results:
        for box in r.boxes:
            coords = box.xyxy.cpu().numpy().flatten()
            x1, y1, x2, y2 = map(int, coords[:4])
            
            # FIXED: Put the back so Windows doesn't fail the array-to-int conversion
            cls = int(box.cls.cpu().numpy().flatten())
            class_name = model.names[cls]
            conf_score = float(box.conf.cpu().numpy().flatten())

            # THE FLEX: Extract Persistent Tracking ID from the Kalman Filter
            track_id = "Unk"
            if box.id is not None:
                # FIXED: Put the back here as well
                track_id = int(box.id.cpu().numpy().flatten())

            print(f"track_id={track_id} class={class_name} conf={conf_score:.2f}")

            x_center = int((x1 + x2) / 2)
            y_bottom = y2

            worker_status = f"ID:{track_id} SAFE"
            box_color = (0, 255, 0)
            breached_this_frame = False  # tracks whether ANY zone triggered a breach this frame

            # Spatial Logic & Event Logging
            for zone_name, zone_data in zones.items():
                is_inside = cv2.pointPolygonTest(zone_data["polygon"], (x_center, y_bottom), measureDist=False)

                if is_inside >= 0:
                    if class_name in zone_data["critical_classes"]:
                        worker_status = f"ID:{track_id} BREACH: {class_name}"
                        box_color = (0, 0, 255)
                        cv2.circle(frame, (x_center, y_bottom), 6, (0, 0, 255), -1)
                        breached_this_frame = True

                        # -- THE LOGGING TRIGGER --
                        # Composite key: this specific worker, this specific violation, in this specific zone
                        event_key = (zone_name, track_id, class_name)
                        current_time = time.time()
                        if (current_time - last_logged_time.get(event_key, 0)) > LOG_COOLDOWN_SECONDS:
                            timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                            with open(csv_file, mode='a', newline='') as file:
                                writer = csv.writer(file)
                                writer.writerow([timestamp_str, zone_name, class_name, f"Worker_ID_{track_id}"])

                            print(f"[LOGGED] {timestamp_str} | {zone_name} | {class_name} | Worker: {track_id}")
                            last_logged_time[event_key] = current_time  # Reset the cooldown timer for THIS event

                    elif not breached_this_frame:
                        # Only show "Compliant" if no breach has already been found in another zone
                        worker_status = f"{zone_name}: Compliant"
                        box_color = (255, 255, 0)

                    # NOTE: no `break` here anymore — we deliberately keep checking remaining zones

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.putText(frame, worker_status, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

    # FPS Calculation
    fps = 1 / (new_frame_time - prev_frame_time)
    prev_frame_time = new_frame_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Industrial PPE Compliance Monitor", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): 
        break

cap.stop()
cv2.destroyAllWindows()