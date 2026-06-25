import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import pandas as pd
import time
import os
from datetime import datetime
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

# --- Page Configuration ---
st.set_page_config(page_title="PPE Compliance Engine", layout="wide")
st.title("🛡️ Enterprise PPE Compliance Dashboard")

# --- Sidebar Metrics ---
st.sidebar.header("System Architecture")
st.sidebar.markdown("**Model:** YOLOv8 Nano")
st.sidebar.markdown("**Quantization:** INT8 (Edge Optimized)")
st.sidebar.markdown("**Tracker:** BotSORT Temporal Engine")
st.sidebar.markdown("**Pipeline:** WebRTC Async Stream")
st.sidebar.markdown("---")

# --- Layout Columns ---
col1, col2 = st.columns(2)

with col1:
    st.markdown("### Live Edge Stream")
    webrtc_ctx = st.empty() # Placeholder for the WebRTC player

with col2:
    st.markdown("### Live Security Logs")
    log_placeholder = st.empty()

csv_file = "compliance_logs.csv"
LOG_COOLDOWN_SECONDS = 5.0 

# --- The Async WebRTC Processor ---
class PPEProcessor(VideoProcessorBase):
    def __init__(self):
        # Explicitly force CPU or CPU-optimized ONNX inference if local GPU is missing
        self.model = YOLO("best_int8.onnx", task="detect")
        self.last_logged_time = {}
        
        self.zones = {
            "Reactor_Area": {
                "polygon": np.array([[120, 150], [320, 150], [320, 350], [120, 350]], np.int32).reshape((-1, 1, 2)),
                "color": (0, 0, 255), 
                "critical_classes": ["NO-Hardhat", "head"] 
            },
            "Loading_Bay": {
                "polygon": np.array([[420, 120], [580, 120], [580, 400], [420, 400]], np.int32).reshape((-1, 1, 2)),
                "color": (0, 165, 255), 
                "critical_classes": [] 
            }
        }
        self.prev_time = time.time()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        current_time_fps = time.time()
        
        for zone_name, zone_data in self.zones.items():
            cv2.polylines(img, [zone_data["polygon"]], isClosed=True, color=zone_data["color"], thickness=2)

        # FIX 1: Removed stream=True. This executes immediately on the current frame array.
        results = self.model.track(img, persist=True, tracker="botsort.yaml", verbose=False, conf=0.3)

        # Check if results is a list and contains elements
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                if box.id is None:
                    continue
                
                track_id = int(box.id.cpu().numpy().flatten()[0])
                coords = box.xyxy.cpu().numpy().flatten()
                x1, y1, x2, y2 = map(int, coords[:4])
                cls = int(box.cls.cpu().numpy().flatten()[0])
                class_name = self.model.names[cls]

                x_center = int((x1 + x2) / 2)
                y_bottom = y2

                worker_status = f"ID:{track_id} SAFE"
                box_color = (0, 255, 0)
                breached_this_frame = False 

                for zone_name, zone_data in self.zones.items():
                    is_inside = cv2.pointPolygonTest(zone_data["polygon"], (x_center, y_bottom), measureDist=False)

                    if is_inside >= 0:
                        if class_name in zone_data["critical_classes"]:
                            worker_status = f"ID:{track_id} BREACH: {class_name}"
                            box_color = (0, 0, 255)
                            cv2.circle(img, (x_center, y_bottom), 6, (0, 0, 255), -1)
                            breached_this_frame = True

                            event_key = (zone_name, track_id, class_name)
                            current_time = time.time()
                            
                            if (current_time - self.last_logged_time.get(event_key, 0)) > LOG_COOLDOWN_SECONDS:
                                timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                # FIX 2: Fast append to log without deep nested dependencies
                                try:
                                    with open(csv_file, mode='a', newline='') as file:
                                        file.write(f"{timestamp_str},{zone_name},{class_name},Worker_ID_{track_id}\n")
                                except Exception:
                                    pass # Prevent file locks from freezing the frame stream
                                self.last_logged_time[event_key] = current_time 

                        elif not breached_this_frame:
                            worker_status = f"{zone_name}: Compliant"
                            box_color = (255, 255, 0)

                cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2)
                cv2.putText(img, worker_status, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        fps = 1 / (current_time_fps - self.prev_time)
        self.prev_time = current_time_fps
        cv2.putText(img, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# --- WebRTC Streamer ---
with col1:
    RTC_CONFIGURATION = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
    webrtc_streamer(
        key="ppe-monitor",
        video_processor_factory=PPEProcessor,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
    )

# --- Log Rendering Loop ---
# This runs independently of the video frame rate
if os.path.exists(csv_file):
    df = pd.read_csv(csv_file, names=["Timestamp", "Zone", "Violation", "Worker_ID"])
    log_placeholder.dataframe(df.tail(10).iloc[::-1], use_container_width=True, hide_index=True)