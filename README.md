# 🛡️ Edge-Optimized Industrial PPE Compliance Engine

## 📌 Business Problem
Industrial worksites require strict adherence to PPE (Personal Protective Equipment) protocols in hazardous zones. Manual surveillance is unscalable, but deploying heavy-compute Vision AI to edge factory cameras is often blocked by hardware constraints, latency bottlenecks, and network reliability.

## 🚀 The Solution
A low-latency, edge-deployable Computer Vision pipeline that monitors localized hazardous zones in real-time. By heavily optimizing a YOLO architecture and integrating persistent temporal tracking into an asynchronous WebRTC loop, the system accurately logs compliance breaches to an event-driven ledger without requiring cloud GPU compute or choking the browser DOM.

---

## 🏗️ System Architecture & Features
* **Asynchronous WebRTC Pipeline:** Decoupled video ingestion and model inference from the frontend rendering thread using `streamlit-webrtc` and `PyAV`, overcoming standard websocket serialization bottlenecks to maintain a stable 10-12 FPS on edge hardware.
* **BotSORT Temporal Tracking:** Integrates Kalman filtering and appearance feature extraction to maintain persistent Worker IDs. Includes a cold-start verification gate to prevent log-spam during occlusions or bounding-box flicker.
* **Spatial Geofencing Logic:** Dynamic 2D polygon mapping built with OpenCV to evaluate intersecting rulesets across overlapping physical safety zones (e.g., "Reactor Area" vs "Loading Bay").
* **Event-Driven Database:** Implements composite-key heuristics (Zone + Worker_ID + Class) with a 5.0-second cooldown parameter to build a clean, timestamped telemetry database without Disk I/O blocking.

---

## ⚡ Edge Optimization Metrics (INT8 Quantization)
To achieve deployment viability on constrained edge hardware (e.g., Raspberry Pi, local CPU), the base PyTorch FP32 weights were serialized to an ONNX graph and dynamically quantized to INT8 integers. 

| Metric | PyTorch Baseline (FP32) | Edge Optimized (INT8) | Delta (Change) |
| :--- | :--- | :--- | :--- |
| **Memory Footprint** | 11.71 MB | 3.20 MB | **-72.6%** |
| **Overall Accuracy (mAP50)** | 0.753 | 0.750 | **-0.003** |
| **Critical Safety Recall (NO-Hardhat)** | 0.830 | 0.830 | **0.000** |

### 📊 Comprehensive Class Validation

<details>
<summary><b>View Before Quantization: PyTorch Baseline (FP32)</b></summary>

*Model summary (fused): 73 layers, 3,008,378 parameters, 0 gradients, 8.1 GFLOPs*

| Class | Images | Instances | Precision (P) | Recall (R) | mAP50 | mAP50-95 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **all** | 8814 | 22077 | 0.700 | 0.778 | 0.753 | 0.474 |
| **Fall-Detected** | 899 | 899 | 0.714 | 0.791 | 0.812 | 0.522 |
| **Gloves** | 395 | 858 | 0.814 | 0.935 | 0.930 | 0.479 |
| **Goggles** | 746 | 827 | 0.806 | 0.959 | 0.954 | 0.558 |
| **Hardhat** | 3191 | 8952 | 0.806 | 0.876 | 0.885 | 0.500 |
| **Ladder** | 193 | 202 | 0.863 | 0.921 | 0.935 | 0.778 |
| **Mask** | 292 | 554 | 0.488 | 0.836 | 0.497 | 0.371 |
| **NO-Gloves** | 571 | 1258 | 0.791 | 0.816 | 0.869 | 0.409 |
| **NO-Goggles** | 679 | 859 | 0.823 | 0.891 | 0.924 | 0.523 |
| **NO-Hardhat** | 865 | 2222 | 0.595 | 0.830 | 0.735 | 0.477 |
| **NO-Mask** | 327 | 505 | 0.542 | 0.715 | 0.554 | 0.378 |
| **NO-Safety Vest** | 189 | 361 | 0.392 | 0.172 | 0.221 | 0.104 |
| **Person** | 193 | 277 | 0.869 | 0.906 | 0.922 | 0.745 |
| **Safety Cone** | 338 | 3016 | 0.700 | 0.626 | 0.641 | 0.340 |
| **Safety Vest** | 609 | 1287 | 0.604 | 0.617 | 0.658 | 0.455 |

*Speed: 0.2ms preprocess, 2.1ms inference, 0.0ms loss, 1.8ms postprocess per image*
</details>

<details>
<summary><b>View After Quantization: Edge Optimized (INT8)</b></summary>

*Validated with ONNX INT8 optimized model on full dataset.*

| Class | Images | Instances | Precision (P) | Recall (R) | mAP50 | mAP50-95 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **all** | 8814 | 22077 | 0.690 | 0.781 | 0.750 | 0.470 |
| **Fall-Detected** | 899 | 899 | 0.710 | 0.776 | 0.804 | 0.502 |
| **Gloves** | 395 | 858 | 0.810 | 0.927 | 0.927 | 0.477 |
| **Goggles** | 746 | 827 | 0.805 | 0.960 | 0.953 | 0.558 |
| **Hardhat** | 3191 | 8952 | 0.797 | 0.870 | 0.882 | 0.496 |
| **Ladder** | 193 | 202 | 0.820 | 0.921 | 0.939 | 0.770 |
| **Mask** | 292 | 554 | 0.479 | 0.848 | 0.508 | 0.377 |
| **NO-Gloves** | 571 | 1258 | 0.789 | 0.803 | 0.862 | 0.399 |
| **NO-Goggles** | 679 | 859 | 0.796 | 0.905 | 0.921 | 0.521 |
| **NO-Hardhat** | 865 | 2222 | 0.578 | 0.830 | 0.727 | 0.472 |
| **NO-Mask** | 327 | 505 | 0.529 | 0.723 | 0.545 | 0.374 |
| **NO-Safety Vest** | 189 | 361 | 0.368 | 0.235 | 0.221 | 0.105 |
| **Person** | 193 | 277 | 0.865 | 0.910 | 0.924 | 0.741 |
| **Safety Cone** | 338 | 3016 | 0.714 | 0.616 | 0.642 | 0.340 |
| **Safety Vest** | 609 | 1287 | 0.605 | 0.612 | 0.649 | 0.455 |

*Speed: 1.2ms preprocess, 159.2ms inference, 0.0ms loss, 1.6ms postprocess per image*
</details>

---

## 🛠️ Engineering Post-Mortem: Bottlenecks & Architectural Pivots
Building a deployment-ready edge system requires navigating strict hardware, concurrency, and environment limitations. Below is a detailed ledger of the technical roadblocks encountered and the system-level workarounds implemented during development.

### Phase 1: Environment & Dependency Engineering
* **1. Global Environment Pollution:** Installing ML packages globally caused version collisions and OS permission errors.
  * **Workaround:** Implemented strict environment isolation via a quarantined sandbox (`python -m venv env`), decoupling the dependency graph from the global OS layer.
* **2. Package Manager Overwrite (ABI Betrayal):** Standard installations automatically upgraded `ml_dtypes`, breaking binary wheel backwards compatibility and inducing ABI compliance errors.
  * **Workaround:** Deployed a muzzled install command (`pip install "ml_dtypes==0.3.2" --force-reinstall --no-deps`) to pin the exact mathematical backend version without triggering surrounding upgrades.
* **3. Vector-to-Scalar Type Thread Crashes:** Extracting PyTorch tensors (`box.cls` and `box.id`) yielded multi-dimensional NumPy arrays that crashed the asynchronous thread when cast to native Python integers.
  * **Workaround:** Enforced precise scalar targeting by appending zero-index extractions (`.flatten()`), guaranteeing only primitive scalar datatypes entered the application logic.

### Phase 2: Core Architecture & Model Optimization
* **4. Edge Compute Constraints (Memory Footprint):** The initial PyTorch (`.pt`) FP32 weights required dense GPU compute, making edge deployment impossible.
  * **Workaround:** Executed INT8 Dynamic Quantization via ONNX serialization, forcefully compressing the weights to 8-bit integers. This shrunk the model by 72.6% with only a 0.003 mAP50 degradation.
* **5. Cloud-to-Hardware Version Mismatch (`libcudart`):** Validating the ONNX graph on a cloud Tesla T4 GPU triggered a crash because standard package managers pulled CUDA 13 binaries for a CUDA 12 hardware layer.
  * **Workaround:** Bypassed the public PyPI index to align software with the physical hardware layout, manually targeting Microsoft's specialized CUDA 12 build repository.

### Phase 3: UI Deployment & Concurrency Architecture
* **6. Browser Transport Overhead (The 1 FPS Trap):** Porting a synchronous OpenCV `while True` loop into Streamlit forced a full top-to-bottom script rerun on every frame, bottlenecking WebSockets to 1 FPS.
  * **Workaround:** Re-architected the app to leverage WebRTC (`streamlit-webrtc` + `PyAV`). This shifted frame decoding and inference onto a dedicated background processing lane, recovering a stable 10+ FPS.
* **7. Generator Engine Latency:** Keeping the `stream=True` flag active in the Ultralytics tracker inside an async callback caused massive synchronization lag due to generator pipeline overhead.
  * **Workaround:** Removed the streaming parameter to force immediate, blocking evaluation of the individual frame arrays in memory.
* **8. Concurrency I/O Hard Drive Blocking:** Executing nested `csv.writer` disk writes inside the WebRTC frame transformation function forced the video thread to stall, waiting for hardware write confirmations.
  * **Workaround:** Decoupled the logging mechanism, replacing heavy library overhead with a localized raw append string bounded inside a low-latency `try-except` structure to prevent file-system locks.

### Phase 4: Data Integrity & Telemetry Heuristics
* **9. Telemetry Identity Degradation (Tracker Spam):** During tracking cold-starts, the BotSORT engine attributed unverified frames to a ghost identity (`Worker_ID_Unk`), corrupting the ledger.
  * **Workaround:** Implemented an identification verification gate (`if box.id is None: continue`) to filter out unconfirmed tracks, ensuring data was only committed for persistent identities.
* **10. Database Notification Cascades (Alarm Fatigue):** Continuous safety breaches generated hundreds of identical logs per second, flooding the database.
  * **Workaround:** Engineered a Composite-Key Cooldown Heuristic (`Zone + Worker_ID + Class`). The system references a high-speed memory cache; if a timestamp falls within a 5.0-second window of an identical key, the disk write is throttled.

### Phase 5: Cloud Pathing & Hardware I/O
* **11. Ephemeral Cloud Directory Pathing:** Cloud dataset downloads (`kagglehub`) buried files in hidden root caches, causing standard CLI commands to fail.
  * **Workaround:** Used `os.path.join` to dynamically construct absolute file paths, injecting them directly into bash execution strings using bracket notation (`data={yaml_file}`).
* **12. Orphaned OS Hardware Locks:** Abrupt thread terminations (`Ctrl+C`) left the OS hardware lock on the webcam engaged, causing subsequent server boots to freeze on a black screen.
  * **Workaround:** Severed the terminal instance completely to force the OS to release the hardware I/O lock on the camera before restarting.

### Phase 6: Code Execution & Compilation
* **13. Abstracted Base Library Dependency:** The quantization script failed because the clean-room environment lacked the baseline parser (`onnx`) to read the graph before passing it to `onnxruntime`.
  * **Workaround:** Explicitly injected the base ONNX library into the virtual environment to restore the abstraction layer.
* **14. Background C-Extension Compilation Latency:** Forcing older package versions required the system to silently compile raw C-code extensions from source in the background, mimicking a terminal freeze.
  * **Workaround:** Diagnosed the hardware bottleneck and allowed the background C-compilation and CUDA payload downloads to complete without interrupting the terminal.
* **15. Frontend DOM Layout Initialization Failure:** The React frontend crashed entirely due to missing mathematical weights in the layout declaration.
  * **Workaround:** Fixed the `st.columns()` call by passing a specific ratio array (``), strictly defining the browser Document Object Model (DOM) divisions.

### Phase 7: Data Science & Upstream Limitations
* **16. Upstream Class Imbalance (Data Starvation):** The model exhibited poor recall for the `NO-Safety Vest` class (17.2%) during validation.
  * **Workaround:** Diagnosed as an upstream data architecture issue. The training set contained 8,952 `Hardhat` instances but only 361 `NO-Safety Vest` instances. Documented for future resolution via synthetic data augmentation.

---

## 💻 Tech Stack
* **Core:** Python 3.12, OpenCV, NumPy, Pandas
* **AI/ML:** YOLOv8 Nano, ONNX Runtime (CUDA 12 Optimized), BotSORT
* **Frontend & Concurrency:** Streamlit, WebRTC, PyAV

---

## ⚙️ How to Run Locally

```bash
# 1. Clone the repository
git clone [https://github.com/yourusername/ppe-compliance-engine.git](https://github.com/yourusername/ppe-compliance-engine.git)
cd ppe-compliance-engine

# 2. Create and activate a quarantined virtual environment
python -m venv env
source env/bin/activate  # (or .\env\Scripts\activate on Windows)

# 3. Install strictly pinned dependencies (Muzzle auto-updates to prevent ABI breaks)
pip install -r requirements.txt
pip install "ml_dtypes==0.3.2" --force-reinstall --no-deps

# 4. Launch the WebRTC Dashboard
streamlit run app.py