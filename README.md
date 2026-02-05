## CloudAI-EdgeAI Demo

This repository contains a simple demo comparing **edge** and **cloud** inference for real‑time computer vision using a webcam.

- **`main.py`**: Edge object detection with **MobileNet-SSD (Caffe)** using OpenCV DNN. Shows bounding boxes, per‑frame and total person counts, and displays **latency (ms)** and **FPS** on the video stream.
- **`yolo_edge.py`**: Edge object detection with **YOLOv8 nano** (`yolov8n.pt`) via the `ultralytics` library, overlaying detections and latency on the webcam feed.
- **`cloud_model.py`**: Sends webcam frames to a **remote cloud endpoint** (a Gradio app URL) and prints round‑trip **cloud latency** while displaying the local camera view.
- **`DemoEdgeAI.ipynb`**: Notebook used for experimentation and visualization (optional, not required to run the basic scripts).

### 1. Environment Setup

- **Python version**: 3.9+ recommended.
- Install dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

You may need additional system dependencies for OpenCV (e.g., camera drivers, codecs) depending on your OS.

### 2. Running the Edge Demos

All scripts assume you have a **webcam** available as device `0`.

- **MobileNet-SSD Edge Demo**:

```bash
python main.py
```

This will:
- Load `models/MobileNetSSD_deploy.prototxt` and `models/MobileNetSSD_deploy.caffemodel`.
- Open the webcam and perform object detection.
- Display bounding boxes, labels, confidence, **Latency (ms)**, **FPS**, and person counts.
- Press **ESC** to quit; press **`s`** to save a screenshot.

- **YOLOv8 Edge Demo**:

```bash
python yolo_edge.py
```

This will:
- Load `yolov8n.pt` (YOLOv8 nano model).
- Run real‑time detection on webcam frames.
- Overlay bounding boxes, labels, confidence, and **Latency (ms)**.
- Press **ESC** to quit.

### 3. Running the Cloud Demo

The cloud demo uses a remote endpoint (Gradio app) defined in `cloud_model.py`:

- Update the `URL` constant in `cloud_model.py` if needed:

```python
URL = "https://<your-gradio-or-api-endpoint>"
```

- Run:

```bash
python cloud_model.py
```

Behavior:
- Captures frames from the webcam.
- Encodes frames as JPEG and sends them to the cloud endpoint via `requests.post`.
- Prints **Cloud Latency (ms)** for each request.
- Displays the local camera feed; press **ESC** to quit.

> **Note**: The cloud endpoint must accept a file field named `"file"` in a multipart POST request. If you are not running the original Gradio app, adapt the URL and payload to your API.

### 4. Project Structure

- **`main.py`** – Edge detection with MobileNet-SSD (OpenCV DNN).
- **`yolo_edge.py`** – Edge detection with YOLOv8 nano.
- **`cloud_model.py`** – Cloud inference latency demo using a remote Gradio/API endpoint.
- **`DemoEdgeAI.ipynb`** – Jupyter notebook for experiments.
- **`models/`**
  - `MobileNetSSD_deploy.prototxt`
  - `MobileNetSSD_deploy.caffemodel`
- **`yolov8n.pt`** – YOLOv8 nano model weights.
- **`requirements.txt`** – Python dependencies.

### 5. Notes & Tips

- Make sure your **webcam is not used by another application** before running any script.
- For better performance on edge devices, consider:
  - Lowering webcam resolution.
  - Using hardware acceleration (e.g., GPU support for OpenCV / PyTorch if available).
- When benchmarking edge vs cloud:
  - Compare the **latency** values printed on the console/frames.
  - Observe the smoothness (FPS) of the edge models versus cloud round‑trip times.


