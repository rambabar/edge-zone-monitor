# Edge Zone Monitor (YOLOv8 ONNX + ByteTrack)

Modular real-time edge computer vision pipeline for **threaded RTSP/video ingestion**, **ONNX Runtime inference** with manual `cv2.dnn.NMSBoxes`, **ByteTrack** multi-object tracking, and **virtual polygon intrusion / dwell-time alerting**.

![Demo](demo.gif)

## Project Structure
```text
edge-zone-monitor/
├── src/
│   ├── stream.py      # Threaded VideoCapture (drops stale frames to eliminate RTSP lag)
│   ├── detector.py    # Letterbox preprocessing + ONNX Runtime + OpenCV NMS
│   └── tracker.py     # ByteTrack ID persistence + polygon dwell-time JSON alerts
├── main.py            # CLI entrypoint
├── benchmark.py       # PyTorch (.pt) vs. ONNX Runtime (.onnx) latency/FPS benchmark
└── requirements.txt
```

## Quickstart
```bash
pip install -r requirements.txt
mkdir -p models
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx')"
mv yolov8n.onnx models/yolov8n.onnx

# Run on webcam (0), local .mp4, or RTSP stream
python main.py --source 0 --dwell 3.0

# Run PyTorch vs. ONNX benchmark
python benchmark.py
```

## Benchmark (Measured on `sample_frame.jpg`, Intel i5 CPU, 50 runs)
| Runtime | Latency (ms/frame) | Throughput (FPS) | Model Size (MB) |
| :--- | :---: | :---: | :---: |
| PyTorch (`.pt`) | 33.72 ms | 29.7 FPS | 6.2 MB |
| ONNX Runtime (`.onnx`) | 70.40 ms | 14.2 FPS | 12.3 MB |

**Benchmark Takeaways:**
- **Size (6.2 MB $\rightarrow$ 12.3 MB):** Ultralytics stores `.pt` weights in FP16 by default, whereas unquantized `export(format="onnx")` exports full FP32 weights.
- **CPU Latency (33.72 ms $\rightarrow$ 70.40 ms):** `detector.py` includes Python/NumPy letterbox + NMS overhead alongside `session.run()`, and default ORT CPU thread contention on logical cores can be tuned via `intra_op_num_threads` or OpenVINO/INT8.
