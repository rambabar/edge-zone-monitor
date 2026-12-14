import os
import time
import cv2
import numpy as np
from ultralytics import YOLO
from src.detector import YOLOv8ONNXDetector


def run_benchmark(
    pt_path: str = "yolov8n.pt",
    onnx_path: str = "models/yolov8n.onnx",
    image_path: str | None = None,
    runs: int = 100,
) -> None:
    if image_path and os.path.exists(image_path):
        img = cv2.imread(image_path)
    else:
        print("Warning: Pass a real street/pedestrian image_path so NMS timing is realistic.")
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    pt_model = YOLO(pt_path)
    onnx_det = YOLOv8ONNXDetector(model_path=onnx_path)

    # Warmup
    for _ in range(10):
        pt_model.predict(img, verbose=False)
        onnx_det.detect(img)

    t0 = time.perf_counter()
    for _ in range(runs):
        pt_model.predict(img, verbose=False)
    pt_ms = ((time.perf_counter() - t0) / runs) * 1000

    t0 = time.perf_counter()
    for _ in range(runs):
        onnx_det.detect(img)
    onnx_ms = ((time.perf_counter() - t0) / runs) * 1000

    pt_mb = os.path.getsize(pt_path) / (1024 * 1024) if os.path.exists(pt_path) else 0.0
    onnx_mb = os.path.getsize(onnx_path) / (1024 * 1024) if os.path.exists(onnx_path) else 0.0

    print(f"PyTorch (.pt)  : {pt_ms:.2f} ms/frame | {1000/pt_ms:.1f} FPS | {pt_mb:.1f} MB")
    print(f"ONNX Runtime   : {onnx_ms:.2f} ms/frame | {1000/onnx_ms:.1f} FPS | {onnx_mb:.1f} MB")


if __name__ == "__main__":
    run_benchmark()
