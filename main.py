import argparse
import time
import cv2
import numpy as np

from src.detector import YOLOv8ONNXDetector
from src.stream import ThreadedVideoStream
from src.tracker import ZoneMonitor


def main() -> None:
    parser = argparse.ArgumentParser(description="Edge Zone Monitor (YOLOv8 ONNX + ByteTrack)")
    parser.add_argument("--source", default="0", help="Webcam index (0), video path, or RTSP URL")
    parser.add_argument("--model", default="models/yolov8n.onnx", help="Path to YOLOv8 ONNX model")
    parser.add_argument("--dwell", type=float, default=3.0, help="Dwell-time alert threshold (seconds)")
    parser.add_argument("--skip-frames", type=int, default=1, help="Run detector every Nth frame")
    parser.add_argument("--no-display", action="store_true", help="Run headless without cv2.imshow")
    parser.add_argument("--save-video", default=None, help="Optional output MP4 path")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    is_live = isinstance(source, int) or (isinstance(source, str) and source.startswith(("rtsp://", "http://")))
    stream = ThreadedVideoStream(source) if is_live else cv2.VideoCapture(source)
    detector = YOLOv8ONNXDetector(model_path=args.model, classes=[0, 2, 3, 5, 7])

    # Normalized polygon ratios (0.0-1.0) scaled to any frame resolution on first valid frame
    zone_ratios = np.array([[0.25, 0.30], [0.75, 0.30], [0.75, 0.85], [0.25, 0.85]])
    monitor = None
    writer = None
    frame_idx = 0
    xyxy, confs, cls_ids = np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)

    try:
        while True:
            ret, frame = stream.read()
            if not ret or frame is None:
                if not is_live:
                    break
                continue

            if monitor is None:
                h, w = frame.shape[:2]
                zone = (zone_ratios * np.array([w, h])).astype(np.int32)
                monitor = ZoneMonitor(polygon=zone, dwell_alert_sec=args.dwell)
                if args.save_video:
                    writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))

            t0 = time.perf_counter()
            if frame_idx % max(1, args.skip_frames) == 0:
                xyxy, confs, cls_ids = detector.detect(frame)
            frame_idx += 1
            monitor.update(frame, xyxy, confs, cls_ids)
            fps = 1.0 / max(1e-6, time.perf_counter() - t0)
            cv2.putText(frame, f"FPS: {fps:.1f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("Edge Zone Monitor", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif frame_idx >= 300:
                break
    finally:
        if writer is not None:
            writer.release()
        stream.stop() if is_live else stream.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
