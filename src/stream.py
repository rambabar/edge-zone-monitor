import threading
import time
import cv2
import numpy as np


class ThreadedVideoStream:
    """Reads frames in a background thread to prevent RTSP/video buffer lag."""

    def __init__(self, source: str | int = 0, use_gstreamer: bool = False) -> None:
        if use_gstreamer and isinstance(source, str) and source.startswith("rtsp://"):
            gst = f"rtspsrc location={source} latency=0 ! decodebin ! videoconvert ! appsink drop=true sync=false"
            self.cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
        else:
            self.cap = cv2.VideoCapture(source)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source}")

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ret: bool = False
        self._running: bool = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            with self._lock:
                self._ret = ret
                self._frame = frame

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ret, self._frame.copy()

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)
        self.cap.release()
