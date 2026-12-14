import json
import os
import time
import cv2
import numpy as np
import supervision as sv


class _SimpleIoUTracker:
    """Lightweight IoU tracker fallback when supervision.ByteTrack is unavailable."""

    def __init__(self, iou_thresh: float = 0.3, max_age: int = 15) -> None:
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.next_id = 1
        self.tracks: dict[int, tuple[np.ndarray, int]] = {}  # id -> (xyxy, age)

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        return inter / max(1e-6, area_a + area_b - inter)

    def update(self, xyxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        matched_ids, matched_boxes = [], []
        used_tracks = set()
        for box in xyxy:
            best_tid, best_iou = None, self.iou_thresh
            for tid, (tbox, _) in self.tracks.items():
                if tid in used_tracks:
                    continue
                iou = self._iou(box, tbox)
                if iou > best_iou:
                    best_tid, best_iou = tid, iou
            if best_tid is None:
                best_tid = self.next_id
                self.next_id += 1
            used_tracks.add(best_tid)
            self.tracks[best_tid] = (box, 0)
            matched_ids.append(best_tid)
            matched_boxes.append(box)

        stale = [tid for tid, (_, age) in self.tracks.items() if tid not in used_tracks and age + 1 > self.max_age]
        for tid in stale:
            del self.tracks[tid]
        for tid in list(self.tracks.keys()):
            if tid not in used_tracks:
                tbox, age = self.tracks[tid]
                self.tracks[tid] = (tbox, age + 1)

        return np.array(matched_boxes) if matched_boxes else np.empty((0, 4)), np.array(matched_ids, dtype=int)


class ZoneMonitor:
    """ByteTrack object tracker with polygon intrusion and dwell-time alerting."""

    def __init__(self, polygon: np.ndarray, dwell_alert_sec: float = 3.0, alert_dir: str = "alerts") -> None:
        self.polygon = polygon.astype(np.int32)
        self.dwell_alert_sec = dwell_alert_sec
        self.alert_dir = alert_dir
        os.makedirs(self.alert_dir, exist_ok=True)
        self.tracker = sv.ByteTrack() if hasattr(sv, "ByteTrack") else _SimpleIoUTracker()
        self.entry_times: dict[int, float] = {}
        self.alerted_ids: set[int] = set()

    def update(
        self, frame: np.ndarray, xyxy: np.ndarray, confidences: np.ndarray, class_ids: np.ndarray
    ) -> list[dict]:
        if isinstance(self.tracker, _SimpleIoUTracker):
            boxes, track_ids = self.tracker.update(xyxy)
        else:
            detections = (
                sv.Detections(xyxy=xyxy, confidence=confidences, class_id=class_ids)
                if len(xyxy) > 0
                else sv.Detections.empty()
            )
            tracked = self.tracker.update_with_detections(detections)
            boxes = tracked.xyxy
            track_ids = tracked.tracker_id if tracked.tracker_id is not None else np.empty((0,), dtype=int)

        now = time.time()
        alerts: list[dict] = []

        cv2.polylines(frame, [self.polygon], isClosed=True, color=(0, 255, 255), thickness=2)

        for box, track_id in zip(boxes, track_ids):
            tid = int(track_id)
            cx, cy = int((box[0] + box[2]) / 2), int(box[3])  # Bottom-center anchor
            inside = cv2.pointPolygonTest(self.polygon, (cx, cy), False) >= 0

            if inside:
                self.entry_times.setdefault(tid, now)
                dwell = now - self.entry_times[tid]
                color = (0, 0, 255) if dwell >= self.dwell_alert_sec else (0, 165, 255)
                if dwell >= self.dwell_alert_sec and tid not in self.alerted_ids:
                    self.alerted_ids.add(tid)
                    x1, y1, x2, y2 = map(int, box)
                    crop = frame[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
                    snap_path = os.path.join(self.alert_dir, f"id_{tid}.jpg")
                    if crop.size > 0:
                        cv2.imwrite(snap_path, crop)
                    alert = {
                        "event": "zone_intrusion",
                        "track_id": tid,
                        "dwell_sec": round(dwell, 2),
                        "snapshot": snap_path,
                        "ts": round(now, 2),
                    }
                    alerts.append(alert)
                    with open(os.path.join(self.alert_dir, "alerts.jsonl"), "a", encoding="utf-8") as f:
                        f.write(json.dumps(alert) + "\n")
                    print(json.dumps(alert))
            else:
                self.entry_times.pop(tid, None)
                dwell = 0.0
                color = (0, 255, 0)

            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID:{tid} {dwell:.1f}s", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        return alerts
