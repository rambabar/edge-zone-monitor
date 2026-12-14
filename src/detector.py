import cv2
import numpy as np
import onnxruntime as ort


class YOLOv8ONNXDetector:
    """YOLOv8 ONNX Runtime detector with letterbox preprocessing and OpenCV NMS."""

    def __init__(
        self,
        model_path: str = "models/yolov8n.onnx",
        input_size: int = 640,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        classes: list[int] | None = None,
    ) -> None:
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes if classes is not None else [0]  # Default: person (class 0)

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
        h, w = frame.shape[:2]
        scale = min(self.input_size / w, self.input_size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        dw, dh = (self.input_size - nw) // 2, (self.input_size - nh) // 2

        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        canvas[dh : dh + nh, dw : dw + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]
        return blob, scale, (dw, dh)

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        blob, scale, (dw, dh) = self.preprocess(frame)
        outputs = self.session.run(None, {self.input_name: blob})[0]
        preds = np.squeeze(outputs).T  # (8400, 4 + num_classes)

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = (confidences >= self.conf_threshold) & np.isin(class_ids, self.classes)
        boxes_xywh = boxes_xywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(boxes_xywh) == 0:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)

        # Convert cx, cy, w, h -> x, y, w, h in original frame coordinates
        x = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2 - dw) / scale
        y = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2 - dh) / scale
        w = boxes_xywh[:, 2] / scale
        h = boxes_xywh[:, 3] / scale
        nms_boxes = np.stack([x, y, w, h], axis=1).tolist()

        indices = cv2.dnn.NMSBoxes(nms_boxes, confidences.tolist(), self.conf_threshold, self.iou_threshold)
        if len(indices) == 0:
            return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)

        idx = np.array(indices).flatten()
        xyxy = np.column_stack([x[idx], y[idx], x[idx] + w[idx], y[idx] + h[idx]])
        return xyxy, confidences[idx], class_ids[idx]
