"""YOLOv8 number-plate detector, ONNX Runtime only (no PyTorch at runtime)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class Box:
    """Axis-aligned detection box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def centroid(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


def _letterbox(img: np.ndarray, size: int) -> Tuple[np.ndarray, float, float, float]:
    """Resize with aspect preserved and pad to a square, returning the transform."""
    h, w = img.shape[:2]
    r = min(size / float(w), size / float(h))
    new_w, new_h = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw = (size - new_w) / 2.0
    dh = (size - new_h) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, dw, dh


class PlateDetector:
    """Runs the exported YOLOv8 plate model and returns boxes + confidences."""

    def __init__(self, model_path: str, conf: float = 0.35, iou: float = 0.45,
                 imgsz: Optional[int] = None, providers: Optional[Sequence[str]] = None):
        import onnxruntime as ort

        self.model_path = model_path
        self.conf = float(conf)
        self.iou = float(iou)
        available = ort.get_available_providers()
        wanted = [p for p in (providers or ("CUDAExecutionProvider", "CPUExecutionProvider"))
                  if p in available] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=wanted)
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        if imgsz:
            self.imgsz = int(imgsz)
        elif len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.imgsz = int(shape[2])
        else:
            self.imgsz = 640

    def detect(self, frame: np.ndarray) -> List[Box]:
        """Detect plates in one BGR frame."""
        if frame is None or frame.size == 0:
            return []
        orig_h, orig_w = frame.shape[:2]
        padded, ratio, dw, dh = _letterbox(frame, self.imgsz)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]

        preds = np.squeeze(self.session.run(None, {self.input_name: blob})[0], axis=0)
        if preds.ndim != 2:
            return []
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T
        if preds.shape[1] < 5:
            return []

        boxes_cxcywh = preds[:, :4]
        scores = preds[:, 4:].max(axis=1)
        keep = scores >= self.conf
        if not np.any(keep):
            return []
        boxes_cxcywh, scores = boxes_cxcywh[keep], scores[keep]

        cx, cy, bw, bh = boxes_cxcywh.T
        nms_boxes = np.stack([cx - bw / 2.0, cy - bh / 2.0, bw, bh], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(),
                                   score_threshold=self.conf, nms_threshold=self.iou)
        if len(indices) == 0:
            return []

        results: List[Box] = []
        for idx in np.array(indices).flatten():
            bx, by, bw_i, bh_i = boxes_cxcywh[idx]
            x1 = (bx - bw_i / 2.0 - dw) / ratio
            y1 = (by - bh_i / 2.0 - dh) / ratio
            x2 = (bx + bw_i / 2.0 - dw) / ratio
            y2 = (by + bh_i / 2.0 - dh) / ratio
            x1, y1 = max(0.0, min(orig_w, x1)), max(0.0, min(orig_h, y1))
            x2, y2 = max(0.0, min(orig_w, x2)), max(0.0, min(orig_h, y2))
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                results.append(Box(x1, y1, x2, y2, float(scores[idx])))
        return results
