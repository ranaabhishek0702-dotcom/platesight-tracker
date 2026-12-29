"""Whole-plate OCR with RapidOCR (ONNX Runtime) and Indian-format validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .plate_format import normalize_plate_text, validate_and_correct_indian_plate


@dataclass
class PlateRead:
    raw_text: str = ""
    text: str = ""
    confidence: float = 0.0
    is_valid: bool = False
    rows: int = 0

    @property
    def best_text(self) -> str:
        return self.text or self.raw_text


def _pad(crop: np.ndarray, max_width: int = 512) -> np.ndarray:
    """Upscale tiny crops and add a white border so DBNet does not clip characters."""
    bgr = crop if crop.ndim == 3 else cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    h, w = bgr.shape[:2]
    if h < 48:
        scale = min(2.5, 48.0 / float(max(h, 1)))
        if w * scale > max_width:
            scale = max_width / float(max(w, 1))
        if scale > 1.05:
            bgr = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                             interpolation=cv2.INTER_CUBIC)
    elif w > max_width:
        scale = max_width / float(w)
        bgr = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)
    h = bgr.shape[0]
    pad = max(16, min(32, int(round(0.22 * h))))
    return cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def _order_lines(items: List[Any]) -> Tuple[List[Tuple[str, float]], int]:
    """Order OCR boxes into reading order: one row left-to-right, or two rows top-to-bottom."""
    entries = []
    for item in items:
        box, text, score = item[0], item[1], item[2]
        ys = [float(p[1]) for p in box]
        xs = [float(p[0]) for p in box]
        entries.append({"text": str(text), "score": float(score),
                        "cy": sum(ys) / len(ys), "cx": sum(xs) / len(xs),
                        "h": max(ys) - min(ys)})
    if not entries:
        return [], 0

    entries.sort(key=lambda e: e["cy"])
    rows: List[List[Dict[str, Any]]] = []
    for entry in entries:
        placed = False
        for row in rows:
            row_cy = sum(e["cy"] for e in row) / len(row)
            row_h = max(e["h"] for e in row)
            if abs(entry["cy"] - row_cy) <= max(8.0, 0.5 * min(row_h, entry["h"])):
                row.append(entry)
                placed = True
                break
        if not placed:
            rows.append([entry])

    ordered: List[Tuple[str, float]] = []
    for row in sorted(rows, key=lambda r: sum(e["cy"] for e in r) / len(r)):
        for entry in sorted(row, key=lambda e: e["cx"]):
            ordered.append((entry["text"], entry["score"]))
    return ordered, len(rows)


class PlateReader:
    """Reads plate crops. First call downloads/loads the RapidOCR models."""

    def __init__(self, use_angle_cls: bool = False):
        from rapidocr_onnxruntime import RapidOCR

        self.engine = RapidOCR()
        self.use_angle_cls = use_angle_cls

    def _rec_only(self, img: np.ndarray) -> Optional[Tuple[str, float]]:
        res, _ = self.engine(img, use_det=False, use_cls=False, use_rec=True)
        if not res or not res[0]:
            return None
        text, score = res[0]
        return normalize_plate_text(str(text)), float(score)

    def _det_rec(self, img: np.ndarray) -> Optional[Tuple[str, float, int]]:
        res, _ = self.engine(img, use_det=True, use_cls=self.use_angle_cls, use_rec=True)
        if not res:
            return None
        ordered, rows = _order_lines(res)
        parts = []
        for text, score in ordered:
            clean = normalize_plate_text(text)
            if not clean:
                continue
            if clean in {"IND", "INO", "1ND"} and len(ordered) > 1:
                continue
            parts.append((clean, score))
        if not parts:
            return None
        joined = "".join(t for t, _ in parts)
        total = sum(len(t) for t, _ in parts)
        conf = sum(len(t) * s for t, s in parts) / float(max(total, 1))
        return joined, float(conf), rows

    def read(self, crop: np.ndarray) -> PlateRead:
        """Read one plate crop, keeping the strongest valid read across passes."""
        if crop is None or crop.size == 0:
            return PlateRead()

        best = PlateRead()
        best_score = -1.0

        def consider(raw: str, conf: float, rows: int) -> None:
            nonlocal best, best_score
            if not raw:
                return
            text, valid = validate_and_correct_indian_plate(raw)
            score = conf + (1.0 if valid else 0.0) + (0.1 if not valid and len(text) >= 8 else 0.0)
            if score > best_score:
                best = PlateRead(raw_text=raw, text=text, confidence=conf, is_valid=valid, rows=rows)
                best_score = score

        padded = _pad(crop)
        aspect = padded.shape[1] / float(max(padded.shape[0], 1))
        if aspect >= 1.8:
            fast = self._rec_only(padded)
            if fast:
                consider(fast[0], fast[1], 1)
        det = self._det_rec(padded)
        if det:
            consider(det[0], det[1], det[2])

        if (not best.is_valid or best.confidence < 0.55) and crop.size:
            lab = cv2.cvtColor(_pad(crop), cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4)).apply(l_ch)
            enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
            det2 = self._det_rec(enhanced)
            if det2:
                consider(det2[0], det2[1], det2[2])

        return best
