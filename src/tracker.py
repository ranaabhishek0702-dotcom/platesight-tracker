"""Lightweight IoU tracker: one identity per physical plate across frames.

A detection box is matched to an existing track by IoU against that track's
predicted position, with a centroid-distance fallback so a plate moving fast
between frames is still matched instead of spawning a duplicate track.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .detector import Box


def iou(a: Box, b: Box) -> float:
    x1, y1 = max(a.x1, b.x1), max(a.y1, b.y1)
    x2, y2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    box: Box
    first_frame: int
    last_frame: int
    velocity: Tuple[float, float] = (0.0, 0.0)
    hits: int = 1
    misses: int = 0
    best_conf: float = 0.0
    best_frame: int = 0
    best_crop: Optional[np.ndarray] = None
    best_score: float = -1.0
    plate_text: str = ""
    raw_text: str = ""
    ocr_conf: float = 0.0
    is_valid: bool = False

    def predict(self) -> Box:
        """Where this box should be next frame, given its recent velocity."""
        dx, dy = self.velocity
        return Box(self.box.x1 + dx, self.box.y1 + dy,
                   self.box.x2 + dx, self.box.y2 + dy, self.box.conf)


class IoUTracker:
    """Greedy IoU + centroid tracker with track ageing."""

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 20,
                 min_hits: int = 3, centroid_gate: float = 0.75, margin: float = 0.08):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.centroid_gate = centroid_gate
        self.margin = margin
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: List[Box], frame_idx: int,
               frame: Optional[np.ndarray] = None) -> List[Track]:
        """Match detections to tracks; returns the tracks updated this frame."""
        matches, unmatched_dets = self._match(detections)

        for track_id, det in matches:
            track = self.tracks[track_id]
            dx = det.centroid[0] - track.box.centroid[0]
            dy = det.centroid[1] - track.box.centroid[1]
            # Exponential smoothing keeps velocity from jittering on a static plate.
            vx = 0.6 * track.velocity[0] + 0.4 * dx
            vy = 0.6 * track.velocity[1] + 0.4 * dy
            track.velocity = (vx, vy)
            track.box = det
            track.last_frame = frame_idx
            track.hits += 1
            track.misses = 0
            self._offer_best_frame(track, det, frame_idx, frame)

        for track_id, track in self.tracks.items():
            if any(track_id == m[0] for m in matches):
                continue
            track.misses += 1
            track.velocity = (track.velocity[0] * 0.5, track.velocity[1] * 0.5)

        for det in unmatched_dets:
            track = Track(id=self._next_id, box=det, first_frame=frame_idx, last_frame=frame_idx,
                          best_conf=det.conf, best_frame=frame_idx)
            self._offer_best_frame(track, det, frame_idx, frame)
            self.tracks[track.id] = track
            self._next_id += 1

        updated = [self.tracks[tid] for tid, _ in matches] + [
            self.tracks[tid] for tid in self.tracks
            if self.tracks[tid].first_frame == frame_idx and self.tracks[tid].hits == 1
        ]
        return updated

    def _match(self, detections: List[Box]) -> Tuple[List[Tuple[int, Box]], List[Box]]:
        pairs: List[Tuple[float, int, int]] = []
        for track_id, track in self.tracks.items():
            predicted = track.predict()
            gate = self.centroid_gate * max(predicted.width, predicted.height, 1.0)
            pc = predicted.centroid
            for det_idx, det in enumerate(detections):
                overlap = iou(predicted, det)
                dc = det.centroid
                distance = math.hypot(dc[0] - pc[0], dc[1] - pc[1])
                if overlap >= self.iou_threshold:
                    pairs.append((overlap + 0.5, track_id, det_idx))
                elif distance <= gate:
                    pairs.append((overlap, track_id, det_idx))

        pairs.sort(key=lambda p: p[0], reverse=True)
        used_tracks, used_dets, matches = set(), set(), []
        for _, track_id, det_idx in pairs:
            if track_id in used_tracks or det_idx in used_dets:
                continue
            used_tracks.add(track_id)
            used_dets.add(det_idx)
            matches.append((track_id, detections[det_idx]))

        unmatched = [d for i, d in enumerate(detections) if i not in used_dets]
        return matches, unmatched

    def _offer_best_frame(self, track: Track, box: Box, frame_idx: int,
                          frame: Optional[np.ndarray]) -> None:
        """Keep the crop most likely to OCR well: confident and large."""
        if frame is None or box.area <= 0:
            return
        score = box.conf * math.sqrt(box.area)
        if score <= track.best_score:
            return
        h, w = frame.shape[:2]
        mx, my = box.width * self.margin, box.height * self.margin
        x1 = int(max(0, box.x1 - mx))
        y1 = int(max(0, box.y1 - my))
        x2 = int(min(w, box.x2 + mx))
        y2 = int(min(h, box.y2 + my))
        if x2 - x1 < 8 or y2 - y1 < 4:
            return
        track.best_score = score
        track.best_conf = box.conf
        track.best_frame = frame_idx
        track.best_crop = frame[y1:y2, x1:x2].copy()

    def pop_finished(self) -> List[Track]:
        """Tracks that have not been seen for max_age frames."""
        finished = [t for t in self.tracks.values() if t.misses > self.max_age]
        for track in finished:
            del self.tracks[track.id]
        return finished

    def flush(self) -> List[Track]:
        """All remaining tracks, e.g. at the end of the video."""
        remaining = list(self.tracks.values())
        self.tracks.clear()
        return remaining
