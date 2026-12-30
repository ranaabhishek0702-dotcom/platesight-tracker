"""Video and image processing: detect -> track -> OCR once per track -> log."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from . import triage
from .detector import Box, PlateDetector
from .plate_ocr import PlateReader
from .tracker import IoUTracker, Track


@dataclass
class ProcessResult:
    frames: int = 0
    fps: float = 0.0
    duration_s: float = 0.0
    tracks: int = 0
    events: int = 0
    accepted: int = 0
    review: int = 0
    missed: int = 0
    unread_tracks: int = 0
    media_name: str = ""
    ocr_calls: int = 0
    seconds: float = 0.0
    per_track: List[Dict[str, Any]] = field(default_factory=list)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resize(frame: np.ndarray, max_width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    return cv2.resize(frame, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _draw(frame: np.ndarray, track_id: int, box: Box, label: str, valid: bool) -> None:
    color = (80, 200, 120) if valid else (60, 165, 240)
    p1 = (int(box.x1), int(box.y1))
    p2 = (int(box.x2), int(box.y2))
    cv2.rectangle(frame, p1, p2, color, 2)
    text = f"T{track_id} {label}".strip()
    if not text:
        return
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    top = max(0, p1[1] - th - 10)
    cv2.rectangle(frame, (p1[0], top), (p1[0] + tw + 8, top + th + 10), color, -1)
    cv2.putText(frame, text, (p1[0] + 4, top + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (20, 20, 20), 2, cv2.LINE_AA)


def process_video(job_id: str, video_path: str, video_name: str, store,
                  data_dir: str, detector: PlateDetector, reader: PlateReader,
                  max_width: int = 1600, stride: int = 1,
                  progress: Optional[Callable[[float], None]] = None) -> ProcessResult:
    """Run the full pipeline over one video and write the annotated copy."""
    started = time.time()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_name}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    tracker = IoUTracker(iou_threshold=0.25, max_age=max(15, int(fps)), min_hits=3)

    frame_records: List[Dict[str, Any]] = []
    all_tracks: List[Track] = []
    idx = 0
    processed = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frame = _resize(frame, max_width)
            detections = detector.detect(frame)
            updated = tracker.update(detections, idx, frame)
            for track in updated:
                if track.last_frame == idx:
                    frame_records.append({"frame": idx, "track": track.id,
                                          "box": track.box.as_tuple()})
            for track in tracker.pop_finished():
                all_tracks.append(track)
            processed += 1
            if progress and processed % 10 == 0 and total:
                progress(min(0.9, processed / max(1.0, total / stride)))
        idx += 1

    all_tracks.extend(tracker.flush())
    cap.release()

    # One OCR call per track, on the frame the tracker liked best.
    thumbs_dir = os.path.join(data_dir, "thumbs")
    os.makedirs(thumbs_dir, exist_ok=True)
    ocr_calls = 0
    confirmed = [t for t in all_tracks if t.hits >= tracker.min_hits and t.best_crop is not None]
    result = ProcessResult(frames=processed, fps=fps, duration_s=processed * stride / max(fps, 1e-6))
    result.tracks = len(all_tracks)

    for track in confirmed:
        read = reader.read(track.best_crop)
        ocr_calls += 1
        track.plate_text = read.text
        track.raw_text = read.raw_text
        track.ocr_conf = read.confidence
        track.is_valid = read.is_valid
        result.per_track.append({
            "track": track.id, "hits": track.hits,
            "first_frame": track.first_frame, "last_frame": track.last_frame,
            "text": read.text, "valid": read.is_valid,
            "det_conf": round(track.best_conf, 3), "ocr_conf": round(read.confidence, 3),
        })
        thumb_name = ""
        if track.best_crop is not None and track.best_crop.size:
            thumb_name = f"{job_id}-t{track.id}.jpg"
            cv2.imwrite(os.path.join(thumbs_dir, thumb_name), track.best_crop)

        first_s = track.first_frame / max(fps, 1e-6)
        last_s = track.last_frame / max(fps, 1e-6)
        state = triage.triage(read.text, read.is_valid, read.confidence)

        if state == triage.MISSED:
            # A plate was tracked but never read: log it, so the user is told to retake
            # instead of seeing an empty result.
            result.missed += 1
            result.unread_tracks += 1
            store.add_event({
                "job_id": job_id, "video_name": video_name, "plate_text": "",
                "raw_text": read.raw_text or "", "is_valid": 0,
                "first_seen_s": round(first_s, 2), "last_seen_s": round(last_s, 2),
                "frame_count": track.hits, "det_conf": round(track.best_conf, 3),
                "ocr_conf": round(read.confidence, 3), "thumbnail": thumb_name,
                "state": triage.MISSED, "created_at": _now(),
            })
            continue

        existing = store.find_event(job_id, read.text)
        if existing and first_s - existing["last_seen_s"] <= 2.5:
            # Same plate re-acquired after a brief loss: keep one record.
            store.merge_event(existing["id"], last_s, track.hits,
                              track.best_conf, read.confidence)
            continue
        store.add_event({
            "job_id": job_id, "video_name": video_name, "plate_text": read.text,
            "raw_text": read.raw_text, "is_valid": int(read.is_valid),
            "first_seen_s": round(first_s, 2), "last_seen_s": round(last_s, 2),
            "frame_count": track.hits, "det_conf": round(track.best_conf, 3),
            "ocr_conf": round(read.confidence, 3), "thumbnail": thumb_name,
            "state": state, "created_at": _now(),
        })
        result.events += 1
        if state == triage.ACCEPTED:
            result.accepted += 1
        else:
            result.review += 1

    result.ocr_calls = ocr_calls
    result.media_name = f"{job_id}.mp4"
    _write_annotated(video_path, os.path.join(data_dir, "media", result.media_name),
                     frame_records, {t.id: t for t in all_tracks}, max_width, stride,
                     poster_path=os.path.join(thumbs_dir, f"{job_id}-poster.jpg"))
    result.seconds = round(time.time() - started, 1)
    if progress:
        progress(1.0)
    return result


def _write_annotated(video_path: str, out_path: str, frame_records: List[Dict[str, Any]],
                     tracks: Dict[int, Track], max_width: int, stride: int,
                     poster_path: Optional[str] = None) -> None:
    """Second pass over the video that draws the final track IDs and plate text."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for record in frame_records:
        by_frame.setdefault(record["frame"], []).append(record)

    # Poster frame: the frame carrying the most tracked boxes, so the job page
    # shows a real annotated frame instead of a black video element.
    poster_frame = max(by_frame, key=lambda f: len(by_frame[f])) if by_frame else -1

    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    writer = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frame = _resize(frame, max_width)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                         max(1.0, fps / stride), (w, h))
            for record in by_frame.get(idx, []):
                track = tracks.get(record["track"])
                if track is None:
                    continue
                x1, y1, x2, y2 = record["box"]
                label = track.plate_text or ""
                _draw(frame, track.id, Box(x1, y1, x2, y2, track.best_conf), label, track.is_valid)
            if poster_path and idx == poster_frame:
                cv2.imwrite(poster_path, frame)
            writer.write(frame)
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()


def process_image(image_path: str, data_dir: str, detector: PlateDetector,
                  reader: PlateReader, max_width: int = 1600) -> Dict[str, Any]:
    """Quick single-image check used by the upload form's image mode."""
    image = cv2.imread(image_path)
    if image is None:
        raise RuntimeError("cannot read image")
    image = _resize(image, max_width)
    detections = detector.detect(image)
    reads = []
    for box in detections:
        crop = image[int(box.y1):int(box.y2), int(box.x1):int(box.x2)]
        if crop.size == 0:
            continue
        read = reader.read(crop)
        reads.append({"text": read.text, "raw": read.raw_text, "valid": read.is_valid,
                      "ocr_conf": round(read.confidence, 3), "det_conf": round(box.conf, 3),
                      "box": [round(v) for v in box.as_tuple()]})
        _draw(image, len(reads), box, read.text, read.is_valid)
    media_dir = os.path.join(data_dir, "media")
    os.makedirs(media_dir, exist_ok=True)
    name = f"image-{int(time.time() * 1000)}.jpg"
    cv2.imwrite(os.path.join(media_dir, name), image)
    return {"reads": reads, "media_name": name}
