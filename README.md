# PlateSight Tracker

Video in, plate events out. Upload a traffic clip and every number plate is tracked across
frames, read once on its best frame, and logged as a single searchable event with timings,
confidences and an Indian-format check.

A plate that is visible for 36 frames produces **one** row, not 36.

- Detector: fine-tuned YOLOv8n exported to ONNX (`models/plate_detector_yolo.onnx`)
- OCR: RapidOCR, ONNX Runtime
- No PyTorch, no Ultralytics at runtime - CPU only
- Stack: FastAPI + SQLite + server-rendered pages, no frontend build step

## What it does

1. **Upload** a video (or a single image for a quick check) on the web UI.
2. **Detect** plates per frame with the ONNX detector.
3. **Track** them: an IoU + centroid tracker keeps one identity per physical plate, so the
   same plate keeps the same track ID across frames even when it moves fast.
4. **Read once per track**, on the frame the tracker scored best (confidence x box size),
   instead of running OCR on every frame.
5. **Log** an event row: plate text, first seen, last seen, frame count, best detector
   confidence, OCR confidence, Indian-format validity, source video.
6. **Browse** a dashboard with newest-first events, search by plate substring or video name,
   and a count summary.

## How it works

```
video ──> decode ──> YOLOv8n (ONNX) ──> IoU tracker ──> best-frame crop
                                                              │
                                                     OCR once per track
                                                              │
                             Indian format validator ──> SQLite event
                                                              │
                                            dashboard / JSON API + annotated video
```

Files:

| Path | What it is |
| --- | --- |
| `app.py` | FastAPI app: dashboard, upload, job pages, JSON API |
| `src/detector.py` | YOLOv8 ONNX detector (letterbox + NMS) |
| `src/tracker.py` | IoU + centroid tracker, best-frame selection |
| `src/pipeline.py` | Video/image processing, event building, annotated output |
| `src/plate_ocr.py` | RapidOCR passes (fast rec-only, DBNet, CLAHE fallback) |
| `src/plate_format.py` | Indian plate syntax validation and correction |
| `src/db.py` | SQLite schema and queries |
| `templates/`, `static/` | Server-rendered UI, one stylesheet |

## Quick start

**Python 3.10, 3.11 or 3.12.** `rapidocr-onnxruntime` declares `Requires-Python <3.13`, so
`pip install` fails on 3.13 no matter which version of it you pin. Use 3.12 if unsure.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py                     # http://localhost:8000
```

Upload a clip on the dashboard. A 10-second 1080p clip is a good size for a free CPU tier.
Frame stride 2 or 3 trades accuracy for speed on longer clips.

Docker (used for Render):

```bash
docker build -t platesight-tracker .
docker run -p 8000:8000 platesight-tracker
```

`render.yaml` is included; the app reads `PORT`, so a free Render Docker web service works
without changes. `DATA_DIR` (default `./data`) holds uploads, the SQLite database, thumbnails
and annotated videos - mount a disk there if you want events to survive a redeploy.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Dashboard (search: `?q=WB02`) |
| `POST /upload` | Multipart upload: `file`, optional `stride` (1-4) |
| `GET /jobs/{id}` | Job status, annotated video, events from that clip |
| `GET /api/events?q=&job_id=&limit=` | JSON events + counts |
| `GET /healthz` | Liveness |

## Measured on a real clip

Kolkata street traffic, 1440p, 10.5 s (251 frames), processed at 1600 px wide on **one CPU
core**:

| Metric | Value |
| --- | --- |
| Processing time | 27.9 s (0.11 s/frame, detection + tracking + 3 OCR calls) |
| Tracks confirmed | 3 of 6 (tracks need 3+ frames) |
| Events logged | 3 |
| Best event | `WB02AX4119`, visible 36 frames, 1 row, 89% OCR, 63% detector |

## Honest limits

- **Small or distant plates are not read.** A second clip (13.8 s, wide junction shot) gave
  5 confirmed tracks and 0 readable plates: the detector found them, OCR could not. Plates
  need roughly 80+ px of width in the processed frame.
- **One OCR per track means a wrong read stays wrong.** If the best frame is blurred, the
  event carries that text. There is no multi-frame voting yet; the raw read is stored next to
  the corrected text so a bad correction is visible.
- **No cross-clip identity.** The same plate in two videos is two events. Merging by plate
  text inside one clip (gap <= 2.5 s) is the only dedupe.
- **Tracker is IoU only** - no appearance embedding, so two plates that cross paths and swap
  positions can swap IDs.
- **Format validity is a syntax check**, not a registry lookup: `WB02AX4119` passing means it
  looks like a West Bengal plate, not that the vehicle exists.
- **No accuracy benchmark.** The numbers above are per-clip measurements, not a recall or
  precision figure on a labelled test set.
- Annotated output is re-encoded with `mp4v`; a 14-second 1600 px clip is ~70 MB, so clean up
  `data/media` on a small disk.

## License and credits

**Code: MIT. Weights: AGPL-3.0.**

The Python in this repo (app, pipeline, tracker, dashboard) is MIT, see `LICENSE`. The
detector weights in `models/plate_detector_yolo.onnx` are a fine-tune of Ultralytics YOLOv8n
and therefore carry **AGPL-3.0**: if you run them as a network service you have to offer the
corresponding source, and redistribution passes those terms on. Commercial use without AGPL
obligations needs an Ultralytics commercial licence, or retraining the detector on a
permissive architecture. The OCR models inside `rapidocr-onnxruntime` are third-party
pretrained weights under their own terms.

The detector, OCR passes and Indian-format validator are shared with
[platesight-in](https://github.com/ranaabhishek0702-dotcom/platesight-in), the single-image
demo. This repo adds the video pipeline, tracker, event log and dashboard.

## What I would do next

1. **Multi-frame voting per track** instead of one OCR call: read the 3 best frames and take a
   confidence-weighted majority, which fixes the wrong-best-frame failure.
2. **Tiling for small plates** (2x2 overlapping crops on 1440p) so distant plates become
   readable, with a per-tile merge.
3. **Cross-video dedupe** by plate text + time window, so a camera feed that reconnects does
   not duplicate every vehicle.
4. **Appearance features** (colour histogram or a small embedding) in the tracker to survive
   crossings and occlusions.
5. **RTSP / camera ingest** and a background worker queue, so one upload does not block the
   server process.
