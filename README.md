<img src="docs/logo.svg" alt="PlateSight Tracker" width="300">

# PlateSight Tracker

**Video in, plate events out.** Upload a traffic clip and every number plate is tracked across frames, read once on its best frame, and logged as a single searchable event.

[![Live demo](https://img.shields.io/badge/live%20demo-platesight--tracker.onrender.com-1f6feb)](https://platesight-tracker.onrender.com)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162-009688?logo=fastapi&logoColor=white)](app.py)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20only-005CED?logo=onnx&logoColor=white)](requirements.txt)
[![License](https://img.shields.io/badge/code%20MIT%20%C2%B7%20weights%20AGPL--3.0-blue)](LICENSE)

![Dashboard with tracked plate events](docs/dashboard.png)

A plate that is visible for 36 frames produces **one row, not 36**. That is the whole point of
the project: the single-image demo answers "what does this plate say", this one answers "which
plates went past, when, and how sure am I".

## How it works

```mermaid
flowchart LR
    A[video upload] --> B["detect<br/>YOLOv8n ONNX"]
    B --> C["track<br/>IoU + centroid"]
    C --> D["read once<br/>best frame, OCR"]
    D --> E["validate<br/>Indian format"]
    E --> F[("SQLite events")]
    F --> G["dashboard, search, JSON API"]
```

1. **Detect** - fine-tuned YOLOv8n exported to ONNX, letterbox + NMS, CPU only.
2. **Track** - IoU matching against the predicted next box, centroid fallback for fast motion,
   track confirmed after 3 frames, dropped after ~1 second unseen.
3. **Read once** - OCR runs on the single best crop of each track, not every frame.
4. **Validate** - standard `SS RR L DDDD`, Delhi `DL R L DDDD` and BH-series syntax, with
   position-aware character correction.
5. **Log** - one SQLite row per plate sighting, plus thumbnails and an annotated MP4.

No PyTorch, no Ultralytics at runtime. FastAPI + SQLite + server-rendered pages, no frontend
build step.

## Reading confidence

Every event, and every track, lands in one of three states:

| State | Rule | What it means |
| --- | --- | --- |
| **accepted** | format valid **and** OCR confidence >= 0.75 | safe to treat as the plate number |
| **needs review** | text was read, but the format failed or confidence is below 0.75 | a human should check it before it is used |
| **missed** | a plate was tracked but OCR returned nothing | the shot was not good enough - retake it |

The threshold is 0.75 because that is where the evidence splits: reads at 86-93% OCR came out
right on the test footage, while the degraded reads at 54% and 78% were wrong plate numbers
(`YB07ZALCN9` for `WB02AX4119`, `KB02AX2119` for the same plate). Set `TRIAGE_ACCEPT_CONF` to
move it. The dashboard badges each row, filters by state, and counts the three states; the JSON
API exposes `state` on every event and accepts `?state=accepted|review|missed`.

A plate that is seen but never read is now a logged row and a plain message on the job page
("Plate seen, too small or too blurry to read"), instead of an empty result that looks broken.

## Results on a real clip

Kolkata street traffic, 1440p, 10.5 s, processed at 1600 px wide on **one CPU core**:

| Metric | Value |
| --- | --- |
| Frames processed | 251 (10.5 s @ 23.98 fps) |
| Tracks created | 6 |
| Tracks confirmed (3+ frames) | 3 |
| Events logged | 3 |
| Wall time, detection + tracking + OCR | 27.9 s (0.11 s per frame) |
| OCR calls | 3 - one per track, not 251 |
| Best event | `WB02AX4119`, 36 frames on screen, **1 row**, 89% OCR, 63% detector |
| Format check | 2 of 3 events valid WB plates, 1 flagged "format not verified" |

Track IDs and read text drawn on the processed output:

![Frame from the annotated output](docs/tracked-frame.jpg)

Second clip, same code path, wide junction shot: 5 confirmed tracks, **0 readable plates** -
the detector finds distant plates, OCR cannot read them. That limit is why the next-steps list
starts with tiling.

## Quick start

```bash
git clone https://github.com/ranaabhishek0702-dotcom/platesight-tracker
cd platesight-tracker
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py                       # http://localhost:8000
```

**Python 3.10, 3.11 or 3.12.** `rapidocr-onnxruntime` declares `Requires-Python <3.13`, so
`pip install` fails on 3.13 whichever version you pin. Use 3.12 if unsure.

Docker:

```bash
docker build -t platesight-tracker .
docker run -p 8000:8000 platesight-tracker
```

Render (free tier): `render.yaml` is included, the app reads `PORT`, health check is `/healthz`.
Mount a disk at `DATA_DIR` (default `./data`) if events should survive a redeploy - the SQLite
database, thumbnails and annotated videos all live there.

Upload a 10-second 1080p clip - uploads are downscaled to 1280 px wide before detection, which
is what keeps a phone video from blowing past the memory limit of a free instance. Get close
enough that the plate fills a good part of the frame, hold steady, and prefer a 3-second clip or
three shots over one shaky photo: OCR needs roughly 80+ px of plate width and clean edges. Frame stride
defaults to 2; stride 1 is the most accurate and the slowest.

No clip handy? **Try the sample clip** on the upload card runs the 2-second Kolkata clip in
`examples/sample-traffic.mp4` through the same pipeline and opens its job page. It takes a few
seconds locally and about two minutes on the free tier (26 frames at ~11 s each, plus the model
load).

### Live demo

**https://platesight-tracker.onrender.com** - free Render tier. The first request after an idle
spell waits for the container to boot: 17 s to first byte, measured after a 15-minute idle, then
0.1 s while it stays warm. CPU is roughly a hundredth of a full core - about 11 s per frame
against 0.11 s here - so a 35-frame clip takes ~6 minutes instead of 4 seconds. Keep clips short
and at most ~1440 px wide on the free plan: a full 1440p clip restarted the instance mid-job in
testing, which is the 512 MB memory cap, not a code path. Frame stride 3-4 is the practical
setting there.

The free tier also has no persistent disk, so the SQLite file lives inside the container: the
events list is wiped by any restart or redeploy. So a cold instance is never a blank page - on
first boot the app loads `seed/sample_events.json`, which is the recorded output of a real run
of the bundled sample clip, and marks those rows **sample run** in the table. They are real
measurements from this pipeline, not invented rows, and they are replaced by your own events as
soon as you process a clip.

## Job queue

Every upload becomes a row in the `jobs` table with an arrival number, and one worker thread
takes them in that order - one at a time, never two. The job page says where it is:

- `queued` - "Waiting in the queue: 2 jobs ahead of this one", plus an estimated run time
- `processing` - a progress bar, refreshed every 3 s
- `too_big` - the estimate was over the budget, so nothing ran and the page says why
- `done` / `failed`

No upload is dropped and no job is rejected for arriving at a busy moment; a clip that is too
long for the instance is the one exception, and it says so instead of dying half way.

## API

| Endpoint | What it does |
| --- | --- |
| `GET /` | Dashboard, `?q=` filters by plate substring, raw read or video name |
| `POST /upload` | Multipart upload: `file`, optional `stride` (1-4) |
| `GET /jobs/{id}` | Job status, annotated video, events from that clip |
| `GET /api/events` | JSON events + counts, `?q=`, `?job_id=`, `?state=`, `?limit=` |
| `GET /healthz` | Liveness probe |

```bash
# upload a clip (returns 303 to the job page)
curl -F "file=@traffic.mp4" -F "stride=1" http://localhost:8000/upload

# search logged events
curl "http://localhost:8000/api/events?q=WB02"

# only the rows a human should check
curl "http://localhost:8000/api/events?state=review"

# events from one job
curl "http://localhost:8000/api/events?job_id=3f0049f70506"
```

```json
{
  "events": [
    {
      "plate_text": "WB02AX4119",
      "is_valid": 1,
      "first_seen_s": 8.97,
      "last_seen_s": 10.43,
      "frame_count": 36,
      "det_conf": 0.629,
      "ocr_conf": 0.889,
      "video_name": "vid-d.mp4",
      "thumbnail": "3f0049f70506-t6.jpg",
      "state": "accepted"
    }
  ],
  "stats": {"events": 3, "plates": 3, "accepted": 1, "review": 2, "missed": 0, "videos": 1},
  "triage": {"states": ["accepted", "review", "missed"], "accept_conf": 0.75}
}
```

## Layout

| Path | What it is |
| --- | --- |
| `app.py` | FastAPI app: dashboard, upload, job pages, JSON API |
| `src/detector.py` | YOLOv8 ONNX detector (letterbox + NMS) |
| `src/tracker.py` | IoU + centroid tracker, best-frame selection |
| `src/pipeline.py` | Video/image processing, event building, annotated output |
| `src/plate_ocr.py` | RapidOCR passes: fast rec-only, DBNet, CLAHE fallback |
| `src/plate_format.py` | Indian plate syntax validation and correction |
| `src/db.py` | SQLite schema and queries |
| `templates/`, `static/` | Server-rendered UI, one stylesheet, logo and favicon |
| `examples/sample-traffic.mp4` | 2-second sample clip behind the "Try the sample clip" button |
| `seed/sample_events.json` | Recorded output of that sample clip, loaded when the database is empty |
| `training/` | Training, export and evaluation scripts copied from the archived original project |

## Training and evaluation

The detector was not trained in this repo. It was trained and evaluated in the original project,
now archived: **[LicensePlateReader-LPR-](https://github.com/ranaabhishek0702-dotcom/LicensePlateReader-LPR-)**.
That repo has the full write-up: dataset, training config, held-out results and failure analysis.

The scripts that produced and measured the model are copied into [`training/`](training/) here, so
the whole project lives in one place: `train_detector.py` (YOLOv8 fine-tune), `train.py` (legacy
character CNN), `eval_harness.py` (CPU benchmark and failure classifier), `benchmark.py` (stage
latency profiler), `quantize_detector.py` and `export_tflite.py` (INT8 and TFLite export),
`compare_ocr.py` (OCR comparison). They are copies kept for reference - their paths and
dependencies assume the original repo. No weights are duplicated: `models/plate_detector_yolo.onnx`
here is the same detector those scripts produced.

## Limits

- **Small or distant plates are not read.** Roughly 80+ px of plate width in the processed
  frame; the wide junction clip gave 5 tracks and 0 reads.
- **One OCR per track means a wrong best frame stays wrong.** The raw read is stored next to
  the corrected text, so a bad correction is visible instead of hidden.
- **No cross-clip identity.** The same plate in two videos is two events. The only dedupe is
  by plate text inside one clip (gap <= 2.5 s).
- **IoU-only tracker.** No appearance embedding, so two plates that cross and swap positions
  can swap IDs.
- **A "needs review" row is not a plate number.** It is a read the system does not trust;
  treat it as a hint that someone should look at the crop.
- **Format validity is a syntax check**, not a registry lookup: a valid event means the text
  looks like a real Indian plate, not that the vehicle exists.
- **No accuracy benchmark.** The numbers above are per-clip measurements, not precision or
  recall on a labelled set.
- **Annotated output is re-encoded with `mp4v`**: ~12 MB for this 10 s clip, ~70 MB for a
  14 s clip at 1600 px, so watch disk on small instances.
- **Free-tier storage is ephemeral.** On Render's free plan the container filesystem is
  recreated on every restart and deploy, so the SQLite database, thumbnails and annotated
  videos go with it. A mounted disk at `DATA_DIR` (paid plans) is what makes them durable.
- **One job at a time, in one process.** Uploads go into a database-backed queue with a single
  worker thread, so two clips never run through the pipeline together (that is what restarted
  the 512 MB free instance). A second upload waits, shows its position, and starts on its own.
  There is still no separate worker process, so a restart interrupts the job that is running
  (the queue itself survives, because it is a column in SQLite).
- **A processing budget refuses clips that cannot finish.** At about 12 s per processed frame
  on the free instance, a 15 minute budget allows roughly 75 frames - about 6 s of video at
  stride 2, or 12 s at stride 4. A longer clip is stopped before it starts, with the numbers
  and a suggested trim length on its job page. Tune with `FRAME_SECONDS` and
  `MAX_JOB_MINUTES`.

## License and credits

**Code: MIT. Weights: AGPL-3.0.**

The Python here (app, pipeline, tracker, dashboard) is MIT - see [LICENSE](LICENSE). The
detector in `models/plate_detector_yolo.onnx` is a fine-tune of Ultralytics YOLOv8n and carries
**AGPL-3.0**: running it as a network service means offering the corresponding source, and
redistribution passes those terms on. Commercial use without AGPL obligations needs an
Ultralytics commercial licence or a detector retrained on a permissive architecture. The OCR
models inside `rapidocr-onnxruntime` are third-party pretrained weights under their own terms.

Detector, OCR passes and validator are shared with
[platesight-in](https://github.com/ranaabhishek0702-dotcom/platesight-in), the single-image
demo. This repo adds the video pipeline, tracker, event log and dashboard.

## What I would do next

1. **Multi-frame voting per track** - read the 3 best frames and take a confidence-weighted
   majority, so one blurred best frame cannot poison the event.
2. **Tiling for small plates** - 2x2 overlapping crops on 1440p, merged with NMS, to make
   distant plates readable.
3. **Cross-video dedupe** by plate text and time window, for cameras that reconnect mid-stream.
4. **Appearance features** (colour histogram or a small embedding) so the tracker survives
   crossings and occlusions.
5. **RTSP ingest and a worker queue**, so a camera feed can run continuously without blocking
   the web process.
