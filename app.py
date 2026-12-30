"""PlateSight Tracker - video in, tracked plate events out, searchable dashboard.

FastAPI + SQLite + server-rendered pages. Detection is the YOLOv8n ONNX plate
model, OCR is RapidOCR, both run on ONNX Runtime (CPU only, no PyTorch).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape

import cv2

from src.db import Store
from src.detector import PlateDetector
from src.pipeline import process_image, process_video
from src import triage
from src.plate_ocr import PlateReader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "data"))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "models", "plate_detector_yolo.onnx"))
# 1280 px is the memory guard: the free Render instance has 512 MB, and a full
# 1440p clip is enough to get the container restarted mid-job.
MAX_WIDTH = int(os.environ.get("MAX_WIDTH", "1280"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "120"))
DEFAULT_STRIDE = int(os.environ.get("DEFAULT_STRIDE", "2"))
SAMPLE_VIDEO = os.path.join(BASE_DIR, "examples", "sample-traffic.mp4")
SEED_JSON = os.path.join(BASE_DIR, "seed", "sample_events.json")
SEED_THUMBS = os.path.join(BASE_DIR, "seed", "thumbs")
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# The free instance does about 12 s per processed frame at 1280 px, and a restart
# in the middle of a job wipes the database. Refuse work that cannot finish
# inside the budget instead of letting it die half way.
FRAME_SECONDS = float(os.environ.get("FRAME_SECONDS", "12"))
MAX_JOB_MINUTES = float(os.environ.get("MAX_JOB_MINUTES", "15"))

for sub in ("uploads", "media", "thumbs"):
    os.makedirs(os.path.join(DATA_DIR, sub), exist_ok=True)

store = Store(os.path.join(DATA_DIR, "platesight.db"))
env = Environment(loader=FileSystemLoader(os.path.join(BASE_DIR, "templates")),
                  autoescape=select_autoescape(["html"]))

app = FastAPI(title="PlateSight Tracker", docs_url="/api/docs")
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

_models: Dict[str, Any] = {}
_model_lock = threading.Lock()


def render(name: str, status_code: int = 200, **context: Any) -> HTMLResponse:
    return HTMLResponse(env.get_template(name).render(**context), status_code=status_code)


def get_models() -> tuple[PlateDetector, PlateReader]:
    """Load the detector and OCR engine once, on first use."""
    with _model_lock:
        if "detector" not in _models:
            _models["detector"] = PlateDetector(MODEL_PATH, conf=0.35)
            _models["reader"] = PlateReader()
        return _models["detector"], _models["reader"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def seed_sample_events() -> None:
    """A cold instance has an empty database; show one real sample run instead of a blank page."""
    if store.count_events() > 0 or not os.path.exists(SEED_JSON):
        return
    with open(SEED_JSON, encoding="utf-8") as handle:
        payload = json.load(handle)
    thumbs_dir = os.path.join(DATA_DIR, "thumbs")
    for event in payload.get("events", []):
        thumb = event.get("thumbnail")
        if thumb:
            src = os.path.join(SEED_THUMBS, thumb)
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(thumbs_dir, thumb))
        state = triage.triage(event.get("plate_text", ""), bool(event.get("is_valid")),
                              float(event.get("ocr_conf") or 0.0))
        store.add_event({**event, "source": "sample", "state": state})


def _reset_stale_jobs() -> None:
    """A restart kills in-flight work; say so instead of showing a stuck job."""
    for job in store.recent_jobs(limit=50):
        if job["status"] in {"queued", "processing"}:
            store.update_job(job["id"], status="failed", finished_at=_now(),
                             error="interrupted by a server restart")


_wake = threading.Event()
_worker: Dict[str, Any] = {"thread": None}
_worker_lock = threading.Lock()


def _ensure_worker() -> None:
    """One worker thread, one job at a time: two pipelines at once is what killed the instance."""
    with _worker_lock:
        thread = _worker.get("thread")
        if thread is None or not thread.is_alive():
            thread = threading.Thread(target=_worker_loop, name="plate-worker", daemon=True)
            _worker["thread"] = thread
            thread.start()


def _worker_loop() -> None:
    while True:
        job = store.next_queued_job()
        if not job:
            _wake.wait(timeout=5.0)
            _wake.clear()
            continue
        try:
            _run_job(job, job.get("source_path") or "")
        except Exception:  # noqa: BLE001 - one bad job must not stop the queue
            store.update_job(job["id"], status="failed", finished_at=_now(),
                             error="worker error, see the server log")


def enqueue(job: Dict[str, Any], path: str) -> None:
    """Queue the job in the database; the single worker picks it up in arrival order."""
    store.create_job({**job, "source_path": path})
    _ensure_worker()
    _wake.set()


def preflight(path: str, stride: int) -> Dict[str, Any]:
    """Estimate the work before it starts, so an oversized clip is refused with a reason."""
    info: Dict[str, Any] = {"frames": None, "fps": None, "duration_s": None,
                            "est_seconds": None, "too_big": False, "note": None}
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return info
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    if fps <= 0 or total <= 0:
        return info
    stride = max(1, stride)
    frames = max(1, math.ceil(total / stride))
    est = frames * FRAME_SECONDS
    info.update(frames=total, fps=round(fps, 2), duration_s=round(total / fps, 1),
                est_seconds=round(est, 1))
    budget = MAX_JOB_MINUTES * 60
    if est > budget:
        keep_frames = max(1, int(budget // FRAME_SECONDS))
        keep_s = keep_frames * stride / fps
        info["too_big"] = True
        info["note"] = (f"This clip needs about {est / 60:.0f} minutes of processing on the free "
                        f"instance: {frames} frames at stride {stride}, about {FRAME_SECONDS:.0f} s "
                        f"per frame, against a {MAX_JOB_MINUTES:.0f} minute budget. Nothing was run. "
                        f"Trim it to about {keep_s:.0f} seconds, or upload it again with a higher "
                        f"frame stride.")
    return info


def _run_job(job: Dict[str, Any], path: str) -> None:
    job_id = job["id"]
    stride = int(job.get("stride") or DEFAULT_STRIDE)
    try:
        detector, reader = get_models()
        store.update_job(job_id, status="processing", progress=0.0)

        if job.get("media_type") == "image":
            result = process_image(path, DATA_DIR, detector, reader, max_width=MAX_WIDTH)
            store.update_job(job_id, status="done", progress=100.0, finished_at=_now(),
                             event_count=len(result["reads"]), media_name=result["media_name"],
                             reads_json=json.dumps(result["reads"]))
            return

        def progress(value: float) -> None:
            store.update_job(job_id, progress=round(value * 100, 1))

        result = process_video(job_id, path, job["filename"], store, DATA_DIR, detector, reader,
                               max_width=MAX_WIDTH, stride=stride, progress=progress)
        store.update_job(job_id, status="done", progress=100.0, finished_at=_now(),
                         frames=result.frames, fps=round(result.fps, 2),
                         duration_s=round(result.duration_s, 2), event_count=result.events,
                         unread_tracks=result.missed,
                         media_name=result.media_name, media_type="video")
    except Exception as exc:  # noqa: BLE001 - the reason belongs on the job page
        store.update_job(job_id, status="failed", finished_at=_now(), error=str(exc)[:500])


@app.get("/")
def dashboard(q: str = "", state: str = ""):
    state = state if state in triage.STATES else ""
    events = store.list_events(query=q.strip(), state=state)
    jobs = store.recent_jobs(limit=5)
    return render("index.html", events=events, stats=store.stats(), query=q, state=state,
                  positions={j["id"]: store.queue_position(j["id"]) for j in jobs},
                  states=triage.STATES, labels=triage.LABELS, accept_conf=triage.ACCEPT_CONF,
                  jobs=jobs, max_upload_mb=MAX_UPLOAD_MB,
                  default_stride=DEFAULT_STRIDE,
                  has_sample=any(e.get("source") == "sample" for e in events))


@app.post("/upload")
async def upload(file: UploadFile = File(...), stride: int = Form(DEFAULT_STRIDE)):
    name = os.path.basename(file.filename or "upload")
    ext = os.path.splitext(name)[1].lower()
    stride = max(1, min(4, int(stride)))
    job_id = uuid.uuid4().hex[:12]
    path = os.path.join(DATA_DIR, "uploads", f"{job_id}{ext}")

    size = 0
    with open(path, "wb") as handle:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                handle.close()
                os.remove(path)
                return render("error.html", status_code=413,
                              message=f"That file is larger than {MAX_UPLOAD_MB} MB. Trim the clip first.")
            handle.write(chunk)

    media_type = "image" if ext in IMAGE_EXT else "video"
    job: Dict[str, Any] = {"id": job_id, "filename": name, "status": "queued",
                           "created_at": _now(), "media_name": None,
                           "media_type": media_type, "stride": stride}
    if media_type == "video":
        info = preflight(path, stride)
        job.update(frames=info["frames"], fps=info["fps"], duration_s=info["duration_s"],
                   est_seconds=info["est_seconds"])
        if info["too_big"]:
            job.update(status="too_big", note=info["note"], finished_at=_now())
    enqueue(job, path)
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


@app.post("/sample")
def run_sample(stride: int = Form(DEFAULT_STRIDE)):
    """Queue the bundled sample clip through the same job path as a real upload."""
    if not os.path.exists(SAMPLE_VIDEO):
        return render("error.html", status_code=500, message="The bundled sample clip is missing.")
    job_id = uuid.uuid4().hex[:12]
    path = os.path.join(DATA_DIR, "uploads", f"{job_id}.mp4")
    shutil.copyfile(SAMPLE_VIDEO, path)
    stride = max(1, min(4, int(stride)))
    info = preflight(path, stride)
    job: Dict[str, Any] = {"id": job_id, "filename": "sample-traffic.mp4", "status": "queued",
                           "created_at": _now(), "media_name": None, "media_type": "video",
                           "stride": stride, "frames": info["frames"], "fps": info["fps"],
                           "duration_s": info["duration_s"], "est_seconds": info["est_seconds"]}
    if info["too_big"]:
        job.update(status="too_big", note=info["note"], finished_at=_now())
    enqueue(job, path)
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


@app.get("/jobs/{job_id}")
def job_page(job_id: str):
    job = store.get_job(job_id)
    if not job:
        return render("error.html", status_code=404, message="No such job.")
    events = store.list_events(job_id=job_id)
    seen = sum(1 for e in events if e["state"] != triage.MISSED)
    reads = json.loads(job.get("reads_json") or "[]")
    for read in reads:
        read["state"] = triage.triage(read.get("text", ""), bool(read.get("valid")),
                                      float(read.get("ocr_conf") or 0.0))
    return render("job.html", job=job, events=events, labels=triage.LABELS, reads=reads,
                  missed=sum(1 for e in events if e["state"] == triage.MISSED),
                  seen_but_unread=(job.get("unread_tracks") or 0), read_ok=seen,
                  position=store.queue_position(job_id), queued=store.queued_count())


@app.get("/media/{name}")
def media(name: str):
    path = os.path.join(DATA_DIR, "media", os.path.basename(name))
    if not os.path.exists(path):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path)


@app.get("/thumbs/{name}")
def thumb(name: str):
    path = os.path.join(DATA_DIR, "thumbs", os.path.basename(name))
    if not os.path.exists(path):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path)


@app.get("/api/events")
def api_events(q: str = "", job_id: str = "", state: str = "", limit: int = 200):
    state = state if state in triage.STATES else ""
    return {"events": store.list_events(query=q, job_id=job_id, state=state,
                                        limit=min(limit, 1000)),
            "stats": store.stats(),
            "triage": {"states": list(triage.STATES), "accept_conf": triage.ACCEPT_CONF}}


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": os.path.basename(MODEL_PATH), "events": store.stats()["events"]}


_reset_stale_jobs()
seed_sample_events()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
