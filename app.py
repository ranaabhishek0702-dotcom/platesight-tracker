"""PlateSight Tracker - video in, tracked plate events out, searchable dashboard.

FastAPI + SQLite + server-rendered pages. Detection is the YOLOv8n ONNX plate
model, OCR is RapidOCR, both run on ONNX Runtime (CPU only, no PyTorch).
"""

from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.db import Store
from src.detector import PlateDetector
from src.pipeline import process_image, process_video
from src.plate_ocr import PlateReader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "data"))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "models", "plate_detector_yolo.onnx"))
MAX_WIDTH = int(os.environ.get("MAX_WIDTH", "1600"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "120"))
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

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


def _reset_stale_jobs() -> None:
    """A restart kills in-flight work; say so instead of showing a stuck job."""
    for job in store.recent_jobs(limit=50):
        if job["status"] in {"queued", "processing"}:
            store.update_job(job["id"], status="failed", finished_at=_now(),
                             error="interrupted by a server restart")


def _run_job(job_id: str, path: str, filename: str) -> None:
    try:
        detector, reader = get_models()

        def progress(value: float) -> None:
            store.update_job(job_id, progress=round(value * 100, 1))

        store.update_job(job_id, status="processing", progress=0.0)
        result = process_video(job_id, path, filename, store, DATA_DIR, detector, reader,
                               max_width=MAX_WIDTH, progress=progress)
        store.update_job(job_id, status="done", progress=100.0, finished_at=_now(),
                         frames=result.frames, fps=round(result.fps, 2),
                         duration_s=round(result.duration_s, 2), event_count=result.events,
                         media_name=result.media_name, media_type="video")
    except Exception as exc:  # noqa: BLE001 - the reason belongs on the job page
        store.update_job(job_id, status="failed", finished_at=_now(), error=str(exc)[:500])


@app.get("/")
def dashboard(q: str = ""):
    return render("index.html", events=store.list_events(query=q.strip()), stats=store.stats(),
                  query=q, jobs=store.recent_jobs(limit=5), max_upload_mb=MAX_UPLOAD_MB)


@app.post("/upload")
async def upload(file: UploadFile = File(...), stride: int = Form(1)):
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

    if ext in IMAGE_EXT:
        try:
            detector, reader = get_models()
            result = process_image(path, DATA_DIR, detector, reader, max_width=MAX_WIDTH)
        except Exception as exc:  # noqa: BLE001
            return render("error.html", status_code=400, message=f"Could not read that image: {exc}")
        return render("image.html", reads=result["reads"], media_name=result["media_name"],
                      filename=name)

    store.create_job({"id": job_id, "filename": name, "status": "queued", "created_at": _now(),
                      "media_name": None, "media_type": "video"})
    threading.Thread(target=_run_job, args=(job_id, path, name), daemon=True).start()
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


@app.get("/jobs/{job_id}")
def job_page(job_id: str):
    job = store.get_job(job_id)
    if not job:
        return render("error.html", status_code=404, message="No such job.")
    return render("job.html", job=job, events=store.list_events(job_id=job_id))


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
def api_events(q: str = "", job_id: str = "", limit: int = 200):
    return {"events": store.list_events(query=q, job_id=job_id, limit=min(limit, 1000)),
            "stats": store.stats()}


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": os.path.basename(MODEL_PATH), "events": store.stats()["events"]}


_reset_stale_jobs()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
