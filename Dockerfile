FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/data \
    PORT=8000

WORKDIR /app

# onnxruntime needs libgomp1; libglib2.0-0 covers OpenCV's runtime lookups.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# rapidocr-onnxruntime pulls the GUI build of OpenCV; swap in the headless build
# so the image needs no X libraries.
RUN pip install --no-cache-dir -r requirements.txt \
    && (pip uninstall -y opencv-python || true) \
    && pip install --no-cache-dir --no-deps --force-reinstall opencv-python-headless==4.11.0.86

COPY src/ ./src/
COPY templates/ ./templates/
COPY static/ ./static/
COPY models/plate_detector_yolo.onnx ./models/plate_detector_yolo.onnx
COPY examples/ ./examples/
COPY seed/ ./seed/
COPY app.py ./

RUN mkdir -p /app/data/uploads /app/data/media /app/data/thumbs \
    && useradd -m -u 1000 user && chown -R user:user /app
USER user

EXPOSE 8000

CMD ["python", "app.py"]
