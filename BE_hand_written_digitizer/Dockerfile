FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Store HuggingFace model cache in a predictable location so it can be
    # mounted as a volume to survive container restarts.
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# OpenCV headless needs these shared libraries at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install PyTorch CPU wheels first (they come from a different index and are
# much smaller than the CUDA variant). Installing torch separately prevents
# pip from pulling a CUDA build when resolving other dependencies.
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.5,<3" \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source and bundled ML model weights.
# The TrOCR model (~300 MB) is downloaded from HuggingFace on first request;
# mount /app/.cache/huggingface as a volume to persist it across restarts.
COPY app/ ./app/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
