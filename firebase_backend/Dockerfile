FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY firebase_backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir \
        --index-url https://pypi.org/simple \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.5,<3" \
    && pip install --no-cache-dir -r requirements.txt

COPY BE_hand_written_digitizer/app ./app
COPY firebase_backend/main.py ./main.py

EXPOSE 8080
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}"]
