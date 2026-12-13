# Handwritten Digitizer — Setup Guide

## Overview

| Component | Technology | Default port |
|-----------|-----------|-------------|
| Backend API | FastAPI + TrOCR (Python) | 8000 |
| Web frontend | Flutter web served by nginx | 80 |
| Mobile app | Flutter (Android / iOS / Windows) | — |
| Database | SQLite (default) or MySQL | — |
| Image storage | Cloudinary | — |

---

## Prerequisites

| Tool | Version | Install |
|------|---------|---------|
| Docker | 24+ | https://docs.docker.com/get-docker/ |
| Docker Compose | v2 (included with Docker Desktop) | — |
| Flutter SDK | 3.14+ | https://docs.flutter.dev/get-started/install |

A free **Cloudinary** account is required for image storage.  
Sign up at https://cloudinary.com → open the Dashboard → copy the **Cloud name**, **API Key**, and **API Secret**.

---

## 1. Clone & configure

```bash
git clone https://github.com/maheenriaz46-ship-it/mobile-project-hand.git
cd mobile-project-hand

# Copy the environment template and fill in your values
cp .env.example .env
```

Open `.env` and set at minimum:

```
CLOUDINARY_CLOUD_NAME=your_cloud_name
CLOUDINARY_API_KEY=your_api_key
CLOUDINARY_API_SECRET=your_api_secret
JWT_SECRET=pick-a-long-random-string
```

Leave all `DB_*` variables empty to use the built-in SQLite database.

---

## 2. Run with Docker Compose

```bash
docker compose up --build
```

| Service | URL |
|---------|-----|
| Backend API | http://localhost:8000 |
| Web app | http://localhost:80 |
| API docs (Swagger) | http://localhost:8000/docs |

> **First start note:** On the first request that involves OCR the backend
> downloads the TrOCR model from HuggingFace (~300 MB). This is a one-time
> download; subsequent starts use the cached model stored in the `hf-cache`
> Docker volume.

To run only the backend (no web frontend):

```bash
docker compose up backend
```

To stop everything and keep data:

```bash
docker compose down
```

To stop and wipe all data (database + model cache):

```bash
docker compose down -v
```

---

## 3. Mobile app (Android / iOS)

The Flutter mobile app is not containerised — it runs natively on the device.

### Android

```bash
cd hand_written_digitizer
flutter pub get

# Debug build pointing at a local backend
flutter run --dart-define=DIGITIZER_API_BASE_URL=http://10.0.2.2:8000
```

> `10.0.2.2` is the Android emulator's alias for the host machine's
> `localhost`. Use your machine's LAN IP (`192.168.x.x`) for a physical
> device on the same network.

Release APK:

```bash
flutter build apk --release \
    --dart-define=DIGITIZER_API_BASE_URL=https://api.yourdomain.com
```

### Windows desktop

```bash
flutter run -d windows \
    --dart-define=DIGITIZER_API_BASE_URL=http://localhost:8000
```

If `DIGITIZER_API_BASE_URL` is omitted the app defaults to
`http://10.0.2.2:8000` on Android and `http://127.0.0.1:8000` everywhere
else.

---

## 4. Backend only (without Docker)

```bash
cd BE_hand_written_digitizer

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# Install PyTorch CPU wheels first
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Copy and configure environment variables
cp ../.env.example .env   # then edit .env

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## 5. Environment variables reference

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `CLOUDINARY_CLOUD_NAME` | Yes | — | Cloudinary cloud name |
| `CLOUDINARY_API_KEY` | Yes | — | Cloudinary API key |
| `CLOUDINARY_API_SECRET` | Yes | — | Cloudinary API secret |
| `JWT_SECRET` | Yes | weak default | Secret used to sign auth tokens |
| `DB_USER` | No | — | MySQL username (leave empty for SQLite) |
| `DB_PASSWORD` | No | — | MySQL password |
| `DB_HOST` | No | — | MySQL host |
| `DB_PORT` | No | — | MySQL port |
| `DB_NAME` | No | — | MySQL database name |
| `SQLITE_PATH` | No | `digitizer.db` next to the package | Path of the SQLite file |
| `API_URL` | No | `http://localhost:8000` | Backend URL baked into the web build |
| `OCR_MIN_LINE_CONFIDENCE` | No | `0.40` | Minimum TrOCR confidence to accept a line |
| `OCR_MAX_NEW_TOKENS` | No | `128` | Maximum tokens the decoder generates per line |

---

## 6. Using MySQL instead of SQLite

Add a MySQL container to `docker-compose.yml`:

```yaml
  db:
    image: mysql:8
    environment:
      MYSQL_ROOT_PASSWORD: rootpass
      MYSQL_DATABASE: digitizer
      MYSQL_USER: app
      MYSQL_PASSWORD: apppass
    volumes:
      - mysql-data:/var/lib/mysql

volumes:
  mysql-data:
```

Then set in `.env`:

```
DB_USER=app
DB_PASSWORD=apppass
DB_HOST=db
DB_PORT=3306
DB_NAME=digitizer
```

And add `depends_on: [db]` to the `backend` service.

---

## 7. Deploying to a remote server

1. Copy the repository to your server.
2. Set `API_URL` in `.env` to the public URL of the backend
   (e.g. `https://api.yourdomain.com`).
3. Run `docker compose up --build -d`.
4. Point a reverse proxy (nginx, Caddy, Traefik) at ports 8000 and 80 and
   issue TLS certificates.

The web app URL is baked in at build time, so changing `API_URL` after the
image is built requires a rebuild (`docker compose build web`).
