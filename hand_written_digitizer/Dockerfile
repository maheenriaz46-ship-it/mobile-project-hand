# ── Stage 1: build Flutter web ───────────────────────────────────────────────
FROM ghcr.io/cirruslabs/flutter:stable AS builder

WORKDIR /app

# Resolve dependencies before copying source so this layer is cached on
# pubspec-only changes.
COPY pubspec.yaml pubspec.lock ./
RUN flutter pub get

COPY . .

# API_URL is baked into the compiled JS at build time.
# Pass your backend's public address here, e.g.:
#   docker build --build-arg API_URL=https://api.example.com ...
ARG API_URL=http://localhost:8000
RUN flutter build web --release \
        --dart-define=DIGITIZER_API_BASE_URL=$API_URL

# ── Stage 2: serve with nginx ─────────────────────────────────────────────────
FROM nginx:alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/build/web /usr/share/nginx/html

EXPOSE 80
