# Build React frontend
FROM node:22-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Runtime image (works on Hugging Face Spaces non-root uid=1000 & Docker Compose)
FROM python:3.12-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg tesseract-ocr tesseract-ocr-eng fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (uid 1000 required by Hugging Face Spaces)
RUN useradd -m -u 1000 user

COPY --chown=user backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r ./backend/requirements.txt

COPY --chown=user backend/ ./backend/
COPY --chown=user --from=frontend-build /app/frontend/dist ./frontend/dist

# Use writable /app/data directory (works for HF Spaces ephemeral storage & Compose volume)
ENV MLBB_DATA_DIR=/app/data \
    MLBB_MAX_UPLOAD_MB=500 \
    MLBB_CHUNK_SECONDS=120 \
    MLBB_SAMPLE_FPS=1.0 \
    PORT=7860

RUN mkdir -p /app/data/uploads /app/data/exports /app/data/thumbs /app/data/sfx /app/data/chunks /app/data/bgm \
    && chown -R user:user /app/data

USER user

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-7860}"]
