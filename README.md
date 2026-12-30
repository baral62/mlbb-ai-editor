---
title: MLBB AI Auto Editor
emoji: ⚡
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Mobile Legends AI gameplay highlight editor
---

# MLBB AI Auto Editor

A mobile-friendly web application that analyzes Mobile Legends: Bang Bang gameplay recordings, detects highlights with OCR/CV/audio analysis, generates chronological storytelling timelines, applies FFmpeg video/audio effects, runs AI Quality Control, and exports YouTube (16:9), Shorts (9:16), individual highlight clips (ZIP), and compilations.

---

## Honest Capability Matrix

Built on CPU-only Linux (4 vCPUs, 15 GiB RAM, 85 GB free disk, no GPU). Below is the exact status of every requested capability:

| Capability | Status | Details |
|---|---|---|
| Video upload (MP4, MOV, MKV) & metadata probe | **Implemented** | Streaming upload with progress bar, `ffprobe` validation, HTTP Range video streaming for mobile scrubbing. |
| Chunked long-video processing (10–30 min) | **Implemented** | Splits long recordings into overlapping timestamp-preserving chunks (`MLBB_CHUNK_SECONDS=120`) with dynamic sampling FPS. |
| Announcement OCR (First Blood, Double–Savage, Wipeout, Killing Spree, Legendary, Turtle/Lord, Tower, Victory/Defeat, Scoreboard) | **Implemented** | Tesseract 5 with upper-center/center ROI cropping, multi-threshold preprocessing, and fuzzy phrase matching. |
| Combat, motion, flash, idle & already-edited detection | **Implemented** | OpenCV frame differencing, luminance flash detection, warm/cyan energy ratios, idle-segment finder, and hard-cut frequency detector. |
| Hook trajectory / multi-enemy hook detection | **Experimental** | Uses OpenCV `HoughLinesP` moving-streak & centroid-displacement heuristics. Not a fine-tuned MLBB object detector—clearly labeled `Heuristic` in the UI. |
| Spoken announcer STT (Whisper) | **Needs Infra / Optional** | Offline RMS/spectral energy spike detector is active out of the box. Install `faster-whisper` or `whisper` (GPU recommended) to auto-enable spoken announcer transcription. |
| Exact player hero & scoreboard parsing | **Experimental** | Scans intro/edge/scoreboard frames with OCR against a 60+ hero roster. Visual portrait embeddings require a labeled MLBB dataset + GPU. |
| Chronological storytelling timeline | **Implemented** | Teaser (strongest moment) → Intro → chronological body (Early, First Blood, Objectives, Mid, Hooks/Outplays, Multi-Kills, Late) → Victory/Defeat → Scoreboard → Outro. |
| Automatic FFmpeg editing | **Implemented** | Zoom in/out, slow motion, instant replay, freeze frames, shake/flash transitions, event title overlays, procedural SFX, original audio preservation, optional BGM mixing, already-edited FX safeguard. |
| Hero-based editing profiles | **Implemented** | Auto-suggest + manual selection for **Franco**, **Wanwan**, **Assassin**, **Marksman**, and **Tank**. |
| Multi-format exports & honest FPS/res labeling | **Implemented** | 16:9 YouTube, 9:16 Shorts, individual highlight clips ZIP, Hook/Savage/Maniac/Wipeout compilations. Never silently upscales or claims 60 FPS on a 30 FPS source without explicit opt-in and visible warning badges. |
| AI Quality Control & Final Editing Report | **Implemented** | Checks missing key kills, timestamp bounds, duplicate overlaps, effect density, chronological order, audio/transition smoothness, and A/V sync. |
| Mobile-friendly 8-screen dark gaming UI | **Implemented** | Upload, Analysis Progress, Highlights, Preview, Editable Timeline, Settings, Export, and History with bottom thumb navigation. |

---

## Architecture

- **Frontend**: React + Vite + Vanilla CSS (`frontend/`), built into `frontend/dist` and served by FastAPI.
- **Backend**: Python 3.12 + FastAPI (`backend/app/main.py`) with background `ThreadPoolExecutor` jobs and SQLite (WAL) persistence (`data/mlbb_editor.db`).
- **Analysis Pipeline**:
  - `video_utils.py`: `ffprobe` metadata, thumbnail generation, WAV audio extraction, timestamp-preserving chunk planner.
  - `ocr_engine.py`: Tesseract 5 ROI banner OCR + hero keyword matcher.
  - `cv_analyzer.py`: OpenCV combat/motion/flash/idle/already-edited/hook-streak heuristics.
  - `audio_analyzer.py`: NumPy RMS/spike announcer energy analyzer + optional `faster-whisper` / `whisper` hook.
  - `analyzer.py`: Fuses OCR + CV + audio + heuristics, merges duplicates and hook→kill chains, computes 0–100 excitement scores.
- **Editing & QC Pipeline**:
  - `timeline.py`: Chronological story builder with hero-profile weighting and already-edited FX dampening.
  - `sfx.py`: Procedural WAV sound effects (impact, whoosh, hook clang, bass drop, chime, victory chord).
  - `editor.py`: FFmpeg segment renderer, replay builder, overlay/SFX/BGM mixer, and multi-preset exporter.
  - `qc.py`: Automated Quality Control checks & final report.

---

## Quick Start (Local)

```bash
# 1. Install system tools (Ubuntu/Debian)
sudo apt-get update && sudo apt-get install -y ffmpeg tesseract-ocr tesseract-ocr-eng fonts-dejavu-core

# 2. Install Python dependencies
pip install -r backend/requirements.txt

# 3. Build frontend
cd frontend && npm install && npm run build && cd ..

# 4. Run full stack (API + built mobile web UI) on port 8000
uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` (or your server's LAN/HTTPS URL from your phone).

## Docker Deployment

```bash
docker compose up --build -d
```

For production mobile access over the internet:
- Place behind a reverse proxy with HTTPS (Caddy, Nginx, or Cloudflare Tunnel) and increase `client_max_body_size` to `2G` for long gameplay uploads.
- Mount persistent storage for `/app/data`.
- To enable full spoken announcer transcription, add `faster-whisper` to `backend/requirements.txt` and provision a GPU worker (recommended for 10–30 min matches).

## Testing

```bash
python3 backend/scripts/generate_sample.py
pytest backend/tests/test_pipeline.py -v -s
```
