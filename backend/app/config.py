from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(os.environ.get("MLBB_DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
EXPORT_DIR = DATA_DIR / "exports"
THUMB_DIR = DATA_DIR / "thumbs"
SFX_DIR = DATA_DIR / "sfx"
CHUNK_DIR = DATA_DIR / "chunks"
BGM_DIR = DATA_DIR / "bgm"
DB_PATH = DATA_DIR / "mlbb_editor.db"

for _d in (DATA_DIR, UPLOAD_DIR, EXPORT_DIR, THUMB_DIR, SFX_DIR, CHUNK_DIR, BGM_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv"}
SUPPORTED_BGM_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".aac"}
MAX_UPLOAD_BYTES = int(os.environ.get("MLBB_MAX_UPLOAD_MB", "1500")) * 1024 * 1024  # 1.5 GB default
CHUNK_DURATION_SECONDS = int(os.environ.get("MLBB_CHUNK_SECONDS", "120"))  # 2-minute chunks for long recordings
ANALYSIS_SAMPLE_FPS = float(os.environ.get("MLBB_SAMPLE_FPS", "1.0"))  # 1 FPS default for CPU efficiency
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
if not Path(FONT_PATH).exists():
    FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _check_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def _get_version(cmd: list[str]) -> str | None:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=5)
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def probe_capabilities() -> Dict[str, Any]:
    """Inspect real host capabilities honestly without overclaiming."""
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    tesseract_path = shutil.which("tesseract")
    has_nvidia = shutil.which("nvidia-smi") is not None
    gpu_info = None
    if has_nvidia:
        gpu_info = _get_version(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])

    disk = shutil.disk_usage(DATA_DIR)
    has_whisper = _check_module("faster_whisper") or _check_module("whisper")
    has_paddle = _check_module("paddleocr")
    has_cv2 = _check_module("cv2")
    has_pytesseract = _check_module("pytesseract") and bool(tesseract_path)
    has_scipy = _check_module("scipy")

    return {
        "cpu_cores": os.cpu_count() or 1,
        "gpu_available": bool(gpu_info),
        "gpu_info": gpu_info or "CPU-only environment",
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        "disk_total_gb": round(disk.total / (1024 ** 3), 2),
        "ffmpeg": bool(ffmpeg_path),
        "ffmpeg_version": _get_version(["ffmpeg", "-version"]) if ffmpeg_path else None,
        "ffprobe": bool(ffprobe_path),
        "tesseract": bool(tesseract_path),
        "tesseract_version": _get_version(["tesseract", "--version"]) if tesseract_path else None,
        "opencv": has_cv2,
        "ocr_engine": "paddleocr" if has_paddle else ("tesseract" if has_pytesseract else "unavailable"),
        "audio_stt_engine": "faster-whisper" if _check_module("faster_whisper") else (
            "whisper" if _check_module("whisper") else "spectral-energy-fallback"
        ),
        "whisper_installed": has_whisper,
        "paddleocr_installed": has_paddle,
        "scipy": has_scipy,
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "chunk_duration_seconds": CHUNK_DURATION_SECONDS,
        "sample_fps": ANALYSIS_SAMPLE_FPS,
        "feature_matrix": [
            {
                "feature": "Video upload (MP4/MOV/MKV) & metadata probe",
                "status": "implemented",
                "notes": "Chunked streaming upload with Range preview & ffprobe validation.",
            },
            {
                "feature": "Announcement OCR (First Blood, Double–Savage, Wipeout, Victory/Defeat)",
                "status": "implemented",
                "notes": "Tesseract 5 with banner ROI cropping, HSV/contrast preprocessing & fuzzy matching.",
            },
            {
                "feature": "Combat, motion, idle & already-edited detection",
                "status": "implemented",
                "notes": "OpenCV frame differencing, color-flash spikes, scene-cut density & edge/motion curves.",
            },
            {
                "feature": "Hook trajectory & multi-enemy hook analysis",
                "status": "experimental",
                "notes": "Heuristic linear projectile/displacement detector via OpenCV optical flow & contour streaks; not a fine-tuned MLBB object detector.",
            },
            {
                "feature": "Announcer speech recognition (Whisper STT)",
                "status": "implemented" if has_whisper else "needs_infra",
                "notes": "Audio RMS/spectral announcer cue detector is active. Install faster-whisper/whisper (+ GPU recommended) for full spoken announcer transcription.",
            },
            {
                "feature": "Player hero & exact scoreboard recognition",
                "status": "experimental",
                "notes": "OCR scans intro/hero-select/scoreboard frames against hero roster keywords. Visual portrait embeddings need a labeled MLBB dataset + GPU.",
            },
            {
                "feature": "Chronological storytelling timeline & FFmpeg auto-editing",
                "status": "implemented",
                "notes": "Teaser, intro, chronological acts, slow-mo, zoom, instant replay, freeze frame, transitions, SFX, overlays, optional BGM & audio ducking.",
            },
            {
                "feature": "Multi-format exports (16:9, 9:16 Shorts, individual & compilations)",
                "status": "implemented",
                "notes": "Honest FPS/resolution labeling; never claims native 60 FPS if source is 30 FPS.",
            },
            {
                "feature": "AI Quality Control & editing report",
                "status": "implemented",
                "notes": "Checks duplicates, overlap, effect density, audio jumps, order, missing high-confidence kills & A/V sync.",
            },
        ],
    }
