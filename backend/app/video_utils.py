from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .config import THUMB_DIR


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 30.0
    try:
        return round(float(Fraction(rate_str)), 3)
    except Exception:
        return 30.0


def probe_video(path: Path) -> Dict[str, Any]:
    """Extract real video/audio stream metadata with ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    raw = subprocess.check_output(cmd, text=True, timeout=30)
    data = json.loads(raw)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not vstream:
        raise ValueError("File does not contain a valid video stream.")

    duration = float(fmt.get("duration") or vstream.get("duration") or 0.0)
    width = int(vstream.get("width") or 0)
    height = int(vstream.get("height") or 0)
    fps = _parse_fps(vstream.get("avg_frame_rate") or vstream.get("r_frame_rate"))
    if fps <= 0 or fps > 240:
        fps = 30.0

    # Check rotation tags for mobile vertical recordings
    tags = vstream.get("tags") or {}
    rotate = str(tags.get("rotate", "0"))
    if rotate in ("90", "270", "-90"):
        width, height = height, width

    return {
        "duration": round(duration, 3),
        "width": width,
        "height": height,
        "fps": fps,
        "codec": vstream.get("codec_name", "unknown"),
        "audio_codec": astream.get("codec_name") if astream else None,
        "has_audio": astream is not None,
        "file_size_bytes": int(fmt.get("size") or path.stat().st_size),
        "format_name": fmt.get("format_name", ""),
    }


def extract_thumbnail(video_path: Path, timestamp: float, out_name: str, width: int = 480) -> Path:
    """Extract a crisp JPEG thumbnail at the given timestamp."""
    out_path = THUMB_DIR / f"{out_name}.jpg"
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{max(0.0, timestamp):.2f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-vf", f"scale={width}:-2",
        "-q:v", "4",
        str(out_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False)
    return out_path


def extract_audio_wav(video_path: Path, out_wav: Path, sample_rate: int = 16000) -> bool:
    """Extract mono PCM WAV for audio energy / optional Whisper analysis."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "wav",
        str(out_wav),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    return res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 100


def plan_chunks(duration: float, chunk_seconds: float) -> List[Tuple[float, float]]:
    """Split a long gameplay recording into overlapping timestamp chunks while preserving original timestamps."""
    if duration <= 0:
        return []
    if duration <= chunk_seconds:
        return [(0.0, duration)]
    chunks: List[Tuple[float, float]] = []
    overlap = 4.0  # preserve multi-kill banners crossing chunk boundaries
    cursor = 0.0
    while cursor < duration:
        end = min(duration, cursor + chunk_seconds)
        chunks.append((round(cursor, 2), round(end, 2)))
        if end >= duration:
            break
        cursor = max(cursor + 1.0, end - overlap)
    return chunks
