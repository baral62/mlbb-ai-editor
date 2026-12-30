from __future__ import annotations

import wave
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from .ocr_engine import EVENT_PATTERNS, _clean_text


def analyze_audio_energy(wav_path: Path, window_sec: float = 0.5) -> List[Dict[str, Any]]:
    """
    Analyze extracted mono WAV to compute normalized RMS loudness & onset spikes per window.
    Works completely offline on CPU with zero paid APIs.
    """
    if not wav_path.exists():
        return []
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
            sampwidth = wf.getsampwidth()
    except Exception:
        return []

    if sampwidth != 2 or not raw:
        return []

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    win = max(1, int(sr * window_sec))
    n_win = len(samples) // win
    if n_win == 0:
        return []

    trimmed = samples[: n_win * win].reshape(n_win, win)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)
    peak = float(np.percentile(rms, 98)) if len(rms) > 4 else float(np.max(rms))
    norm_rms = np.clip(rms / max(0.05, peak), 0.0, 1.0)

    # Spike score relative to median baseline (catches announcer shouts & explosions)
    baseline = float(np.median(norm_rms))
    events: List[Dict[str, Any]] = []
    for i in range(n_win):
        t = round(i * window_sec, 2)
        val = float(norm_rms[i])
        delta = val - baseline
        events.append({
            "t": t,
            "rms": round(val, 4),
            "spike": round(max(0.0, min(1.0, delta * 1.8)), 4),
        })
    return events


def try_whisper_announcer_scan(wav_path: Path) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Optional spoken announcer recognition.
    Auto-activates only if `faster_whisper` or `whisper` is installed locally.
    Otherwise cleanly returns ('spectral-energy-fallback', []).
    """
    segments_out: List[Dict[str, Any]] = []
    engine = "spectral-energy-fallback"

    try:
        from faster_whisper import WhisperModel  # type: ignore

        engine = "faster-whisper"
        model = WhisperModel("tiny", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(str(wav_path), language="en", vad_filter=True)
        for seg in segments:
            cleaned = _clean_text(seg.text)
            for event_type, label, category, phrases in EVENT_PATTERNS:
                if any(p in cleaned for p in phrases):
                    segments_out.append({
                        "start": round(float(seg.start), 2),
                        "end": round(float(seg.end), 2),
                        "text": cleaned,
                        "event_type": event_type,
                        "label": label,
                        "category": category,
                        "confidence": 0.82,
                    })
                    break
        return engine, segments_out
    except ImportError:
        pass
    except Exception:
        return "faster-whisper-error", []

    try:
        import whisper  # type: ignore

        engine = "whisper"
        model = whisper.load_model("tiny")
        res = model.transcribe(str(wav_path), language="en")
        for seg in res.get("segments", []):
            cleaned = _clean_text(seg.get("text", ""))
            for event_type, label, category, phrases in EVENT_PATTERNS:
                if any(p in cleaned for p in phrases):
                    segments_out.append({
                        "start": round(float(seg["start"]), 2),
                        "end": round(float(seg["end"]), 2),
                        "text": cleaned,
                        "event_type": event_type,
                        "label": label,
                        "category": category,
                        "confidence": 0.8,
                    })
                    break
        return engine, segments_out
    except ImportError:
        return "spectral-energy-fallback", []
    except Exception:
        return "whisper-error", []
