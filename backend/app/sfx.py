from __future__ import annotations

import wave
from pathlib import Path
from typing import Dict
import numpy as np

from .config import SFX_DIR

SR = 44100


def _write_wav(path: Path, samples: np.ndarray) -> None:
    clipped = np.clip(samples, -0.95, 0.95)
    pcm = (clipped * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def ensure_sfx_assets() -> Dict[str, Path]:
    """Generate clean procedural esports SFX WAV assets using NumPy (no copyrighted files)."""
    assets: Dict[str, Path] = {}

    # 1. Impact punch (kills)
    p = SFX_DIR / "impact.wav"
    if not p.exists():
        t = np.linspace(0, 0.55, int(SR * 0.55), endpoint=False)
        freq = 160 * np.exp(-t * 9) + 38
        sig = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * 6.5)
        noise = np.random.default_rng(1).normal(0, 0.3, len(t)) * np.exp(-t * 28)
        _write_wav(p, (sig * 0.8 + noise * 0.5))
    assets["impact"] = p

    # 2. Whoosh (transitions / dashes)
    p = SFX_DIR / "whoosh.wav"
    if not p.exists():
        t = np.linspace(0, 0.45, int(SR * 0.45), endpoint=False)
        env = np.sin(np.pi * t / 0.45) ** 1.8
        rng = np.random.default_rng(2)
        n = rng.normal(0, 1, len(t))
        # simple moving bandpass smoothing
        kernel = np.hanning(31)
        kernel /= kernel.sum()
        smooth = np.convolve(n, kernel, mode="same")
        tone = np.sin(2 * np.pi * (180 + 520 * (t / 0.45)) * t) * 0.25
        _write_wav(p, (smooth * 0.9 + tone) * env * 0.7)
    assets["whoosh"] = p

    # 3. Metallic Hook clang
    p = SFX_DIR / "hook.wav"
    if not p.exists():
        t = np.linspace(0, 0.5, int(SR * 0.5), endpoint=False)
        s = (
            np.sin(2 * np.pi * 620 * t) * 0.4
            + np.sin(2 * np.pi * 1180 * t) * 0.3
            + np.sin(2 * np.pi * 1790 * t) * 0.2
            + np.sin(2 * np.pi * 92 * t) * 0.35
        )
        env = np.exp(-t * 10)
        _write_wav(p, s * env * 0.8)
    assets["hook"] = p

    # 4. Bass drop (Savage / Maniac / Wipeout / Lord)
    p = SFX_DIR / "bass.wav"
    if not p.exists():
        t = np.linspace(0, 0.9, int(SR * 0.9), endpoint=False)
        freq = 125 * np.exp(-t * 3.8) + 34
        sig = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * 3.0)
        _write_wav(p, np.tanh(sig * 1.6) * 0.85)
    assets["bass"] = p

    # 5. Replay chime
    p = SFX_DIR / "chime.wav"
    if not p.exists():
        t = np.linspace(0, 0.6, int(SR * 0.6), endpoint=False)
        s = np.sin(2 * np.pi * 587.33 * t) * np.exp(-t * 5) + np.sin(2 * np.pi * 880 * t) * np.exp(-t * 6) * 0.6
        _write_wav(p, s * 0.5)
    assets["chime"] = p

    # 6. Victory fanfare chord
    p = SFX_DIR / "victory.wav"
    if not p.exists():
        t = np.linspace(0, 1.3, int(SR * 1.3), endpoint=False)
        env = np.minimum(1.0, t / 0.05) * np.exp(-t * 1.8)
        chord = (
            np.sin(2 * np.pi * 261.63 * t) * 0.35
            + np.sin(2 * np.pi * 329.63 * t) * 0.3
            + np.sin(2 * np.pi * 392.00 * t) * 0.3
            + np.sin(2 * np.pi * 523.25 * t) * 0.25
        )
        _write_wav(p, chord * env * 0.75)
    assets["victory"] = p

    return assets
