"""
Generate a realistic synthetic MLBB-style gameplay test video (1280x720, 30fps, 36s, H.264 + AAC)
for end-to-end testing of OCR announcement detection, motion/flash analysis, hook heuristic,
audio spike detection, chronological story editing, and FFmpeg exports.
"""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4 = OUT_DIR / "sample_franco_gameplay.mp4"

W, H = 1280, 720
FPS = 30
DURATION = 36
TOTAL_FRAMES = FPS * DURATION
SR = 44100

EVENTS = [
    (0.5, 3.0, "FRANCO", (240, 180, 40), False),
    (5.5, 8.2, "FIRST BLOOD", (60, 60, 235), True),
    (11.5, 13.8, "IRON HOOK", (235, 200, 40), True),
    (15.2, 17.5, "DOUBLE KILL", (40, 140, 245), True),
    (21.5, 24.2, "MANIAC", (50, 110, 250), True),
    (26.5, 29.2, "SAVAGE", (30, 190, 255), True),
    (31.0, 33.4, "VICTORY", (80, 215, 140), False),
    (33.6, 35.9, "SCOREBOARD MVP", (220, 220, 220), False),
]


def _make_audio(wav_path: Path) -> None:
    t = np.linspace(0, DURATION, int(SR * DURATION), endpoint=False)
    # Soft ambient bed
    sig = 0.04 * np.sin(2 * np.pi * 110 * t) + 0.02 * np.sin(2 * np.pi * 165 * t)
    rng = np.random.default_rng(42)
    # Add announcer/combat energy bursts at event timestamps
    for start, end, label, _, loud in EVENTS:
        if not loud:
            continue
        i0 = int(start * SR)
        i1 = int(min(DURATION, start + 1.2) * SR)
        env = np.hanning(max(2, i1 - i0))
        burst = (
            0.55 * np.sin(2 * np.pi * np.linspace(220, 90, i1 - i0) * np.linspace(0, 1.2, i1 - i0))
            + 0.25 * rng.normal(0, 1, i1 - i0)
        ) * env
        sig[i0:i1] += burst
    pcm = (np.clip(sig, -0.95, 0.95) * 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def generate(out_path: Path = OUT_MP4) -> Path:
    tmp_avi = out_path.with_suffix(".tmp.mp4")
    tmp_wav = out_path.with_suffix(".tmp.wav")
    _make_audio(tmp_wav)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_avi), fourcc, FPS, (W, H))

    for idx in range(TOTAL_FRAMES):
        t = idx / FPS
        # Base dark jungle lane surface
        frame = np.full((H, W, 3), (26, 36, 28), dtype=np.uint8)
        # Diagonal mid lane
        cv2.line(frame, (0, H - 60), (W, 60), (54, 62, 52), 140)
        # Minimap frame (top-left)
        cv2.rectangle(frame, (24, 24), (170, 170), (18, 22, 26), -1)
        cv2.rectangle(frame, (24, 24), (170, 170), (95, 110, 120), 2)
        # Simple HUD bar (bottom)
        cv2.rectangle(frame, (360, H - 72), (920, H - 18), (18, 22, 28), -1)
        cv2.putText(frame, f"TIME {int(t//60):02d}:{int(t%60):02d}", (580, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 230, 235), 2)

        # Moving hero & enemy tokens
        hx = int(280 + 260 * np.sin(t * 0.9) + (180 if 11 <= t <= 29 else 0))
        hy = int(420 + 90 * np.cos(t * 1.1))
        cv2.circle(frame, (hx, hy), 32, (235, 180, 50), -1)
        cv2.circle(frame, (hx + 140, hy - 40), 28, (60, 60, 220), -1)

        # Hook chain streak animation during 11.2..13.5s
        if 11.2 <= t <= 13.5:
            prog = (t - 11.2) / 2.3
            tx = int(hx + 340 * np.sin(prog * np.pi))
            cv2.line(frame, (hx, hy), (tx, hy - 65), (255, 240, 120), 10)

        # Render active MLBB-style announcement banner
        for start, end, label, bgr, loud in EVENTS:
            if start <= t <= end:
                # Subtle combat flash on peak entry
                if loud and (t - start) < 0.25:
                    frame = cv2.convertScaleAbs(frame, alpha=1.22, beta=26)
                # Dark high-contrast banner background in upper-center ROI
                bx1, by1, bx2, by2 = 220, 96, 1060, 236
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (10, 12, 16), -1)
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), bgr, 4)
                font_scale = 2.0 if len(label) <= 12 else 1.5
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, font_scale, 4)
                cv2.putText(
                    frame, label,
                    ((W - tw) // 2, by1 + (by2 - by1 + th) // 2),
                    cv2.FONT_HERSHEY_DUPLEX, font_scale, (255, 255, 255), 4, cv2.LINE_AA,
                )
                break

        writer.write(frame)

    writer.release()

    # Mux H.264 + AAC MP4 with FFmpeg
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(tmp_avi),
            "-i", str(tmp_wav),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", "-movflags", "+faststart",
            str(out_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    tmp_avi.unlink(missing_ok=True)
    tmp_wav.unlink(missing_ok=True)
    return out_path


if __name__ == "__main__":
    p = generate()
    print(f"Generated sample video: {p} ({p.stat().st_size} bytes)")
