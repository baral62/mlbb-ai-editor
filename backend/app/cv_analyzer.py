from __future__ import annotations

from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


def compute_frame_metrics(prev_small: np.ndarray | None, curr_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Lightweight CPU-friendly OpenCV metrics on a downscaled frame:
    - motion_score: normalized mean frame difference (0-1)
    - flash_score: sudden luminance jump / warm kill-banner flash (0-1)
    - red_gold_ratio: banner/skill-effect saturation cue (0-1)
    - edge_density: UI/combat clutter density
    - hard_cut: True if frame differs sharply (used to detect already-edited videos)
    - hook_streak: experimental heuristic score for elongated straight projectile/chain motion
    """
    small = cv2.resize(curr_bgr, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    # Edge density
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.mean(edges > 0))

    # Warm red/gold banner or combat effect intensity in central area
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    hue = hsv[:, :, 0]
    warm_mask = (((hue < 28) | (hue > 162)) & (sat > 110) & (val > 120))
    cyan_mask = ((hue >= 80) & (hue <= 108) & (sat > 110) & (val > 150))
    red_gold_ratio = float(np.mean(warm_mask))
    cyan_energy = float(np.mean(cyan_mask))

    motion_score = 0.0
    flash_score = 0.0
    hard_cut = False
    hook_streak = 0.0
    displacement = 0.0

    if prev_small is not None:
        prev_gray = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(prev_gray, gray)
        mean_diff = float(np.mean(diff))
        motion_score = min(1.0, mean_diff / 48.0)

        # Sudden hard cut / transition detector
        if mean_diff > 58.0:
            hard_cut = True

        # Luminance jump (kill flash / ult explosion / edit flash)
        lum_jump = abs(float(np.mean(gray)) - float(np.mean(prev_gray)))
        flash_score = min(1.0, lum_jump / 45.0)

        # Experimental projectile/hook trajectory heuristic:
        # Mask out top announcer banner & bottom HUD bar so banner borders don't trigger false hooks
        _, m_mask = cv2.threshold(diff, 34, 255, cv2.THRESH_BINARY)
        mh = m_mask.shape[0]
        m_mask[: int(mh * 0.38), :] = 0
        m_mask[int(mh * 0.84) :, :] = 0
        lines = cv2.HoughLinesP(m_mask, 1, np.pi / 180, threshold=48, minLineLength=50, maxLineGap=10)
        if lines is not None and len(lines) > 0:
            lengths = []
            for ln in np.reshape(lines, (-1, 4))[:16]:
                x1, y1, x2, y2 = ln
                lengths.append(float(np.hypot(x2 - x1, y2 - y1)))
            max_len = max(lengths)
            if 55 <= max_len <= 220:
                hook_streak = min(1.0, (max_len - 50.0) / 100.0)
                if cyan_energy > 0.012:
                    hook_streak = min(1.0, hook_streak + 0.18)

        # Rough foreground centroid shift between frames (enemy displacement proxy)
        moments_prev = cv2.moments((diff > 45).astype(np.uint8))
        if moments_prev["m00"] > 250:
            displacement = min(1.0, float(moments_prev["m00"]) / 14000.0)

    return {
        "small": small,
        "motion_score": round(motion_score, 4),
        "flash_score": round(flash_score, 4),
        "red_gold_ratio": round(red_gold_ratio, 4),
        "cyan_energy": round(cyan_energy, 4),
        "edge_density": round(edge_density, 4),
        "hard_cut": hard_cut,
        "hook_streak": round(hook_streak, 4),
        "displacement": round(displacement, 4),
        "luma": round(float(np.mean(gray)), 2),
    }


def detect_idle_segments(samples: List[Dict[str, Any]], threshold: float = 0.09, min_duration: float = 8.0) -> List[Tuple[float, float]]:
    """Find long boring/idle intervals with low motion and no combat intensity."""
    idle: List[Tuple[float, float]] = []
    start: float | None = None
    last_t = 0.0
    for s in samples:
        t = s["t"]
        energy = s["motion_score"] * 0.65 + s["flash_score"] * 0.35
        if energy < threshold:
            if start is None:
                start = t
        else:
            if start is not None and (t - start) >= min_duration:
                idle.append((round(start, 2), round(t, 2)))
            start = None
        last_t = t
    if start is not None and (last_t - start) >= min_duration:
        idle.append((round(start, 2), round(last_t, 2)))
    return idle


def estimate_already_edited(samples: List[Dict[str, Any]], duration: float) -> float:
    """
    Estimate likelihood (0..1) that an uploaded clip was already edited
    (frequent hard cuts, flashes, or rapid transitions).
    """
    if not samples or duration <= 0:
        return 0.0
    hard_cuts = sum(1 for s in samples if s.get("hard_cut"))
    flash_spikes = sum(1 for s in samples if s.get("flash_score", 0) > 0.55)
    cuts_per_min = hard_cuts / max(0.25, duration / 60.0)
    flashes_per_min = flash_spikes / max(0.25, duration / 60.0)
    score = min(1.0, (cuts_per_min / 14.0) * 0.65 + (flashes_per_min / 12.0) * 0.35)
    return round(score, 2)
