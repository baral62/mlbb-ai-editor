from __future__ import annotations

from typing import Any, Dict, List
import cv2
import numpy as np


def compute_frame_metrics(prev_small: np.ndarray | None, curr_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Lightweight CPU-friendly OpenCV metrics on a 320x180 downscaled frame for Wanwan POV:
    - motion_score: normalized mean frame difference (0-1)
    - flash_score: sudden luminance jump / skill burst (0-1)
    - red_gold_ratio / cyan_energy: skill & weakness/crossbow FX saturation cues
    - combat_intensity: distinguishes enemy hero fights & Tiger Pace jumps from roaming/farming
    - jump_dx, jump_dy: dominant gameplay motion vector (Tiger Pace jump direction proxy)
    - wanwan_cx, wanwan_cy: normalized active focus position (0-1)
    - env_hist: compact 8-bin hue histogram of the map environment for transition matching
    """
    small = cv2.resize(curr_bgr, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    # Playfield ROI (exclude top announcer/score HUD and bottom skill/joystick HUD)
    play_hsv = hsv[26:152, 20:300]
    play_gray = gray[26:152, 20:300]

    edges = cv2.Canny(play_gray, 80, 180)
    edge_density = float(np.mean(edges > 0))

    hue = play_hsv[:, :, 0]
    sat = play_hsv[:, :, 1]
    val = play_hsv[:, :, 2]

    # Warm gold/red/orange FX (Swallow's Path, weakness procs, enemy HP bars, Crossbow of Tang)
    warm_mask = (((hue < 28) | (hue > 162)) & (sat > 115) & (val > 125))
    # Bright cyan/teal FX (Tiger Pace jumps, Needles in Flowers, skill trails)
    cyan_mask = ((hue >= 78) & (hue <= 110) & (sat > 110) & (val > 145))
    red_gold_ratio = float(np.mean(warm_mask))
    cyan_energy = float(np.mean(cyan_mask))

    # Compact 8-bin environment hue histogram (for smooth export transition matching)
    hist = cv2.calcHist([play_hsv], [0], None, [8], [0, 180]).flatten()
    hist_sum = float(np.sum(hist)) or 1.0
    env_hist = [round(float(x) / hist_sum, 4) for x in hist]

    motion_score = 0.0
    flash_score = 0.0
    jump_dx = 0.0
    jump_dy = 0.0
    wanwan_cx = 0.5
    wanwan_cy = 0.5

    if prev_small is not None:
        prev_play = cv2.cvtColor(prev_small[26:152, 20:300], cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(prev_play, play_gray)
        mean_diff = float(np.mean(diff))
        motion_score = min(1.0, mean_diff / 44.0)

        lum_jump = abs(float(np.mean(play_gray)) - float(np.mean(prev_play)))
        flash_score = min(1.0, lum_jump / 40.0)

        # Active motion centroid (proxy for Wanwan/fight focus & jump direction)
        active = (diff > 32).astype(np.uint8)
        m = cv2.moments(active)
        if m["m00"] > 120:
            ph, pw = active.shape[:2]
            cx = float(m["m10"] / m["m00"]) / max(1.0, float(pw))
            cy = float(m["m01"] / m["m00"]) / max(1.0, float(ph))
            wanwan_cx = round(cx, 3)
            wanwan_cy = round(cy, 3)
            jump_dx = round(cx - 0.5, 3)
            jump_dy = round(cy - 0.5, 3)

    # Hero combat has bursty skill FX + flashes + directional motion;
    # roaming has steady low-FX motion; ordinary minion farming has low FX & low flash.
    fx_energy = min(1.0, (red_gold_ratio * 6.5) + (cyan_energy * 8.0))
    combat_intensity = min(
        1.0,
        motion_score * 0.42 + flash_score * 0.25 + fx_energy * 0.33,
    )

    return {
        "small": small,
        "motion_score": round(motion_score, 4),
        "flash_score": round(flash_score, 4),
        "red_gold_ratio": round(red_gold_ratio, 4),
        "cyan_energy": round(cyan_energy, 4),
        "edge_density": round(edge_density, 4),
        "combat_intensity": round(combat_intensity, 4),
        "jump_dx": jump_dx,
        "jump_dy": jump_dy,
        "wanwan_cx": wanwan_cx,
        "wanwan_cy": wanwan_cy,
        "env_hist": env_hist,
    }


def compute_signature_similarity(sig_a: Dict[str, Any], sig_b: Dict[str, Any]) -> float:
    """
    Score visual continuity (0..1) between clip A's exit and clip B's entry
    based on Wanwan's jump direction, screen position, and map environment.
    """
    if not sig_a or not sig_b:
        return 0.5

    # 1. Jump direction alignment
    dx_a, dy_a = float(sig_a.get("jump_dx", 0.0)), float(sig_a.get("jump_dy", 0.0))
    dx_b, dy_b = float(sig_b.get("jump_dx", 0.0)), float(sig_b.get("jump_dy", 0.0))
    dir_dist = min(1.0, float(np.hypot(dx_a - dx_b, dy_a - dy_b)))
    dir_sim = 1.0 - dir_dist

    # 2. Screen position proximity
    cx_a, cy_a = float(sig_a.get("wanwan_cx", 0.5)), float(sig_a.get("wanwan_cy", 0.5))
    cx_b, cy_b = float(sig_b.get("wanwan_cx", 0.5)), float(sig_b.get("wanwan_cy", 0.5))
    pos_sim = 1.0 - min(1.0, float(np.hypot(cx_a - cx_b, cy_a - cy_b)))

    # 3. Environment histogram intersection
    ha: List[float] = sig_a.get("env_hist") or []
    hb: List[float] = sig_b.get("env_hist") or []
    if len(ha) == len(hb) and ha:
        env_sim = float(sum(min(x, y) for x, y in zip(ha, hb)))
    else:
        env_sim = 0.5

    return round(max(0.0, min(1.0, dir_sim * 0.35 + pos_sim * 0.30 + env_sim * 0.35)), 4)
