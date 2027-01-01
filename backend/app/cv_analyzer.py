from __future__ import annotations

from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


def detect_enemy_hero_hp_bars(frame_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Full-resolution playfield crop detector for MLBB enemy hero red HP bars.
    Optimized for 1920x1080 (and mobile ultrawide like 2000x923) WITHOUT resizing
    the entire frame to 320x180.

    Handles:
    - Screen-edge enemy heroes (wide playfield crop y: 10%..86%, x: 8%..92%,
      explicitly masking out top-left minimap and bottom-right skill buttons)
    - Partial / low-HP enemy hero bars (checks dark hero HP frame width even when red fill shrinks)

    Excludes:
    - Minions (too narrow / thin, no wide hero HP frame)
    - Jungle creeps, Turtle, and Lord HP bars (wide boss bar or top-center boss HUD)
    - Red skill flashes / overlays (lack horizontal bar aspect & dark HP frame border)
    """
    h, w = frame_bgr.shape[:2]
    y0, y1 = int(h * 0.10), int(h * 0.86)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return {"enemy_hero_count": 0, "total_enemy_hp_pixels": 0, "bars": []}

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Saturated MLBB enemy hero HP red (wraps around 0/180 in OpenCV HSV)
    red_mask = (((hue <= 8) | (hue >= 170)) & (sat >= 115) & (val >= 100)).astype(np.uint8) * 255

    # Mask out top-left minimap (x < 21%, y < 32%) and bottom-right skill/K.O. HUD (x > 65%, y > 68%)
    rh, rw = roi.shape[:2]
    mm_x = max(0, int(w * 0.21) - x0)
    mm_y = max(0, int(h * 0.32) - y0)
    if mm_x > 0 and mm_y > 0:
        red_mask[:mm_y, :mm_x] = 0
    sk_x = max(0, int(w * 0.65) - x0)
    sk_y = max(0, int(h * 0.68) - y0)
    if sk_x < rw and sk_y < rh:
        red_mask[sk_y:, sk_x:] = 0

    # Horizontal morphological close bridges the thin black HP-bar segment dividers
    close_w = max(5, int(round(w * 0.004)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, 2))
    closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    # Full-bar and partial-bar geometry bounds (relative to native frame size)
    min_bw_full = max(42, int(w * 0.036))     # standard enemy hero bar
    min_bw_partial = max(24, int(w * 0.020))  # low-HP partial bar (requires wide dark hero frame)
    max_bw = int(w * 0.125)                   # excludes wide Turtle/Lord/boss bars
    min_bh = max(6, int(h * 0.007))
    max_bh = max(24, int(h * 0.026))

    bars: List[Tuple[int, int, int, int, int]] = []
    uncertain_bars: List[Tuple[int, int, int, int, int]] = []

    badge_w = max(16, int(w * 0.016))
    badge_h = max(16, int(h * 0.030))

    for lbl in range(1, num_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])

        if bw < min_bw_partial or bw > max_bw or bh < min_bh or bh > max_bh:
            continue
        fill_ratio = area / max(1.0, float(bw * bh))
        if fill_ratio < 0.45:
            continue

        aspect = bw / max(1.0, float(bh))
        is_partial = bw < min_bw_full
        if not is_partial and (aspect < 3.6 or aspect > 22.0):
            continue
        if is_partial and (aspect < 1.8 or aspect > 12.0):
            continue

        # Verify dark HP-bar frame / hero level badge around the bar
        pad_y0 = max(0, by - 4)
        pad_y1 = min(rh, by + bh + 4)
        pad_x0 = max(0, bx - max(12, int(w * 0.015)))
        # For partial low-HP bars, the empty dark bar extends to the right up to hero bar width
        right_ext = int(w * 0.055) if is_partial else 4
        pad_x1 = min(rw, bx + bw + right_ext)
        border_val = val[pad_y0:pad_y1, pad_x0:pad_x1]
        dark_ratio = float(np.mean(border_val < 75))
        if dark_ratio < (0.22 if is_partial else 0.12):
            continue

        red_px = int(np.count_nonzero(red_mask[by : by + bh, bx : bx + bw]))
        abs_x = x0 + bx
        abs_y = y0 + by

        # Structural enemy-hero validation (replaces unstructured dark/white pixel ratios):
        # 1) Centered bright level digit inside a dark badge core/ring to the left of the bar
        cy = abs_y + bh // 2
        bx0 = max(0, abs_x - badge_w)
        bx1 = max(bx0 + 1, abs_x)
        by0 = max(0, cy - badge_h // 2)
        by1 = min(h, cy + badge_h // 2)
        badge_patch = frame_bgr[by0:by1, bx0:bx1]
        has_centered_badge = False
        if badge_patch.size > 0:
            b_hsv = cv2.cvtColor(badge_patch, cv2.COLOR_BGR2HSV)
            b_val = b_hsv[:, :, 2]
            b_sat = b_hsv[:, :, 1]
            ph, pw = b_val.shape[:2]
            inner_v = b_val[int(ph * 0.20) : max(int(ph * 0.20) + 1, int(ph * 0.80)),
                            int(pw * 0.20) : max(int(pw * 0.20) + 1, int(pw * 0.80))]
            inner_s = b_sat[int(ph * 0.20) : max(int(ph * 0.20) + 1, int(ph * 0.80)),
                            int(pw * 0.20) : max(int(pw * 0.20) + 1, int(pw * 0.80))]
            b_dark = float(np.mean(b_val < 75))
            inner_white = float(np.mean((inner_v >= 150) & (inner_s <= 110)))
            b_std = float(np.std(b_val))
            has_centered_badge = (b_dark >= 0.18) and (inner_white >= 0.04) and (b_std >= 35.0)

        # 2) Player-name text directly above the HP bar (inset 2px from badge_patch; requires horizontal span)
        ny0 = max(0, abs_y - max(14, int(h * 0.026)))
        ny1 = max(ny0 + 1, abs_y - max(2, int(h * 0.002)))
        nx0 = min(w - 1, abs_x + 2)
        nx1 = min(w, abs_x + bw)
        name_patch = frame_bgr[ny0:ny1, nx0:nx1] if nx1 > nx0 else frame_bgr[0:0, 0:0]
        has_player_name = False
        if name_patch.size > 0:
            n_hsv = cv2.cvtColor(name_patch, cv2.COLOR_BGR2HSV)
            n_val = n_hsv[:, :, 2]
            n_sat = n_hsv[:, :, 1]
            white_mask = (n_val >= 145) & (n_sat <= 95)
            name_white = float(np.mean(white_mask))
            name_std = float(np.std(n_val))
            white_cols = np.flatnonzero(np.any(white_mask, axis=0))
            horiz_span = int(white_cols[-1] - white_cols[0]) if len(white_cols) >= 2 else 0
            has_player_name = (
                (0.03 <= name_white <= 0.72)
                and (name_std >= 28.0)
                and (len(white_cols) >= 2)
                and (horiz_span >= max(16, int(bw * 0.30)))
            )

        # 3) Internal vertical 1000-HP tick segmentation inside the top half of the red bar
        # Require >= 2 dark tick valleys separated by realistic block spacing (>= max(6, bw // 10) px)
        bar_patch = frame_bgr[abs_y : min(h, abs_y + bh), abs_x : min(w, abs_x + bw)]
        has_hp_ticks = False
        if bar_patch.size > 0 and bw >= 20:
            bar_v = cv2.cvtColor(bar_patch, cv2.COLOR_BGR2HSV)[:, :, 2]
            col_min = np.min(bar_v[: max(2, bh // 2), :], axis=0)
            is_dark_col = col_min < 95
            tick_xs = np.flatnonzero(is_dark_col[1:] & (~is_dark_col[:-1])) + 1
            min_tick_gap = max(6, bw // 10)
            spaced_ticks = 0
            last_tx = -min_tick_gap - 1
            for tx in tick_xs:
                if int(tx) - last_tx >= min_tick_gap:
                    spaced_ticks += 1
                    last_tx = int(tx)
            has_hp_ticks = spaced_ticks >= 2

        # Require reliable centered badge PLUS either player-name evidence or HP-tick segmentation.
        # Bars without sufficient structural evidence go to uncertain_bars (never enemy_hero_count).
        if has_centered_badge and (has_player_name or has_hp_ticks):
            bars.append((abs_x, abs_y, bw, bh, red_px))
        else:
            uncertain_bars.append((abs_x, abs_y, bw, bh, red_px))

    return {
        "enemy_hero_count": len(bars),
        "uncertain_bar_count": len(uncertain_bars),
        "total_enemy_hp_pixels": sum(b[4] for b in bars),
        "bars": bars,
        "uncertain_bars": uncertain_bars,
    }


def _measure_player_hp_pixels(frame_bgr: np.ndarray) -> int:
    """
    Measure green player HP bar pixels near screen center (Wanwan POV) using
    horizontal HP-bar-shaped contour detection so grass, jungle foliage, and
    green skill effects cannot inflate the measurement.
    """
    h, w = frame_bgr.shape[:2]
    crop = frame_bgr[int(h * 0.36) : int(h * 0.54), int(w * 0.43) : int(w * 0.57)]
    if crop.size == 0:
        return 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green_mask = ((hue >= 38) & (hue <= 85) & (sat >= 95) & (val >= 110)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_bw = max(24, int(w * 0.025))
    max_bh = max(24, int(h * 0.03))
    hp_px = 0
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw >= min_bw and 3 <= bh <= max_bh and (bw / max(1.0, float(bh))) >= 2.8:
            hp_px += int(cv2.countNonZero(green_mask[by : by + bh, bx : bx + bw]))
    return hp_px


def detect_ally_hero_hp_bars(frame_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Lightweight playfield detector for allied hero blue/cyan HP bars
    (distinct from Wanwan's own green HP bar and enemy red HP bars).
    Used to identify team fights (multiple allied + enemy heroes in combat).
    """
    h, w = frame_bgr.shape[:2]
    y0, y1 = int(h * 0.10), int(h * 0.86)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return {"ally_hero_count": 0, "ally_bars": []}

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # MLBB allied hero HP bars are saturated blue/cyan (H in 92..124)
    blue_mask = ((hue >= 92) & (hue <= 124) & (sat >= 100) & (val >= 100)).astype(np.uint8) * 255

    # Mask out top-left minimap and bottom-right skill HUD
    rh, rw = roi.shape[:2]
    mm_x = max(0, int(w * 0.21) - x0)
    mm_y = max(0, int(h * 0.32) - y0)
    if mm_x > 0 and mm_y > 0:
        blue_mask[:mm_y, :mm_x] = 0
    sk_x = max(0, int(w * 0.65) - x0)
    sk_y = max(0, int(h * 0.68) - y0)
    if sk_x < rw and sk_y < rh:
        blue_mask[sk_y:, sk_x:] = 0

    close_w = max(5, int(round(w * 0.004)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, 2))
    closed = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    min_bw = max(36, int(w * 0.030))
    max_bw = int(w * 0.125)
    min_bh = max(8, int(h * 0.009))
    max_bh = max(24, int(h * 0.026))

    ally_bars: List[Tuple[int, int, int, int]] = []
    for lbl in range(1, num_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if bw < min_bw or bw > max_bw or bh < min_bh or bh > max_bh:
            continue
        if (area / max(1.0, float(bw * bh))) < 0.45:
            continue
        aspect = bw / max(1.0, float(bh))
        if aspect < 3.2 or aspect > 18.0:
            continue
        # Exclude hero mana bars: thin blue bars sitting directly beneath a green (self) or red (enemy) HP bar
        above_y0 = max(0, by - max(10, bh * 2))
        above_y1 = max(above_y0 + 1, by - 1)
        above_h = hue[above_y0:above_y1, bx : bx + bw]
        above_s = sat[above_y0:above_y1, bx : bx + bw]
        above_v = val[above_y0:above_y1, bx : bx + bw]
        if above_h.size > 0:
            green_above = float(np.mean((above_h >= 38) & (above_h <= 85) & (above_s >= 90) & (above_v >= 100)))
            red_above = float(np.mean(((above_h <= 8) | (above_h >= 170)) & (above_s >= 110) & (above_v >= 95)))
            if green_above >= 0.12 or red_above >= 0.12:
                continue
        pad_y0 = max(0, by - 4)
        pad_y1 = min(rh, by + bh + 4)
        pad_x0 = max(0, bx - max(10, int(w * 0.012)))
        pad_x1 = min(rw, bx + bw + 4)
        dark_ratio = float(np.mean(val[pad_y0:pad_y1, pad_x0:pad_x1] < 75))
        if dark_ratio < 0.12:
            continue
        ally_bars.append((x0 + bx, y0 + by, bw, bh))

    return {"ally_hero_count": len(ally_bars), "ally_bars": ally_bars}


def detect_structure_and_objective_context(frame_bgr: np.ndarray) -> Dict[str, Any]:
    """
    Lightweight structural detector for MLBB towers, bases/crystals, and Lord/Turtle boss HUD:
    - Enemy tower/base: wide red structure HP bar (wider than standard hero bar, > 12.5% frame width)
    - Allied tower/base: wide blue/cyan structure HP bar (> 12.5% frame width)
    - Lord/Turtle boss: wide top-center boss HP bar (y: 0.05..0.18, x: 0.28..0.72)
    """
    h, w = frame_bgr.shape[:2]
    y0, y1 = int(h * 0.05), int(h * 0.86)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return {
            "enemy_tower_detected": False,
            "allied_tower_detected": False,
            "enemy_base_detected": False,
            "allied_base_detected": False,
            "objective_boss_detected": False,
        }

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Wide structure bar thresholds (wider than hero bars which cap at 0.125*w)
    min_struct_w = int(w * 0.128)
    max_struct_w = int(w * 0.42)
    base_struct_w = int(w * 0.20)
    min_bh = max(6, int(h * 0.007))
    max_bh = max(32, int(h * 0.036))

    enemy_tower = False
    enemy_base = False
    allied_tower = False
    allied_base = False
    objective_boss = False

    close_w = max(7, int(round(w * 0.006)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, 2))

    # 1. Wide red bars -> enemy tower / enemy base / top-center boss bar
    red_mask = (((hue <= 8) | (hue >= 170)) & (sat >= 115) & (val >= 100)).astype(np.uint8) * 255
    red_closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
    n_r, _, st_r, _ = cv2.connectedComponentsWithStats(red_closed, connectivity=8)
    for lbl in range(1, n_r):
        bx = int(st_r[lbl, cv2.CC_STAT_LEFT])
        by = int(st_r[lbl, cv2.CC_STAT_TOP])
        bw = int(st_r[lbl, cv2.CC_STAT_WIDTH])
        bh = int(st_r[lbl, cv2.CC_STAT_HEIGHT])
        area = int(st_r[lbl, cv2.CC_STAT_AREA])
        if bw < min_struct_w or bw > max_struct_w or bh < min_bh or bh > max_bh:
            continue
        if (area / max(1.0, float(bw * bh))) < 0.45:
            continue
        abs_y = y0 + by
        abs_cx = x0 + bx + bw / 2.0
        # Top-center boss HUD (Lord / Turtle)
        if abs_y < int(h * 0.18) and (w * 0.30) <= abs_cx <= (w * 0.70):
            objective_boss = True
        elif bw >= base_struct_w:
            enemy_base = True
        else:
            enemy_tower = True

    # 2. Wide blue/cyan bars -> allied tower / allied base crystal
    blue_mask = ((hue >= 92) & (hue <= 124) & (sat >= 100) & (val >= 100)).astype(np.uint8) * 255
    blue_closed = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
    n_b, _, st_b, _ = cv2.connectedComponentsWithStats(blue_closed, connectivity=8)
    for lbl in range(1, n_b):
        bx = int(st_b[lbl, cv2.CC_STAT_LEFT])
        by = int(st_b[lbl, cv2.CC_STAT_TOP])
        bw = int(st_b[lbl, cv2.CC_STAT_WIDTH])
        bh = int(st_b[lbl, cv2.CC_STAT_HEIGHT])
        area = int(st_b[lbl, cv2.CC_STAT_AREA])
        if bw < min_struct_w or bw > max_struct_w or bh < min_bh or bh > max_bh:
            continue
        if (area / max(1.0, float(bw * bh))) < 0.45:
            continue
        if bw >= base_struct_w:
            allied_base = True
        else:
            allied_tower = True

    return {
        "enemy_tower_detected": enemy_tower,
        "allied_tower_detected": allied_tower,
        "enemy_base_detected": enemy_base,
        "allied_base_detected": allied_base,
        "objective_boss_detected": objective_boss,
    }


def compute_frame_metrics(
    prev_state: Dict[str, Any] | None,
    curr_bgr: np.ndarray,
) -> Dict[str, Any]:
    """
    Wanwan POV visual combat analyzer:
    - Primary signal: full-resolution playfield crop enemy hero red HP bar detection
      (NO full-frame resize to 320x180).
    - Secondary context: allied hero HP bars (team fights), tower/base & boss objective bars.
    - Player participation signals: basic attack/jump motion, skill FX bursts,
      bottom-right skill button cooldown changes, damage flash indicators, and player HP pixels.
    - Continuity signature: jump_dx, jump_dy, wanwan_cx, wanwan_cy, env_hist.
    """
    hp_info = detect_enemy_hero_hp_bars(curr_bgr)
    ally_info = detect_ally_hero_hp_bars(curr_bgr)
    struct_info = detect_structure_and_objective_context(curr_bgr)
    player_hp_px = _measure_player_hp_pixels(curr_bgr)

    h, w = curr_bgr.shape[:2]
    play_crop = curr_bgr[int(h * 0.14) : int(h * 0.82), int(w * 0.10) : int(w * 0.90)]
    sub = play_crop[::4, ::4]
    play_gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    play_hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)

    # Skill buttons region (bottom-right) subsampled for lightweight cooldown-change detection
    skill_crop = curr_bgr[int(h * 0.50) : int(h * 0.92), int(w * 0.66) : int(w * 0.92)]
    skill_gray = cv2.cvtColor(skill_crop[::4, ::4], cv2.COLOR_BGR2GRAY) if skill_crop.size > 0 else None

    hue, sat, val = play_hsv[:, :, 0], play_hsv[:, :, 1], play_hsv[:, :, 2]
    warm_mask = (((hue < 28) | (hue > 162)) & (sat > 115) & (val > 125))
    cyan_mask = ((hue >= 78) & (hue <= 110) & (sat > 110) & (val > 145))
    red_gold_ratio = float(np.mean(warm_mask))
    cyan_energy = float(np.mean(cyan_mask))

    hist = cv2.calcHist([play_hsv], [0], None, [8], [0, 180]).flatten()
    hist_sum = float(np.sum(hist)) or 1.0
    env_hist = [round(float(x) / hist_sum, 4) for x in hist]

    motion_score = 0.0
    flash_score = 0.0
    skill_cooldown_changed = False
    player_hp_reduced = False
    jump_dx = 0.0
    jump_dy = 0.0
    wanwan_cx = 0.5
    wanwan_cy = 0.5

    prev_play_gray = prev_state.get("play_gray") if isinstance(prev_state, dict) else prev_state
    prev_skill_gray = prev_state.get("skill_gray") if isinstance(prev_state, dict) else None
    prev_player_hp = int(prev_state.get("player_hp_pixels", 0)) if isinstance(prev_state, dict) else 0

    if prev_play_gray is not None and prev_play_gray.shape == play_gray.shape:
        diff = cv2.absdiff(prev_play_gray, play_gray)
        mean_diff = float(np.mean(diff))
        motion_score = min(1.0, mean_diff / 44.0)
        lum_jump = abs(float(np.mean(play_gray)) - float(np.mean(prev_play_gray)))
        flash_score = min(1.0, lum_jump / 40.0)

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

    if prev_skill_gray is not None and skill_gray is not None and prev_skill_gray.shape == skill_gray.shape:
        sk_diff = float(np.mean(cv2.absdiff(prev_skill_gray, skill_gray)))
        skill_cooldown_changed = sk_diff >= 10.0

    if prev_player_hp > 150 and player_hp_px < int(prev_player_hp * 0.88):
        player_hp_reduced = True

    fx_energy = min(1.0, (red_gold_ratio * 6.5) + (cyan_energy * 8.0))
    damage_indicator_active = (fx_energy >= 0.14) or (flash_score >= 0.12)
    wanwan_attack_active = (motion_score >= 0.14) or damage_indicator_active or skill_cooldown_changed

    if hp_info["enemy_hero_count"] >= 1 and wanwan_attack_active:
        combat_intensity = min(1.0, 0.55 + motion_score * 0.25 + fx_energy * 0.20)
    else:
        combat_intensity = min(0.30, motion_score * 0.20 + fx_energy * 0.10)

    return {
        "play_gray": play_gray,
        "skill_gray": skill_gray,
        "player_hp_pixels": player_hp_px,
        "player_hp_reduced": player_hp_reduced,
        "skill_cooldown_changed": skill_cooldown_changed,
        "damage_indicator_active": damage_indicator_active,
        "enemy_hero_count": hp_info["enemy_hero_count"],
        "ally_hero_count": ally_info["ally_hero_count"],
        "total_enemy_hp_pixels": hp_info["total_enemy_hp_pixels"],
        "enemy_bars": hp_info["bars"],
        "uncertain_bars": hp_info["uncertain_bars"],
        "enemy_tower_detected": struct_info["enemy_tower_detected"],
        "allied_tower_detected": struct_info["allied_tower_detected"],
        "enemy_base_detected": struct_info["enemy_base_detected"],
        "allied_base_detected": struct_info["allied_base_detected"],
        "objective_boss_detected": struct_info["objective_boss_detected"],
        "wanwan_attack_active": wanwan_attack_active,
        "motion_score": round(motion_score, 4),
        "flash_score": round(flash_score, 4),
        "red_gold_ratio": round(red_gold_ratio, 4),
        "cyan_energy": round(cyan_energy, 4),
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

    dx_a, dy_a = float(sig_a.get("jump_dx", 0.0)), float(sig_a.get("jump_dy", 0.0))
    dx_b, dy_b = float(sig_b.get("jump_dx", 0.0)), float(sig_b.get("jump_dy", 0.0))
    dir_sim = 1.0 - min(1.0, float(np.hypot(dx_a - dx_b, dy_a - dy_b)))

    cx_a, cy_a = float(sig_a.get("wanwan_cx", 0.5)), float(sig_a.get("wanwan_cy", 0.5))
    cx_b, cy_b = float(sig_b.get("wanwan_cx", 0.5)), float(sig_b.get("wanwan_cy", 0.5))
    pos_sim = 1.0 - min(1.0, float(np.hypot(cx_a - cx_b, cy_a - cy_b)))

    ha: List[float] = sig_a.get("env_hist") or []
    hb: List[float] = sig_b.get("env_hist") or []
    env_sim = float(sum(min(x, y) for x, y in zip(ha, hb))) if (len(ha) == len(hb) and ha) else 0.5

    return round(max(0.0, min(1.0, dir_sim * 0.35 + pos_sim * 0.30 + env_sim * 0.35)), 4)


def detect_player_alive_signals(frame: np.ndarray) -> Dict[str, Any]:
    """
    Multi-signal visual check for player alive/respawn confirmation:
    1. `player_own_hp_bar_visible`: strictly checks the centered self-HP bar region
       above the player's own hero (x=0.43..0.57, y=0.36..0.54) for a horizontal green bar.
       Ally HP bars (blue/cyan or off-center) are explicitly excluded.
    2. `player_hero_visible`: checks that the center hero region (x=0.42..0.58, y=0.40..0.62)
       has normal color saturation (not desaturated/greyed-out dead screen).
    3. `recall_regen_active`: checks bottom-center Recall/Regen controls (x=0.42..0.58, y=0.78..0.96)
       for normal active color/brightness (not dimmed while dead).
    """
    if frame is None or frame.size == 0:
        return {
            "player_own_hp_bar_visible": False,
            "player_hero_visible": False,
            "recall_regen_active": False,
            "own_hp_green_pixels": 0,
        }

    h, w = frame.shape[:2]

    # 1. Player's OWN green HP bar strictly in the centered self-hero band
    hp_roi = frame[int(h * 0.36) : int(h * 0.54), int(w * 0.43) : int(w * 0.57)]
    own_hp_visible = False
    own_hp_px = 0
    if hp_roi.size > 0:
        hp_hsv = cv2.cvtColor(hp_roi, cv2.COLOR_BGR2HSV)
        # MLBB self-HP bar is bright green (H in 38..85), distinct from ally blue/cyan (H > 90)
        green_mask = (
            (hp_hsv[:, :, 0] >= 38)
            & (hp_hsv[:, :, 0] <= 85)
            & (hp_hsv[:, :, 1] >= 95)
            & (hp_hsv[:, :, 2] >= 110)
        ).astype(np.uint8) * 255
        own_hp_px = int(cv2.countNonZero(green_mask))
        # Verify horizontal bar geometry so green grass/foliage does not false-trigger
        contours, _ = cv2.findContours(green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_bw = max(24, int(w * 0.025))
        for cnt in contours:
            _, _, bw, bh = cv2.boundingRect(cnt)
            if bw >= min_bw and 3 <= bh <= max(24, int(h * 0.03)) and (bw / max(1.0, float(bh))) >= 2.8:
                own_hp_visible = True
                break

    # 2. Player hero visibility in center playfield (dead screen is desaturated/grey)
    hero_roi = frame[int(h * 0.40) : int(h * 0.62), int(w * 0.42) : int(w * 0.58)]
    player_hero_visible = False
    if hero_roi.size > 0:
        hero_hsv = cv2.cvtColor(hero_roi, cv2.COLOR_BGR2HSV)
        mean_sat = float(np.mean(hero_hsv[:, :, 1]))
        mean_val = float(np.mean(hero_hsv[:, :, 2]))
        player_hero_visible = (mean_sat >= 45.0) and (mean_val >= 55.0)

    # 3. Recall & Regen controls active in bottom-center HUD
    ctrl_roi = frame[int(h * 0.78) : int(h * 0.96), int(w * 0.42) : int(w * 0.58)]
    recall_regen_active = False
    if ctrl_roi.size > 0:
        ctrl_hsv = cv2.cvtColor(ctrl_roi, cv2.COLOR_BGR2HSV)
        active_px = np.mean((ctrl_hsv[:, :, 1] >= 70) & (ctrl_hsv[:, :, 2] >= 90))
        recall_regen_active = float(active_px) >= 0.06

    return {
        "player_own_hp_bar_visible": own_hp_visible,
        "player_hero_visible": player_hero_visible,
        "recall_regen_active": recall_regen_active,
        "own_hp_green_pixels": own_hp_px,
    }
