from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pytesseract

from .wanwan_knowledge import WANWAN_KNOWLEDGE

_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")


def _clean_text(text: str) -> str:
    lowered = text.lower().replace("\n", " ")
    lowered = _NON_ALNUM.sub(" ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def _preprocess_banner(img: np.ndarray) -> List[np.ndarray]:
    """Generate two OCR-friendly variants for stylized MLBB gold/white/red banners."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if w < 640:
        scale = 640.0 / max(1, w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, thresh_bright = cv2.threshold(gray, 165, 255, cv2.THRESH_BINARY)
    _, thresh_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float(np.mean(thresh_otsu)) < 110:
        thresh_otsu = cv2.bitwise_not(thresh_otsu)
    return [thresh_bright, thresh_otsu]


def _detect_portrait_cues(frame: np.ndarray) -> Dict[str, Any]:
    """
    Inspect MLBB top-center notification banner portrait regions:
    - Left killer portrait (blue/teal/gold ally-owned ring vs red enemy ring)
    - Assist portrait strip (small circular portraits below/beside killer portrait)
    - Active banner presence (high-contrast stylized banner bar in upper-center)
    """
    h, w = frame.shape[:2]
    banner_roi = frame[int(h * 0.06):int(h * 0.28), int(w * 0.18):int(w * 0.82)]
    if banner_roi.size == 0:
        return {"banner_active": False, "killer_is_ally_color": False, "assist_portraits_present": False}

    hsv = cv2.cvtColor(banner_roi, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    hue = hsv[:, :, 0]

    # Banner bar has concentrated saturated gold/blue/red pixels in upper-center
    banner_colored = ((sat > 95) & (val > 110))
    banner_active = float(np.mean(banner_colored)) > 0.06

    # Left portrait zone (killer portrait)
    bh, bw = banner_roi.shape[:2]
    left_zone = hsv[:, : max(1, int(bw * 0.28))]
    lh, ls, lv = left_zone[:, :, 0], left_zone[:, :, 1], left_zone[:, :, 2]
    ally_blue_gold = float(np.mean(((lh >= 85) & (lh <= 130) & (ls > 80) & (lv > 90)) | ((lh >= 15) & (lh <= 35) & (ls > 100) & (lv > 120))))
    enemy_red = float(np.mean((((lh <= 10) | (lh >= 165)) & (ls > 110) & (lv > 90))))
    killer_is_ally_color = ally_blue_gold > enemy_red * 1.15 and ally_blue_gold > 0.04

    # Assist portrait strip sits slightly below the main banner text
    assist_roi = frame[int(h * 0.22):int(h * 0.34), int(w * 0.24):int(w * 0.76)]
    assist_portraits_present = False
    if assist_roi.size > 0:
        ag = cv2.cvtColor(assist_roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(ag, 90, 190)
        # Small circular assist portraits produce localized dense edge clusters
        assist_portraits_present = float(np.mean(edges > 0)) > 0.055

    return {
        "banner_active": banner_active,
        "killer_is_ally_color": killer_is_ally_color,
        "assist_portraits_present": assist_portraits_present,
    }


def scan_banner_frame(frame: np.ndarray) -> Dict[str, Any]:
    """
    Strictly visual MLBB notification banner & portrait scanner for Wanwan POV.
    Never uses audio. Returns:
    - cleaned_text: OCR string from banner ROIs
    - banner_active: True if a relevant notification banner is visible
    - events: list of verified visual events:
        - first_blood_wanwan (only when visually owned by Wanwan/player)
        - personal_kill
        - assist (verified visually via kill/ally-slain banner + assist portrait/ownership cue)
        - objective_turtle
        - objective_lord
    """
    h, w = frame.shape[:2]
    rois = [
        frame[int(h * 0.06):int(h * 0.34), int(w * 0.14):int(w * 0.86)],
    ]
    portrait_cues = _detect_portrait_cues(frame)

    best_texts: List[str] = []
    for roi in rois:
        if roi.size == 0:
            continue
        for v_idx, pre in enumerate(_preprocess_banner(roi)):
            psm = "6" if v_idx == 0 else "11"
            config = f"--oem 3 --psm {psm} -l eng"
            try:
                txt = pytesseract.image_to_string(pre, config=config, timeout=3)
            except Exception:
                continue
            cleaned = _clean_text(txt)
            if cleaned:
                best_texts.append(cleaned)

    combined = " ".join(best_texts)
    banners_cfg = WANWAN_KNOWLEDGE["banners"]
    events: List[Dict[str, Any]] = []

    if combined:
        is_enemy_banner = any(p in combined for p in banners_cfg["enemy_ownership_phrases"])
        has_player_owner = any(p in combined for p in banners_cfg["player_ownership_phrases"])
        has_ally_kill = any(p in combined for p in banners_cfg["ally_kill_phrases"])

        # 1. First Blood — strictly only if Wanwan gets it (visual ownership verified)
        if any(p in combined for p in banners_cfg["first_blood_phrases"]):
            if not is_enemy_banner and not has_ally_kill and (has_player_owner or portrait_cues["killer_is_ally_color"]):
                events.append({
                    "type": "first_blood_wanwan",
                    "verified_visual": True,
                    "text": combined[:120],
                })

        # 2. Personal kills (Double/Triple/Maniac/Savage/You have slain/etc.)
        if not is_enemy_banner and not has_ally_kill:
            for p in banners_cfg["personal_kill_phrases"]:
                if p in combined:
                    events.append({
                        "type": "personal_kill",
                        "verified_visual": True,
                        "text": combined[:120],
                    })
                    break

        # 3. Assist — strictly visual via ally-slain banner + assist portrait strip
        if has_ally_kill and not is_enemy_banner and portrait_cues["assist_portraits_present"]:
            events.append({
                "type": "assist",
                "verified_visual": True,
                "text": combined[:120],
            })

        # 4. Objective banners (Turtle / Lord) — participation verified in analyzer against Wanwan combat
        if any(p in combined for p in banners_cfg["objective_turtle_phrases"]):
            events.append({
                "type": "objective_turtle",
                "verified_visual": True,
                "text": combined[:120],
            })
        if any(p in combined for p in banners_cfg["objective_lord_phrases"]):
            events.append({
                "type": "objective_lord",
                "verified_visual": True,
                "text": combined[:120],
            })

    relevant_banner_visible = bool(events) or (
        portrait_cues["banner_active"] and bool(combined) and len(combined) >= 4
    )
    return {
        "cleaned_text": combined,
        "banner_active": relevant_banner_visible,
        "portrait_cues": portrait_cues,
        "events": events,
    }
