from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pytesseract

from .portrait_matcher import WanwanPortraitMatcher, crop_banner_portrait_regions
from .wanwan_knowledge import WANWAN_KNOWLEDGE

_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
_DEFAULT_MATCHER: Optional[WanwanPortraitMatcher] = None


def _get_default_matcher() -> WanwanPortraitMatcher:
    global _DEFAULT_MATCHER
    if _DEFAULT_MATCHER is None:
        _DEFAULT_MATCHER = WanwanPortraitMatcher()
    return _DEFAULT_MATCHER


def reset_default_matcher() -> None:
    global _DEFAULT_MATCHER
    _DEFAULT_MATCHER = None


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


def _banner_bar_visible(frame: np.ndarray) -> bool:
    """Lightweight check for whether a stylized notification banner is visible in upper-center."""
    h, w = frame.shape[:2]
    banner_roi = frame[int(h * 0.06) : int(h * 0.28), int(w * 0.18) : int(w * 0.82)]
    if banner_roi.size == 0:
        return False
    hsv = cv2.cvtColor(banner_roi, cv2.COLOR_BGR2HSV)
    colored = (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 110)
    return float(np.mean(colored)) > 0.06


def verify_banner_ownership(
    cleaned_text: str,
    killer_match: Dict[str, Any],
    assist_match: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Determine Wanwan ownership strictly from OCR banner text + Wanwan portrait recognition.
    Never treats ally color or generic assist portrait presence as proof of Wanwan ownership.
    Returns list of event dicts with `type`, `verified_visual`, `uncertain`, `killer_score`, `assist_score`.
    """
    if not cleaned_text:
        return []

    banners_cfg = WANWAN_KNOWLEDGE["banners"]
    events: List[Dict[str, Any]] = []

    has_player_owner = any(p in cleaned_text for p in banners_cfg["player_ownership_phrases"])
    is_enemy_banner = (not has_player_owner) and any(p in cleaned_text for p in banners_cfg["enemy_ownership_phrases"])
    has_ally_kill = any(p in cleaned_text for p in banners_cfg["ally_kill_phrases"])
    has_first_blood = any(p in cleaned_text for p in banners_cfg["first_blood_phrases"])
    has_personal_kill_phrase = any(p in cleaned_text for p in banners_cfg["personal_kill_phrases"])

    # 1. First Blood: confirmed ONLY when both First Blood banner AND Wanwan portrait ownership are verified.
    if has_first_blood and not is_enemy_banner:
        if has_ally_kill:
            # Another ally got First Blood; check if Wanwan assisted
            if assist_match["matched"]:
                events.append({
                    "type": "assist",
                    "verified_visual": True,
                    "uncertain": False,
                    "killer_score": killer_match["score"],
                    "assist_score": assist_match["score"],
                    "text": cleaned_text[:120],
                })
            elif assist_match["uncertain"]:
                events.append({
                    "type": "first_blood_uncertain",
                    "verified_visual": False,
                    "uncertain": True,
                    "killer_score": killer_match["score"],
                    "assist_score": assist_match["score"],
                    "text": cleaned_text[:120],
                })
        else:
            if killer_match["matched"]:
                events.append({
                    "type": "first_blood_wanwan",
                    "verified_visual": True,
                    "uncertain": False,
                    "killer_score": killer_match["score"],
                    "assist_score": assist_match["score"],
                    "text": cleaned_text[:120],
                })
            elif killer_match["uncertain"]:
                events.append({
                    "type": "first_blood_uncertain",
                    "verified_visual": False,
                    "uncertain": True,
                    "killer_score": killer_match["score"],
                    "assist_score": assist_match["score"],
                    "text": cleaned_text[:120],
                })
            elif assist_match["matched"]:
                events.append({
                    "type": "assist",
                    "verified_visual": True,
                    "uncertain": False,
                    "killer_score": killer_match["score"],
                    "assist_score": assist_match["score"],
                    "text": cleaned_text[:120],
                })

    # 2. Non-First-Blood kill / assist banners
    elif not is_enemy_banner and (has_personal_kill_phrase or has_ally_kill):
        if has_ally_kill:
            # Another ally got the kill -> only include if Wanwan's portrait is verified in assist region
            if assist_match["matched"]:
                events.append({
                    "type": "assist",
                    "verified_visual": True,
                    "uncertain": False,
                    "killer_score": killer_match["score"],
                    "assist_score": assist_match["score"],
                    "text": cleaned_text[:120],
                })
            elif assist_match["uncertain"]:
                events.append({
                    "type": "ownership_uncertain",
                    "verified_visual": False,
                    "uncertain": True,
                    "killer_score": killer_match["score"],
                    "assist_score": assist_match["score"],
                    "text": cleaned_text[:120],
                })
        else:
            # Kill banner (Double/Triple/Maniac/Savage/You have slain/etc.)
            if killer_match["matched"]:
                events.append({
                    "type": "personal_kill",
                    "verified_visual": True,
                    "uncertain": False,
                    "killer_score": killer_match["score"],
                    "assist_score": assist_match["score"],
                    "text": cleaned_text[:120],
                })
            elif assist_match["matched"]:
                events.append({
                    "type": "assist",
                    "verified_visual": True,
                    "uncertain": False,
                    "killer_score": killer_match["score"],
                    "assist_score": assist_match["score"],
                    "text": cleaned_text[:120],
                })
            elif killer_match["uncertain"]:
                events.append({
                    "type": "ownership_uncertain",
                    "verified_visual": False,
                    "uncertain": True,
                    "killer_score": killer_match["score"],
                    "assist_score": assist_match["score"],
                    "text": cleaned_text[:120],
                })

    # 3. Objective banners (Turtle / Lord) — Wanwan participation checked in analyzer
    if any(p in cleaned_text for p in banners_cfg["objective_turtle_phrases"]):
        events.append({
            "type": "objective_turtle",
            "verified_visual": True,
            "uncertain": False,
            "text": cleaned_text[:120],
        })
    if any(p in cleaned_text for p in banners_cfg["objective_lord_phrases"]):
        events.append({
            "type": "objective_lord",
            "verified_visual": True,
            "uncertain": False,
            "text": cleaned_text[:120],
        })

    return events


def scan_banner_frame(
    frame: np.ndarray,
    portrait_matcher: Optional[WanwanPortraitMatcher] = None,
) -> Dict[str, Any]:
    """
    Strictly visual MLBB notification banner & Wanwan portrait scanner on native-resolution crops.
    Never uses audio, ally ring color, or generic assist edge density as ownership proof.
    """
    h, w = frame.shape[:2]
    roi = frame[int(h * 0.06) : int(h * 0.34), int(w * 0.14) : int(w * 0.86)]
    banner_bar = _banner_bar_visible(frame)

    best_texts: List[str] = []
    if roi.size > 0:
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
    events: List[Dict[str, Any]] = []
    killer_match: Dict[str, Any] = {"matched": False, "uncertain": False, "readable": False, "score": 0.0}
    assist_match: Dict[str, Any] = {"matched": False, "uncertain": False, "readable": False, "score": 0.0}

    if combined:
        matcher = portrait_matcher if portrait_matcher is not None else _get_default_matcher()
        killer_roi, assist_roi = crop_banner_portrait_regions(frame)
        killer_match = matcher.match_region(killer_roi, scales=(32, 40, 48, 56))
        assist_match = matcher.match_region(assist_roi, scales=(24, 32, 40, 48))
        events = verify_banner_ownership(combined, killer_match, assist_match)

    relevant_banner_visible = bool(events) or (banner_bar and bool(combined) and len(combined) >= 4)
    return {
        "cleaned_text": combined,
        "banner_active": relevant_banner_visible,
        "killer_match": killer_match,
        "assist_match": assist_match,
        "events": events,
    }
