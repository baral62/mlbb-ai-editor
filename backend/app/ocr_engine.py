from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract

from .portrait_matcher import (
    WanwanPortraitMatcher,
    crop_all_banner_portraits,
    detect_victim_portrait,
)
from .wanwan_knowledge import WANWAN_KNOWLEDGE

_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
_DEFAULT_MATCHER: Optional[WanwanPortraitMatcher] = None

# Skin-specific overlays & non-kill banners to ignore (never treat as kill banners)
NON_KILL_OVERLAY_PHRASES = (
    "perfect",
    "superb control",
    "jungle invaded",
    "k o",
)

# Extended kill banner phrases observed in real MLBB gameplay (including minor OCR typos)
KILL_BANNER_EXTRA_PHRASES = (
    "solo kill",
    "solnkill",
    "solokill",
    "has slain",
    "hasslain",
    "killing spr",
    "kilaing spr",
    "kilting spr",
    "kill spred",
    "meganrill",
    "mega kill",
    "megakill",
    "megaktll",
    "megaskill",
    "unstopp",
    "double kill",
    "doublekill",
    "triple kill",
    "triplekill",
    "triplekiil",
    "maniac",
    "savage",
    "shutdown",
    "shut down",
    "godlike",
    "legendary",
    "monster kill",
    "wiped out",
    "wipeout",
)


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
    _, thresh_bright = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
    _, thresh_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float(np.mean(thresh_otsu)) < 110:
        thresh_otsu = cv2.bitwise_not(thresh_otsu)
    return [thresh_bright, thresh_otsu]


def _ocr_roi(roi: np.ndarray, psm_list: Tuple[str, ...] = ("6", "11"), extra: str = "") -> str:
    if roi is None or roi.size == 0:
        return ""
    texts: List[str] = []
    for pre in _preprocess_banner(roi):
        for psm in psm_list:
            cfg = f"--oem 3 --psm {psm} -l eng {extra}".strip()
            try:
                txt = pytesseract.image_to_string(pre, config=cfg, timeout=3)
            except Exception:
                continue
            cleaned = _clean_text(txt)
            if cleaned:
                texts.append(cleaned)
    return " ".join(texts)


def _banner_bar_visible(frame: np.ndarray) -> bool:
    """Lightweight check for whether a stylized notification banner is visible in upper-center."""
    h, w = frame.shape[:2]
    banner_roi = frame[int(h * 0.16) : int(h * 0.28), int(w * 0.36) : int(w * 0.64)]
    if banner_roi.size == 0:
        return False
    hsv = cv2.cvtColor(banner_roi, cv2.COLOR_BGR2HSV)
    colored = (hsv[:, :, 1] > 85) & (hsv[:, :, 2] > 100)
    return float(np.mean(colored)) > 0.06


def _read_digit_slot(crop: np.ndarray, thr: int = 145) -> Optional[int]:
    if crop is None or crop.size == 0:
        return None
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(g, thr, 255, cv2.THRESH_BINARY_INV)
    th = cv2.copyMakeBorder(th, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    for psm in ("8", "10"):
        try:
            raw = pytesseract.image_to_string(
                th,
                config=f"--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789",
                timeout=2,
            ).strip()
        except Exception:
            continue
        m = re.search(r"\d+", raw)
        if m:
            return int(m.group(0))
    return None


def read_top_right_kda(frame: np.ndarray) -> Optional[Tuple[Optional[int], Optional[int], Optional[int]]]:
    """
    Read Wanwan's top-right KDA counter (Kills / Deaths / Assists) by cropping 3
    separate digit sub-slots that exclude the sword, skull, and assist icons.
    Uses adaptive threshold fallback (175 before 145) to avoid bright-background misreads.
    Returns (K, D, A) where an unreadable slot may be None (if at least 2 slots are readable),
    or None if fewer than 2 digits are readable.
    """
    h, w = frame.shape[:2]
    y0, y1 = int(h * 0.022), int(h * 0.062)
    # Preserved accurate digit-only sub-slots (skipping sword/skull/assist icons)
    slots = ((0.754, 0.773), (0.793, 0.809), (0.827, 0.843))
    limits = (60, 40, 60)
    vals: List[Optional[int]] = []
    for (x0, x1), max_v in zip(slots, limits):
        crop = frame[y0:y1, int(w * x0) : int(w * x1)]
        v175 = _read_digit_slot(crop, thr=175)
        if v175 is not None and not (0 <= v175 <= max_v):
            v175 = None
        v145 = _read_digit_slot(crop, thr=145)
        if v145 is not None and not (0 <= v145 <= max_v):
            v145 = None

        val: Optional[int] = None
        if v175 is not None and v145 is not None:
            if v175 == v145:
                val = v175
            elif v145 >= 10 and v175 < 10 and str(v145).startswith(str(v175)):
                # Higher threshold eroded the second digit of a 2-digit number (e.g. 14->1, 18->1)
                val = v145
            elif v175 == 0 and v145 < 10:
                # Bright background bled into '0' at lower threshold (e.g. 0 misread as 4)
                val = 0
            else:
                # Ambiguous disagreement between thresholds: reject rather than guess
                val = None
        elif v175 is not None:
            val = v175
        elif v145 is not None:
            val = v145
        vals.append(val)

    readable_count = sum(1 for v in vals if v is not None)
    if readable_count < 2:
        return None
    return (vals[0], vals[1], vals[2])


def scan_outcome_and_scoreboard(frame: np.ndarray) -> Dict[str, Any]:
    """
    Detect Victory, Defeat, and final scoreboard screens (and extract player final KDA when visible).
    """
    h, w = frame.shape[:2]
    center_roi = frame[int(h * 0.38) : int(h * 0.58), int(w * 0.28) : int(w * 0.72)]
    top_roi = frame[int(h * 0.02) : int(h * 0.16), int(w * 0.30) : int(w * 0.70)]

    center_txt = _ocr_roi(center_roi, psm_list=("6", "11"))
    if "victory" not in center_txt and "defeat" not in center_txt and center_roi.size > 0:
        cg = cv2.cvtColor(center_roi, cv2.COLOR_BGR2GRAY)
        _, cth = cv2.threshold(cg, 190, 255, cv2.THRESH_BINARY_INV)
        try:
            center_txt += " " + _clean_text(pytesseract.image_to_string(cth, config="--oem 3 --psm 6 -l eng", timeout=2))
        except Exception:
            pass

    top_txt = _ocr_roi(top_roi, psm_list=("6",))

    outcome: Optional[str] = None
    is_scoreboard = False
    final_kda: Optional[Tuple[int, int, int]] = None

    if "victory" in center_txt or "v1ctory" in center_txt:
        outcome = "victory"
    elif "defeat" in center_txt or "d3feat" in center_txt:
        outcome = "defeat"

    # Scoreboard has VICTORY/DEFEAT in top header + team scores + player rows
    if "victory" in top_txt or "defeat" in top_txt:
        is_scoreboard = True
        if outcome is None:
            outcome = "victory" if "victory" in top_txt else "defeat"
        # Row 1 KDA: 3 separated columns (K, D, A) on MLBB scoreboard
        y0, y1 = int(h * 0.215), int(h * 0.265)
        sb_slots = ((0.308, 0.328), (0.330, 0.348), (0.349, 0.367))
        sb_vals: List[int] = []
        for x0, x1 in sb_slots:
            v = _read_digit_slot(frame[y0:y1, int(w * x0) : int(w * x1)], thr=135)
            if v is not None:
                sb_vals.append(v)
        if len(sb_vals) == 3 and sb_vals[0] <= 60 and sb_vals[1] <= 40 and sb_vals[2] <= 60:
            final_kda = (sb_vals[0], sb_vals[1], sb_vals[2])

    return {
        "outcome": outcome,
        "is_scoreboard": is_scoreboard,
        "final_kda": final_kda,
    }


def verify_banner_ownership(
    cleaned_text: str,
    killer_match: Dict[str, Any],
    assist_match: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Determine Wanwan ownership strictly from OCR banner text + Wanwan portrait recognition.
    Never treats ally color, generic assist portrait presence, or skin overlays (PERFECT/K.O.) as kill banners.
    """
    if not cleaned_text:
        return []

    # Reject non-kill overlays (e.g., skin PERFECT / K.O. / Superb Control / Jungle Invaded)
    if any(p in cleaned_text for p in NON_KILL_OVERLAY_PHRASES):
        has_real_kill = any(
            p in cleaned_text
            for p in (
                "first blood", "double kill", "triple kill", "maniac", "savage",
                "killing spr", "mega kill", "meganrill", "unstopp", "shutdown", "shut down",
                "solo kill", "has slain",
            )
        )
        if not has_real_kill:
            return []

    banners_cfg = WANWAN_KNOWLEDGE["banners"]
    events: List[Dict[str, Any]] = []

    has_player_owner = any(p in cleaned_text for p in banners_cfg["player_ownership_phrases"])
    is_enemy_banner = (not has_player_owner) and any(p in cleaned_text for p in banners_cfg["enemy_ownership_phrases"])
    has_ally_kill = any(p in cleaned_text for p in banners_cfg["ally_kill_phrases"])
    has_first_blood = any(p in cleaned_text for p in banners_cfg["first_blood_phrases"])
    has_personal_kill_phrase = (
        any(p in cleaned_text for p in banners_cfg["personal_kill_phrases"])
        or any(p in cleaned_text for p in KILL_BANNER_EXTRA_PHRASES)
    )

    # 1. First Blood: confirmed ONLY when both First Blood banner AND Wanwan portrait ownership are verified.
    if has_first_blood and not is_enemy_banner:
        if has_ally_kill:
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

    # 3. Objective banners (Turtle / Lord)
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
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """
    High-resolution ROI OCR + Wanwan portrait scanner calibrated to real MLBB HUD frames.
    - Tight top-center kill banner text ROI (excludes bottom-right skin overlays like PERFECT / K.O.)
    - Left killer portrait, right defeated enemy portrait, and below-banner assist portraits.
    - When fast_mode=True (Pass 2 4 FPS resampling), skips Tesseract completely when no banner bar is visible.
    """
    h, w = frame.shape[:2]
    banner_bar = _banner_bar_visible(frame)
    empty_match: Dict[str, Any] = {"matched": False, "uncertain": False, "readable": False, "score": 0.0}
    if fast_mode and not banner_bar:
        return {
            "cleaned_text": "",
            "banner_active": False,
            "killer_match": empty_match,
            "victim_present": False,
            "assist_match": empty_match,
            "events": [],
        }

    banner_text_roi = frame[int(h * 0.17) : int(h * 0.28), int(w * 0.40) : int(w * 0.60)]
    combined = _ocr_roi(banner_text_roi, psm_list=("6",) if fast_mode else ("6", "7"))

    events: List[Dict[str, Any]] = []
    killer_match: Dict[str, Any] = dict(empty_match)
    assist_match: Dict[str, Any] = dict(empty_match)
    victim_present = False

    if combined:
        matcher = portrait_matcher if portrait_matcher is not None else _get_default_matcher()
        killer_roi, victim_roi, assist_roi = crop_all_banner_portraits(frame)
        killer_match = matcher.match_region(killer_roi, scales=(48, 56, 68, 80))
        assist_match = matcher.match_region(assist_roi, scales=(28, 36, 44, 52))
        victim_present = detect_victim_portrait(victim_roi)
        events = verify_banner_ownership(combined, killer_match, assist_match)

    relevant_banner_visible = bool(events) or (banner_bar and bool(combined) and len(combined) >= 4)
    return {
        "cleaned_text": combined,
        "banner_active": relevant_banner_visible,
        "killer_match": killer_match,
        "victim_present": victim_present,
        "assist_match": assist_match,
        "events": events,
    }


def scan_death_overlay(frame: np.ndarray, fast_mode: bool = False) -> Dict[str, Any]:
    """
    Detect MLBB's player death overlay in the calibrated central-lower screen region:
    1) "View Death Replay" text (y=0.635..0.680, x=0.43..0.57) using low-saturation
       white-text HSV isolation so bright colored spell effects behind the text do not obscure it.
    2) Large numeric respawn countdown directly underneath it (y=0.67..0.75, x=0.46..0.54).

    BOTH must be detected in their respective regions to confirm player death (`death_overlay_confirmed=True`).
    """
    if frame is None or frame.size == 0:
        return {
            "death_replay_text": False,
            "respawn_countdown": None,
            "death_overlay_confirmed": False,
            "raw_text": "",
        }

    h, w = frame.shape[:2]
    tight_text_roi = frame[int(h * 0.635) : int(h * 0.680), int(w * 0.43) : int(w * 0.57)]
    wide_text_roi = frame[int(h * 0.61) : int(h * 0.69), int(w * 0.40) : int(w * 0.60)]
    num_roi = frame[int(h * 0.67) : int(h * 0.75), int(w * 0.46) : int(w * 0.54)]

    def _has_death_text(txt: str) -> bool:
        return (
            ("view death replay" in txt)
            or ("death replay" in txt)
            or ("view death" in txt)
            or ("replay" in txt)
        )

    # 1) Detect "View Death Replay" white/light-grey text (tight ROI first, then widened ROI + grayscale fallback)
    raw_text = ""
    death_replay_text = False
    for roi_img, psm_mode in ((tight_text_roi, "7"), (wide_text_roi, "6")):
        if roi_img.size == 0 or death_replay_text:
            continue
        up = cv2.resize(roi_img, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        hsv = cv2.cvtColor(up, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 1] <= 95) & (hsv[:, :, 2] >= 140)).astype(np.uint8) * 255
        inv = cv2.copyMakeBorder(255 - mask, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        try:
            cand_txt = _clean_text(
                pytesseract.image_to_string(
                    inv,
                    config=f"--oem 3 --psm {psm_mode} -l eng",
                    timeout=1 if fast_mode else 2,
                )
            )
        except Exception:
            cand_txt = ""
        if cand_txt:
            raw_text = cand_txt
        if _has_death_text(cand_txt):
            death_replay_text = True
            break

        # Grayscale fallback on widened ROI if HSV mask missed due to video compression
        if psm_mode == "6":
            tg = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
            _, tth = cv2.threshold(tg, 165, 255, cv2.THRESH_BINARY_INV)
            tth = cv2.copyMakeBorder(tth, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
            try:
                fb_text = _clean_text(
                    pytesseract.image_to_string(
                        tth,
                        config="--oem 3 --psm 6 -l eng",
                        timeout=1 if fast_mode else 2,
                    )
                )
            except Exception:
                fb_text = ""
            if _has_death_text(fb_text):
                raw_text = fb_text
                death_replay_text = True
                break

    # 2) Gate countdown OCR behind confirmed "View Death Replay" text
    respawn_countdown: Optional[int] = None
    if death_replay_text and num_roi.size > 0:
        up_n = cv2.resize(num_roi, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        hsv_n = cv2.cvtColor(up_n, cv2.COLOR_BGR2HSV)
        raw_white_mask = ((hsv_n[:, :, 1] <= 110) & (hsv_n[:, :, 2] >= 150)).astype(np.uint8) * 255

        # Filter out tiny white noise blobs while preserving valid digits at 2000x923 and 1536x707
        min_digit_h = max(8, int(up_n.shape[0] * 0.18))
        n_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(raw_white_mask, connectivity=8)
        white_num_mask = np.zeros_like(raw_white_mask)
        for lbl in range(1, n_lbl):
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if bh >= min_digit_h and area >= 16:
                white_num_mask[lbl_img == lbl] = 255

        # Primary: white-digit HSV mask; fallback: grayscale thr=185 (enabled in fast_mode too,
        # since this block only runs when death_replay_text is already confirmed)
        ng = cv2.cvtColor(up_n, cv2.COLOR_BGR2GRAY)
        _, nth = cv2.threshold(ng, 185, 255, cv2.THRESH_BINARY_INV)
        candidates: List[np.ndarray] = [
            cv2.copyMakeBorder(255 - white_num_mask, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255),
            cv2.copyMakeBorder(nth, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255),
        ]

        for th in candidates:
            for psm in (("7",) if fast_mode else ("7", "8")):
                try:
                    raw_num = pytesseract.image_to_string(
                        th,
                        config=f"--oem 3 --psm {psm} -c tessedit_char_whitelist=0123456789",
                        timeout=1 if fast_mode else 2,
                    ).strip()
                except Exception:
                    continue
                m = re.search(r"\d+", raw_num)
                if m:
                    val = int(m.group(0))
                    if 1 <= val <= 90:
                        respawn_countdown = val
                        break
            if respawn_countdown is not None:
                break

    death_overlay_confirmed = bool(death_replay_text and respawn_countdown is not None)
    return {
        "death_replay_text": death_replay_text,
        "respawn_countdown": respawn_countdown,
        "death_overlay_confirmed": death_overlay_confirmed,
        "raw_text": raw_text,
    }

