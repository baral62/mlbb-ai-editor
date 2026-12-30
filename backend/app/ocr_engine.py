from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract

from .profiles import HERO_ROSTER

# Ordered by priority (rarer / higher-impact events first)
EVENT_PATTERNS: List[Tuple[str, str, str, List[str]]] = [
    ("savage", "Savage", "multi_kill", ["savage", "5avage", "savag"]),
    ("maniac", "Maniac", "multi_kill", ["maniac", "man1ac", "mania"]),
    ("wipeout", "Wipeout", "multi_kill", ["wipeout", "wipe out", "wlpeout", "wiped out"]),
    ("triple_kill", "Triple Kill", "multi_kill", ["triple kill", "triplekill", "tr1ple kill", "triple"]),
    ("double_kill", "Double Kill", "multi_kill", ["double kill", "doublekill", "d0uble kill"]),
    ("first_blood", "First Blood", "kill", ["first blood", "firstblood", "1st blood"]),
    ("legendary", "Legendary", "multi_kill", ["legendary", "legend"]),
    ("killing_spree", "Killing Spree", "kill", ["killing spree", "killingspree", "unstoppable", "godlike", "mega kill", "monster kill"]),
    ("multi_hook", "Multi-Enemy Hook", "hook", ["multi hook", "double hook", "triple hook"]),
    ("hook_kill", "Hook Follow-Up Kill", "hook", ["hook kill", "iron hook kill", "hooked and killed"]),
    ("best_hook", "Best Hero Hook", "hook", ["iron hook", "hook landed", "best hook", "hooked"]),
    ("missed_hook", "Missed Hook", "fail", ["hook missed", "missed hook"]),
    ("best_outplay", "Best Outplay", "outplay", ["outplay", "outplayed", "shut down", "shutdown"]),
    ("low_hp_escape", "Low HP Escape", "escape", ["escape", "low hp", "clutch escape"]),
    ("epic_fail", "Epic Fail", "fail", ["epic fail", "executed"]),
    ("comeback", "Comeback", "objective", ["comeback", "turnaround"]),
    ("lord_fight", "Lord Fight", "objective", ["lord has spawned", "lord slain", "slain the lord", "lord fight", "the lord"]),
    ("turtle_fight", "Turtle Fight", "objective", ["turtle has spawned", "turtle slain", "slain the turtle", "turtle fight", "the turtle"]),
    ("base_defence", "Base Defence", "objective", ["base is under attack", "base defence", "base defense", "defend the base"]),
    ("tower_destroy", "Tower Destruction", "objective", ["turret destroyed", "tower destroyed", "destroyed a turret", "inner turret", "outer turret"]),
    ("victory", "Victory", "outcome", ["victory", "v1ctory", "vlctory"]),
    ("defeat", "Defeat", "outcome", ["defeat", "d3feat"]),
    ("scoreboard", "Final Scoreboard", "scoreboard", ["scoreboard", "mvp", "match result", "battle details", "kda"]),
]

_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")


def _clean_text(text: str) -> str:
    lowered = text.lower().replace("\n", " ")
    lowered = _NON_ALNUM.sub(" ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def _preprocess_banner(img: np.ndarray) -> List[np.ndarray]:
    """Generate two OCR-friendly variants for stylized MLBB gold/white/red banners."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Upscale small crops for better Tesseract accuracy
    h, w = gray.shape[:2]
    if w < 640:
        scale = 640.0 / max(1, w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    # Variant 1: high-contrast bright text (white/gold)
    _, thresh_bright = cv2.threshold(gray, 165, 255, cv2.THRESH_BINARY)
    # Variant 2: Otsu inverted or normal depending on background luminance
    _, thresh_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if float(np.mean(thresh_otsu)) < 110:
        thresh_otsu = cv2.bitwise_not(thresh_otsu)
    return [thresh_bright, thresh_otsu]


def run_ocr_on_frame(frame: np.ndarray, *, check_full: bool = False) -> Tuple[str, List[Dict[str, Any]], Optional[str]]:
    """
    Scan MLBB announcer banner ROI (top-center & center) using Tesseract 5.
    Returns (cleaned_text, matched_events, hero_hint).
    """
    h, w = frame.shape[:2]
    if check_full:
        rois = [frame]
    else:
        # Banner notifications appear in upper-center band; Victory/Defeat & scoreboard span center
        rois = [
            frame[int(h * 0.06):int(h * 0.36), int(w * 0.14):int(w * 0.86)],
            frame[int(h * 0.32):int(h * 0.65), int(w * 0.18):int(w * 0.82)],
        ]

    best_texts: List[str] = []
    for roi in rois:
        if roi.size == 0:
            continue
        variants = _preprocess_banner(roi)
        for v_idx, pre in enumerate(variants):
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
    if not combined:
        return "", [], None

    matches: List[Dict[str, Any]] = []
    seen_types = set()
    for event_type, label, category, phrases in EVENT_PATTERNS:
        if event_type in seen_types:
            continue
        for p in phrases:
            if p in combined:
                # Longer exact phrase matches get higher OCR confidence
                conf = 0.88 if len(p) >= 8 else (0.78 if len(p) >= 5 else 0.68)
                matches.append({
                    "event_type": event_type,
                    "label": label,
                    "category": category,
                    "confidence": conf,
                    "matched_phrase": p,
                })
                seen_types.add(event_type)
                break

    hero_hint: Optional[str] = None
    for hero in HERO_ROSTER:
        hl = hero.lower()
        if re.search(rf"\b{re.escape(hl)}\b", combined):
            hero_hint = hero
            break

    return combined[:240], matches, hero_hint
