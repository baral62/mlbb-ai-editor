from __future__ import annotations

"""
Synthetic unit tests for Wanwan portrait recognition, strict notification ownership
verification (all 7 required cases), and targeted 4 FPS resampling window selection.
Note: These are synthetic tests using deterministic portrait patches; real-game
portrait accuracy requires annotated full-match Wanwan gameplay footage.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analyzer import extract_wanwan_fights_from_samples, find_suspected_ranges  # noqa: E402
from app.ocr_engine import verify_banner_ownership  # noqa: E402
from app.portrait_matcher import WanwanPortraitMatcher  # noqa: E402


def _make_wanwan_portrait(size: int = 48) -> np.ndarray:
    """Synthetic distinct Wanwan-like portrait (teal/gold tiger motif)."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = (40, 60, 30)
    cv2.circle(img, (size // 2, size // 2), int(size * 0.40), (190, 210, 60), -1)  # teal/cyan
    cv2.rectangle(img, (size // 4, size // 4), (3 * size // 4, size // 2), (40, 180, 240), -1)  # gold band
    cv2.circle(img, (size // 3, size // 2), 4, (20, 20, 20), -1)
    cv2.circle(img, (2 * size // 3, size // 2), 4, (20, 20, 20), -1)
    cv2.line(img, (size // 4, 3 * size // 4), (3 * size // 4, 3 * size // 4), (255, 255, 255), 2)
    return img


def _make_other_ally_portrait(size: int = 48) -> np.ndarray:
    """Synthetic distinct other-ally portrait (purple/blue mage motif) with ally blue ring."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = (160, 70, 20)  # ally blue ring
    cv2.circle(img, (size // 2, size // 2), int(size * 0.36), (180, 40, 160), -1)  # purple core
    cv2.line(img, (8, 8), (size - 8, size - 8), (220, 120, 255), 3)
    cv2.line(img, (size - 8, 8), (8, size - 8), (220, 120, 255), 3)
    return img


def _make_unreadable_portrait(size: int = 48) -> np.ndarray:
    """Synthetic flat/blurry/unreadable portrait crop."""
    return np.full((size, size, 3), 80, dtype=np.uint8)


def _embed_in_strip(portraits: list[np.ndarray], strip_h: int = 64, strip_w: int = 240) -> np.ndarray:
    strip = np.full((strip_h, strip_w, 3), 25, dtype=np.uint8)
    x = 16
    for p in portraits:
        ph, pw = p.shape[:2]
        y = (strip_h - ph) // 2
        if x + pw <= strip_w:
            strip[y : y + ph, x : x + pw] = p
        x += pw + 16
    return strip


def _matcher() -> WanwanPortraitMatcher:
    return WanwanPortraitMatcher(templates=[_make_wanwan_portrait(48)])


def test_1_wanwan_personal_kill():
    m = _matcher()
    killer_res = m.match_region(_make_wanwan_portrait(48))
    assist_res = m.match_region(_embed_in_strip([_make_other_ally_portrait(36)]))
    events = verify_banner_ownership("you have slain an enemy double kill", killer_res, assist_res)
    assert killer_res["matched"] is True
    assert any(e["type"] == "personal_kill" and e["verified_visual"] is True for e in events)


def test_2_another_ally_kill_excluded():
    m = _matcher()
    # Even though other ally has an ally-blue ring, Wanwan portrait is NOT matched
    killer_res = m.match_region(_make_other_ally_portrait(48))
    assist_res = m.match_region(_embed_in_strip([_make_other_ally_portrait(36)]))
    events = verify_banner_ownership("an ally has slain an enemy", killer_res, assist_res)
    assert killer_res["matched"] is False
    assert assist_res["matched"] is False
    assert events == []


def test_3_wanwan_assist_confirmed():
    m = _matcher()
    killer_res = m.match_region(_make_other_ally_portrait(48))
    assist_strip = _embed_in_strip([_make_other_ally_portrait(36), _make_wanwan_portrait(36)])
    assist_res = m.match_region(assist_strip, scales=(24, 32, 36, 40))
    events = verify_banner_ownership("an ally has slain an enemy", killer_res, assist_res)
    assert killer_res["matched"] is False
    assert assist_res["matched"] is True
    assert any(e["type"] == "assist" and e["verified_visual"] is True for e in events)


def test_4_another_ally_assist_excluded():
    m = _matcher()
    # Assist portraits exist, but none of them is Wanwan -> MUST NOT count as Wanwan assist
    killer_res = m.match_region(_make_other_ally_portrait(48))
    assist_strip = _embed_in_strip([_make_other_ally_portrait(36), _make_other_ally_portrait(36)])
    assist_res = m.match_region(assist_strip, scales=(24, 32, 36, 40))
    events = verify_banner_ownership("an ally has slain an enemy", killer_res, assist_res)
    assert assist_res["matched"] is False
    assert events == []


def test_5_wanwan_personal_first_blood_confirmed():
    m = _matcher()
    killer_res = m.match_region(_make_wanwan_portrait(48))
    assist_res = m.match_region(_embed_in_strip([]))
    events = verify_banner_ownership("first blood you have slain an enemy", killer_res, assist_res)
    assert killer_res["matched"] is True
    assert any(e["type"] == "first_blood_wanwan" and e["verified_visual"] is True for e in events)


def test_6_another_ally_first_blood_excluded():
    m = _matcher()
    killer_res = m.match_region(_make_other_ally_portrait(48))
    assist_res = m.match_region(_embed_in_strip([_make_other_ally_portrait(36)]))
    events = verify_banner_ownership("first blood an ally has slain an enemy", killer_res, assist_res)
    assert not any(e["type"] == "first_blood_wanwan" for e in events)
    assert events == []


def test_7_uncertain_or_unreadable_portrait_marked_uncertain_not_confirmed():
    m = _matcher()
    unreadable_res = m.match_region(_make_unreadable_portrait(48))
    assert unreadable_res["matched"] is False
    assert unreadable_res["uncertain"] is True
    assert unreadable_res["readable"] is False

    events = verify_banner_ownership("first blood", unreadable_res, unreadable_res)
    assert any(e["type"] == "first_blood_uncertain" and e["uncertain"] is True and e["verified_visual"] is False for e in events)

    # Uncertain events must NOT be included as confirmed First Blood fights
    samples = [
        {"t": float(t), "combat_intensity": 0.05, "banner_active": (t == 20), "events": events if t == 20 else []}
        for t in range(0, 40)
    ]
    assert extract_wanwan_fights_from_samples(samples, duration=40.0) == []


def test_targeted_resampling_only_covers_suspected_windows():
    # 600s (10-minute) match with only one suspected banner at t=120s
    samples = [
        {"t": float(t), "combat_intensity": 0.05, "banner_active": (t == 120), "events": []}
        for t in range(0, 600)
    ]
    ranges = find_suspected_ranges(samples, duration=600.0, pad_sec=2.0)
    assert ranges == [(118.0, 122.0)]
    total_resampled_sec = sum(e - s for s, e in ranges)
    assert total_resampled_sec == 4.0  # < 1% of full video, never full-video high-FPS
