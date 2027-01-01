from __future__ import annotations

"""
Real MLBB Wanwan screenshot tests using the user's attached 2000x923 gameplay screenshots.
Verifies:
- High-resolution ROI OCR for real kill banners (Solo Kill, Shut Down, Killing Spree,
  Mega Kill, Unstoppable, Triple Kill, Maniac, Has Slain)
- Local Wanwan portrait recognition on left killer slot + defeated enemy portrait on right
- Skin/non-kill overlay filtering (Superb Control, bottom-right K.O. PERFECT)
- Victory screen and Final Scoreboard detection + KDA extraction
"""

import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ocr_engine import (  # noqa: E402
    read_top_right_kda,
    reset_default_matcher,
    scan_banner_frame,
    scan_outcome_and_scoreboard,
)
from app.portrait_matcher import WANWAN_REF_DIR, WanwanPortraitMatcher  # noqa: E402

SHOT_DIR = Path("/home/antigravity/upload/3b5855a9-92c9-450d-9822-145e10099297")
HAS_SHOTS = SHOT_DIR.exists() and (WANWAN_REF_DIR / "wanwan_pov_ref.png").exists()


@pytest.mark.skipif(not HAS_SHOTS, reason="Real MLBB screenshots or local Wanwan reference not present")
def test_real_wanwan_kill_banners_and_portraits():
    reset_default_matcher()
    matcher = WanwanPortraitMatcher()
    assert matcher.has_templates

    kill_shots = [
        "Screenshot_2026-12-31-11-08-23-546_com.google.android.apps.nbu.files.jpg",  # Solo Kill + K.O. PERFECT overlay
        "Screenshot_2026-12-31-11-09-25-457_com.google.android.apps.nbu.files.jpg",  # Has Slain
        "Screenshot_2026-12-31-11-09-37-494_com.google.android.apps.nbu.files.jpg",  # Shut Down
        "Screenshot_2026-12-31-11-09-56-562_com.google.android.apps.nbu.files.jpg",  # Killing Spree
        "Screenshot_2026-12-31-11-10-18-522_com.google.android.apps.nbu.files.jpg",  # Mega Kill
        "Screenshot_2026-12-31-11-10-33-296_com.google.android.apps.nbu.files.jpg",  # Unstoppable
        "Screenshot_2026-12-31-11-13-19-133_com.google.android.apps.nbu.files.jpg",  # Has Slain
        "Screenshot_2026-12-31-11-13-44-176_com.google.android.apps.nbu.files.jpg",  # Killing Spree
        "Screenshot_2026-12-31-11-14-07-389_com.google.android.apps.nbu.files.jpg",  # Mega Kill
        "Screenshot_2026-12-31-11-14-28-178_com.google.android.apps.nbu.files.jpg",  # Triple Kill
        "Screenshot_2026-12-31-11-19-07-212_com.google.android.apps.nbu.files.jpg",  # Maniac (with assist portrait below)
    ]

    for name in kill_shots:
        img = cv2.imread(str(SHOT_DIR / name))
        assert img is not None, name
        res = scan_banner_frame(img, portrait_matcher=matcher)
        assert res["killer_match"]["matched"] is True, f"Missed Wanwan killer portrait on {name}: {res['killer_match']}"
        assert res["victim_present"] is True, f"Missed victim portrait on {name}"
        assert any(e["type"] == "personal_kill" and e["verified_visual"] is True for e in res["events"]), (
            f"Missed personal_kill on {name}: ocr={res['cleaned_text']!r} events={res['events']}"
        )


@pytest.mark.skipif(not HAS_SHOTS, reason="Real MLBB screenshots or local Wanwan reference not present")
def test_real_non_kill_banner_ignored():
    matcher = WanwanPortraitMatcher()
    # Superb Control x3 is NOT a kill banner
    img = cv2.imread(str(SHOT_DIR / "Screenshot_2026-12-31-11-09-15-398_com.google.android.apps.nbu.files.jpg"))
    res = scan_banner_frame(img, portrait_matcher=matcher)
    assert res["events"] == [], f"Non-kill banner falsely triggered: {res['events']}"


@pytest.mark.skipif(not HAS_SHOTS, reason="Real MLBB screenshots or local Wanwan reference not present")
def test_real_victory_and_scoreboard_screens():
    victory_img = cv2.imread(str(SHOT_DIR / "Screenshot_2026-12-31-11-14-40-744_com.google.android.apps.nbu.files.jpg"))
    v_res = scan_outcome_and_scoreboard(victory_img)
    assert v_res["outcome"] == "victory", v_res

    sb_img = cv2.imread(str(SHOT_DIR / "Screenshot_2026-12-31-11-14-53-029_com.google.android.apps.nbu.files.jpg"))
    sb_res = scan_outcome_and_scoreboard(sb_img)
    assert sb_res["outcome"] == "victory", sb_res
    assert sb_res["is_scoreboard"] is True, sb_res
    assert sb_res["final_kda"] == (20, 4, 6), sb_res

    # Top-right KDA on 11-19-07 (MANIAC: 14 / 2 / 1)
    maniac_img = cv2.imread(str(SHOT_DIR / "Screenshot_2026-12-31-11-19-07-212_com.google.android.apps.nbu.files.jpg"))
    assert read_top_right_kda(maniac_img) == (14, 2, 1)


@pytest.mark.skipif(not HAS_SHOTS, reason="Real MLBB screenshots not present")
def test_real_all_14_screenshots_kda_ocr():
    expected = {
        # Bright-background 0 vs 4 fix: must read (1, 0, 0), NOT (1, 4, 0)
        "Screenshot_2026-12-31-11-08-23-546_com.google.android.apps.nbu.files.jpg": (1, 0, 0),
        "Screenshot_2026-12-31-11-09-15-398_com.google.android.apps.nbu.files.jpg": (1, 1, 0),
        "Screenshot_2026-12-31-11-09-25-457_com.google.android.apps.nbu.files.jpg": (2, 1, 0),
        "Screenshot_2026-12-31-11-09-37-494_com.google.android.apps.nbu.files.jpg": (3, 1, 0),
        "Screenshot_2026-12-31-11-09-56-562_com.google.android.apps.nbu.files.jpg": (4, 1, 0),
        "Screenshot_2026-12-31-11-10-18-522_com.google.android.apps.nbu.files.jpg": (5, 1, 0),
        "Screenshot_2026-12-31-11-10-33-296_com.google.android.apps.nbu.files.jpg": (6, 1, 0),
        "Screenshot_2026-12-31-11-13-19-133_com.google.android.apps.nbu.files.jpg": (16, 4, 4),
        # Partial KDA (missing assist digit): K and D preserved safely, A is None
        "Screenshot_2026-12-31-11-13-44-176_com.google.android.apps.nbu.files.jpg": (17, 4, None),
        "Screenshot_2026-12-31-11-14-07-389_com.google.android.apps.nbu.files.jpg": (18, 4, None),
        "Screenshot_2026-12-31-11-14-28-178_com.google.android.apps.nbu.files.jpg": (20, 4, None),
        # Victory and Scoreboard screens have no top-right gameplay KDA HUD
        "Screenshot_2026-12-31-11-14-40-744_com.google.android.apps.nbu.files.jpg": None,
        "Screenshot_2026-12-31-11-14-53-029_com.google.android.apps.nbu.files.jpg": None,
        # Two-digit K=14 must not be eroded to 1 by thr=175
        "Screenshot_2026-12-31-11-19-07-212_com.google.android.apps.nbu.files.jpg": (14, 2, 1),
    }
    assert len(expected) == 14
    for name, exp in expected.items():
        img = cv2.imread(str(SHOT_DIR / name))
        assert img is not None, name
        got = read_top_right_kda(img)
        assert got == exp, f"{name}: expected {exp}, got {got}"


@pytest.mark.skipif(not HAS_SHOTS, reason="Real MLBB screenshots or local Wanwan reference not present")
def test_real_small_assist_portrait_validation():
    from app.ocr_engine import verify_banner_ownership
    from app.portrait_matcher import crop_all_banner_portraits

    matcher = WanwanPortraitMatcher()
    # 1. On real MANIAC screenshot (11-19-07), the small assist portrait below Wanwan is another ally hero (NOT Wanwan)
    maniac_img = cv2.imread(str(SHOT_DIR / "Screenshot_2026-12-31-11-19-07-212_com.google.android.apps.nbu.files.jpg"))
    _, _, real_assist_roi = crop_all_banner_portraits(maniac_img)
    ally_assist_res = matcher.match_region(real_assist_roi, scales=(28, 36, 44, 52))
    assert ally_assist_res["matched"] is False, f"Other ally small assist portrait falsely matched Wanwan: {ally_assist_res}"

    # 2. When Wanwan's real reference portrait is scaled to real small assist-portrait size (44x44)
    #    inside the real assist strip, it is matched and confirmed as a Wanwan assist
    wanwan_ref = cv2.imread(str(WANWAN_REF_DIR / "wanwan_pov_ref.png"))
    small_wanwan = cv2.resize(wanwan_ref, (44, 44), interpolation=cv2.INTER_AREA)
    composite_strip = real_assist_roi.copy()
    composite_strip[10:54, 80:124] = small_wanwan
    wanwan_assist_res = matcher.match_region(composite_strip, scales=(28, 36, 44, 52))
    assert wanwan_assist_res["matched"] is True, f"Small Wanwan assist portrait not matched: {wanwan_assist_res}"
    events = verify_banner_ownership("an ally has slain an enemy", {"matched": False, "uncertain": False, "score": 0.2}, wanwan_assist_res)
    assert any(e["type"] == "assist" and e["verified_visual"] is True for e in events)


def test_1080p_enemy_hero_hp_bar_excludes_minions_and_bosses():
    import numpy as np
    from app.cv_analyzer import detect_enemy_hero_hp_bars

    # 1920x1080 synthetic playfield frame
    frame = np.full((1080, 1920, 3), (60, 95, 55), dtype=np.uint8)
    # 1. Minion bar (too narrow/thin: 40x6) -> MUST be excluded
    cv2.rectangle(frame, (500, 400), (540, 406), (30, 30, 220), -1)
    # 2. Turtle/Lord wide boss bar (320x18) -> MUST be excluded
    cv2.rectangle(frame, (700, 300), (1020, 318), (20, 20, 20), -1)
    cv2.rectangle(frame, (704, 303), (1016, 315), (30, 30, 225), -1)
    # 3. Genuine enemy hero HP bar (130x14 with dark frame + level badge + player name above bar) -> MUST be detected
    cv2.putText(frame, "EnemyHero", (910, 510), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1)
    cv2.rectangle(frame, (870, 514), (1035, 540), (20, 20, 20), -1)
    cv2.putText(frame, "12", (874, 533), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 2)
    cv2.rectangle(frame, (900, 520), (1030, 534), (35, 35, 230), -1)

    res = detect_enemy_hero_hp_bars(frame)
    assert res["enemy_hero_count"] == 1, res
    bx, by, bw, bh, _ = res["bars"][0]
    assert 880 <= bx <= 920 and 510 <= by <= 540


@pytest.mark.skipif(not HAS_SHOTS, reason="Real MLBB screenshots not present")
def test_real_gameplay_enemy_hero_hp_bars():
    from app.cv_analyzer import detect_enemy_hero_hp_bars

    # Frames with visible enemy hero red HP bars in playfield (including top-edge enemy hero on 11-09-15)
    for name in (
        "Screenshot_2026-12-31-11-19-07-212_com.google.android.apps.nbu.files.jpg",  # Kazutora enemy hero
        "Screenshot_2026-12-31-11-09-15-398_com.google.android.apps.nbu.files.jpg",  # AniketBajrangi near top edge
        "Screenshot_2026-12-31-11-09-25-457_com.google.android.apps.nbu.files.jpg",
        "Screenshot_2026-12-31-11-14-07-389_com.google.android.apps.nbu.files.jpg",
    ):
        img = cv2.imread(str(SHOT_DIR / name))
        res = detect_enemy_hero_hp_bars(img)
        assert res["enemy_hero_count"] >= 1, f"Missed enemy hero HP bar on {name}: {res}"

    # Frames with NO enemy hero red HP bar (K.O. PERFECT red overlay, Victory, Scoreboard)
    for name in (
        "Screenshot_2026-12-31-11-08-23-546_com.google.android.apps.nbu.files.jpg",
        "Screenshot_2026-12-31-11-14-40-744_com.google.android.apps.nbu.files.jpg",
        "Screenshot_2026-12-31-11-14-53-029_com.google.android.apps.nbu.files.jpg",
    ):
        img = cv2.imread(str(SHOT_DIR / name))
        res = detect_enemy_hero_hp_bars(img)
        assert res["enemy_hero_count"] == 0, f"False positive enemy hero HP bar on {name}: {res}"
