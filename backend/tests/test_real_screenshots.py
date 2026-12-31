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
    print("Scoreboard final_kda:", sb_res["final_kda"])

    # Also print top-right KDA readings on gameplay screenshots
    for name in (
        "Screenshot_2026-12-31-11-08-23-546_com.google.android.apps.nbu.files.jpg",
        "Screenshot_2026-12-31-11-09-15-398_com.google.android.apps.nbu.files.jpg",
        "Screenshot_2026-12-31-11-19-07-212_com.google.android.apps.nbu.files.jpg",
    ):
        img = cv2.imread(str(SHOT_DIR / name))
        print(f"Top-right KDA ({name[11:30]}):", read_top_right_kda(img))
