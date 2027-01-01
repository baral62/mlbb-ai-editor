from __future__ import annotations

"""
Comprehensive tests for reliable Death and Respawn Detection:
- Central-region OCR for "View Death Replay" + numeric countdown directly underneath
- Decreasing countdown tracking and ignoring combat signals while dead
- Ally HP bar rejection during death
- Countdown disappearance without multi-signal respawn confirmation
- Consecutive-frame respawn confirmation
- Missing/unreliable OCR safety
- Respawn-to-fight 10-second validation rule (clip may exceed 10s)
- Maximum 3-second post-death buffer
- Real MLBB alive screenshots false-positive check
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analyzer import extract_wanwan_fights_from_samples  # noqa: E402
from app.cv_analyzer import detect_player_alive_signals  # noqa: E402
from app.fight_tracker import DeathRespawnTracker  # noqa: E402
from app.ocr_engine import scan_death_overlay  # noqa: E402
from app.timeline import consolidate_clips, find_main_overlaps  # noqa: E402

SHOT_DIR = Path("/home/antigravity/upload/3b5855a9-92c9-450d-9822-145e10099297")
REAL_DEATH_SHOT = Path(
    "/home/antigravity/upload/af3ce630-cd5d-40bf-b49c-4f3224f59932/"
    "Screenshot_2027-01-01-17-11-17-876_com.google.android.apps.nbu.files.jpg"
)


def _make_death_screen_frame(
    text: str = "View Death Replay",
    countdown: str | None = "24",
    w: int = 1280,
    h: int = 720,
) -> np.ndarray:
    """Create a synthetic desaturated MLBB death screen with calibrated lower-center overlay."""
    frame = np.full((h, w, 3), (65, 65, 65), dtype=np.uint8)
    if text:
        cv2.putText(
            frame,
            text,
            (int(w * 0.435), int(h * 0.665)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
    if countdown is not None:
        cv2.putText(
            frame,
            countdown,
            (int(w * 0.475), int(h * 0.735)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (250, 250, 250),
            3,
            cv2.LINE_AA,
        )
    return frame


@pytest.mark.skipif(not REAL_DEATH_SHOT.exists(), reason="Real MLBB death-screen screenshot not present")
def test_0_real_mlbb_death_screenshot_ocr_and_rejection():
    img_native = cv2.imread(str(REAL_DEATH_SHOT))
    assert img_native is not None

    # 1. Native resolution (2000x923) AND 1536x707 resolution must both confirm death + countdown 26
    for label, im in [("native", img_native), ("1536x707", cv2.resize(img_native, (1536, 707)))]:
        res = scan_death_overlay(im, fast_mode=False)
        assert res["death_replay_text"] is True, f"{label}: {res}"
        assert res["respawn_countdown"] == 26, f"{label}: {res}"
        assert res["death_overlay_confirmed"] is True, f"{label}: {res}"

        res_fast = scan_death_overlay(im, fast_mode=True)
        assert res_fast["death_overlay_confirmed"] is True, f"{label} fast: {res_fast}"
        assert res_fast["respawn_countdown"] == 26, f"{label} fast: {res_fast}"

        # Alive signals must reject ally blue HP bar and inactive Recall/Regen
        alive = detect_player_alive_signals(im)
        assert alive["player_own_hp_bar_visible"] is False, f"{label}: {alive}"
        assert alive["recall_regen_active"] is False, f"{label}: {alive}"

    # 2. Same real screenshot with "View Death Replay" text masked out -> MUST reject
    h, w = img_native.shape[:2]
    no_text = img_native.copy()
    no_text[int(h * 0.635) : int(h * 0.680), int(w * 0.43) : int(w * 0.57)] = (50, 50, 50)
    res_no_text = scan_death_overlay(no_text, fast_mode=False)
    assert res_no_text["death_overlay_confirmed"] is False, res_no_text

    # 3. Same real screenshot with countdown "26" masked out -> MUST reject
    no_num = img_native.copy()
    no_num[int(h * 0.67) : int(h * 0.75), int(w * 0.46) : int(w * 0.54)] = (50, 50, 50)
    res_no_num = scan_death_overlay(no_num, fast_mode=False)
    assert res_no_num["death_overlay_confirmed"] is False, res_no_num


def test_1_death_countdown_ocr_requires_both_text_and_number():
    # Both "View Death Replay" and numeric countdown "24" -> confirmed
    frame_both = _make_death_screen_frame("View Death Replay", "24")
    res = scan_death_overlay(frame_both, fast_mode=False)
    assert res["death_replay_text"] is True, res
    assert res["respawn_countdown"] == 24, res
    assert res["death_overlay_confirmed"] is True, res

    # Text only (no number) -> NOT confirmed
    frame_text_only = _make_death_screen_frame("View Death Replay", None)
    res_t = scan_death_overlay(frame_text_only, fast_mode=False)
    assert res_t["death_overlay_confirmed"] is False, res_t

    # Number only (no "View Death Replay" text) -> NOT confirmed
    frame_num_only = _make_death_screen_frame("", "18")
    res_n = scan_death_overlay(frame_num_only, fast_mode=False)
    assert res_n["death_overlay_confirmed"] is False, res_n


def test_2_decreasing_countdown_tracking_and_unreliable_ocr():
    tr = DeathRespawnTracker(confirm_frames=2)

    # Confirm death at t=50 with countdown=22
    r0 = tr.update(50.0, death_overlay_confirmed=True, respawn_countdown=22)
    assert r0["death_confirmed"] is True
    assert r0["is_dead"] is True
    assert r0["last_countdown"] == 22

    # Decreasing countdown 21 -> 20
    r1 = tr.update(51.0, death_overlay_confirmed=True, respawn_countdown=21)
    assert r1["is_dead"] is True
    assert r1["countdown_decreasing"] is True
    assert r1["last_countdown"] == 21

    # Missing/unreliable OCR on one frame (None) while still dead (no alive signals) -> stays DEAD
    r_miss = tr.update(52.0, death_overlay_confirmed=False, respawn_countdown=None)
    assert r_miss["is_dead"] is True
    assert r_miss["respawn_confirmed"] is False

    # Countdown resumes at 19 -> still DEAD and decreasing
    r2 = tr.update(53.0, death_overlay_confirmed=True, respawn_countdown=19)
    assert r2["is_dead"] is True
    assert r2["countdown_decreasing"] is True
    assert r2["last_countdown"] == 19


def test_3_ally_hp_bar_during_death_never_confirms_own_hp_or_respawn():
    # Desaturated dead screen with an ALLY blue HP bar in center AND an off-center green bar
    frame = np.full((720, 1280, 3), (65, 65, 65), dtype=np.uint8)
    # Ally blue/cyan HP bar directly in center (BGR: high B, high G, low R -> HSV H ~ 100)
    cv2.rectangle(frame, (580, 310), (690, 322), (235, 190, 40), -1)
    # Off-center green bar on left side (x=200..310, outside player's centered self-hero band)
    cv2.rectangle(frame, (200, 310), (310, 322), (40, 225, 40), -1)

    sig = detect_player_alive_signals(frame)
    assert sig["player_own_hp_bar_visible"] is False, sig
    assert sig["recall_regen_active"] is False, sig


def test_4_countdown_disappearance_alone_and_consecutive_frame_confirmation():
    tr = DeathRespawnTracker(confirm_frames=2)
    tr.update(50.0, death_overlay_confirmed=True, respawn_countdown=5)

    # Countdown disappears, but NO alive signals -> MUST stay DEAD / unconfirmed
    r1 = tr.update(
        55.0,
        death_overlay_confirmed=False,
        respawn_countdown=None,
        player_hero_visible=False,
        player_own_hp_bar_visible=False,
        recall_regen_active=False,
    )
    assert r1["is_dead"] is True
    assert r1["respawn_confirmed"] is False

    # Partial alive signals (hero visible, but own HP bar missing) -> MUST stay DEAD
    r2 = tr.update(
        56.0,
        death_overlay_confirmed=False,
        respawn_countdown=None,
        player_hero_visible=True,
        player_own_hp_bar_visible=False,
        recall_regen_active=True,
    )
    assert r2["is_dead"] is True
    assert r2["respawn_confirmed"] is False

    # 1st consecutive frame with ALL alive signals -> still pending (requires 2 consecutive frames)
    r3 = tr.update(
        57.0,
        death_overlay_confirmed=False,
        respawn_countdown=None,
        player_hero_visible=True,
        player_own_hp_bar_visible=True,
        recall_regen_active=True,
    )
    assert r3["is_dead"] is True
    assert r3["respawn_confirmed"] is False

    # 2nd consecutive frame with ALL alive signals -> CONFIRMED at exact first alive frame (57.0)
    r4 = tr.update(
        58.0,
        death_overlay_confirmed=False,
        respawn_countdown=None,
        player_hero_visible=True,
        player_own_hp_bar_visible=True,
        recall_regen_active=True,
    )
    assert r4["is_dead"] is False
    assert r4["respawn_confirmed"] is True
    assert r4["respawn_timestamp"] == 57.0


def _make_full_death_respawn_samples(fight_after_respawn_at: float | None) -> list[dict]:
    """
    130s sequence:
    - Fight 1: 42..50s; player dies at t=50s (death_overlay_confirmed=True, countdown=22..1 over 50..71s)
    - Stray ally fight noise at t=60..63s during countdown -> MUST be ignored
    - Respawn confirmed at t=72s (all alive signals on t=72 and t=73)
    - Optional Fight 2 starting at `fight_after_respawn_at` for 12s (so clip exceeds 10s!)
    """
    samples = []
    for t in range(0, 131):
        in_f1 = 42 <= t <= 49
        in_dead = 50 <= t <= 71
        in_stray = 60 <= t <= 63
        in_f2 = fight_after_respawn_at is not None and fight_after_respawn_at <= t <= (fight_after_respawn_at + 12)
        alive = not in_dead
        samples.append({
            "t": float(t),
            "combat_intensity": 0.78 if (in_f1 or in_f2 or in_stray) else 0.10,
            "fight_confidence": 0.80 if (in_f1 or in_f2 or in_stray) else 0.05,
            "enemy_hero_count": 1 if (in_f1 or in_f2 or in_stray) else 0,
            "death_overlay_confirmed": in_dead,
            "respawn_countdown": (72 - t) if in_dead else None,
            "player_dead": in_dead,
            "player_hero_visible": alive,
            "player_own_hp_bar_visible": alive,
            "recall_regen_active": alive,
            "kda_kill_inc": False,
            "kda_assist_inc": False,
            "kda_death_inc": (t == 50),
            "banner_active": False,
            "events": [],
            "resampled": False,
        })
    return samples


def test_5_death_max_3s_buffer_and_respawn_fight_within_10s():
    # Respawn at t=72s; genuine fight starts at t=80s (8s after respawn <= 10s) and lasts 12s (80..92s).
    # Clip 1 (death): 37..53s (max 3s after death at 50s; countdown 54..71s and stray combat 60..63s excluded).
    # Clip 2 (respawn + fight): 72..97s (25s total > 10s, starting from exact respawn timestamp 72s).
    samples = _make_full_death_respawn_samples(fight_after_respawn_at=80.0)
    raw = extract_wanwan_fights_from_samples(samples, duration=130.0)
    clips = consolidate_clips(raw, duration=130.0)
    assert len(clips) == 2, clips
    assert clips[0]["source_start"] == 37.0 and clips[0]["source_end"] == 53.0
    assert clips[1]["source_start"] == 72.0 and clips[1]["source_end"] == 97.0
    assert (clips[1]["source_end"] - clips[1]["source_start"]) > 10.0
    assert find_main_overlaps(clips) == []


def test_6_respawn_without_fight_within_10s_discards_respawn():
    # Respawn at t=72s; next fight starts at t=96s (24s after respawn > 10s).
    # Respawn footage discarded; Clip 2 uses normal 5s pre-buffer (91..113s).
    samples = _make_full_death_respawn_samples(fight_after_respawn_at=96.0)
    raw = extract_wanwan_fights_from_samples(samples, duration=130.0)
    clips = consolidate_clips(raw, duration=130.0)
    assert len(clips) == 2, clips
    assert clips[0]["source_start"] == 37.0 and clips[0]["source_end"] == 53.0
    assert clips[1]["source_start"] == 91.0 and clips[1]["source_end"] == 113.0
    assert find_main_overlaps(clips) == []


@pytest.mark.skipif(not SHOT_DIR.exists(), reason="Real MLBB screenshots not present")
def test_7_real_alive_screenshots_never_false_trigger_death_overlay():
    # None of the 12 real alive gameplay screenshots should falsely confirm death overlay
    shots = sorted(SHOT_DIR.glob("*.jpg"))
    assert len(shots) == 14
    for p in shots:
        img = cv2.imread(str(p))
        assert img is not None
        res = scan_death_overlay(img, fast_mode=True)
        assert res["death_overlay_confirmed"] is False, f"False death overlay on {p.name}: {res}"


def test_8_temporal_countdown_validation_noisy_and_missing_sequences():
    # 1. Valid countdown sequence: 26, 25, 24, 23
    tr = DeathRespawnTracker(confirm_frames=2, countdown_tolerance_sec=2.0)
    assert tr.update(50.0, death_overlay_confirmed=True, respawn_countdown=26)["last_countdown"] == 26
    for dt, val in ((51.0, 25), (52.0, 24), (53.0, 23)):
        r = tr.update(dt, death_overlay_confirmed=True, respawn_countdown=val)
        assert r["is_dead"] is True
        assert r["countdown_decreasing"] is True
        assert r["countdown_rejected"] is False
        assert r["last_countdown"] == val

    # Missing countdown reading at t=54 followed by valid 21 at t=55 -> stays DEAD and accepts 21
    r_miss = tr.update(54.0, death_overlay_confirmed=False, respawn_countdown=None)
    assert r_miss["is_dead"] is True
    assert r_miss["last_countdown"] == 23
    r_resume = tr.update(55.0, death_overlay_confirmed=True, respawn_countdown=21)
    assert r_resume["countdown_rejected"] is False
    assert r_resume["last_countdown"] == 21

    # Respawn transition resets countdown tracking cleanly
    tr.update(76.0, player_hero_visible=True, player_own_hp_bar_visible=True, recall_regen_active=True)
    r_resp = tr.update(77.0, player_hero_visible=True, player_own_hp_bar_visible=True, recall_regen_active=True)
    assert r_resp["respawn_confirmed"] is True
    assert tr.last_countdown is None and tr.last_countdown_t is None

    # 2. Noisy sequence on a new death: 19, 1, 41, 1 -> outliers rejected, last_countdown stays 19
    r_d2 = tr.update(540.0, death_overlay_confirmed=True, respawn_countdown=19)
    assert r_d2["death_confirmed"] is True
    assert r_d2["last_countdown"] == 19
    for dt, noisy in ((541.0, 1), (542.0, 41), (543.0, 1)):
        rn = tr.update(dt, death_overlay_confirmed=True, respawn_countdown=noisy)
        assert rn["is_dead"] is True
        assert rn["countdown_rejected"] is True
        assert rn["last_countdown"] == 19  # never overwritten by noisy outlier


def test_9_death_replay_text_without_countdown_confirms_death_and_noise_rejected():
    # 1. Death Replay text absent + countdown-like visual noise -> MUST stay ALIVE
    tr = DeathRespawnTracker(confirm_frames=2)
    r_noise = tr.update(
        100.0,
        death_overlay_confirmed=False,
        death_replay_text=False,
        respawn_countdown=19,
        player_own_hp_bar_visible=False,
    )
    assert r_noise["is_dead"] is False
    assert r_noise["death_confirmed"] is False

    # 2. Death Replay text present + player's own HP bar VISIBLE (no countdown) -> MUST stay ALIVE
    r_alive_hp = tr.update(
        101.0,
        death_overlay_confirmed=False,
        death_replay_text=True,
        respawn_countdown=None,
        player_own_hp_bar_visible=True,
    )
    assert r_alive_hp["is_dead"] is False

    # 3. Death Replay text present + player's own HP bar ABSENT + countdown missing -> CONFIRMS DEAD
    r_dead = tr.update(
        154.0,
        death_overlay_confirmed=False,
        death_replay_text=True,
        respawn_countdown=None,
        player_own_hp_bar_visible=False,
    )
    assert r_dead["is_dead"] is True
    assert r_dead["death_confirmed"] is True

    # 4. Death-to-respawn transition after 2 consecutive frames of all alive signals
    tr.update(162.0, player_hero_visible=True, player_own_hp_bar_visible=True, recall_regen_active=True)
    r_resp = tr.update(163.0, player_hero_visible=True, player_own_hp_bar_visible=True, recall_regen_active=True)
    assert r_resp["is_dead"] is False
    assert r_resp["respawn_confirmed"] is True
    assert r_resp["respawn_timestamp"] == 162.0


def test_10_dead_state_suppresses_enemy_tracking_and_clears_stale_tracks_after_respawn():
    from app.diagnostic_enricher import enrich_frame_signals
    from app.fight_tracker import EnemyHPBarTracker

    # Build a synthetic death frame that ALSO has a visible enemy hero HP bar (death camera spectating)
    dead_with_enemy = _make_death_screen_frame("View Death Replay", "18", w=1280, h=720)
    cv2.putText(dead_with_enemy, "EnemyHero", (400, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1)
    cv2.rectangle(dead_with_enemy, (370, 215), (510, 238), (20, 20, 20), -1)
    cv2.putText(dead_with_enemy, "12", (374, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 2)
    cv2.rectangle(dead_with_enemy, (398, 220), (505, 232), (35, 35, 230), -1)

    hp_tr = EnemyHPBarTracker()
    dr_tr = DeathRespawnTracker(confirm_frames=2)

    # 1. Initial death-confirmation frame (t=546): enters DEAD cleanly
    sig0, st = enrich_frame_signals(dead_with_enemy, 546.0, hp_tracker=hp_tr, death_tracker=dr_tr, fast_mode=False)
    assert sig0["player_dead"] is True

    # 2. Subsequent dead-camera frame (t=551) with enemy hero visible -> MUST suppress enemy tracking & clear stale tracks
    sig1, st = enrich_frame_signals(dead_with_enemy, 551.0, prev_cv_state=st, hp_tracker=hp_tr, death_tracker=dr_tr, fast_mode=False)
    assert sig1["player_dead"] is True
    assert sig1["enemy_hero_count"] == 0
    assert sig1["enemy_hp_dropped"] is False
    assert sig1["target_type"] == "unknown"
    assert hp_tr._tracks == []

    # 3. After respawn (2 consecutive alive frames), normal enemy hero tracking resumes cleanly with NO stale track
    alive_with_enemy = np.full((720, 1280, 3), (60, 95, 55), dtype=np.uint8)
    # Player own green HP bar + active bottom-center Recall/Regen controls
    cv2.rectangle(alive_with_enemy, (590, 310), (690, 322), (35, 225, 45), -1)
    cv2.rectangle(alive_with_enemy, (570, 590), (710, 660), (220, 180, 40), -1)
    # Enemy hero HP bar at same position as dead-camera enemy
    cv2.putText(alive_with_enemy, "EnemyHero", (400, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1)
    cv2.rectangle(alive_with_enemy, (370, 215), (510, 238), (20, 20, 20), -1)
    cv2.putText(alive_with_enemy, "12", (374, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 2)
    cv2.rectangle(alive_with_enemy, (398, 220), (505, 232), (35, 35, 230), -1)

    # Frame 1 of respawn (still pending confirmation -> dead=True, suppressed)
    s_r1, st = enrich_frame_signals(alive_with_enemy, 565.0, prev_cv_state=st, hp_tracker=hp_tr, death_tracker=dr_tr, fast_mode=True)
    assert s_r1["player_dead"] is True
    assert s_r1["enemy_hero_count"] == 0

    # Frame 2 of respawn -> respawn confirmed, normal enemy hero tracking resumes fresh (no stale drop)
    s_r2, st = enrich_frame_signals(alive_with_enemy, 566.0, prev_cv_state=st, hp_tracker=hp_tr, death_tracker=dr_tr, fast_mode=True)
    assert s_r2["player_dead"] is False
    assert s_r2["player_respawn"] is True
    assert s_r2["enemy_hero_count"] == 1
    assert s_r2["enemy_hp_dropped"] is False
    assert s_r2["target_type"] == "enemy_hero"



