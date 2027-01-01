from __future__ import annotations

"""
Comprehensive validation tests for temporal KDA tracking, per-hero HP bar tracking,
player participation confidence scoring, negative cases (minions, jungle, turrets,
bosses, nearby non-participating fights), and OCR blur/glitch resilience.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analyzer import extract_wanwan_fights_from_samples  # noqa: E402
from app.cv_analyzer import detect_enemy_hero_hp_bars  # noqa: E402
from app.fight_tracker import (  # noqa: E402
    EnemyHPBarTracker,
    KDATracker,
    compute_fight_confidence,
)
from app.timeline import consolidate_clips, find_main_overlaps  # noqa: E402


def test_kda_tracker_kill_assist_death_dedup_and_ocr_glitch_resilience():
    tr = KDATracker()
    # Baseline 0/0/0
    r0 = tr.update((0, 0, 0))
    assert r0["confirmed_kda"] == (0, 0, 0)
    assert not r0["kill_confirmed"] and not r0["assist_confirmed"] and not r0["death_confirmed"]

    # Blurry / obstructed HUD frames (None) and impossible OCR glitch (9, 0, 0) -> rejected
    assert tr.update(None)["confirmed_kda"] == (0, 0, 0)
    glitch = tr.update((9, 0, 0))
    assert glitch["ocr_rejected"] is True
    assert glitch["kill_confirmed"] is False

    # Personal kill: 0/0/0 -> 1/0/0 confirmed on 2nd consistent frame, never double-counted on 3rd
    assert tr.update((1, 0, 0))["kill_confirmed"] is False
    r_kill = tr.update((1, 0, 0))
    assert r_kill["kill_confirmed"] is True
    assert tr.update((1, 0, 0))["kill_confirmed"] is False  # no double count

    # Personal assist: 1/0/0 -> 1/0/1 (corroborated by banner -> immediate, never double-counted)
    r_ast = tr.update((1, 0, 1), corroborated_by_banner=True)
    assert r_ast["assist_confirmed"] is True
    assert tr.update((1, 0, 1))["assist_confirmed"] is False

    # Personal death: 1/0/1 -> 1/1/1
    assert tr.update((1, 1, 1))["death_confirmed"] is False
    r_death = tr.update((1, 1, 1))
    assert r_death["death_confirmed"] is True
    assert tr.total_kill_changes == 1
    assert tr.total_assist_changes == 1
    assert tr.total_death_changes == 1


def test_kda_tracker_partial_readings_and_no_false_increments():
    tr = KDATracker()
    # Baseline must NEVER initialize from a partial reading (missing assist digit)
    r_init = tr.update((16, 4, None))
    assert r_init["confirmed_kda"] is None
    assert r_init["kill_confirmed"] is False
    assert r_init["assist_confirmed"] is False
    assert r_init["death_confirmed"] is False

    # Initialize baseline with 2 consecutive full readings (16, 4, 4)
    assert tr.update((16, 4, 4))["confirmed_kda"] is None
    r0 = tr.update((16, 4, 4))
    assert r0["confirmed_kda"] == (16, 4, 4)

    # Partial reading with missing assist digit (17, 4, None):
    # First frame is pending (requires 2 consecutive frames or banner confirmation)
    p1 = tr.update((17, 4, None))
    assert p1["kill_confirmed"] is False
    assert p1["assist_confirmed"] is False
    assert p1["death_confirmed"] is False

    # Second consecutive partial reading (17, 4, None):
    # Confirms kill increment (16 -> 17), carries forward A=4, NEVER triggers assist increment
    p2 = tr.update((17, 4, None))
    assert p2["kill_confirmed"] is True
    assert p2["assist_confirmed"] is False
    assert p2["death_confirmed"] is False
    assert p2["confirmed_kda"] == (17, 4, 4)

    # Subsequent identical partial reading does not double-count
    p3 = tr.update((17, 4, None))
    assert p3["kill_confirmed"] is False
    assert p3["confirmed_kda"] == (17, 4, 4)

    # Partial reading with missing kill digit (None, 4, 5) + banner corroboration:
    # Confirms assist (4 -> 5), carries forward K=17, NEVER triggers kill increment
    p4 = tr.update((None, 4, 5), corroborated_by_banner=True)
    assert p4["assist_confirmed"] is True
    assert p4["kill_confirmed"] is False
    assert p4["death_confirmed"] is False
    assert p4["confirmed_kda"] == (17, 4, 5)

    # Partial reading with fewer than 2 readable digits is rejected safely
    p5 = tr.update((18, None, None))
    assert p5["ocr_rejected"] is True
    assert p5["kill_confirmed"] is False
    assert p5["confirmed_kda"] == (17, 4, 5)

    # Single-frame glitch on K (19, 4, None) followed by normal (17, 4, None) -> no false increment
    assert tr.update((19, 4, None))["kill_confirmed"] is False
    assert tr.update((17, 4, None))["kill_confirmed"] is False
    assert tr.total_kill_changes == 1
    assert tr.total_assist_changes == 1
    assert tr.total_death_changes == 0


def test_enemy_hp_bar_tracker_moving_enemy_and_hp_reduction():
    tracker = EnemyHPBarTracker()
    # Frame 1: enemy hero at x=600, y=400, red_px=1400
    r1 = tracker.update([(600, 400, 120, 14, 1400)], frame_w=1920)
    assert r1["tracked_enemy_count"] == 1
    assert r1["persistent_enemy_count"] == 0
    assert r1["enemy_hp_reduced"] is False

    # Frame 2: same enemy moved right/down to x=670, y=420 and took damage (red_px=950)
    r2 = tracker.update([(670, 420, 95, 14, 950)], frame_w=1920)
    assert r2["tracked_enemy_count"] == 1
    assert r2["persistent_enemy_count"] == 1
    assert r2["enemy_hp_reduced"] is True
    assert r2["max_hp_drop_ratio"] > 0.25


def test_partial_low_hp_and_screen_edge_enemy_hero_detected_while_negatives_excluded():
    frame = np.full((1080, 1920, 3), (60, 95, 55), dtype=np.uint8)

    # 1. Partial low-HP enemy hero bar near left-middle screen edge (x=220, y=500):
    #    dark empty hero bar frame 130x18 with left level badge + player name + 50x12 red sliver -> MUST be detected
    cv2.putText(frame, "Hero", (222, 492), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1)
    cv2.rectangle(frame, (192, 496), (345, 520), (20, 20, 20), -1)
    cv2.putText(frame, "9", (198, 514), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 2)
    cv2.rectangle(frame, (220, 502), (270, 514), (35, 35, 230), -1)

    # 2. Negative: Minion bar (38x5, no hero frame) -> excluded
    cv2.rectangle(frame, (700, 600), (738, 605), (30, 30, 220), -1)

    # 3. Negative: Jungle monster / Turtle / Lord wide boss bar (310x18) -> excluded
    cv2.rectangle(frame, (800, 260), (1120, 282), (20, 20, 20), -1)
    cv2.rectangle(frame, (805, 263), (1115, 279), (30, 30, 225), -1)

    # 4. Negative: Bottom-right K.O. / skill red overlay (inside masked HUD) -> excluded
    cv2.rectangle(frame, (1400, 820), (1530, 834), (35, 35, 230), -1)

    res = detect_enemy_hero_hp_bars(frame)
    assert res["enemy_hero_count"] == 1, res


def test_confidence_scoring_fights_vs_non_participating_fights():
    # 1. Unsuccessful / nobody-dies fight: enemy HP reduced + player attack -> MUST detect
    nobody_dies = compute_fight_confidence(
        enemy_hero_count=1,
        persistent_enemy_count=1,
        enemy_hp_reduced=True,
        player_attack_active=True,
    )
    assert nobody_dies["is_fight"] is True

    # 2. Player damaged near enemy hero (ambush / failed attack) -> MUST detect
    player_hit = compute_fight_confidence(
        enemy_hero_count=1,
        player_hp_reduced=True,
    )
    assert player_hit["is_fight"] is True

    # 3. Nearby fight between OTHER players WITHOUT player participation -> MUST exclude
    other_players = compute_fight_confidence(
        enemy_hero_count=2,
        persistent_enemy_count=2,
        enemy_hp_reduced=True,
        player_attack_active=False,
        skill_cooldown_changed=False,
        damage_indicator_active=False,
        player_hp_reduced=False,
    )
    assert other_players["is_fight"] is False

    # 4. Personal death confirmed via KDA -> MUST detect
    death_fight = compute_fight_confidence(kda_death=True)
    assert death_fight["is_fight"] is True


def test_nobody_dies_and_death_fights_generate_chronological_merged_clips():
    samples = [
        {"t": float(t), "combat_intensity": 0.05, "fight_confidence": 0.0, "banner_active": False, "events": []}
        for t in range(0, 120)
    ]
    # Unsuccessful fight (nobody dies) at 20..22s
    for t in (20, 21, 22):
        samples[t]["fight_confidence"] = 0.78
    # Another fight 8s later (t=30s -> actual gap 30 - 22 = 8s <= 10s -> merges cleanly)
    samples[30]["kda_death_inc"] = True
    # Separate assist fight at 90s
    samples[90]["kda_assist_inc"] = True

    raw = extract_wanwan_fights_from_samples(samples, duration=120.0)
    clips = consolidate_clips(raw, duration=120.0, merge_gap_sec=10.0)
    assert len(clips) == 2
    assert clips[0]["source_start"] <= 15.0 and clips[0]["source_end"] == 33.0
    assert clips[1]["source_start"] <= 85.0 and clips[1]["source_end"] >= 95.0
    assert find_main_overlaps(clips) == []


def test_no_381s_megaclip_during_laning_and_no_full_video_fallback():
    # 6-minute (360s) laning/roaming match where combat_intensity is 0.28-0.58 continuously
    # (enemy laner visible, walking/farming), but fight_confidence is only 0.20 (no HP drop/KDA/banner),
    # except for 2 real fights at t=60..64s and t=240..245s.
    samples = [
        {
            "t": float(t),
            "combat_intensity": 0.56 if t % 5 == 0 else 0.28,
            "fight_confidence": 0.20,
            "banner_active": False,
            "events": [],
        }
        for t in range(0, 360)
    ]
    for t in range(60, 65):
        samples[t]["fight_confidence"] = 0.78
    for t in range(240, 246):
        samples[t]["fight_confidence"] = 0.80

    raw = extract_wanwan_fights_from_samples(samples, duration=360.0)
    clips = consolidate_clips(raw, duration=360.0, merge_gap_sec=10.0)
    assert len(clips) == 2, f"Expected 2 tight fight clips, got {len(clips)}: {clips}"
    assert clips[0]["source_start"] == 55.0 and clips[0]["source_end"] == 69.0
    assert clips[1]["source_start"] == 235.0 and clips[1]["source_end"] == 250.0

    # Zero confirmed fights -> MUST return [] (never a full-video fallback clip)
    no_fight_samples = [
        {"t": float(t), "combat_intensity": 0.58, "fight_confidence": 0.20, "banner_active": False, "events": []}
        for t in range(0, 360)
    ]
    assert extract_wanwan_fights_from_samples(no_fight_samples, duration=360.0) == []


def test_p0_badge_validation_rejects_turret_jungle_minion_and_marks_occluded_uncertain():
    frame = np.full((1080, 1920, 3), (60, 95, 55), dtype=np.uint8)

    # 1. Turret HP bar: full-width red bar with strong dark border, NO left level badge -> NOT confirmed as hero (marked uncertain)
    cv2.rectangle(frame, (500, 300), (650, 324), (20, 20, 20), -1)
    cv2.rectangle(frame, (506, 305), (644, 319), (35, 35, 230), -1)

    # 2. Jungle monster / buff HP bar: medium red bar with dark border, NO left level badge -> NOT confirmed as hero
    cv2.rectangle(frame, (900, 400), (1010, 420), (20, 20, 20), -1)
    cv2.rectangle(frame, (905, 404), (1005, 416), (35, 35, 230), -1)

    # 3. Minion HP bar: narrow thin bar -> excluded
    cv2.rectangle(frame, (1200, 500), (1240, 506), (30, 30, 220), -1)

    res = detect_enemy_hero_hp_bars(frame)
    assert res["enemy_hero_count"] == 0, res
    assert res["uncertain_bar_count"] == 2, res  # turret + jungle marked uncertain, NOT enemy hero


def test_p1_sustained_2s_combat_rejects_1frame_spike_preserves_kda_and_banner():
    samples = [
        {"t": float(t), "combat_intensity": 0.1, "fight_confidence": 0.05, "banner_active": False, "events": []}
        for t in range(0, 140)
    ]
    # 1. Isolated 1-frame high-confidence spike at t=20s (no KDA/banner) -> MUST NOT create a clip
    samples[20]["fight_confidence"] = 0.80

    # 2. Sustained >=2.0s enemy-hero combat at t=50, 51, 52s (3 frames, 2.0s span) -> MUST create a clip
    for t in (50, 51, 52):
        samples[t]["fight_confidence"] = 0.78

    # 3. Short 1-frame KDA-confirmed kill at t=90s -> MUST still create a clip
    samples[90]["kda_kill_inc"] = True

    # 4. Short 1-frame visually verified banner at t=120s -> MUST still create a clip
    samples[120]["banner_active"] = True
    samples[120]["events"] = [{"type": "personal_kill", "verified_visual": True, "uncertain": False}]

    raw = extract_wanwan_fights_from_samples(samples, duration=140.0)
    clips = consolidate_clips(raw, duration=140.0, merge_gap_sec=10.0)
    assert len(clips) == 3, clips
    assert clips[0]["source_start"] == 45.0 and clips[0]["source_end"] == 57.0  # sustained 2s combat
    assert clips[1]["source_start"] == 85.0 and clips[1]["source_end"] == 95.0  # short KDA kill
    assert clips[2]["source_start"] == 115.0 and clips[2]["source_end"] == 125.0  # short verified banner


def test_p0_structural_hero_vs_jungle_minion_and_occluded_badge():
    # 1. Genuine enemy hero bar: centered badge + player name above bar -> CONFIRMED
    f_hero = np.full((1080, 1920, 3), (60, 95, 55), dtype=np.uint8)
    cv2.putText(f_hero, "Kazutora", (615, 336), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1)
    cv2.rectangle(f_hero, (582, 341), (730, 365), (20, 20, 20), -1)
    cv2.putText(f_hero, "11", (586, 359), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 2)
    cv2.rectangle(f_hero, (612, 347), (725, 361), (35, 35, 230), -1)
    r_hero = detect_enemy_hero_hp_bars(f_hero)
    assert r_hero["enemy_hero_count"] == 1, r_hero

    # 2. Jungle monster bar with dark surroundings + white damage FX to its left (NO name above, NO ticks) -> REJECTED
    f_jungle = np.full((1080, 1920, 3), (35, 45, 35), dtype=np.uint8)
    cv2.rectangle(f_jungle, (870, 400), (1010, 424), (20, 20, 20), -1)
    cv2.putText(f_jungle, "320", (872, 418), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 2)  # white dmg FX
    cv2.rectangle(f_jungle, (900, 405), (1005, 418), (35, 35, 230), -1)
    r_jungle = detect_enemy_hero_hp_bars(f_jungle)
    assert r_jungle["enemy_hero_count"] == 0, r_jungle
    assert r_jungle["uncertain_bar_count"] == 1, r_jungle

    # 3. Siege minion bar with white damage FX to its left (NO name above, NO ticks) -> REJECTED
    f_minion = np.full((1080, 1920, 3), (55, 65, 55), dtype=np.uint8)
    cv2.rectangle(f_minion, (780, 500), (885, 520), (25, 25, 25), -1)
    cv2.putText(f_minion, "95", (784, 516), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 2)  # white dmg FX
    cv2.rectangle(f_minion, (810, 504), (880, 515), (35, 35, 230), -1)
    r_minion = detect_enemy_hero_hp_bars(f_minion)
    assert r_minion["enemy_hero_count"] == 0, r_minion

    # 4. Partially occluded hero badge (name present above bar, but left badge occluded by solid dark/color) -> UNCERTAIN
    f_occ = np.full((1080, 1920, 3), (60, 95, 55), dtype=np.uint8)
    cv2.putText(f_occ, "EnemyHero", (615, 336), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1)
    cv2.rectangle(f_occ, (582, 341), (730, 365), (20, 20, 20), -1)  # badge area occluded (no white digit)
    cv2.rectangle(f_occ, (612, 347), (725, 361), (35, 35, 230), -1)
    r_occ = detect_enemy_hero_hp_bars(f_occ)
    assert r_occ["enemy_hero_count"] == 0, r_occ
    assert r_occ["uncertain_bar_count"] == 1, r_occ


def test_470s_isolated_jungle_spike_rejected_and_adjacent_hero_occlusion_bridged():
    # 1. 470s isolated 1-frame jungle spike (469s=0, 470s=1, 471s=0):
    #    persistent_enemy_count stays 0, and fight extraction produces 0 clips.
    tr = EnemyHPBarTracker()
    assert tr.update([], frame_w=1920)["persistent_enemy_count"] == 0
    r470 = tr.update([(900, 405, 105, 13, 1100)], frame_w=1920)
    assert r470["tracked_enemy_count"] == 1
    assert r470["persistent_enemy_count"] == 0
    assert tr.update([], frame_w=1920)["tracked_enemy_count"] == 0

    samples = [
        {"t": float(t), "combat_intensity": 0.1, "fight_confidence": 0.78 if t == 470 else 0.05, "banner_active": False, "events": []}
        for t in range(465, 476)
    ]
    assert extract_wanwan_fights_from_samples(samples, duration=500.0) == []

    # 2. Uncertain bars alone can NEVER start a new track
    tr2 = EnemyHPBarTracker()
    ru = tr2.update([], frame_w=1920, uncertain_bars=[(600, 350, 110, 14, 1200)])
    assert ru["tracked_enemy_count"] == 0
    assert ru["persistent_enemy_count"] == 0

    # 3. Genuine enemy hero detected on frame t, momentarily occluded (uncertain_bars) on t+1,
    #    and confirmed again on t+2 -> stays continuous across adjacent frames
    tr3 = EnemyHPBarTracker()
    r1 = tr3.update([(615, 347, 108, 14, 1340)], frame_w=1920)
    assert r1["tracked_enemy_count"] == 1 and r1["persistent_enemy_count"] == 0
    # Frame t+1: occluded into uncertain_bars -> bridged for 1 frame, frames_seen NOT incremented
    r2 = tr3.update([], frame_w=1920, uncertain_bars=[(625, 350, 108, 14, 1200)])
    assert r2["tracked_enemy_count"] == 1 and r2["persistent_enemy_count"] == 0
    # Frame t+2: confirmed again -> now persistent_enemy_count == 1
    r3 = tr3.update([(635, 352, 108, 14, 950)], frame_w=1920)
    assert r3["tracked_enemy_count"] == 1
    assert r3["persistent_enemy_count"] == 1
    assert r3["enemy_hp_reduced"] is True


def test_470s_jungle_58x8_with_topleft_damage_spark_rejected():
    # Reproduce 470s jungle monster bar (58x8) on 2000x923 with dark surroundings and
    # a localized white damage spark near the top-left corner (touching badge + left edge of name_patch)
    frame = np.full((923, 2000, 3), (30, 35, 30), dtype=np.uint8)
    # Dark bar border + 58x8 solid red jungle monster bar at (893, 633)
    cv2.rectangle(frame, (868, 628), (954, 645), (18, 18, 18), -1)
    cv2.rectangle(frame, (893, 633), (951, 641), (35, 35, 230), -1)
    # Localized white damage spark near top-left corner (narrow horizontal span < 30% of 58px)
    cv2.rectangle(frame, (882, 624), (898, 631), (245, 245, 245), -1)

    res = detect_enemy_hero_hp_bars(frame)
    assert res["enemy_hero_count"] == 0, res
    assert res["uncertain_bar_count"] == 1, res




