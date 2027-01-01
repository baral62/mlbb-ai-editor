from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pytest

from app.analyzer import extract_wanwan_fights_from_samples
from app.cv_analyzer import (
    detect_ally_hero_hp_bars,
    detect_enemy_hero_hp_bars,
    detect_structure_and_objective_context,
)
from app.fight_tracker import classify_highlight_event
from app.timeline import consolidate_clips, find_main_overlaps


def _make_blank_frame(w: int = 1920, h: int = 1080) -> np.ndarray:
    frame = np.full((h, w, 3), 45, dtype=np.uint8)
    return frame


def _draw_structure_bar(frame: np.ndarray, x: int, y: int, bw: int, bh: int, bgr: tuple[int, int, int]) -> None:
    cv2.rectangle(frame, (x - 4, y - 4), (x + bw + 4, y + bh + 4), (15, 15, 15), -1)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), bgr, -1)


def _draw_ally_hero_bar(frame: np.ndarray, x: int, y: int, bw: int = 100, bh: int = 12) -> None:
    cv2.rectangle(frame, (x - 16, y - 4), (x + bw + 4, y + bh + 4), (15, 15, 15), -1)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (235, 170, 30), -1)  # BGR blue/cyan


def test_classify_enemy_hero_fight_and_team_fight():
    # 1v1 enemy hero fight -> highest priority
    r1 = classify_highlight_event(
        is_hero_fight=True, enemy_hero_count=1, ally_hero_count=0, player_participating=True
    )
    assert r1["category"] == "enemy_hero_fight"
    assert r1["reference_label"] == "ENEMY_HERO_FIGHT"
    assert r1["priority"] == "highest"
    assert r1["include"] is True

    # Multiple enemy heroes -> team fight (highest priority)
    r2 = classify_highlight_event(
        is_hero_fight=True, enemy_hero_count=2, ally_hero_count=0, player_participating=True
    )
    assert r2["category"] == "team_fight"
    assert r2["reference_label"] == "TEAM_FIGHT"
    assert r2["priority"] == "highest"
    assert r2["include"] is True

    # Enemy hero + allied hero + Wanwan participating -> team fight (highest priority)
    r3 = classify_highlight_event(
        is_hero_fight=True, enemy_hero_count=1, ally_hero_count=2, player_participating=True
    )
    assert r3["category"] == "team_fight"
    assert r3["reference_label"] == "TEAM_FIGHT"
    assert r3["priority"] == "highest"
    assert r3["include"] is True

    # Nearby heroes WITHOUT actual combat / participation -> excluded
    r4 = classify_highlight_event(
        is_hero_fight=False, enemy_hero_count=2, ally_hero_count=2, player_participating=False
    )
    assert r4["priority"] == "exclude"
    assert r4["include"] is False


def test_classify_kill_events_and_streaks():
    r = classify_highlight_event(
        kda_kill=True, verified_kill_banner=True, enemy_hero_count=1, player_participating=True
    )
    assert r["category"] == "kill_streak"
    assert r["reference_label"] == "KILL_EVENT"
    assert r["priority"] == "highest"
    assert r["include"] is True


def test_classify_towers_bases_and_objectives():
    # 1. Enemy tower push WITHOUT enemy hero combat -> ENEMY_TOWER_ATTACK (medium priority)
    r_tower = classify_highlight_event(
        enemy_tower_detected=True, enemy_hero_count=0, player_participating=True
    )
    assert r_tower["category"] == "enemy_tower_push"
    assert r_tower["reference_label"] == "ENEMY_TOWER_ATTACK"
    assert r_tower["priority"] == "medium"
    assert r_tower["include"] is True

    # 7. Enemy hero combat near a tower -> HERO_FIGHT + TOWER_CONTEXT (highest priority)
    r_tower_hero = classify_highlight_event(
        is_hero_fight=True,
        enemy_tower_detected=True,
        enemy_hero_count=1,
        player_participating=True,
    )
    assert r_tower_hero["category"] == "enemy_hero_fight"
    assert r_tower_hero["reference_label"] == "HERO_FIGHT + TOWER_CONTEXT"
    assert r_tower_hero["priority"] == "highest"
    assert r_tower_hero["include"] is True

    # 8. Enemy base siege WITH enemy hero combat -> TEAM_FIGHT + BASE_SIEGE (highest priority)
    r_siege = classify_highlight_event(
        is_hero_fight=True,
        enemy_base_detected=True,
        enemy_hero_count=2,
        ally_hero_count=1,
        player_participating=True,
    )
    assert r_siege["category"] == "enemy_base_siege_team_fight"
    assert r_siege["reference_label"] == "TEAM_FIGHT + BASE_SIEGE"
    assert r_siege["priority"] == "highest"
    assert r_siege["include"] is True

    # 2. Allied tower -> ALLIED_TOWER_EXCLUDE
    r_allied_tower = classify_highlight_event(allied_tower_detected=True, player_participating=True)
    assert r_allied_tower["category"] == "allied_tower"
    assert r_allied_tower["reference_label"] == "ALLIED_TOWER_EXCLUDE"
    assert r_allied_tower["priority"] == "exclude"
    assert r_allied_tower["include"] is False

    # 3. Allied base / crystal -> ALLIED_BASE_EXCLUDE
    r_allied_base = classify_highlight_event(allied_base_detected=True, player_participating=True)
    assert r_allied_base["category"] == "allied_base"
    assert r_allied_base["reference_label"] == "ALLIED_BASE_EXCLUDE"
    assert r_allied_base["priority"] == "exclude"
    assert r_allied_base["include"] is False

    # Lord / Turtle -> high priority
    r_lord = classify_highlight_event(objective_boss_detected=True, player_participating=True)
    assert r_lord["category"] == "objective_lord_turtle"
    assert r_lord["priority"] == "high"
    assert r_lord["include"] is True

    # Red / Blue buff -> low priority
    r_buff = classify_highlight_event(buff_objective_detected=True, player_participating=True)
    assert r_buff["category"] == "buff_objective"
    assert r_buff["priority"] == "low"
    assert r_buff["include"] is False

    # Minion / jungle / roaming -> excluded
    r_farm = classify_highlight_event(player_participating=True)
    assert r_farm["category"] == "minion_jungle_roaming"
    assert r_farm["priority"] == "exclude"
    assert r_farm["include"] is False


def test_cv_structure_and_ally_detectors():
    # Allied hero blue bar
    f_ally = _make_blank_frame()
    _draw_ally_hero_bar(f_ally, 600, 420, bw=100, bh=12)
    ally_res = detect_ally_hero_hp_bars(f_ally)
    assert ally_res["ally_hero_count"] == 1

    # Enemy tower wide red bar (not classified as enemy hero)
    f_etower = _make_blank_frame()
    _draw_structure_bar(f_etower, 700, 360, bw=280, bh=16, bgr=(30, 35, 235))
    assert detect_enemy_hero_hp_bars(f_etower)["enemy_hero_count"] == 0
    st_e = detect_structure_and_objective_context(f_etower)
    assert st_e["enemy_tower_detected"] is True
    assert st_e["allied_tower_detected"] is False

    # Allied base wide blue bar
    f_abase = _make_blank_frame()
    _draw_structure_bar(f_abase, 700, 400, bw=420, bh=18, bgr=(235, 170, 30))
    st_a = detect_structure_and_objective_context(f_abase)
    assert st_a["allied_base_detected"] is True
    assert st_a["enemy_tower_detected"] is False

    # Top-center Lord / Turtle boss bar
    f_boss = _make_blank_frame()
    _draw_structure_bar(f_boss, 760, 100, bw=380, bh=16, bgr=(30, 35, 235))
    st_b = detect_structure_and_objective_context(f_boss)
    assert st_b["objective_boss_detected"] is True


def test_extract_clips_excludes_allied_tower_and_keeps_hero_and_enemy_tower():
    samples = []
    for t in range(0, 120):
        s = {
            "t": float(t),
            "combat_intensity": 0.10,
            "fight_confidence": 0.0,
            "enemy_hero_count": 0,
            "ally_hero_count": 0,
            "wanwan_attack_active": False,
            "events": [],
        }
        # 10..15s: Allied tower scene -> MUST be excluded
        if 10 <= t <= 15:
            s["allied_tower_detected"] = True
            s["wanwan_attack_active"] = True
        # 30..34s: Enemy tower push without enemy heroes -> medium priority objective
        elif 30 <= t <= 34:
            s["enemy_tower_detected"] = True
            s["wanwan_attack_active"] = True
            s["combat_intensity"] = 0.35
        # 60..66s: Team fight (2 enemy heroes + 1 ally) -> highest priority
        elif 60 <= t <= 66:
            s["enemy_hero_count"] = 2
            s["ally_hero_count"] = 1
            s["fight_confidence"] = 0.80
            s["combat_intensity"] = 0.80
            s["wanwan_attack_active"] = True
        # 90..94s: Lord objective fight -> high priority
        elif 90 <= t <= 94:
            s["objective_boss_detected"] = True
            s["wanwan_attack_active"] = True
            s["combat_intensity"] = 0.40
        samples.append(s)

    raw = extract_wanwan_fights_from_samples(samples, duration=120.0)
    merged = consolidate_clips(raw, duration=120.0)

    # Allied tower (10..15s) must NOT appear
    assert all(float(c["source_start"]) >= 24.0 for c in merged)
    assert len(merged) == 3
    assert find_main_overlaps(merged) == []

    # Verify chronological order & categories/priorities
    assert merged[0]["highlight_category"] == "enemy_tower_push"
    assert merged[0]["highlight_priority"] == "medium"
    assert merged[1]["highlight_category"] == "team_fight"
    assert merged[1]["highlight_priority"] == "highest"
    assert merged[2]["highlight_category"] == "objective_lord_turtle"
    assert merged[2]["highlight_priority"] == "high"
    # Verify ~5s pre/post buffer preserved on team fight
    assert merged[1]["source_start"] <= 55.0
    assert merged[1]["source_end"] >= 71.0


def test_real_screenshot_enemy_hero_still_detected():
    shot = Path(
        "/home/antigravity/upload/3b5855a9-92c9-450d-9822-145e10099297/"
        "Screenshot_2026-12-31-11-19-07-212_com.google.android.apps.nbu.files.jpg"
    )
    if not shot.exists():
        pytest.skip("Real screenshot fixture not present")
    img = cv2.imread(str(shot))
    assert img is not None
    res = detect_enemy_hero_hp_bars(img)
    assert res["enemy_hero_count"] >= 1


def test_drive_reference_screenshots_classification():
    from app.ocr_engine import scan_banner_frame

    drive_dir = Path(
        "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
        "07701aeb-6c97-4366-81c2-bad20977b8c5/scratch/drive_refs"
    )
    if not drive_dir.exists():
        pytest.skip("Drive reference screenshots not present locally")

    # 1. Blue buff / non-combat frame: 0 enemy heroes, 0 ally heroes (mana bar must be excluded)
    p_buff = drive_dir / "13d2ohYjS6zQp6H2F3rHuZ4Q8mvsDL7sh.jpg"
    if p_buff.exists():
        img = cv2.imread(str(p_buff))
        assert detect_enemy_hero_hp_bars(img)["enemy_hero_count"] == 0
        assert detect_ally_hero_hp_bars(img)["ally_hero_count"] == 0

    # 2. Multi-hero team fight: >= 2 enemy heroes and >= 1 ally hero -> TEAM_FIGHT
    p_tf = drive_dir / "1yH_fSHoQFGSNd1WIvTSYrLcDKjSKORPV.jpg"
    if p_tf.exists():
        img = cv2.imread(str(p_tf))
        eh = detect_enemy_hero_hp_bars(img)["enemy_hero_count"]
        al = detect_ally_hero_hp_bars(img)["ally_hero_count"]
        assert eh >= 2
        assert al >= 1
        cls = classify_highlight_event(
            is_hero_fight=True, enemy_hero_count=eh, ally_hero_count=al, player_participating=True
        )
        assert cls["reference_label"] == "TEAM_FIGHT"

    # 3. Kill event (HAS SLAIN + K.O. PERFECT + enemy heroes) -> KILL_EVENT
    p_kill = drive_dir / "1AkXFGZIpogqewv2E6r-LVOAxz3DExEDm.jpg"
    if p_kill.exists():
        img = cv2.imread(str(p_kill))
        eh = detect_enemy_hero_hp_bars(img)["enemy_hero_count"]
        bn = scan_banner_frame(img, fast_mode=True)
        has_kill = any(e.get("type") == "personal_kill" and e.get("verified_visual") for e in bn["events"])
        assert eh >= 1
        assert has_kill
        cls = classify_highlight_event(
            is_hero_fight=True,
            verified_kill_banner=has_kill,
            enemy_hero_count=eh,
            player_participating=True,
        )
        assert cls["reference_label"] == "KILL_EVENT"

