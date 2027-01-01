from __future__ import annotations

"""
Regression tests for apply_selective_correction:
1. 381-second mega-clip splitting into separate confirmed Wanwan fights
2. Multiple fights inside one clip
3. Non-combat removal (remove non-combat / remove walking / remove laning)
4. Start/end trimming (trim start 10s, trim end 10s, start earlier 5s, extend end 5s)
5. Comment parsing (including explicit time ranges 01:10-01:35 and 70s-95s)
6. No-fight result (no_fights_found=True, never invents fight intervals)
7. Preview persistence via FastAPI endpoint -> GET /api/videos/{id}
"""

import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.timeline import (  # noqa: E402
    _parse_comment_instructions,
    apply_selective_correction,
    find_main_overlaps,
)


def _sample(t: float, conf: float = 0.15, ci: float = 0.25) -> Dict[str, Any]:
    return {
        "t": float(t),
        "combat_intensity": ci,
        "fight_confidence": conf,
        "banner_active": False,
        "events": [],
        "jump_dx": 0.0,
        "jump_dy": 0.0,
        "wanwan_cx": 0.5,
        "wanwan_cy": 0.5,
        "env_hist": [0.125] * 8,
    }


def _clip(cid: str, start: float, end: float, idx: int = 1) -> Dict[str, Any]:
    return {
        "id": cid,
        "index": idx,
        "source_start": start,
        "source_end": end,
        "combat_start": start + 5.0,
        "combat_end": max(start + 5.0, end - 5.0),
        "banner_end": max(start + 5.0, end - 5.0),
        "enabled": True,
        "comment": "",
        "entry_signature": {},
        "exit_signature": {},
    }


def test_1_and_2_381s_megaclip_splits_into_multiple_confirmed_fights():
    # 381s mega-clip (0..381s) containing 3 real fights amidst roaming/laning/farming
    samples = [_sample(t, conf=0.20, ci=0.52) for t in range(0, 420)]
    for t in range(40, 45):
        samples[t]["fight_confidence"] = 0.78
    for t in range(180, 186):
        samples[t]["fight_confidence"] = 0.85
    for t in range(320, 325):
        samples[t]["kda_kill_inc"] = True
        samples[t]["fight_confidence"] = 0.90

    clips = [_clip("mega1", 0.0, 381.0, idx=1), _clip("late1", 400.0, 418.0, idx=2)]
    res = apply_selective_correction(
        clips=clips,
        clip_id="mega1",
        action="regenerate",
        comment="remove non-combat",
        cached_samples=samples,
        duration=420.0,
    )
    assert res["no_fights_found"] is False
    out = res["clips"]
    # 3 split fights + 1 unrelated late clip = 4 chronological clips
    assert len(out) == 4
    assert out[0]["source_start"] == 35.0 and out[0]["source_end"] == 49.0
    assert out[1]["source_start"] == 175.0 and out[1]["source_end"] == 190.0
    assert out[2]["source_start"] == 315.0 and out[2]["source_end"] == 329.0
    # Unrelated clip preserved untouched
    assert out[3]["source_start"] == 400.0 and out[3]["source_end"] == 418.0
    assert [c["index"] for c in out] == [1, 2, 3, 4]
    assert find_main_overlaps(out) == []


def test_3_non_combat_removal_phrases():
    samples = [_sample(t, conf=0.15) for t in range(0, 120)]
    for t in range(50, 54):
        samples[t]["fight_confidence"] = 0.80

    for phrase in ("remove non-combat", "remove walking", "remove laning"):
        res = apply_selective_correction(
            clips=[_clip("c1", 0.0, 110.0)],
            clip_id="c1",
            action="regenerate",
            comment=phrase,
            cached_samples=samples,
            duration=120.0,
        )
        assert res["no_fights_found"] is False
        assert len(res["clips"]) == 1
        assert res["clips"][0]["source_start"] == 45.0
        assert res["clips"][0]["source_end"] == 58.0


def test_4_start_and_end_trimming_and_extending():
    clips = [_clip("c1", 20.0, 60.0)]

    r_trim_s = apply_selective_correction(clips, "c1", "regenerate", "trim start 10s", [], 120.0)
    assert r_trim_s["clips"][0]["source_start"] == 30.0
    assert r_trim_s["clips"][0]["source_end"] == 60.0

    r_trim_e = apply_selective_correction(clips, "c1", "regenerate", "trim end 10s", [], 120.0)
    assert r_trim_e["clips"][0]["source_start"] == 20.0
    assert r_trim_e["clips"][0]["source_end"] == 50.0

    r_earlier = apply_selective_correction(clips, "c1", "regenerate", "start earlier 5s", [], 120.0)
    assert r_earlier["clips"][0]["source_start"] == 15.0

    r_extend = apply_selective_correction(clips, "c1", "regenerate", "extend end 5s", [], 120.0)
    assert r_extend["clips"][0]["source_end"] == 65.0


def test_5_comment_parsing_and_explicit_time_ranges():
    p1 = _parse_comment_instructions("01:10-01:35")
    assert p1["explicit_range"] == (70.0, 95.0)

    p2 = _parse_comment_instructions("keep 70s to 95s")
    assert p2["explicit_range"] == (70.0, 95.0)

    p3 = _parse_comment_instructions("remove walking")
    assert p3["reextract_fights"] is True

    p4 = _parse_comment_instructions("trim start 10s, trim end 10s")
    assert p4["start_delta"] == 10.0 and p4["end_delta"] == -10.0

    p5 = _parse_comment_instructions("start earlier 5s and extend end 5s")
    assert p5["start_delta"] == -5.0 and p5["end_delta"] == 5.0

    res = apply_selective_correction([_clip("c1", 0.0, 200.0)], "c1", "regenerate", "01:10-01:35", [], 200.0)
    assert res["clips"][0]["source_start"] == 70.0
    assert res["clips"][0]["source_end"] == 95.0


def test_6_no_fight_result_never_invents_intervals():
    samples = [_sample(t, conf=0.18, ci=0.40) for t in range(0, 120)]
    res = apply_selective_correction(
        clips=[_clip("c1", 0.0, 100.0)],
        clip_id="c1",
        action="regenerate",
        comment="remove non-combat",
        cached_samples=samples,
        duration=120.0,
    )
    assert res["no_fights_found"] is True
    assert res["clips"] == []
    assert "no confirmed wanwan fights" in res["message"].lower()


def test_7_preview_persistence_via_api():
    from fastapi.testclient import TestClient
    from app import db
    from app.analyzer import cache_path_for_video, save_cached_samples
    from app.main import app

    client = TestClient(app)
    vid = "persist_test_vid"
    db.init_db()
    db.insert_video(
        vid,
        "persist.mp4",
        "/tmp/nonexistent_persist.mp4",
        ".mp4",
        {"duration": 200.0, "width": 1920, "height": 1080, "fps": 30.0, "has_audio": True},
        {"merge_gap_seconds": 10.0, "previews_approved": True},
    )
    db.save_timeline(vid, [_clip("clipA", 10.0, 90.0, idx=1)])
    save_cached_samples(vid, [_sample(t, conf=0.80 if 40 <= t <= 44 else 0.10) for t in range(0, 100)])

    try:
        r = client.post(
            f"/api/videos/{vid}/clips/clipA/correct",
            json={"action": "regenerate", "comment": "remove non-combat"},
        )
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["no_fights_found"] is False
        assert len(data["timeline"]) == 1
        assert data["timeline"][0]["source_start"] == 35.0
        assert data["timeline"][0]["source_end"] == 49.0

        # Verify persisted via GET /api/videos/{vid}
        detail = client.get(f"/api/videos/{vid}").json()
        assert len(detail["timeline"]) == 1
        assert detail["timeline"][0]["source_start"] == 35.0
        assert detail["timeline"][0]["source_end"] == 49.0
    finally:
        db.delete_video(vid)
        cache_path_for_video(vid).unlink(missing_ok=True)


def test_8_607s_elevated_signal_sequence_splits_into_separate_fights():
    from app.analyzer import extract_wanwan_fights_from_samples
    from app.timeline import consolidate_clips

    # 607-second (10:07) match where combat-related signals stay continuously elevated (0.58)
    # across hero select / laning / roaming / minion clearing / jungle farming,
    # with 3 genuine separated Wanwan fights at 120-128s, 310-318s, and 520-528s.
    samples = []
    for t in range(0, 608):
        in_f1 = 120 <= t <= 128
        in_f2 = 310 <= t <= 318
        in_f3 = 520 <= t <= 528
        is_real_fight = in_f1 or in_f2 or in_f3
        samples.append({
            "t": float(t),
            "combat_intensity": 0.75 if is_real_fight else 0.45,
            "fight_confidence": 0.80 if is_real_fight else 0.58,
            "enemy_hero_count": 1 if is_real_fight else 0,
            "kda_kill_inc": t in (127, 317, 527),
            "kda_assist_inc": False,
            "kda_death_inc": False,
            "banner_active": t in (127, 317, 527),
            "events": [],
            "resampled": False,
        })

    raw = extract_wanwan_fights_from_samples(samples, duration=607.0)
    clips = consolidate_clips(raw, duration=607.0)

    # Must produce 3 separate chronological fight clips, NEVER a 607-second mega-clip
    assert len(clips) == 3, clips
    assert all((c["source_end"] - c["source_start"]) <= 40.0 for c in clips), clips
    assert clips[0]["source_start"] == 110.0 and clips[0]["source_end"] == 133.0
    assert clips[1]["source_start"] == 300.0 and clips[1]["source_end"] == 323.0
    assert clips[2]["source_start"] == 510.0 and clips[2]["source_end"] == 533.0

    # Also verify regenerating an existing 00:00-10:07 (607s) mega-clip splits it into the 3 fights
    mega = [{
        "id": "mega607",
        "index": 1,
        "source_start": 0.0,
        "source_end": 607.0,
        "combat_start": 0.0,
        "combat_end": 607.0,
        "banner_end": 607.0,
        "enabled": True,
        "comment": "",
    }]
    res = apply_selective_correction(
        clips=mega,
        clip_id="mega607",
        action="regenerate",
        comment="",
        cached_samples=samples,
        duration=607.0,
    )
    assert res["no_fights_found"] is False
    assert len(res["clips"]) == 3
    assert all((c["source_end"] - c["source_start"]) <= 40.0 for c in res["clips"])


def test_9_consolidate_clips_prevents_chain_merge_megaclip():
    from app.timeline import consolidate_clips, find_main_overlaps

    # Simulate 25 short 18-second clips spaced 8 seconds apart (gap <= 10s each, spanning ~650s).
    # Without a chain-merge cap, consolidate_clips would merge them into one ~650s mega-clip.
    clips = []
    t = 0.0
    for i in range(25):
        clips.append({
            "id": f"c{i}",
            "source_start": t,
            "source_end": t + 18.0,
            "combat_start": t + 5.0,
            "combat_end": t + 13.0,
            "banner_end": t + 13.0,
            "enabled": True,
        })
        t += 26.0  # 8s gap between consecutive clips

    consolidated = consolidate_clips(clips, duration=700.0)
    assert len(consolidated) > 1
    assert all((c["source_end"] - c["source_start"]) <= 120.0 for c in consolidated), consolidated
    assert find_main_overlaps(consolidated) == []

