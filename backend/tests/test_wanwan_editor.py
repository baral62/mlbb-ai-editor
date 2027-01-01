from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analyzer import extract_wanwan_fights_from_samples  # noqa: E402
from app.qc import run_quality_control  # noqa: E402
from app.timeline import (  # noqa: E402
    apply_selective_correction,
    consolidate_clips,
    find_main_overlaps,
)
from app.wanwan_knowledge import get_wanwan_knowledge  # noqa: E402


def _clip(cid: str, start: float, end: float, combat_s: float | None = None, combat_e: float | None = None, banner_e: float | None = None, enabled: bool = True) -> Dict[str, Any]:
    cs = start + 5.0 if combat_s is None else combat_s
    ce = end - 5.0 if combat_e is None else combat_e
    be = ce if banner_e is None else banner_e
    return {
        "id": cid,
        "index": 1,
        "source_start": start,
        "source_end": end,
        "combat_start": cs,
        "combat_end": ce,
        "banner_end": be,
        "enabled": enabled,
        "comment": "",
        "entry_signature": {},
        "exit_signature": {},
    }


def _sample(t: float, ci: float = 0.05, banner_active: bool = False, events: List[Dict[str, Any]] | None = None) -> Dict[str, Any]:
    return {
        "t": float(t),
        "combat_intensity": ci,
        "motion_score": ci,
        "flash_score": ci * 0.5,
        "banner_active": banner_active,
        "events": events or [],
        "jump_dx": 0.1,
        "jump_dy": -0.05,
        "wanwan_cx": 0.5,
        "wanwan_cy": 0.5,
        "env_hist": [0.125] * 8,
    }


def test_wanwan_local_knowledge_available_offline():
    kb = get_wanwan_knowledge()
    assert kb["hero"]["name"] == "Wanwan"
    assert kb["hero"]["pov_assumed"] is True
    assert kb["abilities"]["passive"]["name"] == "Tiger Pace"
    assert kb["abilities"]["ultimate"]["name"] == "Crossbow of Tang"


def test_ten_second_gap_merging_retains_entire_gap():
    clips = [
        {"id": "c1", "source_start": 10.0, "source_end": 25.0, "combat_start": 15.0, "combat_end": 20.0, "banner_end": 20.0, "enabled": True},
        {"id": "c2", "source_start": 25.0, "source_end": 50.0, "combat_start": 30.0, "combat_end": 45.0, "banner_end": 45.0, "enabled": True},  # actual gap = 10.0s -> MUST merge
        {"id": "c3", "source_start": 52.0, "source_end": 80.0, "combat_start": 57.0, "combat_end": 75.0, "banner_end": 75.0, "enabled": True},  # actual gap = 12.0s -> MUST stay separate
    ]
    out = consolidate_clips(clips, duration=120.0, merge_gap_sec=10.0)
    assert len(out) == 2
    assert out[0]["index"] == 1
    assert out[0]["source_start"] == 10.0
    assert out[0]["source_end"] == 50.0
    assert out[1]["index"] == 2
    assert out[1]["source_start"] == 52.0
    assert out[1]["source_end"] == 80.0
    assert find_main_overlaps(out) == []


def test_overlap_merging_and_zero_repeat():
    clips = [
        _clip("c1", 5.0, 22.0),
        _clip("c2", 18.0, 30.0),
        _clip("c3", 28.0, 40.0),
    ]
    out = consolidate_clips(clips, duration=100.0, merge_gap_sec=10.0)
    assert len(out) == 1
    assert out[0]["source_start"] == 5.0
    assert out[0]["source_end"] == 40.0
    assert find_main_overlaps(out) == []


def test_strict_chronological_order_preserved():
    clips = [
        _clip("c3", 100.0, 115.0),
        _clip("c1", 10.0, 25.0),
        _clip("c2", 50.0, 65.0),
    ]
    out = consolidate_clips(clips, duration=150.0, merge_gap_sec=10.0)
    assert [c["source_start"] for c in out] == [10.0, 50.0, 100.0]
    assert [c["index"] for c in out] == [1, 2, 3]
    qc = run_quality_control(out, {"duration": 150.0}, {"merge_gap_seconds": 10.0})
    assert next(c for c in qc["checks"] if c["id"] == "chronological_order")["status"] == "pass"
    assert next(c for c in qc["checks"] if c["id"] == "duplicates")["status"] == "pass"


def test_complete_fight_boundaries_and_banner_disappearance():
    # Combat at 20..24s, personal kill banner visible until 27s -> must end >= 32s and start <= 15s
    samples = [_sample(t, ci=0.05) for t in range(0, 60)]
    for t in range(20, 25):
        samples[t]["combat_intensity"] = 0.55
    samples[24]["events"] = [{"type": "personal_kill", "verified_visual": True}]
    samples[24]["banner_active"] = True
    samples[25]["banner_active"] = True
    samples[26]["banner_active"] = True
    samples[27]["banner_active"] = True

    raw = extract_wanwan_fights_from_samples(samples, duration=60.0)
    out = consolidate_clips(raw, duration=60.0, merge_gap_sec=10.0)
    assert len(out) == 1
    assert out[0]["source_start"] <= 15.0
    assert out[0]["source_end"] >= 32.0
    assert out[0]["banner_end"] >= 27.0


def test_objective_included_only_when_wanwan_participates():
    # Turtle banner at 30s with NO Wanwan combat -> excluded
    # Lord banner at 90s WITH Wanwan combat -> included
    samples = [_sample(t, ci=0.05) for t in range(0, 120)]
    samples[30]["events"] = [{"type": "objective_turtle", "verified_visual": True}]
    samples[30]["banner_active"] = True

    for t in range(86, 92):
        samples[t]["combat_intensity"] = 0.45
    samples[90]["events"] = [{"type": "objective_lord", "verified_visual": True}]
    samples[90]["banner_active"] = True

    raw = extract_wanwan_fights_from_samples(samples, duration=120.0)
    out = consolidate_clips(raw, duration=120.0, merge_gap_sec=10.0)
    assert len(out) == 1
    assert out[0]["source_start"] <= 81.0
    assert out[0]["source_end"] >= 95.0


def test_selective_correction_preserves_unrelated_clips_and_complete_fights():
    clips = [
        _clip("c1", 10.0, 26.0, combat_s=15.0, combat_e=21.0, banner_e=21.0),
        _clip("c2", 50.0, 68.0, combat_s=55.0, combat_e=63.0, banner_e=63.0),
        _clip("c3", 100.0, 118.0, combat_s=105.0, combat_e=113.0, banner_e=113.0),
    ]
    # Regenerate c2 with "start 4s earlier, trim end 10s" -> start moves to 46s,
    # but end MUST NOT cut into combat/banner + 5s buffer (stays >= 68s).
    # Unrelated c1 and c3 MUST remain untouched.
    res = apply_selective_correction(
        clips=clips,
        clip_id="c2",
        action="regenerate",
        comment="start 4s earlier, trim end 10s",
        cached_samples=[],
        duration=150.0,
        merge_gap_sec=10.0,
    )
    out = res["clips"]
    assert res["reprocessed_clip_ids"] == ["c2"]
    assert len(out) == 3
    assert out[0]["source_start"] == 10.0 and out[0]["source_end"] == 26.0
    assert out[1]["source_start"] == 46.0
    assert out[1]["source_end"] == 58.0  # legitimate trim end 10s honored without hard clamp
    assert out[2]["source_start"] == 100.0 and out[2]["source_end"] == 118.0
    assert find_main_overlaps(out) == []

    # Remove and restore c2
    rem = apply_selective_correction(out, "c2", "remove", "", [], 150.0)
    assert next(c for c in rem["clips"] if c["id"] == "c2")["enabled"] is False
    rest = apply_selective_correction(rem["clips"], "c2", "restore", "", [], 150.0)
    assert next(c for c in rest["clips"] if c["id"] == "c2")["enabled"] is True
    assert find_main_overlaps(rest["clips"]) == []


def test_pass2_per_window_progress_and_checkpoint_resume(tmp_path: Path):
    import json
    import subprocess
    from app.analyzer import analyze_video_full, cache_path_for_video, checkpoint_path_for_video

    synth_clip = tmp_path / "synth_16s.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=320x180:r=10:d=16.0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(synth_clip),
        ],
        check=True,
    )

    vid = "test_ckpt_resume"
    ckpt = checkpoint_path_for_video(vid)
    # Seed a Pass 1 checkpoint with 2 suspected windows so Pass 1 is skipped and Pass 2 runs directly
    samples = [
        {"t": float(t), "combat_intensity": 0.55 if t in (3, 4, 11, 12) else 0.05, "banner_active": False, "events": []}
        for t in range(0, 16)
    ]
    ckpt.write_text(
        json.dumps({"file_size_bytes": synth_clip.stat().st_size, "samples": samples}),
        encoding="utf-8",
    )

    try:
        stages = []
        res = analyze_video_full(vid, synth_clip, {}, progress_cb=lambda pct, st, msg: stages.append((pct, st, msg)))
        assert res["summary"]["resumed_from_checkpoint"] is True
        assert any("Pass 2 window" in st for _, st, _ in stages), f"Missing per-window Pass 2 updates: {stages}"
        assert not ckpt.exists()  # cleaned up after completion
    finally:
        ckpt.unlink(missing_ok=True)
        cache_path_for_video(vid).unlink(missing_ok=True)
