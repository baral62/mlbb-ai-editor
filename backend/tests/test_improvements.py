from __future__ import annotations

"""
Unit and FFmpeg integration tests for:
1. Fight merge timing logic (actual fight gap before buffers, 10s threshold, zero duplicate frames).
2. Death (max 3s post-death) and respawn (10s fight validation window) handling.
3. Export 1.0-second Cross Dissolve (xfade + acrossfade) across multiple consecutive clips.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analyzer import extract_wanwan_fights_from_samples  # noqa: E402
from app.editor import (  # noqa: E402
    CROSS_DISSOLVE_SEC,
    build_cross_dissolve_filter_complex,
    merge_segments_with_cross_dissolve,
)
from app.timeline import consolidate_clips, find_main_overlaps  # noqa: E402
from app.video_utils import probe_video  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Fight Merge Timing Logic
# ---------------------------------------------------------------------------


def test_actual_fight_gap_10s_merges():
    # Fight 1: combat 50..60s (buffered 45..65s)
    # Fight 2: combat 70..80s (buffered 65..85s) -> actual gap = 70 - 60 = 10.0s -> MERGE
    clips = [
        {"id": "f1", "source_start": 45.0, "source_end": 65.0, "combat_start": 50.0, "combat_end": 60.0, "banner_end": 60.0, "enabled": True},
        {"id": "f2", "source_start": 65.0, "source_end": 85.0, "combat_start": 70.0, "combat_end": 80.0, "banner_end": 80.0, "enabled": True},
    ]
    out = consolidate_clips(clips, duration=120.0, merge_gap_sec=10.0)
    assert len(out) == 1
    assert out[0]["source_start"] == 45.0
    assert out[0]["source_end"] == 85.0
    assert find_main_overlaps(out) == []


def test_actual_fight_gap_greater_than_10s_stays_separate():
    # Exact example from spec:
    # Fight 1 ends at 60s (buffered 45..65s)
    # Fight 2 starts at 72s (buffered 67..87s) -> actual gap = 12s > 10s -> SEPARATE
    # Note: buffered gap is 67 - 65 = 2s (which previously caused an incorrect merge!).
    clips = [
        {"id": "f1", "source_start": 45.0, "source_end": 65.0, "combat_start": 50.0, "combat_end": 60.0, "banner_end": 60.0, "enabled": True},
        {"id": "f2", "source_start": 67.0, "source_end": 87.0, "combat_start": 72.0, "combat_end": 82.0, "banner_end": 82.0, "enabled": True},
    ]
    out = consolidate_clips(clips, duration=120.0, merge_gap_sec=10.0)
    assert len(out) == 2
    assert out[0]["source_start"] == 45.0 and out[0]["source_end"] == 65.0
    assert out[1]["source_start"] == 67.0 and out[1]["source_end"] == 87.0
    assert find_main_overlaps(out) == []


def test_buffered_overlap_does_not_distort_actual_gap_or_duplicate_frames():
    # Actual gap = 71 - 60 = 11.0s (> 10s), but custom buffers overlap (66.0 > 65.0).
    # Must remain 2 separate clips AND trim buffer overlap cleanly so zero frames are duplicated.
    clips = [
        {"id": "f1", "source_start": 45.0, "source_end": 66.0, "combat_start": 50.0, "combat_end": 60.0, "banner_end": 60.0, "enabled": True},
        {"id": "f2", "source_start": 65.0, "source_end": 86.0, "combat_start": 71.0, "combat_end": 81.0, "banner_end": 81.0, "enabled": True},
    ]
    out = consolidate_clips(clips, duration=120.0, merge_gap_sec=10.0)
    assert len(out) == 2
    assert out[0]["source_end"] <= out[1]["source_start"]
    assert out[0]["source_end"] >= 60.0  # Fight 1 combat intact
    assert out[1]["source_start"] <= 71.0  # Fight 2 combat intact
    assert find_main_overlaps(out) == []


# ---------------------------------------------------------------------------
# 2. Death and Respawn Handling
# ---------------------------------------------------------------------------


def _make_death_respawn_samples(fight_after_respawn_at: float | None) -> list[dict]:
    """
    Build a 130s match sequence:
    - Fight 1: 42..50s, Wanwan dies at t=50s (kda_death_inc=True)
    - Respawn countdown: 51..73s (23s dead countdown, player_hp_pixels=0)
    - Respawn moment: t=74s (player_hp_pixels=400)
    - Optional Fight 2 starting at `fight_after_respawn_at` for 8 seconds.
    """
    samples = []
    for t in range(0, 131):
        in_f1 = 42 <= t <= 50
        in_dead = 51 <= t <= 73
        in_f2 = fight_after_respawn_at is not None and fight_after_respawn_at <= t <= (fight_after_respawn_at + 8)
        hp = 0 if in_dead else 400
        samples.append({
            "t": float(t),
            "combat_intensity": 0.78 if (in_f1 or in_f2) else 0.12,
            "fight_confidence": 0.80 if (in_f1 or in_f2) else 0.05,
            "enemy_hero_count": 1 if (in_f1 or in_f2) else 0,
            "player_hp_pixels": hp,
            "kda_kill_inc": False,
            "kda_assist_inc": False,
            "kda_death_inc": (t == 50),
            "banner_active": False,
            "events": [],
            "resampled": False,
        })
    return samples


def test_death_with_23s_respawn_countdown_caps_at_3s_after_death():
    samples = _make_death_respawn_samples(fight_after_respawn_at=None)
    raw = extract_wanwan_fights_from_samples(samples, duration=130.0)
    clips = consolidate_clips(raw, duration=130.0)
    assert len(clips) == 1
    assert clips[0]["source_start"] == 37.0  # 42 - 5s pre-buffer
    assert clips[0]["source_end"] == 53.0    # 50 + 3s max post-death (NOT 55s and NOT respawn countdown)


def test_respawn_followed_by_fight_within_10s_includes_from_respawn():
    # Respawn at t=74s; genuine fight starts at t=82s (8s after respawn <= 10s).
    # Must include complete footage from exact respawn timestamp (74s) through fight + 5s post-buffer (95s).
    samples = _make_death_respawn_samples(fight_after_respawn_at=82.0)
    raw = extract_wanwan_fights_from_samples(samples, duration=130.0)
    clips = consolidate_clips(raw, duration=130.0)
    assert len(clips) == 2
    assert clips[0]["source_start"] == 37.0 and clips[0]["source_end"] == 53.0
    assert clips[1]["source_start"] == 74.0  # Exact respawn moment, NOT 82 - 5 = 77s
    assert clips[1]["source_end"] == 95.0    # 90 + 5s post-buffer


def test_respawn_without_fight_within_10s_excludes_respawn():
    # Respawn at t=74s; next fight doesn't start until t=100s (26s after respawn > 10s).
    # Respawn footage (74..94s) must be excluded; Fight 2 uses normal 5s pre-buffer (95..113s).
    samples = _make_death_respawn_samples(fight_after_respawn_at=100.0)
    raw = extract_wanwan_fights_from_samples(samples, duration=130.0)
    clips = consolidate_clips(raw, duration=130.0)
    assert len(clips) == 2
    assert clips[0]["source_start"] == 37.0 and clips[0]["source_end"] == 53.0
    assert clips[1]["source_start"] == 95.0  # Normal 100 - 5s pre-buffer (respawn excluded)
    assert clips[1]["source_end"] == 113.0


# ---------------------------------------------------------------------------
# 3. Export Transition: 1-Second Cross Dissolve
# ---------------------------------------------------------------------------


def test_cross_dissolve_filter_exactly_1s_and_duration_math():
    assert CROSS_DISSOLVE_SEC == 1.0
    fc, v_lbl, a_lbl, exp_dur, t_durs = build_cross_dissolve_filter_complex([4.0, 5.0, 4.0], transition_sec=1.0)
    assert t_durs == [1.0, 1.0]
    # Total duration = 4 + 5 + 4 - (1.0 + 1.0) = 11.0s
    assert exp_dur == 11.0
    assert "xfade=transition=fade:duration=1.000:offset=3.000" in fc
    assert "xfade=transition=fade:duration=1.000:offset=7.000" in fc
    assert "acrossfade=d=1.000:c1=tri:c2=tri" in fc
    assert v_lbl == "vx2" and a_lbl == "ax2"


def test_ffmpeg_multiple_consecutive_cross_dissolve_clips(tmp_path: Path):
    # Generate 3 synthetic 3.0s clips (red, green, blue) with distinct audio tones
    colors = [("red", 440), ("green", 554), ("blue", 659)]
    segs = []
    for idx, (color, freq) in enumerate(colors):
        p = tmp_path / f"seg_{idx}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=30:d=3.0",
                "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100:duration=3.0",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-ac", "2",
                "-shortest", str(p),
            ],
            check=True,
        )
        segs.append(p)

    out_mp4 = tmp_path / "merged_dissolve.mp4"
    info = merge_segments_with_cross_dissolve(segs, out_mp4, out_fps=30.0, transition_sec=1.0)
    assert out_mp4.exists() and out_mp4.stat().st_size > 1000
    assert info["transition_durations"] == [1.0, 1.0]

    meta = probe_video(out_mp4)
    assert meta["has_audio"] is True
    # 3 clips * 3.0s - 2 transitions * 1.0s = ~7.0s
    assert 6.7 <= float(meta["duration"]) <= 7.3, meta
