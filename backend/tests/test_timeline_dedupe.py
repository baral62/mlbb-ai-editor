from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.models import EditSettings  # noqa: E402
from app.qc import run_quality_control  # noqa: E402
from app.timeline import find_main_overlaps, generate_story_timeline  # noqa: E402


def _default_settings(**overrides: Any) -> Dict[str, Any]:
    s = EditSettings()
    data = s.model_dump() if hasattr(s, "model_dump") else s.dict()
    data.update(overrides)
    return data


def _meta(duration: float) -> Dict[str, Any]:
    return {
        "duration": duration,
        "detected_hero": None,
        "is_already_edited_likelihood": 0.0,
    }


def _hl(
    hid: str,
    event_type: str,
    start: float,
    end: float,
    score: int = 80,
    category: str | None = None,
) -> Dict[str, Any]:
    if category is None:
        category = "outcome" if event_type in ("victory", "defeat", "scoreboard") else "combat"
    return {
        "id": hid,
        "event_type": event_type,
        "label": event_type.replace("_", " ").title(),
        "category": category,
        "start_time": float(start),
        "end_time": float(end),
        "peak_time": round((float(start) + float(end)) / 2.0, 2),
        "confidence": 0.9,
        "excitement_score": score,
        "reason": "synthetic test highlight",
        "included": True,
    }


def _merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: x[0])
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + 0.05:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _interval_covered(target: Tuple[float, float], covering: List[Tuple[float, float]], tol: float = 0.05) -> bool:
    ts, te = target
    merged = _merge_intervals(covering)
    return any(cs <= ts + tol and ce >= te - tol for cs, ce in merged)


def _main_clips(clips: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [c for c in clips if c.get("enabled", True) and c.get("slot") not in ("hook", "teaser")]


def test_overlapping_and_nearby_fights_merge():
    highlights = [
        _hl("h1", "double_kill", 10.0, 18.0, score=75),
        _hl("h2", "triple_kill", 15.0, 22.0, score=85),
        _hl("h3", "maniac", 24.0, 30.0, score=95),
    ]
    tl = generate_story_timeline(highlights, _meta(60.0), _default_settings())
    assert find_main_overlaps(tl) == []

    body = [c for c in _main_clips(tl) if c["slot"] not in ("intro", "outro")]
    assert len(body) == 1
    assert body[0]["source_start"] <= 10.0 + 0.05
    assert body[0]["source_end"] >= 30.0 - 0.05


def test_intro_does_not_overlap_body_starting_at_zero():
    highlights = [
        _hl("h1", "first_blood", 0.0, 12.0, score=82),
        _hl("h2", "victory", 50.0, 60.0, score=70),
    ]
    tl = generate_story_timeline(highlights, _meta(60.0), _default_settings())
    assert find_main_overlaps(tl) == []

    main = _main_clips(tl)
    intros = [c for c in main if c["slot"] == "intro"]
    body = [c for c in main if c["slot"] not in ("intro", "outro")]
    if intros:
        assert intros[0]["source_end"] <= body[0]["source_start"] + 0.05
    else:
        assert body[0]["source_start"] == 0.0


def test_outro_does_not_overlap_ending_or_scoreboard():
    highlights = [
        _hl("h1", "triple_kill", 15.0, 25.0, score=85),
        _hl("h2", "victory", 52.0, 60.0, score=70),
    ]
    tl = generate_story_timeline(highlights, _meta(60.0), _default_settings())
    assert find_main_overlaps(tl) == []

    main = _main_clips(tl)
    outros = [c for c in main if c["slot"] == "outro"]
    assert not outros or outros[0]["source_start"] >= 60.0 - 0.05


def test_outcome_overlapping_last_fight_is_trimmed_not_combat():
    highlights = [
        _hl("h1", "maniac", 40.0, 50.0, score=95),
        _hl("h2", "victory", 47.0, 60.0, score=75),
    ]
    tl = generate_story_timeline(highlights, _meta(60.0), _default_settings())
    assert find_main_overlaps(tl) == []

    body = [c for c in _main_clips(tl) if c["slot"] not in ("intro", "outro")]
    fights = [c for c in body if c["event_type"] == "maniac"]
    victories = [c for c in body if c["event_type"] == "victory"]
    assert len(fights) == 1
    assert fights[0]["source_start"] <= 40.0 + 0.05
    assert fights[0]["source_end"] >= 50.0 - 0.05
    assert len(victories) == 1
    assert victories[0]["source_start"] >= 50.0 - 0.05


def test_main_timeline_chronological_order():
    highlights = [
        _hl("h1", "first_blood", 4.0, 10.0, score=75),
        _hl("h2", "double_kill", 18.0, 24.0, score=78),
        _hl("h3", "lord_fight", 30.0, 38.0, score=84),
        _hl("h4", "savage", 42.0, 50.0, score=99),
        _hl("h5", "victory", 48.5, 56.0, score=70),
        _hl("h6", "scoreboard", 54.0, 60.0, score=65),
    ]
    tl = generate_story_timeline(highlights, _meta(60.0), _default_settings())
    assert find_main_overlaps(tl) == []

    main = _main_clips(tl)
    for i in range(1, len(main)):
        assert main[i]["source_start"] >= main[i - 1]["source_start"] - 0.01
        assert main[i]["source_start"] >= main[i - 1]["source_end"] - 0.05


def test_hook_may_overlap_body_and_is_excluded_from_overlap_check():
    highlights = [
        _hl("h1", "first_blood", 4.0, 10.0, score=75),
        _hl("h2", "double_kill", 14.0, 20.0, score=78),
        _hl("h3", "triple_kill", 24.0, 31.0, score=88),
        _hl("h4", "maniac", 36.0, 44.0, score=95),
    ]
    tl = generate_story_timeline(highlights, _meta(60.0), _default_settings(hook_enabled=True, hook_duration_seconds=15.0))
    hooks = [c for c in tl if c["slot"] == "hook"]
    body = [c for c in _main_clips(tl) if c["slot"] not in ("intro", "outro")]
    assert len(hooks) >= 1
    assert any(
        min(h["source_end"], b["source_end"]) - max(h["source_start"], b["source_start"]) > 0.5
        for h in hooks for b in body
    )
    assert find_main_overlaps(tl) == []


def test_combat_coverage_preserved_including_full_span():
    settings = _default_settings()
    min_score = int(settings.get("min_excitement", 35))

    scenarios = [
        (
            16.28,
            [_hl("h1", "best_hook", 0.0, 16.28, score=80, category="hook")],
        ),
        (
            60.0,
            [
                _hl("h1", "first_blood", 0.5, 8.0, score=75),
                _hl("h2", "double_kill", 6.0, 14.0, score=78),
                _hl("h3", "triple_kill", 25.0, 33.0, score=85),
                _hl("h4", "maniac", 45.0, 54.0, score=95),
                _hl("h5", "victory", 51.0, 60.0, score=70),
            ],
        ),
        (
            45.0,
            [
                _hl("h1", "combat_peak", 2.0, 12.0, score=50),
                _hl("h2", "victory", 10.0, 15.0, score=70),
                _hl("h3", "savage", 14.0, 24.0, score=99),
                _hl("h4", "scoreboard", 38.0, 45.0, score=65),
            ],
        ),
    ]

    for duration, highlights in scenarios:
        tl = generate_story_timeline(highlights, _meta(duration), settings)
        assert find_main_overlaps(tl) == []
        non_hook_intervals = [(float(c["source_start"]), float(c["source_end"])) for c in _main_clips(tl)]
        combat_intervals = [
            (float(h["start_time"]), float(h["end_time"]))
            for h in highlights
            if h["event_type"] not in ("victory", "defeat", "scoreboard") and h["excitement_score"] >= min_score
        ]
        for interval in _merge_intervals(combat_intervals):
            assert _interval_covered(interval, non_hook_intervals, tol=0.05), (
                f"Combat interval {interval} not covered by {non_hook_intervals}"
            )


def test_qc_flags_intro_overlapping_body():
    highlights = [_hl("h1", "first_blood", 0.0, 12.0, score=82)]
    meta = _meta(30.0)
    settings = _default_settings()
    tl = generate_story_timeline(highlights, meta, settings)
    # Inject an overlapping intro clip
    tl.append({
        "id": "badintro",
        "highlight_id": None,
        "slot": "intro",
        "label": "Bad Intro",
        "event_type": "intro",
        "source_start": 0.0,
        "source_end": 3.0,
        "peak_time": 1.5,
        "excitement_score": 50,
        "confidence": 1.0,
        "enabled": True,
        "zoom": False,
        "slow_mo": False,
        "flash": False,
        "shake": False,
        "instant_replay": False,
        "transition": "fade",
    })
    qc = run_quality_control(highlights, tl, meta, settings)
    dup_check = next(c for c in qc["checks"] if c["id"] == "duplicates")
    assert dup_check["status"] == "warn"
