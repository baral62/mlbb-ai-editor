from __future__ import annotations

import uuid
from typing import Any, Dict, List

from .profiles import resolve_profile

SLOT_LABELS = {
    "teaser": "Opening Teaser",
    "intro": "Match Intro",
    "early": "Early Game",
    "first_blood": "First Blood",
    "objective": "Objective & Farming",
    "mid": "Mid-Game Fight",
    "hook_outplay": "Hook / Outplay",
    "multi_kill": "Multi-Kill Streak",
    "late": "Late-Game Climax",
    "outcome": "Victory / Defeat",
    "scoreboard": "Final Scoreboard",
    "outro": "Outro",
}


def _classify_slot(hl: Dict[str, Any], duration: float) -> str:
    et = hl["event_type"]
    cat = hl["category"]
    ratio = hl["peak_time"] / max(1.0, duration)

    if et == "first_blood":
        return "first_blood"
    if et in ("victory", "defeat"):
        return "outcome"
    if et == "scoreboard":
        return "scoreboard"
    if et in ("savage", "maniac", "wipeout"):
        return "multi_kill"
    if cat == "hook" or et in ("best_outplay", "low_hp_escape"):
        return "hook_outplay"
    if et in ("turtle_fight", "lord_fight", "tower_destroy"):
        return "objective"
    if et in ("base_defence", "comeback") or ratio >= 0.72:
        return "late"
    if ratio <= 0.25:
        return "early"
    return "mid"


def _pick_sfx(event_type: str, category: str, profile: Dict[str, Any]) -> str:
    if event_type in ("victory",):
        return "victory"
    if event_type in ("savage", "maniac", "wipeout", "lord_fight", "comeback"):
        return "bass"
    if category == "hook":
        return "hook"
    if event_type in ("first_blood", "triple_kill", "double_kill", "legendary"):
        return "impact"
    return profile.get("default_sfx", "whoosh")


def generate_story_timeline(
    highlights: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    settings: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Build an engaging chronological gameplay story:
    1. Opening teaser (strongest moment)
    2. Short match/hero intro
    3. Chronological body (early, First Blood, objectives, mid, hooks/outplays, multi-kills, late)
    4. Final Victory/Defeat
    5. Final scoreboard
    6. Short outro
    Automatically caps visual effect density and suppresses repeated effects on already-edited videos.
    """
    duration = float(metadata.get("duration") or 0.0)
    if duration <= 0:
        return []

    already_edited = float(metadata.get("is_already_edited_likelihood") or 0.0)
    suppress_fx = bool(settings.get("respect_already_edited", True)) and already_edited >= 0.55

    min_score = int(settings.get("min_excitement", 35))
    profile = resolve_profile(
        settings.get("profile", "auto"),
        metadata.get("detected_hero"),
        [h["event_type"] for h in highlights],
    )

    eligible = [
        h for h in highlights
        if h.get("included", True) and (
            h["excitement_score"] >= min_score or h["event_type"] in ("first_blood", "victory", "defeat", "scoreboard")
        )
    ]
    if not eligible and highlights:
        eligible = sorted(highlights, key=lambda x: x["excitement_score"], reverse=True)[:5]

    # Sort body strictly in chronological order
    body = sorted(eligible, key=lambda x: x["start_time"])
    clips: List[Dict[str, Any]] = []

    # 1. Opening teaser (strongest non-outcome/scoreboard moment)
    teaser_candidates = [h for h in body if h["event_type"] not in ("victory", "defeat", "scoreboard")]
    if settings.get("enable_teaser", True) and teaser_candidates and duration >= 6.0:
        strongest = max(teaser_candidates, key=lambda x: x["excitement_score"])
        t_start = max(strongest["start_time"], strongest["peak_time"] - 2.2)
        t_end = min(duration, strongest["peak_time"] + 1.8)
        clips.append({
            "id": str(uuid.uuid4())[:8],
            "highlight_id": strongest["id"],
            "slot": "teaser",
            "label": f"TEASER: {strongest['label']}",
            "event_type": strongest["event_type"],
            "source_start": round(t_start, 2),
            "source_end": round(max(t_start + 1.5, t_end), 2),
            "peak_time": strongest["peak_time"],
            "excitement_score": strongest["excitement_score"],
            "confidence": strongest["confidence"],
            "enabled": True,
            "zoom": bool(settings.get("enable_zoom", True)) and not suppress_fx,
            "zoom_factor": min(1.22, profile["zoom_factor"]),
            "slow_mo": False,
            "slow_mo_factor": 1.0,
            "instant_replay": False,
            "freeze_frame": bool(settings.get("enable_freeze_frame", True)) and not suppress_fx,
            "flash": bool(settings.get("enable_shake_flash", True)) and not suppress_fx,
            "shake": False,
            "transition": "flash" if not suppress_fx else "fade",
            "overlay_text": strongest["label"].upper(),
            "sfx": "bass" if settings.get("enable_sfx", True) and not suppress_fx else "none",
            "notes": "Opening hook using strongest detected moment.",
        })

    # 2. Short hero / match introduction
    if settings.get("enable_intro", True) and duration >= 4.0:
        hero = metadata.get("detected_hero") or profile["name"].split("—")[0].strip()
        intro_title = settings.get("custom_title") or f"{hero.upper()} GAMEPLAY"
        clips.append({
            "id": str(uuid.uuid4())[:8],
            "highlight_id": None,
            "slot": "intro",
            "label": "Match Intro",
            "event_type": "intro",
            "source_start": 0.0,
            "source_end": round(min(duration, 3.0), 2),
            "peak_time": 1.5,
            "excitement_score": 50,
            "confidence": 1.0,
            "enabled": True,
            "zoom": False,
            "zoom_factor": 1.0,
            "slow_mo": False,
            "slow_mo_factor": 1.0,
            "instant_replay": False,
            "freeze_frame": False,
            "flash": False,
            "shake": False,
            "transition": "fade",
            "overlay_text": intro_title,
            "sfx": "whoosh" if settings.get("enable_sfx", True) and not suppress_fx else "none",
            "notes": "Short hero/match opener.",
        })

    # 3. Chronological body clips (keep exact order, trim overlaps gently)
    max_fx_clips = max(1, int(round(len(body) * float(settings.get("max_effect_ratio", 0.55)))))
    fx_used = 0
    prev_end = -1.0

    replay_events = set(profile.get("replay_events", ["savage", "maniac", "best_hook", "best_outplay"]))
    high_tier = {"savage", "maniac", "wipeout", "multi_hook", "hook_kill", "best_hook", "best_outplay", "first_blood"}

    for h in body:
        s_start = float(h["start_time"])
        s_end = float(h["end_time"])
        # Prevent overlapping duplicate footage in chronological body
        if s_start < prev_end and (prev_end - s_start) < (s_end - s_start) - 1.5:
            s_start = prev_end + 0.05
        if s_end - s_start < 1.2:
            continue
        prev_end = s_end

        slot = _classify_slot(h, duration)
        is_big = h["event_type"] in high_tier or h["excitement_score"] >= 78
        allow_fx = (not suppress_fx) and (fx_used < max_fx_clips) and is_big

        do_zoom = bool(settings.get("enable_zoom", True)) and allow_fx
        do_slow = bool(settings.get("enable_slow_mo", True)) and allow_fx and h["event_type"] in {"savage", "maniac", "wipeout", "multi_hook", "hook_kill", "best_outplay"}
        do_replay = bool(settings.get("enable_replay", True)) and allow_fx and h["event_type"] in replay_events
        do_freeze = bool(settings.get("enable_freeze_frame", True)) and allow_fx and h["event_type"] in {"savage", "maniac", "first_blood"}
        do_flash = bool(settings.get("enable_shake_flash", True)) and allow_fx
        do_shake = bool(settings.get("enable_shake_flash", True)) and allow_fx and h["event_type"] in {"savage", "wipeout", "multi_hook", "hook_kill"}

        if allow_fx:
            fx_used += 1

        clips.append({
            "id": str(uuid.uuid4())[:8],
            "highlight_id": h["id"],
            "slot": slot,
            "label": h["label"],
            "event_type": h["event_type"],
            "source_start": round(s_start, 2),
            "source_end": round(s_end, 2),
            "peak_time": h["peak_time"],
            "excitement_score": h["excitement_score"],
            "confidence": h["confidence"],
            "enabled": True,
            "zoom": do_zoom,
            "zoom_factor": profile["zoom_factor"] if do_zoom else 1.0,
            "slow_mo": do_slow,
            "slow_mo_factor": profile["slow_mo_factor"] if do_slow else 1.0,
            "instant_replay": do_replay,
            "freeze_frame": do_freeze,
            "flash": do_flash,
            "shake": do_shake,
            "transition": "flash" if do_flash else "fade",
            "overlay_text": h["label"].upper() if settings.get("enable_overlays", True) else "",
            "sfx": _pick_sfx(h["event_type"], h["category"], profile) if (settings.get("enable_sfx", True) and not suppress_fx) else "none",
            "notes": ("FX dampened: source appears already edited." if suppress_fx else h["reason"]),
        })

    # 4. Short outro (last 2.5s)
    if settings.get("enable_outro", True) and duration >= 6.0:
        out_start = max(0.0, duration - 2.8)
        clips.append({
            "id": str(uuid.uuid4())[:8],
            "highlight_id": None,
            "slot": "outro",
            "label": "Outro",
            "event_type": "outro",
            "source_start": round(out_start, 2),
            "source_end": round(duration, 2),
            "peak_time": round((out_start + duration) / 2, 2),
            "excitement_score": 40,
            "confidence": 1.0,
            "enabled": True,
            "zoom": False,
            "zoom_factor": 1.0,
            "slow_mo": False,
            "slow_mo_factor": 1.0,
            "instant_replay": False,
            "freeze_frame": False,
            "flash": False,
            "shake": False,
            "transition": "fade",
            "overlay_text": "THANKS FOR WATCHING",
            "sfx": "none",
            "notes": "Clean closing segment.",
        })

    return clips
