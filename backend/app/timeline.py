from __future__ import annotations

import uuid
from typing import Any, Dict, List

from .profiles import resolve_profile

SLOT_LABELS = {
    "hook": "Opening Hook",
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


def _merge_highlights(
    prev: Dict[str, Any],
    h: Dict[str, Any],
    event_rank: Dict[str, int],
) -> Dict[str, Any]:
    prev_rank = event_rank.get(prev["event_type"], 40)
    cur_rank = event_rank.get(h["event_type"], 40)
    primary = h if cur_rank > prev_rank or (cur_rank == prev_rank and h["excitement_score"] > prev["excitement_score"]) else prev
    labels = list(dict.fromkeys([prev["label"], h["label"]]))
    return {
        **primary,
        "start_time": round(min(float(prev["start_time"]), float(h["start_time"])), 2),
        "end_time": round(max(float(prev["end_time"]), float(h["end_time"])), 2),
        "confidence": round(max(float(prev["confidence"]), float(h["confidence"])), 2),
        "excitement_score": max(int(prev["excitement_score"]), int(h["excitement_score"])),
        "label": primary["label"] if len(labels) == 1 else " + ".join(labels[:2]),
        "reason": f"Merged nearby fight ({len(labels)} events) to preserve full combat action.",
    }


def find_main_overlaps(
    clips: List[Dict[str, Any]],
    tolerance: float = 0.05,
) -> List[tuple[str, str, float]]:
    """Return [(label_a, label_b, overlap_sec)] for overlapping enabled non-hook clips (hook/teaser may repeat footage)."""
    main = [
        c for c in clips
        if c.get("enabled", True) and c.get("slot") not in ("hook", "teaser")
    ]
    overlaps: List[tuple[str, str, float]] = []
    for i in range(len(main)):
        for j in range(i + 1, len(main)):
            a, b = main[i], main[j]
            ov = min(float(a["source_end"]), float(b["source_end"])) - max(float(a["source_start"]), float(b["source_start"]))
            if ov > tolerance:
                overlaps.append((a["label"], b["label"], round(ov, 3)))
    return overlaps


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

    # 1. AngryWanwan Opening Hook System (0:00–0:10/0:20, default 15s)
    # Combines 3–6 short, readable, non-overlapping clips from anywhere in the match.
    # Never reveals victory/defeat/scoreboard; no random zoom/effects/transitions.
    hook_enabled = bool(settings.get("hook_enabled", settings.get("enable_teaser", True)))
    hook_target_sec = max(10.0, min(20.0, float(settings.get("hook_duration_seconds", 15.0))))
    HOOK_PRIORITY = {
        "savage": 100,
        "maniac": 95,
        "triple_kill": 88,
        "wipeout": 86,
        "lord_fight": 84,
        "low_hp_escape": 82,
        "best_outplay": 80,
        "comeback": 79,
        "base_defence": 77,
        "double_kill": 75,
        "multi_hook": 74,
        "hook_kill": 73,
        "best_hook": 70,
        "first_blood": 68,
        "combat_peak": 64,
        "killing_spree": 62,
        "legendary": 60,
        "turtle_fight": 56,
        "tower_destroy": 50,
    }
    SPOILER_TYPES = {"victory", "defeat", "scoreboard", "missed_hook", "epic_fail"}
    hook_pool = [h for h in body if h["event_type"] not in SPOILER_TYPES]
    if hook_enabled and hook_pool and duration >= 6.0:
        ranked_hook = sorted(
            hook_pool,
            key=lambda h: (HOOK_PRIORITY.get(h["event_type"], 45), h["excitement_score"]),
            reverse=True,
        )
        # Pick 3–6 non-overlapping clips (fall back to fewer if video only has 1–2 moments)
        picked_hooks: List[Dict[str, Any]] = []
        for cand in ranked_hook:
            if len(picked_hooks) >= 6:
                break
            overlaps_existing = any(
                abs(cand["peak_time"] - p["peak_time"]) < 2.8 for p in picked_hooks
            )
            if not overlaps_existing:
                picked_hooks.append(cand)

        n_clips = len(picked_hooks)
        per_clip = max(2.0, min(5.0, hook_target_sec / max(1, n_clips)))
        # Keep fast but readable cuts within source duration
        remaining = hook_target_sec
        for idx, h in enumerate(picked_hooks):
            # Distribute remaining evenly on the last clip so total matches target closely
            slot_dur = per_clip if idx < n_clips - 1 else max(1.8, min(5.5, remaining))
            half = slot_dur / 2.0
            t_start = max(0.0, h["peak_time"] - half)
            t_end = min(duration, t_start + slot_dur)
            if t_end - t_start < 1.2:
                continue
            remaining -= (t_end - t_start)
            clips.append({
                "id": str(uuid.uuid4())[:8],
                "highlight_id": h["id"],
                "slot": "hook",
                "label": f"HOOK {idx + 1}: {h['label']}",
                "event_type": h["event_type"],
                "source_start": round(t_start, 2),
                "source_end": round(t_end, 2),
                "peak_time": h["peak_time"],
                "excitement_score": h["excitement_score"],
                "confidence": h["confidence"],
                "enabled": True,
                # No random zoom, effects, transitions, or synthetic SFX in hook
                "zoom": False,
                "zoom_factor": 1.0,
                "slow_mo": False,
                "slow_mo_factor": 1.0,
                "instant_replay": False,
                "freeze_frame": False,
                "flash": False,
                "shake": False,
                "transition": "cut",
                "overlay_text": h["label"].upper() if settings.get("enable_overlays", True) else "",
                "sfx": "none",
                "notes": "AngryWanwan opening hook clip (original audio preserved, no random FX).",
            })

    # 2. Merge overlapping and nearby fight highlights (<= 3.5s gap) so fights are never cut mid-action
    MERGE_GAP_SEC = 3.5
    EVENT_RANK = {
        "savage": 100, "maniac": 95, "wipeout": 90, "triple_kill": 85,
        "lord_fight": 82, "base_defence": 80, "comeback": 79,
        "multi_hook": 78, "hook_kill": 76, "best_outplay": 75,
        "double_kill": 72, "first_blood": 70, "victory": 68, "defeat": 65,
        "scoreboard": 60, "best_hook": 58, "low_hp_escape": 56,
        "killing_spree": 54, "legendary": 52, "turtle_fight": 50,
        "tower_destroy": 48, "combat_peak": 45,
    }
    merged_body: List[Dict[str, Any]] = []
    for h in body:
        s_start = float(h["start_time"])
        s_end = float(h["end_time"])
        if s_end - s_start < 1.2:
            continue
        if merged_body:
            prev = merged_body[-1]
            # Do not merge final scoreboard/outcome with an earlier fight
            is_end_pair = (h["event_type"] in ("victory", "defeat", "scoreboard")) != (prev["event_type"] in ("victory", "defeat", "scoreboard"))
            gap = s_start - float(prev["end_time"])
            if not is_end_pair and gap <= MERGE_GAP_SEC:
                merged_body[-1] = _merge_highlights(prev, h, EVENT_RANK)
                continue
        merged_body.append(dict(h))

    # Overlap-resolution sweep: never shorten/drop combat; trim outcome/scoreboard when overlapping combat
    NON_COMBAT = {"victory", "defeat", "scoreboard"}
    resolved: List[Dict[str, Any]] = []
    for h in merged_body:
        h = dict(h)
        while resolved and float(resolved[-1]["end_time"]) > float(h["start_time"]) + 0.01:
            prev = resolved[-1]
            p_nc = prev["event_type"] in NON_COMBAT
            h_nc = h["event_type"] in NON_COMBAT
            if h_nc and not p_nc:
                h["start_time"] = round(float(prev["end_time"]), 2)
                break
            elif p_nc and not h_nc:
                prev["end_time"] = round(float(h["start_time"]), 2)
                if float(prev["end_time"]) - float(prev["start_time"]) < 1.2:
                    resolved.pop()
                else:
                    break
            else:
                resolved[-1] = _merge_highlights(prev, h, EVENT_RANK)
                h = None
                break
        if h is None:
            continue
        if float(h["end_time"]) - float(h["start_time"]) < 1.2:
            if h["event_type"] in NON_COMBAT:
                continue
        resolved.append(h)
    merged_body = resolved

    # 3. Short hero / match introduction (never overlaps main body)
    first_body_start = float(merged_body[0]["start_time"]) if merged_body else duration
    intro_end = round(min(duration, 3.0, first_body_start), 2)
    intro_appended = False
    if settings.get("enable_intro", True) and duration >= 4.0 and intro_end >= 1.2:
        hero = metadata.get("detected_hero") or profile["name"].split("—")[0].strip()
        intro_title = settings.get("custom_title") or f"{hero.upper()} GAMEPLAY"
        clips.append({
            "id": str(uuid.uuid4())[:8],
            "highlight_id": None,
            "slot": "intro",
            "label": "Match Intro",
            "event_type": "intro",
            "source_start": 0.0,
            "source_end": intro_end,
            "peak_time": round(intro_end / 2, 2),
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
        intro_appended = True

    # Build chronological body clips with clean cuts and artificial effects OFF by default
    max_fx_clips = max(1, int(round(len(merged_body) * float(settings.get("max_effect_ratio", 0.55)))))
    fx_used = 0
    replay_events = set(profile.get("replay_events", ["savage", "maniac", "best_hook", "best_outplay"]))
    high_tier = {"savage", "maniac", "wipeout", "multi_hook", "hook_kill", "best_hook", "best_outplay", "first_blood"}

    for h in merged_body:
        s_start = float(h["start_time"])
        s_end = float(h["end_time"])
        slot = _classify_slot(h, duration)
        is_big = h["event_type"] in high_tier or h["excitement_score"] >= 78
        allow_fx = (not suppress_fx) and (fx_used < max_fx_clips) and is_big

        do_zoom = bool(settings.get("enable_zoom", False)) and allow_fx
        do_slow = bool(settings.get("enable_slow_mo", False)) and allow_fx and h["event_type"] in {"savage", "maniac", "wipeout", "multi_hook", "hook_kill", "best_outplay"}
        do_replay = bool(settings.get("enable_replay", False)) and allow_fx and h["event_type"] in replay_events
        do_freeze = bool(settings.get("enable_freeze_frame", False)) and allow_fx and h["event_type"] in {"savage", "maniac", "first_blood"}
        do_flash = bool(settings.get("enable_shake_flash", False)) and allow_fx
        do_shake = bool(settings.get("enable_shake_flash", False)) and allow_fx and h["event_type"] in {"savage", "wipeout", "multi_hook", "hook_kill"}
        do_overlay = bool(settings.get("enable_overlays", False))
        do_sfx = bool(settings.get("enable_sfx", False)) and not suppress_fx

        if any((do_zoom, do_slow, do_replay, do_freeze, do_flash, do_shake)):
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
            "transition": "flash" if do_flash else "cut",
            "overlay_text": h["label"].upper() if do_overlay else "",
            "sfx": _pick_sfx(h["event_type"], h["category"], profile) if do_sfx else "none",
            "notes": ("FX dampened: source appears already edited." if suppress_fx else h["reason"]),
        })

    # 4. Short outro (only after the last main clip so it never overlaps ending/scoreboard)
    last_main_end = max([float(h["end_time"]) for h in merged_body] + [intro_end if intro_appended else 0.0])
    out_start = max(duration - 2.8, last_main_end)
    if settings.get("enable_outro", True) and duration >= 6.0 and duration - out_start >= 1.2:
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
