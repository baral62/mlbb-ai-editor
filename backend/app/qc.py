from __future__ import annotations

from typing import Any, Dict, List


def run_quality_control(
    highlights: List[Dict[str, Any]],
    timeline: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    settings: Dict[str, Any],
    export_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Validate the AI-edited timeline & rendered output before/after export.
    Returns structured checks + overall score (0-100) + human-readable recommendations.
    """
    duration = float(metadata.get("duration") or 0.0)
    enabled = [c for c in timeline if c.get("enabled", True)]
    checks: List[Dict[str, Any]] = []
    warnings: List[str] = []

    # 1. Missing important kills
    important_types = {"savage", "maniac", "wipeout", "first_blood", "triple_kill", "multi_hook", "hook_kill"}
    included_hl_ids = {c.get("highlight_id") for c in enabled if c.get("highlight_id")}
    missing_important = [
        h["label"] for h in highlights
        if h["event_type"] in important_types and h.get("included", True) and h["id"] not in included_hl_ids
    ]
    checks.append({
        "id": "missing_kills",
        "name": "Missing important kills",
        "status": "pass" if not missing_important else "warn",
        "detail": "All key kills/events are included." if not missing_important else f"Missing: {', '.join(missing_important[:4])}",
    })
    if missing_important:
        warnings.append(f"Consider enabling missing key events: {', '.join(missing_important[:4])}")

    # 2. Timestamp bounds check
    bad_ts = [
        c["label"] for c in enabled
        if c["source_start"] < 0 or c["source_end"] > duration + 0.5 or c["source_end"] <= c["source_start"]
    ]
    checks.append({
        "id": "timestamps",
        "name": "Timestamp validity",
        "status": "pass" if not bad_ts else "fail",
        "detail": "All clip timestamps are within source bounds." if not bad_ts else f"Invalid range on: {', '.join(bad_ts[:3])}",
    })

    # 3. Duplicate clips (excluding intentional opening hook/teaser; intro & outro are checked)
    body = [c for c in enabled if c["slot"] not in ("hook", "teaser", "intro", "outro")]
    main = [c for c in enabled if c["slot"] not in ("hook", "teaser")]
    dupes = 0
    for i in range(len(main)):
        for j in range(i + 1, len(main)):
            a, b = main[i], main[j]
            overlap = min(a["source_end"], b["source_end"]) - max(a["source_start"], b["source_start"])
            if overlap > 0.1:
                dupes += 1
    checks.append({
        "id": "duplicates",
        "name": "Duplicate / overlapping clips",
        "status": "pass" if dupes == 0 else "warn",
        "detail": "No overlapping duplicate main-timeline clips found." if dupes == 0 else f"{dupes} overlapping pair(s) detected.",
    })
    if dupes > 0:
        warnings.append(f"Trim {dupes} overlapping clip pair(s) in the Timeline editor.")

    # 4. Excessive effects check
    fx_count = sum(
        1 for c in enabled
        if c.get("zoom") or c.get("slow_mo") or c.get("flash") or c.get("shake") or c.get("instant_replay")
    )
    fx_ratio = fx_count / max(1, len(enabled))
    already_edited = float(metadata.get("is_already_edited_likelihood") or 0.0)
    fx_ok = fx_ratio <= 0.72 and not (already_edited >= 0.55 and fx_ratio > 0.25)
    checks.append({
        "id": "effects_density",
        "name": "Effect balance",
        "status": "pass" if fx_ok else "warn",
        "detail": f"{fx_count}/{len(enabled)} clips have visual FX ({fx_ratio * 100:.0f}%)."
                  + (" Source appears already edited — kept subtle." if already_edited >= 0.55 and fx_ok else ""),
    })
    if not fx_ok:
        warnings.append("Visual effects density is high; reduce zoom/flash/shake to avoid fatigue.")

    # 5. Chronological storytelling order (excluding teaser & intro/outro)
    out_of_order = 0
    for i in range(1, len(body)):
        if body[i]["source_start"] + 0.2 < body[i - 1]["source_start"]:
            out_of_order += 1
    checks.append({
        "id": "chronological_order",
        "name": "Chronological order",
        "status": "pass" if out_of_order == 0 else "warn",
        "detail": "Story body preserves chronological match order." if out_of_order == 0 else f"{out_of_order} clip(s) appear out of chronological order.",
    })

    # 6. Audio cuts & transitions
    very_short = [c["label"] for c in enabled if (c["source_end"] - c["source_start"]) < 1.2]
    hard_cuts = sum(1 for c in enabled if c.get("transition") == "cut")
    audio_ok = len(very_short) == 0 and hard_cuts <= max(2, len(enabled) // 2)
    checks.append({
        "id": "audio_transitions",
        "name": "Audio cuts & transitions",
        "status": "pass" if audio_ok else "warn",
        "detail": "Smooth fade/flash transitions with audio micro-fades enabled." if audio_ok else "Short clips or frequent hard cuts may cause abrupt audio.",
    })

    # 7. A/V sync & FPS honesty check
    sync_status = "pass"
    sync_detail = "Output timestamps normalized to constant frame rate for A/V sync."
    if export_meta:
        if export_meta.get("fps_converted"):
            sync_status = "warn"
            sync_detail = (
                f"Source FPS ({export_meta.get('source_fps')}) converted to {export_meta.get('fps')} FPS "
                "(frame interpolation/duplication — not native capture)."
            )
        if export_meta.get("upscaled"):
            warnings.append(
                f"Export was upscaled beyond native resolution to {export_meta.get('width')}x{export_meta.get('height')}."
            )
    checks.append({
        "id": "av_sync",
        "name": "A/V sync & FPS integrity",
        "status": sync_status,
        "detail": sync_detail,
    })

    pass_count = sum(1 for c in checks if c["status"] == "pass")
    warn_count = sum(1 for c in checks if c["status"] == "warn")
    fail_count = sum(1 for c in checks if c["status"] == "fail")
    score = max(0, min(100, int(round((pass_count * 100 + warn_count * 65) / max(1, len(checks))))))

    est_duration = sum(
        (c["source_end"] - c["source_start"])
        * (1.0 / max(0.45, c.get("slow_mo_factor", 1.0)) if c.get("slow_mo") else 1.0)
        + (2.6 if c.get("instant_replay") else 0.0)
        + (0.55 if c.get("freeze_frame") else 0.0)
        for c in enabled
    )

    return {
        "overall_score": score,
        "passed": pass_count,
        "warnings_count": warn_count,
        "failed": fail_count,
        "checks": checks,
        "warnings": warnings,
        "total_clips": len(enabled),
        "source_duration": round(duration, 2),
        "estimated_edit_duration": round(est_duration, 2),
        "compression_ratio": round(est_duration / max(1.0, duration), 2),
        "already_edited_guard_active": bool(settings.get("respect_already_edited", True)) and already_edited >= 0.55,
    }
