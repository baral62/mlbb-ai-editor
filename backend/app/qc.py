from __future__ import annotations

from typing import Any, Dict, List

from .timeline import find_main_overlaps
from .wanwan_knowledge import MERGE_GAP_SEC, POST_COMBAT_BUFFER_SEC, PRE_COMBAT_BUFFER_SEC


def run_quality_control(
    timeline: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    settings: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Validate Wanwan POV timeline invariants:
    1. Timestamp bounds validity
    2. Zero duplicate / overlapping frames
    3. Strict chronological order
    4. No unmerged gaps <= 10s between active clips
    5. Complete fight boundaries (>=5s pre-combat, >=5s post-combat & after banners)
    """
    duration = float(metadata.get("duration") or 0.0)
    active = [c for c in timeline if c.get("enabled", True)]
    merge_gap = float(settings.get("merge_gap_seconds", MERGE_GAP_SEC))
    checks: List[Dict[str, Any]] = []
    warnings: List[str] = []

    # 1. Timestamp bounds
    bad_ts = [
        c.get("index", i + 1)
        for i, c in enumerate(active)
        if float(c["source_start"]) < -0.01
        or float(c["source_end"]) > duration + 0.5
        or float(c["source_end"]) <= float(c["source_start"])
    ]
    checks.append({
        "id": "timestamps",
        "name": "Timestamp validity",
        "status": "pass" if not bad_ts else "fail",
        "detail": "All clip timestamps are within source bounds." if not bad_ts else f"Invalid range on clip(s): {bad_ts}",
    })

    # 2. Zero duplicate / overlapping frames
    overlaps = find_main_overlaps(active, tolerance=0.05)
    checks.append({
        "id": "duplicates",
        "name": "Zero repeated frames",
        "status": "pass" if not overlaps else "fail",
        "detail": "Every original frame appears at most once." if not overlaps else f"{len(overlaps)} overlapping clip pair(s) detected.",
    })
    if overlaps:
        warnings.append(f"{len(overlaps)} overlapping clip pair(s) detected.")

    # 3. Strict chronological order
    out_of_order = sum(
        1 for i in range(1, len(active))
        if float(active[i]["source_start"]) < float(active[i - 1]["source_end"]) - 0.05
    )
    checks.append({
        "id": "chronological_order",
        "name": "Chronological order",
        "status": "pass" if out_of_order == 0 else "fail",
        "detail": "Strict original chronological order maintained." if out_of_order == 0 else f"{out_of_order} clip(s) out of order.",
    })

    # 4. 10-second gap consolidation check
    unmerged_gaps = [
        (active[i - 1].get("index", i), active[i].get("index", i + 1))
        for i in range(1, len(active))
        if 0.0 <= (float(active[i]["source_start"]) - float(active[i - 1]["source_end"])) <= merge_gap - 0.05
    ]
    checks.append({
        "id": "gap_consolidation",
        "name": f"<= {int(merge_gap)}s gap merging",
        "status": "pass" if not unmerged_gaps else "warn",
        "detail": f"No unmerged gaps <= {int(merge_gap)}s between active clips." if not unmerged_gaps else f"Unmerged short gap(s): {unmerged_gaps}",
    })

    # 5. Complete fight boundaries (>=5s pre-combat, >=5s post-combat/banner when source allows)
    truncated = []
    for c in active:
        s = float(c["source_start"])
        e = float(c["source_end"])
        cs = float(c.get("combat_start", s))
        ce = float(c.get("combat_end", e))
        be = float(c.get("banner_end", ce))
        req_s = max(0.0, cs - PRE_COMBAT_BUFFER_SEC)
        req_e = min(duration, max(ce, be) + POST_COMBAT_BUFFER_SEC)
        if s > req_s + 0.15 or e < req_e - 0.15:
            truncated.append(c.get("index"))
    checks.append({
        "id": "fight_boundaries",
        "name": "Complete fight boundaries",
        "status": "pass" if not truncated else "warn",
        "detail": "All fights preserve >=5s pre-combat and >=5s post-combat/banner buffers." if not truncated else f"Short buffer on clip(s): {truncated}",
    })

    score = 100
    for chk in checks:
        if chk["status"] == "fail":
            score -= 25
        elif chk["status"] == "warn":
            score -= 10
    score = max(0, min(100, score))

    return {
        "overall_score": score,
        "status": "pass" if score >= 80 else ("warn" if score >= 60 else "fail"),
        "active_clip_count": len(active),
        "checks": checks,
        "warnings": warnings,
    }
