from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .wanwan_knowledge import MERGE_GAP_SEC, POST_COMBAT_BUFFER_SEC, PRE_COMBAT_BUFFER_SEC


def find_main_overlaps(
    clips: List[Dict[str, Any]],
    tolerance: float = 0.05,
) -> List[Tuple[int, int, float]]:
    """Return [(index_a, index_b, overlap_sec)] for any overlapping enabled clips."""
    active = [c for c in clips if c.get("enabled", True)]
    overlaps: List[Tuple[int, int, float]] = []
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            a, b = active[i], active[j]
            ov = min(float(a["source_end"]), float(b["source_end"])) - max(
                float(a["source_start"]), float(b["source_start"])
            )
            if ov > tolerance:
                overlaps.append((int(a.get("index", i + 1)), int(b.get("index", j + 1)), round(ov, 3)))
    return overlaps


def _nearest_sig(samples: List[Dict[str, Any]], t: float) -> Dict[str, Any]:
    if not samples:
        return {}
    best = min(samples, key=lambda s: abs(float(s["t"]) - t))
    return {
        "jump_dx": best.get("jump_dx", 0.0),
        "jump_dy": best.get("jump_dy", 0.0),
        "wanwan_cx": best.get("wanwan_cx", 0.5),
        "wanwan_cy": best.get("wanwan_cy", 0.5),
        "env_hist": best.get("env_hist", []),
    }


def consolidate_clips(
    clips: List[Dict[str, Any]],
    duration: float,
    merge_gap_sec: float = MERGE_GAP_SEC,
) -> List[Dict[str, Any]]:
    """
    Consolidate clips into strict original chronological order:
    - Merge overlapping clips.
    - Merge active clips with gaps <= merge_gap_sec (default 10.0s), retaining the entire gap footage.
    - Guarantee every original frame appears at most once across active clips.
    - Keep soft-removed clips (`enabled=False`) so users can restore them, ordered chronologically.
    - Assign simple sequential preview numbers: 1, 2, 3, 4...
    """
    if not clips:
        return []

    max_dur = float(duration) if duration and duration > 0 else max(float(c["source_end"]) for c in clips)

    active_in = []
    removed_in = []
    for c in clips:
        item = dict(c)
        s = max(0.0, min(max_dur, float(item["source_start"])))
        e = max(0.0, min(max_dur, float(item["source_end"])))
        if e <= s + 0.05:
            continue
        item["source_start"] = round(s, 2)
        item["source_end"] = round(e, 2)
        item.setdefault("id", str(uuid.uuid4())[:8])
        item.setdefault("combat_start", item["source_start"])
        item.setdefault("combat_end", item["source_end"])
        item.setdefault("banner_end", item["combat_end"])
        item.setdefault("comment", "")
        item.setdefault("entry_signature", {})
        item.setdefault("exit_signature", {})
        if item.get("enabled", True):
            active_in.append(item)
        else:
            removed_in.append(item)

    # Sort active clips strictly by original chronological start time
    active_in.sort(key=lambda x: (float(x["source_start"]), float(x["source_end"])))

    merged_active: List[Dict[str, Any]] = []
    for c in active_in:
        if not merged_active:
            merged_active.append(c)
            continue

        prev = merged_active[-1]
        gap = float(c["source_start"]) - float(prev["source_end"])
        # Merge overlapping clips (gap <= 0) AND clips with gaps <= merge_gap_sec (10.0s)
        if gap <= float(merge_gap_sec) + 1e-6:
            new_start = round(min(float(prev["source_start"]), float(c["source_start"])), 2)
            new_end = round(max(float(prev["source_end"]), float(c["source_end"])), 2)
            prev_end_was_later = float(prev["source_end"]) >= float(c["source_end"])

            comments = [x.strip() for x in (prev.get("comment", ""), c.get("comment", "")) if x and x.strip()]
            merged_comment = " | ".join(dict.fromkeys(comments))

            merged_active[-1] = {
                **prev,
                "source_start": new_start,
                "source_end": new_end,
                "combat_start": round(min(float(prev.get("combat_start", new_start)), float(c.get("combat_start", new_start))), 2),
                "combat_end": round(max(float(prev.get("combat_end", new_end)), float(c.get("combat_end", new_end))), 2),
                "banner_end": round(max(float(prev.get("banner_end", new_end)), float(c.get("banner_end", new_end))), 2),
                "enabled": True,
                "comment": merged_comment,
                "entry_signature": prev.get("entry_signature") or c.get("entry_signature") or {},
                "exit_signature": (prev.get("exit_signature") if prev_end_was_later else c.get("exit_signature")) or {},
            }
        else:
            merged_active.append(c)

    # Combine active + soft-removed in chronological order and assign simple 1, 2, 3... numbering
    combined = sorted(merged_active + removed_in, key=lambda x: (float(x["source_start"]), float(x["source_end"])))
    for idx, item in enumerate(combined, start=1):
        item["index"] = idx

    return combined


def _parse_comment_adjustments(comment: str) -> Tuple[float, float]:
    """
    Parse simple user timing instructions from a clip comment.
    Returns (start_delta, end_delta) in seconds:
    - Negative start_delta moves start earlier; positive end_delta extends end later.
    """
    text = (comment or "").lower().strip()
    if not text:
        return 0.0, 0.0

    start_delta = 0.0
    end_delta = 0.0

    # e.g. "start 4s earlier", "earlier 3s", "3s earlier", "more before"
    m_earlier = re.search(r"(?:start\s+)?(\d+(?:\.\d+)?)\s*s?(?:ec|econds?)?\s*earlier|earlier\s*(?:by\s*)?(\d+(?:\.\d+)?)", text)
    if m_earlier:
        val = float(m_earlier.group(1) or m_earlier.group(2))
        start_delta -= val
    elif any(k in text for k in ("earlier", "more before", "start sooner", "cut off start", "missed start")):
        start_delta -= 3.0

    # e.g. "extend 4s", "end 3s later", "3s longer", "more after"
    m_later = re.search(r"(?:extend|later|longer|add)\s*(?:by\s*)?(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*s?(?:ec|econds?)?\s*(?:later|longer|more)", text)
    if m_later:
        val = float(m_later.group(1) or m_later.group(2))
        end_delta += val
    elif any(k in text for k in ("extend", "later", "longer", "more after", "banner cut", "cut off end")):
        end_delta += 3.0

    # e.g. "trim start 2s"
    m_trim_s = re.search(r"trim\s+start\s*(?:by\s*)?(\d+(?:\.\d+)?)", text)
    if m_trim_s:
        start_delta += float(m_trim_s.group(1))

    # e.g. "trim end 2s"
    m_trim_e = re.search(r"trim\s+end\s*(?:by\s*)?(\d+(?:\.\d+)?)", text)
    if m_trim_e:
        end_delta -= float(m_trim_e.group(1))

    return start_delta, end_delta


def apply_selective_correction(
    clips: List[Dict[str, Any]],
    clip_id: str,
    action: str,
    comment: str,
    cached_samples: List[Dict[str, Any]],
    duration: float,
    merge_gap_sec: float = MERGE_GAP_SEC,
) -> Dict[str, Any]:
    """
    Selective clip correction:
    - Reprocesses ONLY the selected clip and directly affected neighboring clips.
    - Preserves all unrelated clips and cached analysis.
    - Preserves complete fights (never trims inside combat or banner windows).
    - Reapplies consolidation, strict chronological order, and duplicate validation.
    """
    target_idx = next((i for i, c in enumerate(clips) if c["id"] == clip_id), None)
    if target_idx is None:
        raise KeyError(f"Clip '{clip_id}' not found.")

    updated = [dict(c) for c in clips]
    target = updated[target_idx]
    affected_ids = [clip_id]

    if action == "comment":
        target["comment"] = comment.strip()
        # Preserve unrelated clips; still ensure numbering & chronology
        consolidated = consolidate_clips(updated, duration, merge_gap_sec=merge_gap_sec)
        return {"clips": consolidated, "reprocessed_clip_ids": affected_ids}

    if action == "remove":
        target["enabled"] = False
        if comment.strip():
            target["comment"] = comment.strip()
        consolidated = consolidate_clips(updated, duration, merge_gap_sec=merge_gap_sec)
        return {"clips": consolidated, "reprocessed_clip_ids": affected_ids}

    if action == "restore":
        target["enabled"] = True
        if comment.strip():
            target["comment"] = comment.strip()
        consolidated = consolidate_clips(updated, duration, merge_gap_sec=merge_gap_sec)
        return {"clips": consolidated, "reprocessed_clip_ids": affected_ids}

    if action == "regenerate":
        if comment.strip():
            target["comment"] = comment.strip()
        effective_comment = target.get("comment", "")
        s_delta, e_delta = _parse_comment_adjustments(effective_comment)

        cur_start = float(target["source_start"])
        cur_end = float(target["source_end"])
        combat_start = float(target.get("combat_start", cur_start))
        combat_end = float(target.get("combat_end", cur_end))
        banner_end = float(target.get("banner_end", combat_end))

        # Local cached-sample refinement around the selected clip only (no full re-analysis)
        if s_delta == 0.0 and e_delta == 0.0 and cached_samples:
            # Check if cached samples show nearby combat/banners right outside current bounds
            for s in cached_samples:
                st = float(s["t"])
                if cur_start - 5.0 <= st < cur_start and float(s.get("combat_intensity", 0.0)) >= 0.28:
                    combat_start = min(combat_start, st)
                if cur_end < st <= cur_end + 5.0 and (s.get("banner_active") or float(s.get("combat_intensity", 0.0)) >= 0.28):
                    banner_end = max(banner_end, st)

        new_start = max(0.0, cur_start + s_delta)
        new_end = min(duration, cur_end + e_delta)

        # Preserve complete fights even after manual corrections:
        # Never cut into combat or banners, and keep at least 5s before combat & 5s after combat/banners
        required_start = max(0.0, combat_start - PRE_COMBAT_BUFFER_SEC)
        required_end = min(duration, max(combat_end, banner_end) + POST_COMBAT_BUFFER_SEC)
        new_start = min(new_start, required_start)
        new_end = max(new_end, required_end)

        target["source_start"] = round(new_start, 2)
        target["source_end"] = round(new_end, 2)
        target["combat_start"] = round(combat_start, 2)
        target["combat_end"] = round(combat_end, 2)
        target["banner_end"] = round(banner_end, 2)
        if cached_samples:
            target["entry_signature"] = _nearest_sig(cached_samples, new_start)
            target["exit_signature"] = _nearest_sig(cached_samples, new_end)

        # Track directly affected neighboring clips (within merge_gap_sec)
        for idx_n in (target_idx - 1, target_idx + 1):
            if 0 <= idx_n < len(updated):
                nb = updated[idx_n]
                if nb.get("enabled", True):
                    gap_left = new_start - float(nb["source_end"])
                    gap_right = float(nb["source_start"]) - new_end
                    if max(gap_left, gap_right) <= merge_gap_sec:
                        affected_ids.append(nb["id"])

        consolidated = consolidate_clips(updated, duration, merge_gap_sec=merge_gap_sec)
        return {"clips": consolidated, "reprocessed_clip_ids": affected_ids}

    raise ValueError(f"Unsupported correction action: {action}")
