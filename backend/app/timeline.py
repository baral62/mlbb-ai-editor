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
    max_merged_duration_sec: float = 120.0,
) -> List[Dict[str, Any]]:
    """
    Consolidate clips into strict original chronological order:
    - Merge overlapping clips (always, to guarantee every original frame appears at most once).
    - Merge active clips with gaps <= merge_gap_sec (default 10.0s), retaining the entire gap footage,
      unless chain-merging non-overlapping clips would exceed max_merged_duration_sec (default 120s).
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
        # Calculate actual gap using ORIGINAL fight end and next fight start BEFORE adding buffers
        prev_fight_end = max(
            float(prev.get("combat_end", prev["source_end"])),
            float(prev.get("banner_end", prev.get("combat_end", prev["source_end"]))),
        )
        next_fight_start = float(c.get("combat_start", c["source_start"]))
        actual_gap = next_fight_start - prev_fight_end

        candidate_start = round(min(float(prev["source_start"]), float(c["source_start"])), 2)
        candidate_end = round(max(float(prev["source_end"]), float(c["source_end"])), 2)
        candidate_dur = candidate_end - candidate_start

        # Always merge overlapping actual fights (actual_gap <= 0) to guarantee zero duplicate frames.
        # Merge separate fights only if actual_gap <= merge_gap_sec (10.0s) AND total duration <= max_merged_duration_sec.
        should_merge = (actual_gap <= 1e-6) or (
            actual_gap <= float(merge_gap_sec) + 1e-6 and candidate_dur <= float(max_merged_duration_sec) + 1e-6
        )
        if should_merge:
            new_start = candidate_start
            new_end = candidate_end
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
            # Keep as separate clips, but prevent duplicate footage if only their buffers overlap
            if float(prev["source_end"]) > float(c["source_start"]):
                mid = round(
                    max(prev_fight_end, min(next_fight_start, (float(prev["source_end"]) + float(c["source_start"])) / 2.0)),
                    2,
                )
                prev["source_end"] = mid
                c["source_start"] = mid
            merged_active.append(c)

    # Combine active + soft-removed in chronological order and assign simple 1, 2, 3... numbering
    combined = sorted(merged_active + removed_in, key=lambda x: (float(x["source_start"]), float(x["source_end"])))
    for idx, item in enumerate(combined, start=1):
        item["index"] = idx

    return combined


def _parse_timestamp_token(token: str) -> Optional[float]:
    tok = token.strip().lower().rstrip("s")
    if ":" in tok:
        parts = tok.split(":")
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            return None
        if len(nums) == 2:
            return nums[0] * 60.0 + nums[1]
        if len(nums) == 3:
            return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def _parse_comment_instructions(comment: str) -> Dict[str, Any]:
    """
    Parse user correction instructions from a clip comment:
    - remove non-combat / remove walking / remove laning / remove roaming / remove farming / split
    - trim start 10s / trim end 10s
    - start earlier 5s / extend end 5s
    - explicit time ranges (e.g. '01:10-01:35', '01:10 to 01:35', '70s-95s')
    """
    text = (comment or "").lower().strip()
    res: Dict[str, Any] = {
        "start_delta": 0.0,
        "end_delta": 0.0,
        "explicit_range": None,
        "reextract_fights": False,
    }
    if not text:
        return res

    # 1. Explicit time range: e.g. "01:10-01:35", "01:10 to 01:35", "70s-95s"
    m_range = re.search(
        r"(\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?|\d+(?:\.\d+)?s)\s*(?:-|–|—|\bto\b)\s*(\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?|\d+(?:\.\d+)?s)",
        text,
    )
    if m_range:
        rs = _parse_timestamp_token(m_range.group(1))
        re_ = _parse_timestamp_token(m_range.group(2))
        if rs is not None and re_ is not None and re_ > rs:
            res["explicit_range"] = (round(rs, 2), round(re_, 2))

    # 2. Non-combat removal / fight re-extraction triggers
    if any(
        k in text
        for k in (
            "remove non-combat",
            "remove non combat",
            "remove walking",
            "remove laning",
            "remove roaming",
            "remove farming",
            "only fight",
            "only keep fight",
            "split",
            "too long",
        )
    ):
        res["reextract_fights"] = True

    # 3. Start earlier (negative start_delta)
    m_earlier = re.search(
        r"(?:start\s+)?(?:earlier\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*s?|(\d+(?:\.\d+)?)\s*s?(?:ec|econds?)?\s*earlier)",
        text,
    )
    if m_earlier:
        val = float(m_earlier.group(1) or m_earlier.group(2))
        res["start_delta"] -= val
    elif any(k in text for k in ("earlier", "more before", "start sooner", "cut off start", "missed start")):
        res["start_delta"] -= 3.0

    # 4. Extend end / later (positive end_delta)
    m_later = re.search(
        r"(?:extend\s+end|extend|later|longer|add)\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*s?|(\d+(?:\.\d+)?)\s*s?(?:ec|econds?)?\s*(?:later|longer|more)",
        text,
    )
    if m_later:
        val = float(m_later.group(1) or m_later.group(2))
        res["end_delta"] += val
    elif any(k in text for k in ("extend", "later", "longer", "more after", "banner cut", "cut off end")):
        res["end_delta"] += 3.0

    # 5. Trim start (positive start_delta)
    m_trim_s = re.search(r"(?:trim|cut)\s+start\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*s?", text)
    if m_trim_s:
        res["start_delta"] += float(m_trim_s.group(1))

    # 6. Trim end (negative end_delta)
    m_trim_e = re.search(r"(?:trim|cut)\s+end\s*(?:by\s*)?(\d+(?:\.\d+)?)\s*s?", text)
    if m_trim_e:
        res["end_delta"] -= float(m_trim_e.group(1))

    return res


def _parse_comment_adjustments(comment: str) -> Tuple[float, float]:
    """Backward-compatible wrapper returning (start_delta, end_delta)."""
    parsed = _parse_comment_instructions(comment)
    return float(parsed["start_delta"]), float(parsed["end_delta"])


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
    - On 'regenerate':
      * Explicit time ranges set exact bounded [start, end].
      * Non-combat removal comments (or empty/default regenerate with cached_samples)
        re-run extract_wanwan_fights_from_samples() inside the selected clip window,
        splitting mega-clips into separate confirmed Wanwan fights and removing
        roaming, laning, walking, minion farming, and jungle farming.
      * Legitimate start/end trimming ('trim start 10s', 'trim end 10s', 'start earlier 5s',
        'extend end 5s') is applied directly without hard-clamping back to old timestamps.
      * Never invents fight intervals: if no confirmed fight exists in the window,
        removes the invalid clip and returns no_fights_found=True.
    - Preserves unrelated clips, original audio, chronological order, and duplicate validation.
    """
    target_idx = next((i for i, c in enumerate(clips) if c["id"] == clip_id), None)
    if target_idx is None:
        raise KeyError(f"Clip '{clip_id}' not found.")

    updated = [dict(c) for c in clips]
    target = updated[target_idx]
    affected_ids = [clip_id]

    if action == "comment":
        target["comment"] = comment.strip()
        consolidated = consolidate_clips(updated, duration, merge_gap_sec=merge_gap_sec)
        return {"clips": consolidated, "reprocessed_clip_ids": affected_ids, "no_fights_found": False, "message": "Comment saved."}

    if action == "remove":
        target["enabled"] = False
        if comment.strip():
            target["comment"] = comment.strip()
        consolidated = consolidate_clips(updated, duration, merge_gap_sec=merge_gap_sec)
        return {"clips": consolidated, "reprocessed_clip_ids": affected_ids, "no_fights_found": False, "message": "Clip removed."}

    if action == "restore":
        target["enabled"] = True
        if comment.strip():
            target["comment"] = comment.strip()
        consolidated = consolidate_clips(updated, duration, merge_gap_sec=merge_gap_sec)
        return {"clips": consolidated, "reprocessed_clip_ids": affected_ids, "no_fights_found": False, "message": "Clip restored."}

    if action == "regenerate":
        if comment.strip():
            target["comment"] = comment.strip()
        effective_comment = target.get("comment", "")
        inst = _parse_comment_instructions(effective_comment)
        s_delta = float(inst["start_delta"])
        e_delta = float(inst["end_delta"])
        explicit_range = inst["explicit_range"]
        reextract = bool(inst["reextract_fights"])

        cur_start = float(target["source_start"])
        cur_end = float(target["source_end"])
        max_dur = float(duration) if duration and duration > 0 else cur_end

        # Case 1: Explicit time range requested (e.g. "01:10-01:35" or "70s-95s")
        if explicit_range is not None:
            new_start = max(0.0, min(explicit_range[0], max_dur - 0.5))
            new_end = min(max_dur, max(explicit_range[1], new_start + 0.5))
            target["source_start"] = round(new_start, 2)
            target["source_end"] = round(new_end, 2)
            target["combat_start"] = round(new_start, 2)
            target["combat_end"] = round(new_end, 2)
            target["banner_end"] = round(new_end, 2)
            if cached_samples:
                target["entry_signature"] = _nearest_sig(cached_samples, new_start)
                target["exit_signature"] = _nearest_sig(cached_samples, new_end)
            consolidated = consolidate_clips(updated, max_dur, merge_gap_sec=merge_gap_sec)
            return {
                "clips": consolidated,
                "reprocessed_clip_ids": affected_ids,
                "no_fights_found": False,
                "message": f"Updated clip range to {new_start:.2f}s–{new_end:.2f}s.",
            }

        # Case 2: Re-extract confirmed Wanwan fights from cached_samples inside the selected clip window
        # (triggered by non-combat removal comments OR default regenerate when cached_samples exist and no trim delta)
        if cached_samples and (reextract or (s_delta == 0.0 and e_delta == 0.0)):
            from .analyzer import extract_wanwan_fights_from_samples

            window_samples = [
                s for s in cached_samples
                if cur_start - 1.0 <= float(s["t"]) <= cur_end + 1.0
            ]
            re_clips = extract_wanwan_fights_from_samples(
                window_samples,
                duration=max_dur,
                pre_buffer=PRE_COMBAT_BUFFER_SEC,
                post_buffer=POST_COMBAT_BUFFER_SEC,
            )

            if not re_clips:
                # Never invent fight intervals: remove the non-combat clip and report clearly
                remaining = [c for i, c in enumerate(updated) if i != target_idx]
                consolidated = consolidate_clips(remaining, max_dur, merge_gap_sec=merge_gap_sec)
                return {
                    "clips": consolidated,
                    "reprocessed_clip_ids": affected_ids,
                    "no_fights_found": True,
                    "message": "No confirmed Wanwan fights found in the selected clip window.",
                }

            # Apply any optional trim/extend delta to the re-extracted clip(s)
            for rc in re_clips:
                rc["comment"] = effective_comment
                if s_delta != 0.0 or e_delta != 0.0:
                    rs = max(0.0, float(rc["source_start"]) + s_delta)
                    re_ = min(max_dur, float(rc["source_end"]) + e_delta)
                    if re_ > rs + 0.5:
                        rc["source_start"] = round(rs, 2)
                        rc["source_end"] = round(re_, 2)

            # Replace ONLY the selected clip with the newly extracted confirmed fight clip(s)
            new_list = updated[:target_idx] + re_clips + updated[target_idx + 1 :]
            consolidated = consolidate_clips(new_list, max_dur, merge_gap_sec=merge_gap_sec)
            return {
                "clips": consolidated,
                "reprocessed_clip_ids": affected_ids + [rc["id"] for rc in re_clips],
                "no_fights_found": False,
                "message": f"Re-extracted {len(re_clips)} confirmed fight clip(s) from selected window.",
            }

        # Case 3: Direct start/end trimming or extending (no hard clamp restoring old timestamps)
        new_start = max(0.0, min(cur_start + s_delta, max_dur - 0.5))
        new_end = min(max_dur, max(cur_end + e_delta, new_start + 0.5))

        target["source_start"] = round(new_start, 2)
        target["source_end"] = round(new_end, 2)
        target["combat_start"] = round(max(new_start, min(float(target.get("combat_start", new_start)), new_end)), 2)
        target["combat_end"] = round(min(new_end, max(float(target.get("combat_end", new_end)), new_start)), 2)
        target["banner_end"] = round(min(new_end, max(float(target.get("banner_end", new_end)), target["combat_end"])), 2)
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

        consolidated = consolidate_clips(updated, max_dur, merge_gap_sec=merge_gap_sec)
        return {
            "clips": consolidated,
            "reprocessed_clip_ids": affected_ids,
            "no_fights_found": False,
            "message": f"Adjusted clip to {new_start:.2f}s–{new_end:.2f}s.",
        }

    raise ValueError(f"Unsupported correction action: {action}")
