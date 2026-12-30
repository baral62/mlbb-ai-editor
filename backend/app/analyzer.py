from __future__ import annotations

import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2

from .audio_analyzer import analyze_audio_energy, try_whisper_announcer_scan
from .config import ANALYSIS_SAMPLE_FPS, CHUNK_DIR, CHUNK_DURATION_SECONDS
from .cv_analyzer import compute_frame_metrics, detect_idle_segments, estimate_already_edited
from .ocr_engine import run_ocr_on_frame
from .profiles import resolve_profile, suggest_profile
from .video_utils import extract_audio_wav, extract_thumbnail, plan_chunks, probe_video

BASE_EXCITEMENT: Dict[str, int] = {
    "savage": 96,
    "maniac": 90,
    "wipeout": 88,
    "multi_hook": 89,
    "hook_kill": 85,
    "best_hook": 79,
    "triple_kill": 82,
    "best_outplay": 81,
    "comeback": 84,
    "base_defence": 80,
    "legendary": 78,
    "low_hp_escape": 74,
    "first_blood": 76,
    "lord_fight": 77,
    "double_kill": 70,
    "killing_spree": 68,
    "turtle_fight": 64,
    "tower_destroy": 58,
    "victory": 72,
    "defeat": 52,
    "scoreboard": 48,
    "epic_fail": 56,
    "missed_hook": 44,
    "combat_peak": 62,
}

# Events that can merge/upgrade cleanly when occurring very close together
MERGE_WINDOW_SEC = 5.5


def _score_excitement(
    event_type: str,
    category: str,
    motion_peak: float,
    audio_peak: float,
    flash_peak: float,
    confidence: float,
    profile: Dict[str, Any],
) -> int:
    base = BASE_EXCITEMENT.get(event_type, 55)
    weight = profile.get("weights", {}).get(category, 1.0)
    raw = (base * 0.72) + (motion_peak * 11.0) + (audio_peak * 10.0) + (flash_peak * 7.0)
    weighted = raw * (0.85 + 0.15 * weight) * (0.82 + 0.18 * confidence)
    return int(max(10, min(100, round(weighted))))


def _dedupe_and_merge(candidates: List[Dict[str, Any]], duration: float) -> List[Dict[str, Any]]:
    """Avoid duplicate highlights and merge overlapping/adjacent events intelligently."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: (c["peak_time"], -c["excitement_score"]))
    merged: List[Dict[str, Any]] = []

    for c in ordered:
        matched_idx: Optional[int] = None
        for idx in range(len(merged) - 1, -1, -1):
            prev = merged[idx]
            close_time = abs(c["peak_time"] - prev["peak_time"]) <= MERGE_WINDOW_SEC
            same_event = c["event_type"] == prev["event_type"]
            overlapping = c["start_time"] <= prev["end_time"] and c["end_time"] >= prev["start_time"]
            if same_event and (close_time or overlapping):
                matched_idx = idx
                break
            # Upgrade OCR hook + kill occurring within 5.5s (skip low-conf heuristic streaks from hijacking kills)
            is_ocr_hook_pair = (
                (prev["category"] == "hook" and "ocr" in prev.get("sources", []) and c["category"] in ("kill", "multi_kill"))
                or (c["category"] == "hook" and "ocr" in c.get("sources", []) and prev["category"] in ("kill", "multi_kill"))
            )
            if close_time and is_ocr_hook_pair:
                matched_idx = idx
                break

        if matched_idx is None:
            merged.append(dict(c))
            continue

        prev = merged[matched_idx]
        # Hook + Kill fusion (only when hook came from OCR or explicit fusion)
        is_ocr_hook_pair = (
            (prev["category"] == "hook" and "ocr" in prev.get("sources", []) and c["category"] in ("kill", "multi_kill"))
            or (c["category"] == "hook" and "ocr" in c.get("sources", []) and prev["category"] in ("kill", "multi_kill"))
        )
        if is_ocr_hook_pair:
            if prev["event_type"] != c["event_type"]:
                kill_ev = c if c["category"] in ("kill", "multi_kill") else prev
                preserve_type = kill_ev["event_type"] in ("first_blood", "savage", "maniac", "wipeout", "triple_kill")
                new_type = kill_ev["event_type"] if preserve_type else "hook_kill"
                merged[matched_idx] = {
                    **prev,
                    "event_type": new_type,
                    "label": f"Hook → {kill_ev['label']}",
                    "category": kill_ev["category"] if preserve_type else "hook",
                    "start_time": round(min(prev["start_time"], c["start_time"]), 2),
                    "end_time": round(min(duration, max(prev["end_time"], c["end_time"])), 2),
                    "peak_time": round((prev["peak_time"] + c["peak_time"]) / 2, 2),
                    "confidence": round(min(0.98, max(prev["confidence"], c["confidence"]) + 0.06), 2),
                    "excitement_score": min(100, max(prev["excitement_score"], c["excitement_score"]) + 8),
                    "sources": sorted(set(prev["sources"]) | set(c["sources"])),
                    "reason": f"{prev['reason']} + chained into {kill_ev['label']}",
                    "ocr_text": prev.get("ocr_text") or c.get("ocr_text"),
                    "hero_hint": prev.get("hero_hint") or c.get("hero_hint"),
                    "metadata": {**prev.get("metadata", {}), **c.get("metadata", {}), "merged": True},
                }
                continue

        # Standard duplicate merge: keep stronger confidence/score & widest context
        if c["excitement_score"] > prev["excitement_score"] or c["confidence"] > prev["confidence"]:
            winner, loser = c, prev
        else:
            winner, loser = prev, c

        merged[matched_idx] = {
            **winner,
            "start_time": round(min(prev["start_time"], c["start_time"]), 2),
            "end_time": round(min(duration, max(prev["end_time"], c["end_time"])), 2),
            "confidence": round(min(0.99, max(winner["confidence"], loser["confidence"]) + 0.04), 2),
            "excitement_score": max(winner["excitement_score"], loser["excitement_score"]),
            "sources": sorted(set(prev["sources"]) | set(c["sources"])),
            "ocr_text": winner.get("ocr_text") or loser.get("ocr_text"),
            "hero_hint": winner.get("hero_hint") or loser.get("hero_hint"),
        }

    return sorted(merged, key=lambda x: x["start_time"])


def analyze_video_full(
    video_id: str,
    video_path: Path,
    settings: Dict[str, Any],
    progress_cb: Callable[[int, str, str], None],
) -> Dict[str, Any]:
    """
    Full chunked end-to-end analysis combining:
    - ffprobe metadata
    - audio RMS energy spikes + optional Whisper announcer scan
    - OpenCV motion/flash/idle/already-edited/hook-streak analysis
    - Tesseract OCR banner & scoreboard scan
    """
    progress_cb(4, "Probing video", "Reading resolution, FPS, codec and audio streams...")
    meta = probe_video(video_path)
    duration = float(meta["duration"])
    if duration <= 0.1:
        raise ValueError("Video duration is empty or unreadable.")

    # Extract audio for announcer & intensity detection
    audio_samples: List[Dict[str, Any]] = []
    audio_engine = "no-audio-track"
    whisper_hits: List[Dict[str, Any]] = []
    if meta.get("has_audio"):
        progress_cb(10, "Extracting audio", "Analyzing announcer energy & combat loudness...")
        wav_path = CHUNK_DIR / f"{video_id}_audio.wav"
        try:
            if extract_audio_wav(video_path, wav_path):
                audio_samples = analyze_audio_energy(wav_path, window_sec=0.5)
                progress_cb(16, "Checking announcer STT", "Running optional local Whisper or spectral fallback...")
                audio_engine, whisper_hits = try_whisper_announcer_scan(wav_path)
        finally:
            if wav_path.exists():
                wav_path.unlink(missing_ok=True)

    audio_map = {int(round(a["t"])): a for a in audio_samples}

    # Chunk plan for 10-30 min videos while preserving exact original timestamps
    chunks = plan_chunks(duration, CHUNK_DURATION_SECONDS)
    # Dynamically tune sampling fps so even 30-min videos finish reasonably on CPU
    if duration > 1200:
        sample_fps = 0.5
    elif duration > 480:
        sample_fps = 0.75
    else:
        sample_fps = max(1.0, ANALYSIS_SAMPLE_FPS)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("OpenCV failed to open the uploaded video file.")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or meta["fps"] or 30.0
    frame_step = max(1, int(round(native_fps / sample_fps)))

    samples: List[Dict[str, Any]] = []
    ocr_hits: List[Dict[str, Any]] = []
    hero_votes: Counter[str] = Counter()

    prev_small = None
    total_chunks = len(chunks)

    try:
        for ci, (c_start, c_end) in enumerate(chunks):
            chunk_pct_base = 20 + int((ci / max(1, total_chunks)) * 58)
            progress_cb(
                chunk_pct_base,
                f"Analyzing chunk {ci + 1}/{total_chunks}",
                f"Scanning {c_start:.0f}s–{c_end:.0f}s with OpenCV + Tesseract OCR...",
            )
            start_frame = int(c_start * native_fps)
            end_frame = int(min(duration, c_end) * native_fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            fidx = start_frame

            while fidx <= end_frame:
                ok, frame = cap.read()
                if not ok:
                    break
                t = round(fidx / native_fps, 2)
                if fidx % frame_step == 0:
                    metrics = compute_frame_metrics(prev_small, frame)
                    prev_small = metrics.pop("small")
                    a = audio_map.get(int(round(t)), {"rms": 0.0, "spike": 0.0})
                    metrics["t"] = t
                    metrics["audio_rms"] = a["rms"]
                    metrics["audio_spike"] = a["spike"]
                    samples.append(metrics)

                    # Run OCR on banner ROI on frames with activity, near start/end, or every 2s
                    is_edge = t <= 6.0 or t >= max(0.0, duration - 12.0)
                    active = (
                        metrics["motion_score"] > 0.14
                        or metrics["flash_score"] > 0.16
                        or metrics["red_gold_ratio"] > 0.04
                        or metrics["audio_spike"] > 0.28
                        or is_edge
                    )
                    if active or (int(t) % 2 == 0):
                        txt, matches, hero_hint = run_ocr_on_frame(frame, check_full=(t >= max(0.0, duration - 8.0)))
                        if hero_hint:
                            hero_votes[hero_hint] += 1
                        for m in matches:
                            ocr_hits.append({
                                "t": t,
                                "text": txt,
                                "hero_hint": hero_hint,
                                **m,
                            })

                fidx += 1
                # Periodically skip instead of reading unused frames for speed on long videos
                if frame_step > 4 and fidx % frame_step != 0:
                    next_f = fidx + (frame_step - (fidx % frame_step))
                    if next_f <= end_frame:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, next_f)
                        fidx = next_f

            # Update progress inside long single-chunk videos
            progress_cb(
                min(78, chunk_pct_base + int(56 / max(1, total_chunks))),
                f"Chunk {ci + 1}/{total_chunks} complete",
                f"Processed {len(samples)} frames, {len(ocr_hits)} OCR cue hits so far.",
            )
    finally:
        cap.release()

    progress_cb(80, "Scoring & ranking highlights", "Merging OCR, combat motion, audio cues & hook heuristics...")

    detected_hero = hero_votes.most_common(1)[0][0] if hero_votes else None
    event_types_seen = [h["event_type"] for h in ocr_hits]
    suggested_prof = suggest_profile(detected_hero, event_types_seen)
    chosen_prof_key = settings.get("profile", "auto")
    active_profile = resolve_profile(chosen_prof_key, detected_hero, event_types_seen)

    already_edited = estimate_already_edited(samples, duration)
    idle_segments = detect_idle_segments(samples)

    meta["detected_hero"] = detected_hero
    meta["suggested_profile"] = suggested_prof
    meta["is_already_edited_likelihood"] = already_edited

    pre_roll = float(settings.get("pre_roll_seconds", active_profile["pre_roll"]))
    post_roll = float(settings.get("post_roll_seconds", active_profile["post_roll"]))

    candidates: List[Dict[str, Any]] = []

    def _window_peaks(t: float, radius: float = 3.0) -> tuple[float, float, float]:
        win = [s for s in samples if abs(s["t"] - t) <= radius]
        if not win:
            return (0.2, 0.2, 0.1)
        return (
            max(s["motion_score"] for s in win),
            max(s["audio_spike"] for s in win),
            max(s["flash_score"] for s in win),
        )

    # 1. OCR banner hits
    for hit in ocr_hits:
        t = hit["t"]
        m_pk, a_pk, f_pk = _window_peaks(t)
        sources = ["ocr"]
        if m_pk > 0.2:
            sources.append("cv")
        if a_pk > 0.25:
            sources.append("audio")
        conf = hit["confidence"]
        if a_pk > 0.3:
            conf = min(0.97, conf + 0.05)
        if m_pk > 0.25:
            conf = min(0.98, conf + 0.04)

        score = _score_excitement(hit["event_type"], hit["category"], m_pk, a_pk, f_pk, conf, active_profile)
        candidates.append({
            "id": str(uuid.uuid4())[:8],
            "video_id": video_id,
            "event_type": hit["event_type"],
            "label": hit["label"],
            "category": hit["category"],
            "start_time": round(max(0.0, t - pre_roll), 2),
            "end_time": round(min(duration, t + post_roll), 2),
            "peak_time": t,
            "confidence": round(conf, 2),
            "excitement_score": score,
            "reason": f"OCR matched '{hit['matched_phrase']}' on banner"
                      + (" with audio spike" if a_pk > 0.25 else "")
                      + (" and combat motion peak" if m_pk > 0.2 else ""),
            "sources": sources,
            "ocr_text": hit.get("text"),
            "hero_hint": hit.get("hero_hint") or detected_hero,
            "metadata": {"motion_peak": round(m_pk, 2), "audio_peak": round(a_pk, 2), "flash_peak": round(f_pk, 2)},
            "included": True,
        })

    # 2. Whisper announcer hits (if installed)
    for wh in whisper_hits:
        t = wh["start"]
        m_pk, a_pk, f_pk = _window_peaks(t)
        score = _score_excitement(wh["event_type"], wh["category"], m_pk, a_pk, f_pk, wh["confidence"], active_profile)
        candidates.append({
            "id": str(uuid.uuid4())[:8],
            "video_id": video_id,
            "event_type": wh["event_type"],
            "label": wh["label"],
            "category": wh["category"],
            "start_time": round(max(0.0, wh["start"] - pre_roll), 2),
            "end_time": round(min(duration, wh["end"] + post_roll), 2),
            "peak_time": t,
            "confidence": wh["confidence"],
            "excitement_score": score,
            "reason": f"Announcer STT ({audio_engine}) heard '{wh['text'][:48]}'",
            "sources": ["audio"],
            "ocr_text": wh["text"],
            "hero_hint": detected_hero,
            "metadata": {"stt": True},
            "included": True,
        })

    # 3. Experimental hook projectile heuristic (when CV sees straight moving streak + displacement)
    last_hook_t = -99.0
    for s in samples:
        if s["hook_streak"] >= 0.52 and (s["t"] - last_hook_t) >= 6.0:
            last_hook_t = s["t"]
            m_pk, a_pk, f_pk = _window_peaks(s["t"], radius=2.5)
            conf = round(min(0.68, 0.36 + s["hook_streak"] * 0.28 + s["displacement"] * 0.08), 2)
            score = _score_excitement("best_hook", "hook", m_pk, a_pk, f_pk, conf, active_profile)
            candidates.append({
                "id": str(uuid.uuid4())[:8],
                "video_id": video_id,
                "event_type": "best_hook",
                "label": "Possible Hook Play",
                "category": "hook",
                "start_time": round(max(0.0, s["t"] - pre_roll), 2),
                "end_time": round(min(duration, s["t"] + post_roll), 2),
                "peak_time": s["t"],
                "confidence": conf,
                "excitement_score": score,
                "reason": f"Experimental CV projectile-streak heuristic (streak={s['hook_streak']:.2f}, displacement={s['displacement']:.2f})",
                "sources": ["cv", "hook_heuristic"],
                "ocr_text": None,
                "hero_hint": detected_hero,
                "metadata": {"experimental": True, "hook_streak": s["hook_streak"], "displacement": s["displacement"]},
                "included": True,
            })

    # 4. Combat/action peaks fallback so even raw footage without text banners gets highlights
    last_combat_t = -99.0
    for s in samples:
        combo = s["motion_score"] * 0.45 + s["flash_score"] * 0.25 + s["audio_spike"] * 0.30
        if combo >= 0.56 and (s["t"] - last_combat_t) >= 8.0:
            nearby_ocr = any(abs(c["peak_time"] - s["t"]) <= 5.0 for c in candidates)
            if nearby_ocr:
                continue
            last_combat_t = s["t"]
            conf = round(min(0.75, 0.42 + combo * 0.35), 2)
            score = _score_excitement("combat_peak", "outplay", s["motion_score"], s["audio_spike"], s["flash_score"], conf, active_profile)
            candidates.append({
                "id": str(uuid.uuid4())[:8],
                "video_id": video_id,
                "event_type": "combat_peak",
                "label": "High-Intensity Fight",
                "category": "outplay",
                "start_time": round(max(0.0, s["t"] - pre_roll), 2),
                "end_time": round(min(duration, s["t"] + post_roll), 2),
                "peak_time": s["t"],
                "confidence": conf,
                "excitement_score": score,
                "reason": f"Combined motion ({s['motion_score']:.2f}), flash ({s['flash_score']:.2f}) & audio spike ({s['audio_spike']:.2f})",
                "sources": ["cv"] + (["audio"] if s["audio_spike"] > 0.2 else []),
                "ocr_text": None,
                "hero_hint": detected_hero,
                "metadata": {"combo_intensity": round(combo, 2)},
                "included": True,
            })

    highlights = _dedupe_and_merge(candidates, duration)

    # Guarantee at least one highlight if video is valid so user always has an inspectable result
    if not highlights and duration >= 2.0:
        peak_s = max(samples, key=lambda x: x["motion_score"] + x["audio_spike"], default={"t": duration / 2, "motion_score": 0.2, "audio_spike": 0.1, "flash_score": 0.0})
        pt = float(peak_s["t"])
        highlights.append({
            "id": str(uuid.uuid4())[:8],
            "video_id": video_id,
            "event_type": "combat_peak",
            "label": "Top Activity Moment",
            "category": "outplay",
            "start_time": round(max(0.0, pt - pre_roll), 2),
            "end_time": round(min(duration, pt + post_roll), 2),
            "peak_time": pt,
            "confidence": 0.45,
            "excitement_score": 52,
            "reason": "Highest relative motion/audio activity in recording (no announcement banners matched).",
            "sources": ["cv"],
            "ocr_text": None,
            "hero_hint": detected_hero,
            "metadata": {},
            "included": True,
        })

    # Generate thumbnails for detected highlights
    progress_cb(90, "Generating previews", f"Creating thumbnails for {len(highlights)} highlights...")
    for hl in highlights[:30]:
        thumb_name = f"{video_id}_{hl['id']}"
        tp = extract_thumbnail(video_path, hl["peak_time"], thumb_name)
        if tp.exists():
            hl["thumbnail_url"] = f"/api/thumbnails/{thumb_name}.jpg"

    summary = {
        "chunks_processed": len(chunks),
        "frames_sampled": len(samples),
        "sample_fps": sample_fps,
        "ocr_raw_hits": len(ocr_hits),
        "audio_engine": audio_engine,
        "whisper_hits": len(whisper_hits),
        "detected_hero": detected_hero,
        "suggested_profile": suggested_prof,
        "active_profile": active_profile["id"],
        "already_edited_likelihood": already_edited,
        "idle_segments": idle_segments,
        "idle_seconds_total": round(sum(e - s for s, e in idle_segments), 1),
        "highlight_count": len(highlights),
        "top_event": max(highlights, key=lambda h: h["excitement_score"])["label"] if highlights else None,
        "intensity_curve": [
            {
                "t": s["t"],
                "energy": round(min(1.0, s["motion_score"] * 0.5 + s["audio_spike"] * 0.35 + s["flash_score"] * 0.15), 2),
            }
            for s in samples[:: max(1, len(samples) // 80)]
        ],
    }

    progress_cb(97, "Finalizing results", "Saving highlights and generating chronological timeline...")
    return {
        "metadata": meta,
        "highlights": highlights,
        "summary": summary,
    }
