from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2

from .config import ANALYSIS_SAMPLE_FPS, CHUNK_DIR, CHUNK_DURATION_SECONDS
from .cv_analyzer import compute_frame_metrics
from .ocr_engine import read_top_right_kda, scan_banner_frame, scan_outcome_and_scoreboard
from .portrait_matcher import WanwanPortraitMatcher
from .video_utils import plan_chunks, probe_video
from .wanwan_knowledge import (
    POST_COMBAT_BUFFER_SEC,
    PRE_COMBAT_BUFFER_SEC,
    WANWAN_KNOWLEDGE,
)

ProgressCallback = Callable[[int, str, str], None]

# Thresholds tuned to include active enemy hero fights while excluding roaming and ordinary minion farming
COMBAT_ACTIVE_THRESHOLD = 0.34
COMBAT_APPROACH_THRESHOLD = 0.22
OBJECTIVE_PARTICIPATION_THRESHOLD = 0.26

# Targeted high-FPS resampling ONLY for suspected fights and notification windows (3-5 FPS)
RESAMPLE_FPS = 4.0
RESAMPLE_PAD_SEC = 2.0


def cache_path_for_video(video_id: str) -> Path:
    return CHUNK_DIR / f"{video_id}_samples.json"


def load_cached_samples(video_id: str) -> List[Dict[str, Any]]:
    p = cache_path_for_video(video_id)
    if not p.exists():
        return []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_cached_samples(video_id: str, samples: List[Dict[str, Any]]) -> None:
    p = cache_path_for_video(video_id)
    p.write_text(json.dumps(samples), encoding="utf-8")


def _sample_signature(sample: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "jump_dx": sample.get("jump_dx", 0.0),
        "jump_dy": sample.get("jump_dy", 0.0),
        "wanwan_cx": sample.get("wanwan_cx", 0.5),
        "wanwan_cy": sample.get("wanwan_cy", 0.5),
        "env_hist": sample.get("env_hist", []),
    }


def _find_nearest_sample(samples: List[Dict[str, Any]], t: float) -> Dict[str, Any]:
    if not samples:
        return {}
    best = min(samples, key=lambda s: abs(float(s["t"]) - t))
    return _sample_signature(best)


def find_suspected_ranges(
    samples: List[Dict[str, Any]],
    duration: float,
    pad_sec: float = RESAMPLE_PAD_SEC,
) -> List[Tuple[float, float]]:
    """
    Identify narrow timestamp ranges around suspected fights or notification banners
    so targeted 3-5 FPS native-resolution resampling runs ONLY where needed, never on the full video.
    """
    raw: List[Tuple[float, float]] = []
    for s in samples:
        t = float(s["t"])
        if s.get("banner_active") or (s.get("events") or []) or float(s.get("combat_intensity", 0.0)) >= COMBAT_ACTIVE_THRESHOLD:
            raw.append((max(0.0, t - pad_sec), min(duration, t + pad_sec)))
    if not raw:
        return []
    raw.sort(key=lambda x: x[0])
    merged: List[Tuple[float, float]] = [raw[0]]
    for rs, re_ in raw[1:]:
        ps, pe = merged[-1]
        if rs <= pe + 0.5:
            merged[-1] = (ps, max(pe, re_))
        else:
            merged.append((rs, re_))
    return [(round(s, 2), round(e, 2)) for s, e in merged]


def extract_wanwan_fights_from_samples(
    samples: List[Dict[str, Any]],
    duration: float,
    pre_buffer: float = PRE_COMBAT_BUFFER_SEC,
    post_buffer: float = POST_COMBAT_BUFFER_SEC,
) -> List[Dict[str, Any]]:
    """
    Strictly visual Wanwan POV fight selector from cached samples (1 FPS base + targeted 4 FPS resamples).
    Rules:
    - Include every enemy hero fight where Wanwan actively participates (confirmed kills, assists, active hero combat).
    - Include First Blood ONLY if visually verified as Wanwan's (`first_blood_wanwan` with `verified_visual=True`).
    - Uncertain events (`first_blood_uncertain`, `ownership_uncertain`) are never treated as confirmed ownership.
    - Include Turtle/Lord fights ONLY if Wanwan actively participates in the objective window.
    - Exclude roaming, ordinary creep/minion farming, and unrelated fights.
    - Enforce >= 5s before combat (extend earlier if approach activity) and >= 5s after combat & banner disappearance.
    """
    if not samples or duration <= 0:
        return []

    ordered = sorted(samples, key=lambda x: float(x["t"]))
    pre_buf = max(PRE_COMBAT_BUFFER_SEC, float(pre_buffer))
    post_buf = max(POST_COMBAT_BUFFER_SEC, float(post_buffer))

    raw_windows: List[Dict[str, Any]] = []

    # A) Visually verified banner events
    for idx, s in enumerate(ordered):
        t = float(s["t"])
        events = s.get("events") or []
        if not events:
            continue

        for ev in events:
            if not ev.get("verified_visual", False) or ev.get("uncertain", False):
                continue
            ev_type = ev.get("type", "")
            if ev_type in ("objective_turtle", "objective_lord"):
                near_combat = any(
                    float(x.get("combat_intensity", 0.0)) >= OBJECTIVE_PARTICIPATION_THRESHOLD
                    for x in ordered
                    if abs(float(x["t"]) - t) <= 8.0
                )
                if not near_combat:
                    continue
            elif ev_type not in ("first_blood_wanwan", "personal_kill", "assist"):
                continue

            # Track exact banner disappearance timestamp
            banner_end = t
            for nxt in ordered[idx + 1 :]:
                nt = float(nxt["t"])
                if nt - banner_end > 2.5:
                    break
                if nxt.get("banner_active") or (nxt.get("events") or []):
                    banner_end = nt
                else:
                    break

            raw_windows.append({
                "combat_start": t,
                "combat_end": t,
                "banner_end": banner_end,
            })

    # B) Active Wanwan enemy hero combat windows (bursty skill FX + Tiger Pace jump motion)
    in_fight = False
    f_start = 0.0
    f_end = 0.0
    peak_intensity = 0.0
    for s in ordered:
        if s.get("resampled"):
            continue
        t = float(s["t"])
        ci = float(s.get("combat_intensity", 0.0))
        if ci >= COMBAT_ACTIVE_THRESHOLD:
            if not in_fight:
                in_fight = True
                f_start = t
                f_end = t
                peak_intensity = ci
            else:
                f_end = t
                peak_intensity = max(peak_intensity, ci)
        else:
            if in_fight:
                if (f_end - f_start) >= 1.5 or peak_intensity >= 0.52:
                    raw_windows.append({
                        "combat_start": f_start,
                        "combat_end": f_end,
                        "banner_end": f_end,
                    })
                in_fight = False
    if in_fight and ((f_end - f_start) >= 1.5 or peak_intensity >= 0.52):
        raw_windows.append({
            "combat_start": f_start,
            "combat_end": f_end,
            "banner_end": f_end,
        })

    if not raw_windows:
        return []

    clips: List[Dict[str, Any]] = []
    for w in sorted(raw_windows, key=lambda x: x["combat_start"]):
        c_start = float(w["combat_start"])
        c_end = float(w["combat_end"])
        b_end = float(w["banner_end"])

        # Extend combat_start earlier if continuous approach/skirmish activity precedes it
        ext_start = c_start
        for s in reversed(ordered):
            st = float(s["t"])
            if st >= ext_start:
                continue
            if ext_start - st > 2.0:
                break
            if float(s.get("combat_intensity", 0.0)) >= COMBAT_APPROACH_THRESHOLD:
                ext_start = st
            else:
                break

        # Extend banner_end if a relevant banner is still visible right after combat_end
        for s in ordered:
            st = float(s["t"])
            if st < c_end:
                continue
            if st - max(c_end, b_end) > 2.0:
                break
            if s.get("banner_active") or (s.get("events") or []):
                b_end = max(b_end, st)

        src_start = round(max(0.0, ext_start - pre_buf), 2)
        src_end = round(min(duration, max(c_end, b_end) + post_buf), 2)
        if src_end <= src_start:
            continue

        clips.append({
            "id": str(uuid.uuid4())[:8],
            "index": 1,
            "source_start": src_start,
            "source_end": src_end,
            "combat_start": round(ext_start, 2),
            "combat_end": round(c_end, 2),
            "banner_end": round(b_end, 2),
            "enabled": True,
            "comment": "",
            "entry_signature": _find_nearest_sample(ordered, src_start),
            "exit_signature": _find_nearest_sample(ordered, src_end),
        })

    return clips


def analyze_video_full(
    video_id: str,
    video_path: Path,
    settings: Dict[str, Any],
    progress_cb: Optional[ProgressCallback] = None,
    portrait_matcher: Optional[WanwanPortraitMatcher] = None,
) -> Dict[str, Any]:
    """
    Two-pass low-memory Wanwan POV full-match analysis (Termux 8GB RAM friendly):
    - Pass 1: Sequential 2-minute chunks at 1 FPS.
    - Pass 2: Targeted 4 FPS native-resolution resampling ONLY for suspected fight/notification ranges.
    - Never runs full-video high-FPS analysis.
    """
    def report(pct: int, stage: str, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, stage, msg)

    report(5, "Probing video", "Reading resolution, FPS, duration, and audio stream...")
    metadata = probe_video(video_path)
    metadata["detected_hero"] = WANWAN_KNOWLEDGE["hero"]["name"]
    duration = float(metadata.get("duration") or 0.0)

    if duration <= 0:
        raise ValueError("Could not read video duration.")

    chunks = plan_chunks(duration, CHUNK_DURATION_SECONDS)
    total_chunks = len(chunks)
    sample_step = 1.0 / max(0.5, ANALYSIS_SAMPLE_FPS)
    matcher = portrait_matcher if portrait_matcher is not None else WanwanPortraitMatcher()

    report(10, "Pass 1: 1 FPS scan", f"Scanning {total_chunks} sequential chunk(s) at {ANALYSIS_SAMPLE_FPS} FPS...")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("OpenCV could not open video file.")

    samples: List[Dict[str, Any]] = []
    prev_small = None
    prev_kda: Optional[Tuple[int, int, int]] = None
    detected_outcome: Optional[str] = None
    scoreboard_detected = False
    final_kda: Optional[Tuple[int, int, int]] = None
    resampled_ranges: List[Tuple[float, float]] = []
    resampled_frames = 0

    try:
        # Pass 1: Base 1 FPS sequential chunked scan
        for ci, (c_start, c_end) in enumerate(chunks):
            pct = 10 + int((ci / max(1, total_chunks)) * 64)
            report(pct, f"Pass 1 chunk {ci + 1}/{total_chunks}", f"Scanning {int(c_start)}s–{int(c_end)}s at 1 FPS...")

            t = float(c_start)
            while t < c_end:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    t += sample_step
                    continue

                cv_m = compute_frame_metrics(prev_small, frame)
                prev_small = cv_m["small"]
                ocr_res = scan_banner_frame(frame, portrait_matcher=matcher)

                # Track top-right KDA counter across consecutive frames to cross-check kills & assists
                curr_kda = read_top_right_kda(frame)
                kda_kill_inc = False
                kda_assist_inc = False
                if curr_kda is not None and prev_kda is not None:
                    if curr_kda[0] == prev_kda[0] + 1 and curr_kda[1] >= prev_kda[1]:
                        kda_kill_inc = True
                    if curr_kda[2] == prev_kda[2] + 1 and curr_kda[1] >= prev_kda[1]:
                        kda_assist_inc = True
                if curr_kda is not None:
                    prev_kda = curr_kda

                # Check Victory/Defeat/Scoreboard only in the final 15% of the video (saves CPU)
                if t >= duration * 0.85:
                    out_res = scan_outcome_and_scoreboard(frame)
                    if out_res["outcome"] and detected_outcome is None:
                        detected_outcome = out_res["outcome"]
                    if out_res["is_scoreboard"]:
                        scoreboard_detected = True
                    if out_res["final_kda"] is not None:
                        final_kda = out_res["final_kda"]

                samples.append({
                    "t": round(t, 2),
                    "combat_intensity": cv_m["combat_intensity"],
                    "motion_score": cv_m["motion_score"],
                    "flash_score": cv_m["flash_score"],
                    "banner_active": ocr_res["banner_active"],
                    "events": ocr_res["events"],
                    "kda": list(curr_kda) if curr_kda else None,
                    "kda_kill_inc": kda_kill_inc,
                    "kda_assist_inc": kda_assist_inc,
                    "jump_dx": cv_m["jump_dx"],
                    "jump_dy": cv_m["jump_dy"],
                    "wanwan_cx": cv_m["wanwan_cx"],
                    "wanwan_cy": cv_m["wanwan_cy"],
                    "env_hist": cv_m["env_hist"],
                })
                t += sample_step

        # Pass 2: Targeted 4 FPS native-resolution resampling ONLY for suspected fights/notifications
        resampled_ranges = find_suspected_ranges(samples, duration, pad_sec=RESAMPLE_PAD_SEC)
        if resampled_ranges:
            report(78, "Pass 2: Targeted 4 FPS verify", f"Refining {len(resampled_ranges)} suspected window(s) at {RESAMPLE_FPS:.0f} FPS...")
            existing_ts = {round(float(s["t"]), 2) for s in samples}
            hi_step = 1.0 / RESAMPLE_FPS
            for rs, re_ in resampled_ranges:
                t = rs
                while t <= re_:
                    rt = round(t, 2)
                    if rt not in existing_ts:
                        cap.set(cv2.CAP_PROP_POS_MSEC, rt * 1000.0)
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            ocr_res = scan_banner_frame(frame, portrait_matcher=matcher)
                            samples.append({
                                "t": rt,
                                "combat_intensity": 0.0,
                                "motion_score": 0.0,
                                "flash_score": 0.0,
                                "banner_active": ocr_res["banner_active"],
                                "events": ocr_res["events"],
                                "jump_dx": 0.0,
                                "jump_dy": 0.0,
                                "wanwan_cx": 0.5,
                                "wanwan_cy": 0.5,
                                "env_hist": [],
                                "resampled": True,
                            })
                            existing_ts.add(rt)
                            resampled_frames += 1
                    t += hi_step
            samples.sort(key=lambda x: float(x["t"]))
    finally:
        cap.release()

    report(90, "Caching timestamps", "Saving lightweight visual cache for selective corrections...")
    save_cached_samples(video_id, samples)

    pre_buf = float(settings.get("pre_combat_seconds", PRE_COMBAT_BUFFER_SEC))
    post_buf = float(settings.get("post_combat_seconds", POST_COMBAT_BUFFER_SEC))
    raw_clips = extract_wanwan_fights_from_samples(samples, duration, pre_buffer=pre_buf, post_buffer=post_buf)

    # Cross-check detected personal kills & assists against final KDA when available
    kda_kill_incs = sum(1 for s in samples if s.get("kda_kill_inc"))
    kda_assist_incs = sum(1 for s in samples if s.get("kda_assist_inc"))
    kda_crosscheck = {
        "final_kda": list(final_kda) if final_kda else (list(prev_kda) if prev_kda else None),
        "kda_kill_increments_observed": kda_kill_incs,
        "kda_assist_increments_observed": kda_assist_incs,
        "outcome": detected_outcome,
        "scoreboard_detected": scoreboard_detected,
    }

    report(96, "Finalizing fights", f"Detected {len(raw_clips)} raw fight segment(s) before consolidation.")
    return {
        "metadata": metadata,
        "raw_clips": raw_clips,
        "summary": {
            "chunks_processed": total_chunks,
            "samples_cached": len(samples),
            "base_sample_fps": ANALYSIS_SAMPLE_FPS,
            "targeted_resample_fps": RESAMPLE_FPS,
            "resampled_ranges": resampled_ranges,
            "resampled_frames": resampled_frames,
            "wanwan_templates_loaded": len(matcher.templates),
            "kda_crosscheck": kda_crosscheck,
            "hero": "Wanwan",
            "raw_fight_count": len(raw_clips),
        },
    }
