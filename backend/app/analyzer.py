from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2

from .config import ANALYSIS_SAMPLE_FPS, CHUNK_DIR, CHUNK_DURATION_SECONDS
from .cv_analyzer import compute_frame_metrics
from .ocr_engine import scan_banner_frame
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


def extract_wanwan_fights_from_samples(
    samples: List[Dict[str, Any]],
    duration: float,
    pre_buffer: float = PRE_COMBAT_BUFFER_SEC,
    post_buffer: float = POST_COMBAT_BUFFER_SEC,
) -> List[Dict[str, Any]]:
    """
    Strictly visual Wanwan POV fight selector from cached per-second samples.
    Rules:
    - Include every enemy hero fight where Wanwan actively participates (kills, assists, sustained hero combat).
    - Include First Blood ONLY if visually verified as Wanwan's (`first_blood_wanwan`).
    - Include Turtle/Lord fights ONLY if Wanwan actively participates in the objective window.
    - Exclude roaming, ordinary creep/minion farming, and unrelated fights.
    - Enforce >= pre_buffer (5s) before combat (extend earlier if approach/combat starts earlier).
    - Enforce >= post_buffer (5s) after combat AND only after relevant notification banners disappear.
    """
    if not samples or duration <= 0:
        return []

    pre_buf = max(PRE_COMBAT_BUFFER_SEC, float(pre_buffer))
    post_buf = max(POST_COMBAT_BUFFER_SEC, float(post_buffer))

    # 1. Collect verified visual anchor windows (combat windows + visual banners)
    raw_windows: List[Dict[str, Any]] = []

    # A) Verified visual banner events (personal kill, Wanwan First Blood, visual assist, participated objective)
    for idx, s in enumerate(samples):
        t = float(s["t"])
        events = s.get("events") or []
        if not events:
            continue

        for ev in events:
            ev_type = ev.get("type", "")
            if ev_type in ("objective_turtle", "objective_lord"):
                # Include Turtle/Lord ONLY if Wanwan actively participates around the objective window
                near_combat = any(
                    float(x.get("combat_intensity", 0.0)) >= OBJECTIVE_PARTICIPATION_THRESHOLD
                    for x in samples
                    if abs(float(x["t"]) - t) <= 8.0
                )
                if not near_combat:
                    continue
            elif ev_type not in ("first_blood_wanwan", "personal_kill", "assist"):
                continue

            # Find when the notification banner disappears
            banner_end = t
            for nxt in samples[idx + 1 :]:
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
    for s in samples:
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
                # Require at least 2s of sustained combat or a high-intensity burst to exclude single-frame noise/farming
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

    # 2. Apply fight boundary rules (>= 5s before combat, extend earlier if approach activity;
    #    >= 5s after combat AND only after relevant notification banners disappear)
    clips: List[Dict[str, Any]] = []
    for w in sorted(raw_windows, key=lambda x: x["combat_start"]):
        c_start = float(w["combat_start"])
        c_end = float(w["combat_end"])
        b_end = float(w["banner_end"])

        # Extend combat_start earlier if continuous approach/skirmish activity precedes it
        ext_start = c_start
        for s in reversed(samples):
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
        for s in samples:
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
            "entry_signature": _find_nearest_sample(samples, src_start),
            "exit_signature": _find_nearest_sample(samples, src_end),
        })

    return clips


def analyze_video_full(
    video_id: str,
    video_path: Path,
    settings: Dict[str, Any],
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """
    Sequential, low-memory Wanwan POV full-match analysis (Termux 8GB RAM friendly).
    - Processes in 2-minute chunks at 1 FPS.
    - Strictly visual verification (OpenCV + Tesseract OCR banners/portraits; never audio alone).
    - Caches per-second timestamps & visual signatures to disk for fast selective correction.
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

    report(12, "Scanning footage", f"Analyzing {total_chunks} sequential chunk(s) at {ANALYSIS_SAMPLE_FPS} FPS...")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("OpenCV could not open video file.")

    samples: List[Dict[str, Any]] = []
    prev_small = None

    try:
        for ci, (c_start, c_end) in enumerate(chunks):
            pct = 12 + int((ci / max(1, total_chunks)) * 76)
            report(pct, f"Analyzing chunk {ci + 1}/{total_chunks}", f"Scanning {int(c_start)}s–{int(c_end)}s...")

            t = float(c_start)
            while t < c_end:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    t += sample_step
                    continue

                cv_m = compute_frame_metrics(prev_small, frame)
                prev_small = cv_m["small"]

                # Run OCR on banner region every second (lightweight top-center crop)
                ocr_res = scan_banner_frame(frame)

                samples.append({
                    "t": round(t, 2),
                    "combat_intensity": cv_m["combat_intensity"],
                    "motion_score": cv_m["motion_score"],
                    "flash_score": cv_m["flash_score"],
                    "banner_active": ocr_res["banner_active"],
                    "events": ocr_res["events"],
                    "jump_dx": cv_m["jump_dx"],
                    "jump_dy": cv_m["jump_dy"],
                    "wanwan_cx": cv_m["wanwan_cx"],
                    "wanwan_cy": cv_m["wanwan_cy"],
                    "env_hist": cv_m["env_hist"],
                })
                t += sample_step
    finally:
        cap.release()

    report(90, "Caching timestamps", "Saving lightweight visual cache for selective corrections...")
    save_cached_samples(video_id, samples)

    pre_buf = float(settings.get("pre_combat_seconds", PRE_COMBAT_BUFFER_SEC))
    post_buf = float(settings.get("post_combat_seconds", POST_COMBAT_BUFFER_SEC))
    raw_clips = extract_wanwan_fights_from_samples(samples, duration, pre_buffer=pre_buf, post_buffer=post_buf)

    report(96, "Finalizing fights", f"Detected {len(raw_clips)} raw fight segment(s) before consolidation.")
    return {
        "metadata": metadata,
        "raw_clips": raw_clips,
        "summary": {
            "chunks_processed": total_chunks,
            "samples_cached": len(samples),
            "hero": "Wanwan",
            "raw_fight_count": len(raw_clips),
        },
    }
