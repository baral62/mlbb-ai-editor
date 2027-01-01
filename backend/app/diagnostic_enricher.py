from __future__ import annotations

"""
Standalone targeted diagnostic cache enrichment utility.

- Separate from the full-analysis pipeline (does not modify analyzer.py or original caches).
- Resolves the latest analyzed video ID and cache path from the SQLite database (never assumes a hardcoded ID).
- Decodes ONLY the requested timestamp windows using 1 seek per window + sequential forward cap.grab().
- Computes death/respawn, player-alive, enemy-hero, and HP signals.
- Never invents target_type: reports "enemy_hero" only when enemy_hero_count >= 1, else "unknown".
- Preserves the original cache file and writes enriched output to a separate versioned file:
  `<video_id>_diagnostic_v2.json`.
"""

import argparse
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

from .config import CHUNK_DIR, DB_PATH, UPLOAD_DIR
from .cv_analyzer import compute_frame_metrics, detect_player_alive_signals
from .fight_tracker import DeathRespawnTracker, EnemyHPBarTracker
from .ocr_engine import scan_death_overlay

DIAGNOSTIC_SCHEMA_VERSION = 2

DEFAULT_DIAGNOSTIC_TARGETS: List[Tuple[str, float]] = [
    ("02:39", 159.0),
    ("07:48", 468.0),
    ("09:06", 546.0),
    ("09:32", 572.0),
    ("12:54", 774.0),
    ("14:44", 884.0),
]


def resolve_latest_video_and_cache(
    db_path: Path = DB_PATH,
    chunk_dir: Path = CHUNK_DIR,
    upload_dir: Path = UPLOAD_DIR,
    video_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve a video_id (or the latest analyzed video from SQLite) to its upload path,
    timeline clip count, and sample cache path using the actual videos/timelines schema.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        if video_id:
            row = conn.execute(
                """
                SELECT v.id, v.original_filename, v.stored_path, v.file_ext, v.status, v.created_at,
                       t.clips_json, t.updated_at AS timeline_updated_at
                FROM videos v
                LEFT JOIN timelines t ON t.video_id = v.id
                WHERE v.id = ?
                """,
                (video_id,),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT v.id, v.original_filename, v.stored_path, v.file_ext, v.status, v.created_at,
                       t.clips_json, t.updated_at AS timeline_updated_at
                FROM videos v
                LEFT JOIN timelines t ON t.video_id = v.id
                WHERE t.clips_json IS NOT NULL
                ORDER BY COALESCE(t.updated_at, v.created_at) DESC
                LIMIT 1
                """
            ).fetchone()
    finally:
        conn.close()

    if row is None:
        raise ValueError(f"No analyzed video found in database (video_id={video_id!r}).")

    vid = str(row["id"])
    clips = json.loads(row["clips_json"]) if row["clips_json"] else []
    stored = Path(row["stored_path"]) if row["stored_path"] else None
    file_ext = str(row["file_ext"] or ".mp4")
    if stored is None or not stored.exists():
        fallback = upload_dir / f"{vid}{file_ext}"
        file_path = fallback if fallback.exists() else stored
    else:
        file_path = stored

    cache_path = chunk_dir / f"{vid}_samples.json"
    return {
        "video_id": vid,
        "original_filename": row["original_filename"],
        "file_path": file_path,
        "status": row["status"],
        "clip_count": len(clips),
        "cache_path": cache_path,
        "cache_exists": cache_path.exists(),
    }


def enrich_frame_signals(
    frame: Any,
    t: float,
    *,
    prev_cv_state: Optional[Dict[str, Any]] = None,
    hp_tracker: Optional[EnemyHPBarTracker] = None,
    death_tracker: Optional[DeathRespawnTracker] = None,
    fast_mode: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Compute diagnostic signals on a single BGR frame without modifying any full-analysis state.
    Returns (signals_dict, next_cv_state).
    """
    cv_m = compute_frame_metrics(prev_cv_state, frame)
    next_cv_state = {
        "play_gray": cv_m["play_gray"],
        "skill_gray": cv_m["skill_gray"],
        "player_hp_pixels": cv_m["player_hp_pixels"],
    }

    if hp_tracker is not None:
        hp_tr = hp_tracker.update(
            cv_m["enemy_bars"],
            int(frame.shape[1]),
            uncertain_bars=cv_m.get("uncertain_bars", []),
        )
        eh_count = int(hp_tr["tracked_enemy_count"])
        eh_dropped = bool(hp_tr["enemy_hp_reduced"])
    else:
        eh_count = int(cv_m["enemy_hero_count"])
        eh_dropped = False

    alive_sig = detect_player_alive_signals(frame)
    need_death_ocr = (not alive_sig["player_own_hp_bar_visible"]) or (
        death_tracker is not None and death_tracker.state == "DEAD"
    )
    death_ov = (
        scan_death_overlay(frame, fast_mode=fast_mode)
        if need_death_ocr
        else {
            "death_replay_text": False,
            "respawn_countdown": None,
            "death_overlay_confirmed": False,
            "raw_text": "",
        }
    )

    if death_tracker is not None:
        dr_res = death_tracker.update(
            t,
            death_overlay_confirmed=death_ov["death_overlay_confirmed"],
            death_replay_text=death_ov["death_replay_text"],
            respawn_countdown=death_ov["respawn_countdown"],
            kda_death_inc=False,
            player_hero_visible=alive_sig["player_hero_visible"],
            player_own_hp_bar_visible=alive_sig["player_own_hp_bar_visible"],
            recall_regen_active=alive_sig["recall_regen_active"],
        )
        player_dead = bool(dr_res["is_dead"])
        death_confirmed_now = bool(dr_res["death_confirmed"])
        player_respawn = bool(dr_res["respawn_confirmed"])
    else:
        player_dead = bool(
            death_ov["death_overlay_confirmed"]
            or (death_ov["death_replay_text"] and not alive_sig["player_own_hp_bar_visible"])
        )
        death_confirmed_now = False
        player_respawn = False

    # Suppress dead-camera enemy hero tracking while player is dead (after initial death frame)
    # and clear hp_tracker state so stale dead-camera tracks cannot carry into respawn frames.
    if player_dead and not death_confirmed_now:
        eh_count = 0
        eh_dropped = False
        if hp_tracker is not None:
            hp_tracker._tracks.clear()

    # Do NOT invent target_type: current CV only detects enemy hero HP bars;
    # minions, jungle monsters, and turrets are not classified separately.
    target_type = "enemy_hero" if eh_count >= 1 else "unknown"

    signals = {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "t": round(float(t), 2),
        "combat_intensity": cv_m["combat_intensity"],
        "enemy_hero_count": eh_count,
        "target_type": target_type,
        "enemy_hp_pixels": int(cv_m["total_enemy_hp_pixels"]),
        "enemy_hp_dropped": eh_dropped,
        "player_hp_pixels": int(cv_m["player_hp_pixels"]),
        "player_hp_reduced": bool(cv_m["player_hp_reduced"]),
        "death_replay_text": bool(death_ov["death_replay_text"]),
        "death_overlay_confirmed": bool(death_ov["death_overlay_confirmed"]),
        "respawn_countdown": death_ov["respawn_countdown"],
        "player_dead": player_dead,
        "player_alive": not player_dead,
        "player_respawn": player_respawn,
        "player_hero_visible": bool(alive_sig["player_hero_visible"]),
        "player_own_hp_bar_visible": bool(alive_sig["player_own_hp_bar_visible"]),
        "recall_regen_active": bool(alive_sig["recall_regen_active"]),
    }
    return signals, next_cv_state


def enrich_diagnostic_windows(
    video_id: str,
    video_path: Path,
    source_cache_path: Optional[Path] = None,
    targets: List[Tuple[str, float]] = DEFAULT_DIAGNOSTIC_TARGETS,
    half_window_sec: float = 5.0,
    out_dir: Path = CHUNK_DIR,
    fast_mode: bool = True,
) -> Dict[str, Any]:
    """
    Decode ONLY the requested diagnostic windows (sequentially within each window via 1 seek + cap.grab()),
    merge enriched signals with any existing cached samples, and write to a separate versioned file
    `<video_id>_diagnostic_v2.json` without modifying the original cache.
    """
    t0 = time.perf_counter()
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    existing_samples: List[Dict[str, Any]] = []
    if source_cache_path and source_cache_path.exists():
        raw_cache = json.loads(source_cache_path.read_text(encoding="utf-8"))
        existing_samples = raw_cache["samples"] if isinstance(raw_cache, dict) and "samples" in raw_cache else list(raw_cache)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV could not open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps <= 0:
        src_fps = 30.0
    frame_stride = max(1, int(round(src_fps)))  # 1 FPS sequential stepping inside each window

    window_reports: List[Dict[str, Any]] = []
    enriched_by_sec: Dict[int, Dict[str, Any]] = {}

    try:
        for label, center_t in targets:
            w_start = max(0.0, float(center_t) - float(half_window_sec))
            w_end = float(center_t) + float(half_window_sec)
            wt0 = time.perf_counter()

            # Single seek to window start, then sequential forward cap.grab() stepping
            cap.set(cv2.CAP_PROP_POS_MSEC, w_start * 1000.0)
            prev_cv_state: Optional[Dict[str, Any]] = None
            hp_tracker = EnemyHPBarTracker()
            death_tracker = DeathRespawnTracker(confirm_frames=2)

            win_samples: List[Dict[str, Any]] = []
            cur_t = w_start
            while cur_t <= w_end + 0.05:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                rt = round(pos_ms / 1000.0, 2) if pos_ms > 0 else round(cur_t, 2)
                if rt > w_end + 0.5:
                    break

                sig, prev_cv_state = enrich_frame_signals(
                    frame,
                    rt,
                    prev_cv_state=prev_cv_state,
                    hp_tracker=hp_tracker,
                    death_tracker=death_tracker,
                    fast_mode=fast_mode,
                )
                win_samples.append(sig)
                enriched_by_sec[int(round(rt))] = sig

                for _ in range(frame_stride - 1):
                    if not cap.grab():
                        break
                cur_t = rt + 1.0

            window_reports.append({
                "label": label,
                "center_t": center_t,
                "window_start": round(w_start, 2),
                "window_end": round(w_end, 2),
                "frames_decoded": len(win_samples),
                "elapsed_sec": round(time.perf_counter() - wt0, 3),
                "samples": win_samples,
            })
    finally:
        cap.release()

    # Merge into a copy of existing samples without modifying the original cache file
    merged_samples: List[Dict[str, Any]] = []
    seen_secs = set()
    for s in existing_samples:
        sec = int(round(float(s.get("t", 0.0))))
        if not s.get("resampled") and sec in enriched_by_sec:
            merged_samples.append({**s, **enriched_by_sec[sec]})
            seen_secs.add(sec)
        else:
            merged_samples.append(dict(s))
    for sec, sig in sorted(enriched_by_sec.items()):
        if sec not in seen_secs:
            merged_samples.append(sig)
    merged_samples.sort(key=lambda x: float(x.get("t", 0.0)))

    total_elapsed = round(time.perf_counter() - t0, 3)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video_id}_diagnostic_v{DIAGNOSTIC_SCHEMA_VERSION}.json"
    payload = {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "video_id": video_id,
        "video_path": str(video_path),
        "source_cache_path": str(source_cache_path) if source_cache_path else None,
        "total_elapsed_sec": total_elapsed,
        "windows": window_reports,
        "enriched_samples": merged_samples,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {
        "output_path": str(out_path),
        "total_elapsed_sec": total_elapsed,
        "windows": window_reports,
        "total_enriched_samples": len(merged_samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted diagnostic cache enrichment for MLBB Wanwan Editor")
    parser.add_argument("--video-id", default=None, help="Optional video ID (defaults to latest analyzed video in DB)")
    parser.add_argument("--half-window", type=float, default=5.0, help="Seconds before/after each target timestamp")
    args = parser.parse_args()

    resolved = resolve_latest_video_and_cache(video_id=args.video_id)
    print(
        f"Resolved video_id={resolved['video_id']} file={resolved['file_path']} "
        f"clips={resolved['clip_count']} cache={resolved['cache_path']} (exists={resolved['cache_exists']})"
    )
    res = enrich_diagnostic_windows(
        video_id=resolved["video_id"],
        video_path=resolved["file_path"],
        source_cache_path=resolved["cache_path"] if resolved["cache_exists"] else None,
        half_window_sec=args.half_window,
    )
    print(f"Wrote versioned diagnostic cache: {res['output_path']} in {res['total_elapsed_sec']:.2f}s")
    for w in res["windows"]:
        print(f"\n=== {w['label']} ({w['window_start']}s–{w['window_end']}s, {w['frames_decoded']} frames, {w['elapsed_sec']}s) ===")
        for s in w["samples"]:
            print(
                f"  t={s['t']:6.1f} eh={s['enemy_hero_count']} target={s['target_type']:10s} "
                f"eh_drop={str(s['enemy_hp_dropped']):5s} hp={s['player_hp_pixels']:4d} "
                f"dead={str(s['player_dead']):5s} cd={str(s['respawn_countdown']):4s} "
                f"own_hp={str(s['player_own_hp_bar_visible']):5s} ctrl={str(s['recall_regen_active']):5s}"
            )


if __name__ == "__main__":
    main()
