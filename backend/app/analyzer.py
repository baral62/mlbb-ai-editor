from __future__ import annotations

import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2

from .config import ANALYSIS_SAMPLE_FPS, CHUNK_DIR, CHUNK_DURATION_SECONDS
from .cv_analyzer import compute_frame_metrics, detect_player_alive_signals
from .fight_tracker import (
    FIGHT_CONFIDENCE_THRESHOLD,
    DeathRespawnTracker,
    EnemyHPBarTracker,
    KDATracker,
    classify_highlight_event,
    compute_fight_confidence,
)
from .ocr_engine import (
    read_top_right_kda,
    scan_banner_frame,
    scan_death_overlay,
    scan_outcome_and_scoreboard,
)
from .portrait_matcher import WanwanPortraitMatcher
from .video_utils import plan_chunks, probe_video
from .wanwan_knowledge import (
    POST_COMBAT_BUFFER_SEC,
    PRE_COMBAT_BUFFER_SEC,
    WANWAN_KNOWLEDGE,
)

logger = logging.getLogger("mlbb.analyzer")

ProgressCallback = Callable[[int, str, str], None]

# Thresholds tuned to include active enemy hero fights while excluding roaming and ordinary minion farming
COMBAT_ACTIVE_THRESHOLD = 0.34
COMBAT_APPROACH_THRESHOLD = 0.22
OBJECTIVE_PARTICIPATION_THRESHOLD = 0.26

# Targeted high-FPS resampling ONLY for suspected fights and notification windows (3-5 FPS)
RESAMPLE_FPS = 4.0
RESAMPLE_PAD_SEC = 2.0
PASS2_WINDOW_TIMEOUT_SEC = float(os.environ.get("MLBB_PASS2_WINDOW_TIMEOUT_SEC", "20.0"))
PASS2_TOTAL_TIMEOUT_SEC = float(os.environ.get("MLBB_PASS2_TIMEOUT_SEC", "180.0"))


def cache_path_for_video(video_id: str) -> Path:
    return CHUNK_DIR / f"{video_id}_samples.json"


def checkpoint_path_for_video(video_id: str) -> Path:
    return CHUNK_DIR / f"{video_id}_pass1_ckpt.json"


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


DEATH_POST_BUFFER_SEC = 3.0
RESPAWN_VALIDATION_WINDOW_SEC = 10.0


def _detect_death_respawn_intervals(
    ordered: List[Dict[str, Any]],
) -> List[Tuple[float, Optional[float]]]:
    """
    Detect (t_death, t_respawn) pairs:
    - When multi-signal death/respawn fields (`death_overlay_confirmed`, `respawn_countdown`,
      `player_own_hp_bar_visible`, `player_hero_visible`, `recall_regen_active`) are present,
      uses DeathRespawnTracker with consecutive-frame multi-signal respawn confirmation.
    - Falls back to legacy `kda_death_inc` + `player_hp_pixels` / `player_respawn` for older cached samples.
    """
    has_multi_signal = any(
        ("death_overlay_confirmed" in s)
        or ("respawn_countdown" in s)
        or ("player_own_hp_bar_visible" in s)
        for s in ordered
    )
    if has_multi_signal:
        tracker = DeathRespawnTracker(confirm_frames=2)
        for s in ordered:
            if s.get("resampled"):
                continue
            tracker.update(
                float(s["t"]),
                death_overlay_confirmed=bool(s.get("death_overlay_confirmed", False)),
                death_replay_text=bool(s.get("death_replay_text", False)),
                respawn_countdown=s.get("respawn_countdown"),
                kda_death_inc=bool(s.get("kda_death_inc", False)),
                player_hero_visible=bool(s.get("player_hero_visible", False)),
                player_own_hp_bar_visible=bool(s.get("player_own_hp_bar_visible", False)),
                recall_regen_active=bool(s.get("recall_regen_active", False)),
            )
        return tracker.confirmed_intervals

    death_times: List[float] = []
    for s in ordered:
        if s.get("kda_death_inc") or s.get("player_dead_event"):
            td = float(s["t"])
            if not death_times or (td - death_times[-1]) > 5.0:
                death_times.append(td)

    intervals: List[Tuple[float, Optional[float]]] = []
    for td in death_times:
        t_respawn: Optional[float] = None
        saw_dead_hp = False
        for s in ordered:
            st = float(s["t"])
            if st <= td:
                continue
            if s.get("player_respawn") and st >= td + DEATH_POST_BUFFER_SEC:
                t_respawn = st
                break
            if "player_hp_pixels" in s:
                hp = int(s.get("player_hp_pixels", 0))
                if hp <= 50:
                    saw_dead_hp = True
                elif saw_dead_hp and hp >= 150 and st >= td + DEATH_POST_BUFFER_SEC:
                    t_respawn = st
                    break
        intervals.append((td, t_respawn))
    return intervals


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
    - Death handling: keep max 3s after player death; exclude respawn countdown unless a genuine fight starts within 10s of respawn.
    """
    if not samples or duration <= 0:
        return []

    ordered = sorted(samples, key=lambda x: float(x["t"]))
    pre_buf = max(PRE_COMBAT_BUFFER_SEC, float(pre_buffer))
    post_buf = max(POST_COMBAT_BUFFER_SEC, float(post_buffer))
    death_intervals = _detect_death_respawn_intervals(ordered)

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
                "reason": f"verified_banner:{ev_type}",
            })

    # A2) Confirmed KDA changes (personal kill, assist, or death)
    for s in ordered:
        if s.get("kda_kill_inc") or s.get("kda_assist_inc") or s.get("kda_death_inc"):
            t = float(s["t"])
            tag = "kda_kill" if s.get("kda_kill_inc") else ("kda_assist" if s.get("kda_assist_inc") else "kda_death")
            raw_windows.append({
                "combat_start": t,
                "combat_end": t,
                "banner_end": t,
                "reason": tag,
            })

    # B) Active Wanwan enemy hero combat windows (strictly gated by fight_confidence when present)
    MAX_SINGLE_FIGHT_WINDOW_SEC = 75.0
    MIN_SUSTAINED_COMBAT_SEC = 2.0

    def _emit_or_split_window(w_start: float, w_end: float, w_peak: float, w_frames: int) -> None:
        if (w_end - w_start) <= MAX_SINGLE_FIGHT_WINDOW_SEC:
            # Require at least 2 consecutive frames AND >= 2.0s of sustained combat for ordinary windows.
            # Isolated 1-frame spikes cannot independently create clips (short KDA/banner highlights are handled in A/A2).
            if w_frames >= 2 and (w_end - w_start) >= MIN_SUSTAINED_COMBAT_SEC:
                raw_windows.append({
                    "combat_start": w_start,
                    "combat_end": w_end,
                    "banner_end": w_end,
                    "reason": f"enemy_hero_combat(conf={w_peak:.2f})",
                })
            return

        # Oversized continuous window (>75s): signals stayed elevated across laning/roaming/farming.
        # Split into discrete high-confidence fight bursts; reject if no strong combat anchors exist.
        sub_samples = [
            x for x in ordered
            if not x.get("resampled") and w_start <= float(x["t"]) <= w_end
        ]
        in_burst = False
        b_start = 0.0
        b_end = 0.0
        b_peak = 0.0
        b_frames = 0
        for x in sub_samples:
            xt = float(x["t"])
            has_strong_anchor = bool(
                x.get("kda_kill_inc")
                or x.get("kda_assist_inc")
                or x.get("kda_death_inc")
                or any(e.get("verified_visual") and not e.get("uncertain") for e in (x.get("events") or []))
            )
            if "fight_confidence" in x:
                xscore = float(x.get("fight_confidence", 0.0))
                strong = has_strong_anchor or (
                    xscore >= 0.68
                    and (int(x.get("enemy_hero_count", 1)) >= 1)
                )
            else:
                xscore = float(x.get("combat_intensity", 0.0))
                strong = has_strong_anchor or (xscore >= 0.55)

            if strong:
                if not in_burst:
                    in_burst = True
                    b_start = xt
                    b_end = xt
                    b_peak = xscore
                    b_frames = 1
                else:
                    b_end = xt
                    b_peak = max(b_peak, xscore)
                    b_frames += 1
            else:
                if in_burst:
                    if b_frames >= 2 and MIN_SUSTAINED_COMBAT_SEC <= (b_end - b_start) <= MAX_SINGLE_FIGHT_WINDOW_SEC:
                        raw_windows.append({
                            "combat_start": b_start,
                            "combat_end": b_end,
                            "banner_end": b_end,
                            "reason": f"split_enemy_hero_combat(conf={b_peak:.2f})",
                        })
                    in_burst = False
                    b_frames = 0
        if in_burst and b_frames >= 2 and MIN_SUSTAINED_COMBAT_SEC <= (b_end - b_start) <= MAX_SINGLE_FIGHT_WINDOW_SEC:
            raw_windows.append({
                "combat_start": b_start,
                "combat_end": b_end,
                "banner_end": b_end,
                "reason": f"split_enemy_hero_combat(conf={b_peak:.2f})",
            })

    in_fight = False
    f_start = 0.0
    f_end = 0.0
    peak_score = 0.0
    f_frames = 0
    for s in ordered:
        if s.get("resampled"):
            continue
        t = float(s["t"])
        # Ignore combat signals while player is dead / respawn countdown is visible
        if s.get("player_dead") or s.get("death_overlay_confirmed") or (s.get("respawn_countdown") is not None):
            if in_fight:
                _emit_or_split_window(f_start, f_end, peak_score, f_frames)
                in_fight = False
                f_frames = 0
            continue
        if "fight_confidence" in s:
            score = float(s.get("fight_confidence", 0.0))
            is_active = score >= FIGHT_CONFIDENCE_THRESHOLD
        else:
            # Backward compatibility for synthetic unit-test samples without fight_confidence
            score = float(s.get("combat_intensity", 0.0))
            is_active = score >= COMBAT_ACTIVE_THRESHOLD

        if is_active:
            if not in_fight:
                in_fight = True
                f_start = t
                f_end = t
                peak_score = score
                f_frames = 1
            else:
                f_end = t
                peak_score = max(peak_score, score)
                f_frames += 1
        else:
            if in_fight:
                _emit_or_split_window(f_start, f_end, peak_score, f_frames)
                in_fight = False
                f_frames = 0
    if in_fight:
        _emit_or_split_window(f_start, f_end, peak_score, f_frames)

    # B2) Separate sustained Enemy Tower Push (medium priority) & Lord/Turtle Boss (high priority) windows
    # ONLY when there is active player participation and NO allied-only tower/base exclusion.
    for flag_key, win_reason in (
        ("objective_boss_detected", "objective_lord_turtle"),
        ("enemy_tower_detected", "enemy_tower_push"),
    ):
        in_obj = False
        o_start = 0.0
        o_end = 0.0
        o_frames = 0
        for s in ordered:
            if s.get("resampled"):
                continue
            if s.get("player_dead") or s.get("death_overlay_confirmed") or (s.get("respawn_countdown") is not None):
                if in_obj:
                    if o_frames >= 2 and (o_end - o_start) >= MIN_SUSTAINED_COMBAT_SEC:
                        raw_windows.append({
                            "combat_start": o_start,
                            "combat_end": o_end,
                            "banner_end": o_end,
                            "reason": win_reason,
                        })
                    in_obj = False
                    o_frames = 0
                continue
            t = float(s["t"])
            active_part = bool(
                s.get("wanwan_attack_active")
                or float(s.get("combat_intensity", 0.0)) >= OBJECTIVE_PARTICIPATION_THRESHOLD
            )
            # Enemy tower push must NOT fire when allied tower/base is the only structure
            matched = bool(s.get(flag_key)) and active_part
            if flag_key == "enemy_tower_detected" and int(s.get("enemy_hero_count", 0)) >= 1:
                matched = False  # Handled as hero fight, not pure tower push
            if matched:
                if not in_obj:
                    in_obj = True
                    o_start = t
                    o_end = t
                    o_frames = 1
                else:
                    o_end = t
                    o_frames += 1
            else:
                if in_obj:
                    if o_frames >= 2 and (o_end - o_start) >= MIN_SUSTAINED_COMBAT_SEC:
                        raw_windows.append({
                            "combat_start": o_start,
                            "combat_end": o_end,
                            "banner_end": o_end,
                            "reason": win_reason,
                        })
                    in_obj = False
                    o_frames = 0
        if in_obj and o_frames >= 2 and (o_end - o_start) >= MIN_SUSTAINED_COMBAT_SEC:
            raw_windows.append({
                "combat_start": o_start,
                "combat_end": o_end,
                "banner_end": o_end,
                "reason": win_reason,
            })

    if not raw_windows:
        return []

    clips: List[Dict[str, Any]] = []
    for w in sorted(raw_windows, key=lambda x: x["combat_start"]):
        c_start = float(w["combat_start"])
        c_end = float(w["combat_end"])
        b_end = float(w["banner_end"])
        reason = str(w.get("reason") or "confirmed_fight")

        # Extend combat_start earlier by AT MOST 5s if high-confidence approach precedes it
        ext_start = c_start
        for s in reversed(ordered):
            if s.get("resampled"):
                continue
            st = float(s["t"])
            if st >= ext_start:
                continue
            if ext_start - st > 2.0 or (c_start - st) > 5.0:
                break
            if "fight_confidence" in s:
                if float(s.get("fight_confidence", 0.0)) >= 0.45:
                    ext_start = st
                else:
                    break
            elif float(s.get("combat_intensity", 0.0)) >= COMBAT_ACTIVE_THRESHOLD:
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

        # Death & respawn handling:
        # 1) Exclude any stray combat window that occurs strictly during a dead respawn countdown
        skip_dead = False
        for t_death, t_respawn in death_intervals:
            if t_respawn is not None and (t_death + DEATH_POST_BUFFER_SEC) < ext_start and c_end < t_respawn:
                skip_dead = True
                break
        if skip_dead:
            continue

        # 2) If the player died during/at the end of this fight, keep AT MOST 3.0s after death
        for t_death, _ in death_intervals:
            if (ext_start - 1.0) <= t_death <= (max(c_end, b_end) + 2.0):
                death_cap = round(min(duration, t_death + DEATH_POST_BUFFER_SEC), 2)
                if src_end > death_cap:
                    src_end = death_cap
                c_end = min(c_end, t_death)
                b_end = min(b_end, t_death)
                break

        if src_end <= src_start:
            continue

        # Safety validation: reject any single raw clip with > 25s continuous non-combat inside it
        clip_dur = src_end - src_start
        if clip_dur > 45.0:
            win_s = [s for s in ordered if not s.get("resampled") and src_start <= float(s["t"]) <= src_end]
            combat_secs = sum(
                1 for s in win_s
                if float(s.get("fight_confidence", s.get("combat_intensity", 0.0))) >= COMBAT_ACTIVE_THRESHOLD
                or s.get("kda_kill_inc") or s.get("kda_assist_inc") or s.get("kda_death_inc")
                or any(e.get("verified_visual") for e in (s.get("events") or []))
            )
            if win_s and (combat_secs / len(win_s)) < 0.15:
                logger.warning(
                    "Rejected low-combat clip %.2fs-%.2fs (combat_secs=%d/%d, reason=%s)",
                    src_start, src_end, combat_secs, len(win_s), reason,
                )
                continue

        # Classify highlight category & priority from window samples
        core_samples = [
            s for s in ordered
            if not s.get("resampled") and (ext_start - 1.0) <= float(s["t"]) <= (max(c_end, b_end) + 1.0)
        ]
        max_eh = max((int(s.get("enemy_hero_count", 0)) for s in core_samples), default=0)
        max_ally = max((int(s.get("ally_hero_count", 0)) for s in core_samples), default=0)
        has_kda_ka = any(s.get("kda_kill_inc") or s.get("kda_assist_inc") for s in core_samples)
        has_v_kill = any(
            e.get("verified_visual") and not e.get("uncertain")
            and e.get("type") in ("first_blood_wanwan", "personal_kill", "assist")
            for s in core_samples for e in (s.get("events") or [])
        )
        has_v_obj = any(
            e.get("verified_visual") and not e.get("uncertain")
            and e.get("type") in ("objective_turtle", "objective_lord")
            for s in core_samples for e in (s.get("events") or [])
        )
        has_enemy_tower = any(s.get("enemy_tower_detected") for s in core_samples)
        has_allied_tower = any(s.get("allied_tower_detected") for s in core_samples)
        has_enemy_base = any(s.get("enemy_base_detected") for s in core_samples)
        has_allied_base = any(s.get("allied_base_detected") for s in core_samples)
        has_boss = any(s.get("objective_boss_detected") for s in core_samples) or (reason == "objective_lord_turtle")

        hl = classify_highlight_event(
            is_hero_fight=("enemy_hero_combat" in reason or max_eh >= 1),
            kda_kill=any(s.get("kda_kill_inc") for s in core_samples) or (reason == "kda_kill"),
            kda_assist=any(s.get("kda_assist_inc") for s in core_samples) or (reason == "kda_assist"),
            verified_kill_banner=has_v_kill,
            enemy_hero_count=max_eh,
            ally_hero_count=max_ally,
            player_participating=True,
            enemy_tower_detected=has_enemy_tower or (reason == "enemy_tower_push"),
            allied_tower_detected=has_allied_tower,
            enemy_base_detected=has_enemy_base,
            allied_base_detected=has_allied_base,
            objective_boss_detected=has_boss,
            verified_objective_banner=has_v_obj,
        )
        # Explicitly exclude allied-tower / allied-base scenes when there is no enemy hero combat or KDA/banner event
        if hl["category"] in ("allied_tower", "allied_base") and not (has_kda_ka or has_v_kill or max_eh >= 1):
            continue

        logger.info(
            "Fight clip candidate: source=%.2fs-%.2fs combat=%.2fs-%.2fs banner_end=%.2fs reason=%s cat=%s prio=%s",
            src_start, src_end, ext_start, c_end, b_end, reason, hl["category"], hl["priority"],
        )
        clips.append({
            "id": str(uuid.uuid4())[:8],
            "index": 1,
            "source_start": src_start,
            "source_end": src_end,
            "combat_start": round(ext_start, 2),
            "combat_end": round(c_end, 2),
            "banner_end": round(b_end, 2),
            "detection_reason": reason,
            "highlight_category": hl["category"],
            "highlight_priority": hl["priority"],
            "enabled": True,
            "comment": "",
            "entry_signature": _find_nearest_sample(ordered, src_start),
            "exit_signature": _find_nearest_sample(ordered, src_end),
        })

    # 3) Respawn validation window (10s):
    # If a genuine fight starts within 10.0s after respawn, include complete footage from the exact respawn moment.
    # Otherwise, exclude respawn footage completely.
    for _, t_respawn in death_intervals:
        if t_respawn is None:
            continue
        next_fight = next(
            (c for c in clips if t_respawn <= float(c["combat_start"]) <= (t_respawn + RESPAWN_VALIDATION_WINDOW_SEC)),
            None,
        )
        if next_fight is not None:
            new_start = round(max(0.0, min(float(next_fight["source_start"]), t_respawn)), 2)
            next_fight["source_start"] = new_start
            next_fight["entry_signature"] = _find_nearest_sample(ordered, new_start)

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
    prev_cv_state: Optional[Dict[str, Any]] = None
    kda_tracker = KDATracker()
    hp_tracker = EnemyHPBarTracker()
    death_tracker = DeathRespawnTracker()
    prev_kda: Optional[Tuple[int, int, int]] = None
    detected_outcome: Optional[str] = None
    scoreboard_detected = False
    final_kda: Optional[Tuple[int, int, int]] = None
    resampled_ranges: List[Tuple[float, float]] = []
    resampled_frames = 0
    pass2_timed_out = False
    pass2_warnings: List[str] = []
    resumed_from_checkpoint = False
    src_size = video_path.stat().st_size if video_path.exists() else 0
    src_fps = float(metadata.get("fps") or 30.0)
    if src_fps <= 0:
        src_fps = 30.0

    # Check if a Pass 1 checkpoint exists from an interrupted run (resume directly at Pass 2)
    ckpt_path = checkpoint_path_for_video(video_id)
    if ckpt_path.exists():
        try:
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if ckpt.get("file_size_bytes") == src_size and ckpt.get("samples"):
                samples = ckpt["samples"]
                detected_outcome = ckpt.get("detected_outcome")
                scoreboard_detected = bool(ckpt.get("scoreboard_detected", False))
                final_kda = tuple(ckpt["final_kda"]) if ckpt.get("final_kda") else None
                prev_kda = tuple(ckpt["prev_kda"]) if ckpt.get("prev_kda") else None
                resumed_from_checkpoint = True
                logger.info("Resumed video=%s from Pass 1 checkpoint (%d samples).", video_id, len(samples))
                report(75, "Resuming at Pass 2", f"Loaded {len(samples)} cached Pass 1 samples; skipping Pass 1.")
        except Exception as exc:
            logger.warning("Ignoring corrupt Pass 1 checkpoint for %s: %s", video_id, exc)

    try:
        # Pass 1: Base 1 FPS sequential chunked scan (skipped if resumed from checkpoint)
        if not resumed_from_checkpoint:
            t_p1_start = time.monotonic()
            for ci, (c_start, c_end) in enumerate(chunks):
                pct = 10 + int((ci / max(1, total_chunks)) * 64)
                report(pct, f"Pass 1 chunk {ci + 1}/{total_chunks}", f"Scanning {int(c_start)}s–{int(c_end)}s at 1 FPS...")
                logger.info("Pass 1 video=%s chunk=%d/%d range=%.0fs-%.0fs", video_id, ci + 1, total_chunks, c_start, c_end)

                t = float(c_start)
                while t < c_end:
                    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        t += sample_step
                        continue

                    cv_m = compute_frame_metrics(prev_cv_state, frame)
                    prev_cv_state = {
                        "play_gray": cv_m["play_gray"],
                        "skill_gray": cv_m["skill_gray"],
                        "player_hp_pixels": cv_m["player_hp_pixels"],
                    }
                    ocr_res = scan_banner_frame(frame, portrait_matcher=matcher, fast_mode=True)
                    verified_banner = any(e.get("verified_visual") and not e.get("uncertain") for e in ocr_res["events"])

                    # Temporal per-hero HP bar tracking
                    hp_tr = hp_tracker.update(
                        cv_m["enemy_bars"],
                        int(frame.shape[1]),
                        uncertain_bars=cv_m.get("uncertain_bars", []),
                    )

                    # Robust top-right KDA tracking (every 2s, or every 1s during combat/banners, to stay fast on Termux)
                    do_kda = ocr_res["banner_active"] or hp_tr["tracked_enemy_count"] >= 1 or (int(round(t)) % 2 == 0)
                    curr_kda = read_top_right_kda(frame) if do_kda else None
                    kda_res = kda_tracker.update(curr_kda, corroborated_by_banner=verified_banner)
                    if kda_res["confirmed_kda"] is not None:
                        prev_kda = kda_res["confirmed_kda"]

                    # Death overlay OCR + multi-signal alive/respawn check
                    alive_sig = detect_player_alive_signals(frame)
                    # Run death overlay OCR whenever player's own HP bar is absent or already DEAD (saves CPU when clearly alive)
                    need_death_ocr = (not alive_sig["player_own_hp_bar_visible"]) or (death_tracker.state == "DEAD") or kda_res["death_confirmed"]
                    death_ov = scan_death_overlay(frame, fast_mode=True) if need_death_ocr else {
                        "death_replay_text": False,
                        "respawn_countdown": None,
                        "death_overlay_confirmed": False,
                        "raw_text": "",
                    }
                    dr_res = death_tracker.update(
                        t,
                        death_overlay_confirmed=death_ov["death_overlay_confirmed"],
                        death_replay_text=death_ov["death_replay_text"],
                        respawn_countdown=death_ov["respawn_countdown"],
                        kda_death_inc=kda_res["death_confirmed"],
                        player_hero_visible=alive_sig["player_hero_visible"],
                        player_own_hp_bar_visible=alive_sig["player_own_hp_bar_visible"],
                        recall_regen_active=alive_sig["recall_regen_active"],
                    )

                    # Combine all evidence into a single fight confidence score (0..1)
                    conf_res = compute_fight_confidence(
                        kda_kill=kda_res["kill_confirmed"],
                        kda_assist=kda_res["assist_confirmed"],
                        kda_death=kda_res["death_confirmed"],
                        verified_banner=verified_banner,
                        enemy_hero_count=hp_tr["tracked_enemy_count"],
                        persistent_enemy_count=hp_tr["persistent_enemy_count"],
                        enemy_hp_reduced=hp_tr["enemy_hp_reduced"],
                        player_hp_reduced=cv_m["player_hp_reduced"],
                        player_attack_active=cv_m["wanwan_attack_active"],
                        skill_cooldown_changed=cv_m["skill_cooldown_changed"],
                        damage_indicator_active=cv_m["damage_indicator_active"],
                    )
                    # Ignore combat signals & suppress dead-camera enemy hero tracking during death countdown
                    # (preserving the initial death_confirmed frame so death transition detection is unaffected)
                    if dr_res["is_dead"] and not dr_res["death_confirmed"]:
                        hp_tracker._tracks.clear()
                        hp_tr["tracked_enemy_count"] = 0
                        hp_tr["persistent_enemy_count"] = 0
                        hp_tr["enemy_hp_reduced"] = False
                        conf_res["confidence"] = 0.0
                        conf_res["is_fight"] = False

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
                        "fight_confidence": conf_res["confidence"],
                        "enemy_hero_count": hp_tr["tracked_enemy_count"],
                        "ally_hero_count": int(cv_m.get("ally_hero_count", 0)),
                        "enemy_hp_pixels": int(cv_m["total_enemy_hp_pixels"]),
                        "enemy_hp_dropped": hp_tr["enemy_hp_reduced"],
                        "enemy_tower_detected": bool(cv_m.get("enemy_tower_detected", False)),
                        "allied_tower_detected": bool(cv_m.get("allied_tower_detected", False)),
                        "enemy_base_detected": bool(cv_m.get("enemy_base_detected", False)),
                        "allied_base_detected": bool(cv_m.get("allied_base_detected", False)),
                        "objective_boss_detected": bool(cv_m.get("objective_boss_detected", False)),
                        "wanwan_attack_active": bool(cv_m.get("wanwan_attack_active", False)),
                        "player_hp_pixels": int(cv_m["player_hp_pixels"]),
                        "player_hp_reduced": cv_m["player_hp_reduced"],
                        "death_replay_text": bool(death_ov["death_replay_text"]),
                        "death_overlay_confirmed": death_ov["death_overlay_confirmed"],
                        "respawn_countdown": death_ov["respawn_countdown"],
                        "player_dead": dr_res["is_dead"],
                        "player_respawn": dr_res["respawn_confirmed"],
                        "player_hero_visible": alive_sig["player_hero_visible"],
                        "player_own_hp_bar_visible": alive_sig["player_own_hp_bar_visible"],
                        "recall_regen_active": alive_sig["recall_regen_active"],
                        "motion_score": cv_m["motion_score"],
                        "flash_score": cv_m["flash_score"],
                        "banner_active": ocr_res["banner_active"],
                        "events": ocr_res["events"],
                        "kda": list(kda_res["confirmed_kda"]) if kda_res["confirmed_kda"] else None,
                        "kda_kill_inc": kda_res["kill_confirmed"],
                        "kda_assist_inc": kda_res["assist_confirmed"],
                        "kda_death_inc": kda_res["death_confirmed"],
                        "jump_dx": cv_m["jump_dx"],
                        "jump_dy": cv_m["jump_dy"],
                        "wanwan_cx": cv_m["wanwan_cx"],
                        "wanwan_cy": cv_m["wanwan_cy"],
                        "env_hist": cv_m["env_hist"],
                    })
                    t += sample_step

            # Save Pass 1 checkpoint so an interruption during Pass 2 can resume directly here
            try:
                ckpt_path.write_text(
                    json.dumps({
                        "file_size_bytes": src_size,
                        "samples": samples,
                        "detected_outcome": detected_outcome,
                        "scoreboard_detected": scoreboard_detected,
                        "final_kda": list(final_kda) if final_kda else None,
                        "prev_kda": list(prev_kda) if prev_kda else None,
                    }),
                    encoding="utf-8",
                )
            except Exception as exc:
                logger.warning("Could not write Pass 1 checkpoint for %s: %s", video_id, exc)
            logger.info("Pass 1 complete video=%s samples=%d elapsed=%.1fs", video_id, len(samples), time.monotonic() - t_p1_start)

        # Pass 2: Targeted 4 FPS native-resolution resampling ONLY for suspected fights/notifications
        # Uses ONE seek per window + sequential forward cap.grab() stepping (avoids H.264 keyframe seek stalls)
        resampled_ranges = find_suspected_ranges(samples, duration, pad_sec=RESAMPLE_PAD_SEC)
        if resampled_ranges:
            total_win = len(resampled_ranges)
            t_p2_start = time.monotonic()
            existing_ts = {round(float(s["t"]), 2) for s in samples}
            hi_step = 1.0 / RESAMPLE_FPS
            frame_stride = max(1, int(round(src_fps / RESAMPLE_FPS)))
            logger.info(
                "Pass 2 start video=%s windows=%d fps=%.1f stride=%d timeout=%.0fs",
                video_id, total_win, RESAMPLE_FPS, frame_stride, PASS2_TOTAL_TIMEOUT_SEC,
            )

            for wi, (rs, re_) in enumerate(resampled_ranges):
                p2_elapsed = time.monotonic() - t_p2_start
                if p2_elapsed >= PASS2_TOTAL_TIMEOUT_SEC:
                    pass2_timed_out = True
                    msg = f"Pass 2 reached {PASS2_TOTAL_TIMEOUT_SEC:.0f}s budget at window {wi + 1}/{total_win}; continuing with {resampled_frames} refined frames."
                    logger.warning("Pass 2 timeout video=%s: %s", video_id, msg)
                    pass2_warnings.append(msg)
                    break

                pct = 78 + int(((wi + 1) / max(1, total_win)) * 11)  # 78% -> 89%
                report(
                    pct,
                    f"Pass 2 window {wi + 1}/{total_win}",
                    f"Verifying {rs:.1f}s–{re_:.1f}s ({resampled_frames} frames, {p2_elapsed:.0f}s elapsed)...",
                )
                logger.info("Pass 2 video=%s window=%d/%d range=%.2fs-%.2fs", video_id, wi + 1, total_win, rs, re_)

                t_win_start = time.monotonic()
                cap.set(cv2.CAP_PROP_POS_MSEC, rs * 1000.0)
                cur_t = rs
                while cur_t <= re_:
                    if (time.monotonic() - t_win_start) >= PASS2_WINDOW_TIMEOUT_SEC:
                        msg = f"Window {wi + 1} ({rs:.1f}s–{re_:.1f}s) exceeded {PASS2_WINDOW_TIMEOUT_SEC:.0f}s limit; moving to next window."
                        logger.warning("Pass 2 window timeout video=%s: %s", video_id, msg)
                        pass2_warnings.append(msg)
                        break

                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    rt = round(pos_ms / 1000.0, 2) if pos_ms > 0 else round(cur_t, 2)
                    if rt > re_ + 0.05:
                        break

                    if rt not in existing_ts:
                        ocr_res = scan_banner_frame(frame, portrait_matcher=matcher, fast_mode=True)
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

                    # Advance forward sequentially without keyframe re-seek
                    for _ in range(frame_stride - 1):
                        if not cap.grab():
                            break
                    cur_t = rt + hi_step

            samples.sort(key=lambda x: float(x["t"]))
            logger.info(
                "Pass 2 complete video=%s resampled_frames=%d elapsed=%.1fs timed_out=%s",
                video_id, resampled_frames, time.monotonic() - t_p2_start, pass2_timed_out,
            )
    finally:
        cap.release()

    report(90, "Caching timestamps", "Saving lightweight visual cache for selective corrections...")
    save_cached_samples(video_id, samples)
    ckpt_path.unlink(missing_ok=True)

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
            "pass2_timed_out": pass2_timed_out,
            "pass2_warnings": pass2_warnings,
            "resumed_from_checkpoint": resumed_from_checkpoint,
            "wanwan_templates_loaded": len(matcher.templates),
            "kda_crosscheck": kda_crosscheck,
            "hero": "Wanwan",
            "raw_fight_count": len(raw_clips),
        },
    }
