from __future__ import annotations

import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from .config import CHUNK_DIR, EXPORT_DIR
from .cv_analyzer import compute_signature_similarity
from .qc import run_quality_control
from .timeline import consolidate_clips, find_main_overlaps
from .video_utils import probe_video


def _compute_output_dims(
    src_w: int,
    src_h: int,
    src_fps: float,
    preset: str,
    target_resolution: str,
    target_fps: str,
    allow_upscale: bool,
    allow_fps_conversion: bool,
) -> Tuple[int, int, float, bool, bool]:
    """Compute honest target resolution and FPS (never silently upscales)."""
    is_vertical = preset == "shorts_9_16"

    if target_resolution == "720p":
        want_short = 720
    elif target_resolution == "1080p":
        want_short = 1080
    else:
        want_short = min(src_w, src_h) if (src_w and src_h) else 720

    src_short = min(src_w, src_h) if (src_w and src_h) else 720
    upscaled = False
    if want_short > src_short and not allow_upscale:
        want_short = src_short
    elif want_short > src_short and allow_upscale:
        upscaled = True

    if is_vertical:
        out_w = max(360, (want_short // 2) * 2)
        out_h = max(640, (int(round(out_w * 16 / 9)) // 2) * 2)
    else:
        out_h = max(360, (want_short // 2) * 2)
        out_w = max(640, (int(round(out_h * 16 / 9)) // 2) * 2)

    fps_converted = False
    if target_fps == "60":
        if src_fps >= 55.0:
            out_fps = 60.0
        elif allow_fps_conversion:
            out_fps = 60.0
            fps_converted = True
        else:
            out_fps = round(src_fps, 2)
    elif target_fps == "30":
        out_fps = 30.0
        if abs(src_fps - 30.0) > 4.0:
            fps_converted = True
    else:
        out_fps = round(src_fps, 2) if src_fps > 0 else 30.0

    return out_w, out_h, out_fps, upscaled, fps_converted


def _run_ffmpeg(cmd: List[str], timeout: int = 600) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = proc.stderr[-500:] if proc.stderr else "unknown ffmpeg error"
        raise RuntimeError(f"FFmpeg failed: {tail}")


def _choose_transition_fade(prev_clip: Dict[str, Any], next_clip: Dict[str, Any]) -> Tuple[float, float]:
    """
    Match Wanwan's jump direction, screen position, movement, and environment between separate clips.
    Returns (fade_duration_sec, continuity_score):
    - Higher visual continuity -> brisk, clean 0.22s fade
    - Larger scene/position/direction shift -> smoother 0.42s fade
    Never reuses source frames and never applied inside a continuous merged fight.
    """
    sim = compute_signature_similarity(
        prev_clip.get("exit_signature") or {},
        next_clip.get("entry_signature") or {},
    )
    fade_dur = round(0.42 - (sim * 0.20), 2)
    return max(0.20, min(0.45, fade_dur)), sim


def _render_segment(
    src_path: Path,
    out_path: Path,
    start: float,
    end: float,
    out_w: int,
    out_h: int,
    out_fps: float,
    has_src_audio: bool,
    fade_in_dur: float,
    fade_out_dur: float,
    keep_audio: bool = True,
) -> Path:
    """
    Render a single continuous chronological clip sequentially (low RAM for Termux).
    - Transitions (fade-in/fade-out + matching audio fades) are applied ONLY at clip boundaries.
    - Never reuses source frames, no freeze frames, no artificial FX.
    - Preserves synchronized original gameplay audio.
    """
    dur = max(0.2, end - start)
    f_in = min(fade_in_dur, dur * 0.25) if fade_in_dur > 0 else 0.0
    f_out = min(fade_out_dur, dur * 0.25) if fade_out_dur > 0 else 0.0

    vf_parts: List[str] = []
    if out_h > out_w:
        vf_parts.append(f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h}")
    else:
        vf_parts.append(
            f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,"
            f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:black"
        )
    if f_in > 0:
        vf_parts.append(f"fade=t=in:st=0:d={f_in:.3f}")
    if f_out > 0:
        vf_parts.append(f"fade=t=out:st={max(0.0, dur - f_out):.3f}:d={f_out:.3f}")
    vf_parts.append(f"fps={out_fps}")
    vf_parts.append("format=yuv420p")
    vf_str = ",".join(vf_parts)

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.3f}",
        "-i", str(src_path),
        "-t", f"{dur:.3f}",
    ]

    if has_src_audio and keep_audio:
        af_parts = ["aresample=async=1:first_pts=0"]
        if f_in > 0:
            af_parts.append(f"afade=t=in:st=0:d={f_in:.3f}")
        if f_out > 0:
            af_parts.append(f"afade=t=out:st={max(0.0, dur - f_out):.3f}:d={f_out:.3f}")
        cmd += [
            "-vf", vf_str,
            "-af", ",".join(af_parts),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-threads", "2",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            str(out_path),
        ]
    else:
        cmd += [
            "-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", vf_str,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-threads", "2",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
            "-shortest",
            "-movflags", "+faststart",
            str(out_path),
        ]

    _run_ffmpeg(cmd)
    return out_path


CROSS_DISSOLVE_SEC = 1.0


def build_cross_dissolve_filter_complex(
    durations: List[float],
    transition_sec: float = CROSS_DISSOLVE_SEC,
) -> Tuple[str, str, str, float, List[float]]:
    """
    Build an FFmpeg filter_complex string for genuine overlapping Cross Dissolve
    (`xfade=transition=fade`) + matching audio crossfade (`acrossfade`) across N clips.
    Returns (filter_complex, final_v_label, final_a_label, expected_duration, transition_durations).
    """
    n = len(durations)
    if n < 2:
        raise ValueError("Cross dissolve requires at least 2 clips.")

    parts: List[str] = []
    for i in range(n):
        parts.append(f"[{i}:v]settb=AVTB,setpts=PTS-STARTPTS[v{i}in]")
        parts.append(f"[{i}:a]asetpts=PTS-STARTPTS[a{i}in]")

    running_dur = float(durations[0])
    v_prev = "v0in"
    a_prev = "a0in"
    t_durs: List[float] = []

    for i in range(1, n):
        d_next = float(durations[i])
        # Use exact transition_sec (1.0s) for normal clips; clamp safely only for very short clips (<2.5s)
        t_dur = round(min(float(transition_sec), running_dur * 0.4, d_next * 0.4), 3)
        t_dur = max(0.05, t_dur)
        offset = max(0.0, round(running_dur - t_dur, 3))
        v_out = f"vx{i}"
        a_out = f"ax{i}"
        parts.append(f"[{v_prev}][v{i}in]xfade=transition=fade:duration={t_dur:.3f}:offset={offset:.3f}[{v_out}]")
        parts.append(f"[{a_prev}][a{i}in]acrossfade=d={t_dur:.3f}:c1=tri:c2=tri[{a_out}]")
        v_prev = v_out
        a_prev = a_out
        running_dur = round(running_dur + d_next - t_dur, 3)
        t_durs.append(t_dur)

    return ";".join(parts), v_prev, a_prev, running_dur, t_durs


def merge_segments_with_cross_dissolve(
    segment_paths: List[Path],
    out_file: Path,
    out_fps: float = 30.0,
    transition_sec: float = CROSS_DISSOLVE_SEC,
) -> Dict[str, Any]:
    """
    Merge 2+ pre-rendered segments using genuine 1.0-second Cross Dissolve (xfade + acrossfade).
    """
    if len(segment_paths) == 1:
        shutil.copy2(segment_paths[0], out_file)
        dur = float(probe_video(segment_paths[0]).get("duration") or 0.0)
        return {"expected_duration": dur, "transition_durations": [], "filter_complex": ""}

    durations = [max(0.2, float(probe_video(p).get("duration") or 0.2)) for p in segment_paths]
    fc, v_label, a_label, expected_dur, t_durs = build_cross_dissolve_filter_complex(
        durations, transition_sec=transition_sec
    )

    cmd: List[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for p in segment_paths:
        cmd += ["-i", str(p)]
    cmd += [
        "-filter_complex", fc,
        "-map", f"[{v_label}]",
        "-map", f"[{a_label}]",
        "-r", f"{out_fps}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-threads", "2",
        "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
        "-movflags", "+faststart",
        str(out_file),
    ]
    _run_ffmpeg(cmd)
    return {
        "expected_duration": expected_dur,
        "transition_durations": t_durs,
        "filter_complex": fc,
    }


def render_export(
    video_id: str,
    src_path: Path,
    metadata: Dict[str, Any],
    timeline: List[Dict[str, Any]],
    settings: Dict[str, Any],
    export_req: Dict[str, Any],
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> Dict[str, Any]:
    """
    Merge approved chronological clips into one final MP4.
    - Re-validates chronology & zero repeated frames before rendering.
    - Applies genuine 1.0-second Cross Dissolve (xfade + acrossfade) between consecutive clips.
    - Sequential low-memory rendering with temp file cleanup.
    """
    def report(pct: int, stage: str, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, stage, msg)

    duration = float(metadata.get("duration") or 0.0)
    merge_gap = float(settings.get("merge_gap_seconds", 10.0))
    consolidated = consolidate_clips(timeline, duration, merge_gap_sec=merge_gap)
    active = [c for c in consolidated if c.get("enabled", True)]

    if not active:
        raise ValueError("No approved active clips to export.")
    if find_main_overlaps(active):
        raise ValueError("Cannot export: overlapping duplicate frames detected.")

    preset = export_req.get("preset", "youtube_16_9")
    out_w, out_h, out_fps, upscaled, fps_converted = _compute_output_dims(
        int(metadata.get("width") or 1280),
        int(metadata.get("height") or 720),
        float(metadata.get("fps") or 30.0),
        preset,
        export_req.get("target_resolution", "source"),
        export_req.get("target_fps", "source"),
        bool(export_req.get("allow_upscale", False)),
        bool(export_req.get("allow_fps_conversion", False)),
    )

    has_src_audio = bool(metadata.get("has_audio", False))
    keep_audio = bool(settings.get("keep_original_audio", True))

    export_id = str(uuid.uuid4())[:10]
    work_dir = CHUNK_DIR / f"exp_{export_id}"
    work_dir.mkdir(parents=True, exist_ok=True)

    n = len(active)
    transition_scores: List[float] = []
    for i in range(n - 1):
        _, sim = _choose_transition_fade(active[i], active[i + 1])
        transition_scores.append(sim)

    segment_paths: List[Path] = []
    try:
        for i, clip in enumerate(active):
            pct = 10 + int((i / max(1, n)) * 72)
            report(pct, f"Rendering clip {clip['index']}/{n}", f"{clip['source_start']:.2f}s–{clip['source_end']:.2f}s")
            seg_path = work_dir / f"seg_{i:04d}.mp4"
            # Render clean clips without fade-to-black; 1.0s Cross Dissolve is applied during merge
            _render_segment(
                src_path=src_path,
                out_path=seg_path,
                start=float(clip["source_start"]),
                end=float(clip["source_end"]),
                out_w=out_w,
                out_h=out_h,
                out_fps=out_fps,
                has_src_audio=has_src_audio,
                fade_in_dur=0.0,
                fade_out_dur=0.0,
                keep_audio=keep_audio,
            )
            segment_paths.append(seg_path)

        report(86, "Merging clips", f"Applying 1.0s Cross Dissolve across {len(segment_paths)} chronological clip(s)...")
        out_file = EXPORT_DIR / f"{video_id}_{export_id}_{preset}.mp4"
        merge_segments_with_cross_dissolve(
            segment_paths=segment_paths,
            out_file=out_file,
            out_fps=out_fps,
            transition_sec=CROSS_DISSOLVE_SEC,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    report(95, "Verifying output", "Probing final MP4 and running QC...")
    out_meta = probe_video(out_file)
    qc_report = run_quality_control(active, metadata, settings)

    return {
        "id": export_id,
        "video_id": video_id,
        "preset": preset,
        "label": "Wanwan Match Edit (16:9)" if preset == "youtube_16_9" else "Wanwan Match Edit (9:16)",
        "file_path": str(out_file),
        "download_url": f"/api/exports/{export_id}/download",
        "width": int(out_meta.get("width") or out_w),
        "height": int(out_meta.get("height") or out_h),
        "fps": float(out_meta.get("fps") or out_fps),
        "duration": float(out_meta.get("duration") or 0.0),
        "file_size_bytes": out_file.stat().st_size,
        "upscaled": upscaled,
        "fps_converted": fps_converted,
        "transition_continuity_scores": transition_scores,
        "qc_report": qc_report,
    }
