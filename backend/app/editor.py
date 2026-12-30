from __future__ import annotations

import shutil
import subprocess
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from .config import BGM_DIR, CHUNK_DIR, EXPORT_DIR, FONT_PATH
from .qc import run_quality_control
from .sfx import ensure_sfx_assets
from .video_utils import probe_video


def _esc_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
        .replace(",", "\\,")
    )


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
    """
    Compute honest target resolution and FPS.
    Never upscales or claims 60 FPS unless explicitly opted in.
    """
    is_vertical = preset == "shorts_9_16"

    # Decide nominal height
    if target_resolution == "720p":
        want_short = 720
    elif target_resolution == "1080p":
        want_short = 1080
    else:
        want_short = min(src_w, src_h) if (src_w and src_h) else 720

    src_short = min(src_w, src_h) if (src_w and src_h) else 720
    upscaled = False

    if want_short > src_short and not allow_upscale:
        # Cap at native source size so we never silently upscale
        want_short = src_short
    elif want_short > src_short and allow_upscale:
        upscaled = True

    # Ensure even dimensions for H.264 yuv420p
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


def _run_ffmpeg(cmd: List[str], timeout: int = 300) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = proc.stderr[-500:] if proc.stderr else "unknown ffmpeg error"
        raise RuntimeError(f"FFmpeg failed: {tail}")


def _render_single_segment(
    src_path: Path,
    out_path: Path,
    start: float,
    end: float,
    out_w: int,
    out_h: int,
    out_fps: float,
    has_src_audio: bool,
    clip: Dict[str, Any],
    settings: Dict[str, Any],
    is_replay: bool = False,
    sfx_assets: Dict[str, Path] | None = None,
) -> Path:
    dur = max(0.8, end - start)
    vf_parts: List[str] = []

    # Base scale + pad (or center crop for 9:16 vertical Shorts)
    if out_h > out_w:
        vf_parts.append(f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,crop={out_w}:{out_h}")
    else:
        vf_parts.append(f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:black")

    # Zoom-in / out (smooth dynamic crop)
    if clip.get("zoom") and settings.get("enable_zoom", True) and not is_replay:
        zf = max(1.06, min(1.32, float(clip.get("zoom_factor", 1.18))))
        zw = (int(out_w * zf) // 2) * 2
        zh = (int(out_h * zf) // 2) * 2
        vf_parts.append(f"scale={zw}:{zh}")
        if clip.get("shake") and settings.get("enable_shake_flash", True):
            vf_parts.append(f"crop={out_w}:{out_h}:'(iw-ow)/2+6*sin(t*38)':'(ih-oh)/2+5*cos(t*42)'")
        else:
            vf_parts.append(f"crop={out_w}:{out_h}")

    # Slow motion
    speed = 1.0
    if is_replay:
        speed = 0.72
    elif clip.get("slow_mo") and settings.get("enable_slow_mo", True):
        speed = max(0.5, min(0.9, float(clip.get("slow_mo_factor", 0.65))))

    eff_dur = dur / speed
    if speed < 0.99:
        vf_parts.append(f"setpts={1.0 / speed:.3f}*PTS")

    # Subtle flash fade on entry
    if clip.get("flash") and settings.get("enable_shake_flash", True) and not is_replay:
        vf_parts.append("eq=brightness='if(lt(t,0.18),0.28*(1-t/0.18),0)':eval=frame")

    # Freeze frame at end of clip
    if clip.get("freeze_frame") and settings.get("enable_freeze_frame", True) and not is_replay:
        vf_parts.append("tpad=stop_mode=clone:stop_duration=0.45")
        eff_dur += 0.45

    # Transitions (clean short fade in/out to avoid harsh cuts)
    if clip.get("transition", "fade") in ("fade", "flash", "zoom"):
        fade_d = min(0.28, eff_dur * 0.15)
        vf_parts.append(f"fade=t=in:st=0:d={fade_d:.2f},fade=t=out:st={max(0.0, eff_dur - fade_d):.2f}:d={fade_d:.2f}")

    # Event title overlay
    overlay_text = "INSTANT REPLAY" if is_replay else (clip.get("overlay_text") or "")
    if overlay_text and settings.get("enable_overlays", True):
        font_sz = max(20, int(out_h * (0.042 if out_h > out_w else 0.052)))
        y_pos = int(out_h * (0.14 if out_h > out_w else 0.10))
        safe = _esc_drawtext(overlay_text[:40])
        vf_parts.append(
            f"drawtext=fontfile='{FONT_PATH}':text='{safe}':fontsize={font_sz}:fontcolor=white:"
            f"box=1:boxcolor=0x0c0f14@0.72:boxborderw=14:x=(w-text_w)/2:y={y_pos}:"
            f"enable='between(t,0.15,{min(eff_dur, 2.8):.2f})'"
        )

    vf_parts.append(f"fps={out_fps}")
    vf_parts.append("format=yuv420p")
    vf_chain = ",".join(vf_parts)

    # Audio chain with micro-fades & optional SFX overlay
    sfx_key = "chime" if is_replay else (clip.get("sfx") or "none")
    sfx_path = sfx_assets.get(sfx_key) if (sfx_assets and settings.get("enable_sfx", True)) else None
    keep_orig = bool(settings.get("keep_original_audio", True))
    orig_vol = float(settings.get("original_audio_volume", 1.0)) if keep_orig else 0.0
    sfx_vol = float(settings.get("sfx_volume", 0.75))

    cmd = ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", str(src_path)]

    if has_src_audio:
        if sfx_path and sfx_path.exists():
            cmd += ["-i", str(sfx_path)]
            atempo = f"atempo={speed:.3f}," if speed < 0.99 else ""
            af = (
                f"[0:a]{atempo}volume={orig_vol:.2f},afade=t=in:st=0:d=0.12,"
                f"afade=t=out:st={max(0.0, eff_dur - 0.18):.2f}:d=0.18,apad=whole_dur={eff_dur:.2f}[a0];"
                f"[1:a]volume={sfx_vol:.2f},adelay=120|120[a1];"
                f"[a0][a1]amix=inputs=2:duration=first:dropout_transition=0[aout]"
            )
            cmd += ["-filter_complex", f"[0:v]{vf_chain}[vout];{af}", "-map", "[vout]", "-map", "[aout]"]
        else:
            atempo = f"atempo={speed:.3f}," if speed < 0.99 else ""
            af = (
                f"{atempo}volume={orig_vol:.2f},afade=t=in:st=0:d=0.12,"
                f"afade=t=out:st={max(0.0, eff_dur - 0.18):.2f}:d=0.18,apad=whole_dur={eff_dur:.2f}"
            )
            cmd += ["-vf", vf_chain, "-af", af, "-map", "0:v:0", "-map", "0:a:0"]
    else:
        if sfx_path and sfx_path.exists():
            cmd += ["-i", str(sfx_path)]
            af = f"[1:a]volume={sfx_vol:.2f},apad=whole_dur={eff_dur:.2f}[aout]"
            cmd += ["-filter_complex", f"[0:v]{vf_chain}[vout];{af}", "-map", "[vout]", "-map", "[aout]"]
        else:
            cmd += ["-f", "lavfi", "-t", f"{eff_dur:.2f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]
            cmd += ["-vf", vf_chain, "-map", "0:v:0", "-map", "1:a:0"]

    cmd += [
        "-t", f"{eff_dur:.2f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
        "-movflags", "+faststart",
        str(out_path),
    ]
    _run_ffmpeg(cmd, timeout=240)
    return out_path


def _concat_segments(segments: List[Path], out_path: Path, bgm_path: Path | None, bgm_volume: float) -> None:
    list_file = out_path.with_suffix(".concat.txt")
    list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in segments), encoding="utf-8")
    try:
        if bgm_path and bgm_path.exists() and bgm_volume > 0.01:
            tmp_concat = out_path.with_suffix(".nomusic.mp4")
            _run_ffmpeg(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(tmp_concat)])
            # Mix looped BGM underneath original gameplay + SFX audio
            _run_ffmpeg([
                "ffmpeg", "-y",
                "-i", str(tmp_concat),
                "-stream_loop", "-1", "-i", str(bgm_path),
                "-filter_complex",
                f"[1:a]volume={bgm_volume:.2f}[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest",
                "-movflags", "+faststart",
                str(out_path),
            ])
            tmp_concat.unlink(missing_ok=True)
        else:
            _run_ffmpeg([
                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                "-i", str(list_file), "-c", "copy", "-movflags", "+faststart", str(out_path),
            ])
    finally:
        list_file.unlink(missing_ok=True)


PRESET_LABELS = {
    "youtube_16_9": "Full YouTube Video (16:9)",
    "shorts_9_16": "YouTube Shorts (9:16)",
    "individual_clips": "Individual Highlight Clips (ZIP)",
    "hook_compilation": "Best Hook Compilation",
    "savage_compilation": "Savage Compilation",
    "maniac_compilation": "Maniac Compilation",
    "wipeout_compilation": "Wipeout Compilation",
}


def render_export(
    video_id: str,
    src_path: Path,
    metadata: Dict[str, Any],
    highlights: List[Dict[str, Any]],
    timeline: List[Dict[str, Any]],
    settings: Dict[str, Any],
    export_req: Dict[str, Any],
    progress_cb: Callable[[int, str, str], None],
) -> Dict[str, Any]:
    preset = export_req.get("preset", "youtube_16_9")
    src_w = int(metadata.get("width") or 1280)
    src_h = int(metadata.get("height") or 720)
    src_fps = float(metadata.get("fps") or 30.0)
    has_audio = bool(metadata.get("has_audio", False))

    out_w, out_h, out_fps, upscaled, fps_converted = _compute_output_dims(
        src_w, src_h, src_fps,
        preset,
        export_req.get("target_resolution", "1080p"),
        export_req.get("target_fps", "source"),
        bool(export_req.get("allow_upscale", False)),
        bool(export_req.get("allow_fps_conversion", False)),
    )

    sfx_assets = ensure_sfx_assets()
    bgm_name = settings.get("bgm_filename")
    bgm_path = (BGM_DIR / Path(bgm_name).name) if bgm_name else None
    bgm_vol = float(settings.get("bgm_volume", 0.22))

    # Select clips based on preset
    enabled_clips = [c for c in timeline if c.get("enabled", True)]
    if export_req.get("highlight_id"):
        target_id = export_req["highlight_id"]
        chosen = [c for c in timeline if c.get("highlight_id") == target_id]
        if not chosen:
            hl = next((h for h in highlights if h["id"] == target_id), None)
            if hl:
                chosen = [{
                    "id": hl["id"], "highlight_id": hl["id"], "slot": "mid",
                    "label": hl["label"], "event_type": hl["event_type"],
                    "source_start": hl["start_time"], "source_end": hl["end_time"],
                    "peak_time": hl["peak_time"], "excitement_score": hl["excitement_score"],
                    "overlay_text": hl["label"].upper(), "sfx": "impact",
                    "transition": "fade", "zoom": settings.get("enable_zoom", True),
                    "zoom_factor": 1.16, "slow_mo": False, "instant_replay": False,
                    "freeze_frame": False, "flash": False, "shake": False,
                }]
        clips_to_render = chosen
    elif preset == "hook_compilation":
        clips_to_render = [c for c in enabled_clips if "hook" in c.get("event_type", "")]
    elif preset == "savage_compilation":
        clips_to_render = [c for c in enabled_clips if c.get("event_type") == "savage"]
    elif preset == "maniac_compilation":
        clips_to_render = [c for c in enabled_clips if c.get("event_type") == "maniac"]
    elif preset == "wipeout_compilation":
        clips_to_render = [c for c in enabled_clips if c.get("event_type") == "wipeout"]
    elif preset == "shorts_9_16":
        # Pick top moments up to ~55s for Shorts
        ranked = sorted(
            [c for c in enabled_clips if c["slot"] not in ("intro", "outro", "scoreboard")],
            key=lambda x: x.get("excitement_score", 50), reverse=True,
        )
        picked, total = [], 0.0
        for c in ranked:
            d = c["source_end"] - c["source_start"]
            if total + d <= 55.0 or not picked:
                picked.append(c)
                total += d
        clips_to_render = picked
    else:
        clips_to_render = enabled_clips

    if not clips_to_render:
        raise ValueError(
            f"No matching clips found for '{PRESET_LABELS.get(preset, preset)}'. "
            "Enable clips in the Timeline or choose a different export preset."
        )

    export_id = str(uuid.uuid4())[:10]
    work_dir = CHUNK_DIR / f"render_{export_id}"
    work_dir.mkdir(parents=True, exist_ok=True)
    segments: List[Path] = []

    try:
        total = len(clips_to_render)
        for i, clip in enumerate(clips_to_render):
            pct = 10 + int((i / max(1, total)) * 70)
            progress_cb(pct, f"Rendering clip {i + 1}/{total}", f"{clip['label']} ({clip['source_start']:.1f}s–{clip['source_end']:.1f}s)")
            seg_out = work_dir / f"seg_{i:03d}.mp4"
            _render_single_segment(
                src_path, seg_out,
                float(clip["source_start"]), float(clip["source_end"]),
                out_w, out_h, out_fps, has_audio, clip, settings,
                is_replay=False, sfx_assets=sfx_assets,
            )
            segments.append(seg_out)

            # Optional instant replay for top moments (skip for ZIP individual export to keep each clip atomic)
            if preset != "individual_clips" and clip.get("instant_replay") and settings.get("enable_replay", True):
                r_start = max(float(clip["source_start"]), float(clip["peak_time"]) - 1.5)
                r_end = min(float(clip["source_end"]), float(clip["peak_time"]) + 1.4)
                if r_end - r_start >= 1.0:
                    rep_out = work_dir / f"seg_{i:03d}_replay.mp4"
                    _render_single_segment(
                        src_path, rep_out, r_start, r_end,
                        out_w, out_h, out_fps, has_audio, clip, settings,
                        is_replay=True, sfx_assets=sfx_assets,
                    )
                    segments.append(rep_out)

        if preset == "individual_clips":
            progress_cb(86, "Packaging ZIP", f"Bundling {len(segments)} individual highlight clips...")
            out_file = EXPORT_DIR / f"mlbb_{video_id}_{export_id}_clips.zip"
            with zipfile.ZipFile(out_file, "w", zipfile.ZIP_DEFLATED) as zf:
                for idx, seg in enumerate(segments):
                    safe_lbl = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in clips_to_render[idx]["label"])[:28]
                    zf.write(seg, arcname=f"{idx + 1:02d}_{safe_lbl}.mp4")
            out_duration = sum(c["source_end"] - c["source_start"] for c in clips_to_render)
        else:
            progress_cb(84, "Assembling final video", "Concatenating clips and mixing optional background music...")
            out_file = EXPORT_DIR / f"mlbb_{video_id}_{export_id}_{preset}.mp4"
            _concat_segments(segments, out_file, bgm_path, bgm_vol)
            out_meta_probe = probe_video(out_file)
            out_duration = out_meta_probe["duration"]
            out_w = out_meta_probe["width"]
            out_h = out_meta_probe["height"]
            out_fps = out_meta_probe["fps"]

        progress_cb(94, "Running AI Quality Control", "Checking cuts, audio sync, duplicates & effect balance...")
        export_info = {
            "id": export_id,
            "video_id": video_id,
            "preset": preset,
            "label": PRESET_LABELS.get(preset, preset),
            "file_path": str(out_file),
            "download_url": f"/api/exports/{export_id}/download",
            "file_size_bytes": out_file.stat().st_size,
            "duration": round(out_duration, 2),
            "width": out_w,
            "height": out_h,
            "fps": out_fps,
            "source_fps": src_fps,
            "upscaled": upscaled,
            "fps_converted": fps_converted,
        }
        qc_report = run_quality_control(highlights, clips_to_render, metadata, settings, export_info)
        export_info["qc_report"] = qc_report
        progress_cb(100, "Complete", "Export ready for download.")
        return export_info
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
