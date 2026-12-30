from __future__ import annotations

import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict

from . import db
from .analyzer import analyze_video_full
from .editor import render_export
from .qc import run_quality_control
from .timeline import generate_story_timeline

_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mlbb-worker")


def submit_analysis_job(video_id: str) -> str:
    job_id = str(uuid.uuid4())[:10]
    db.create_job(job_id, video_id, "analysis", stage="Queued", message="Waiting for analysis worker...")
    db.update_video(video_id, status="analyzing")
    _EXECUTOR.submit(_run_analysis, job_id, video_id)
    return job_id


def _run_analysis(job_id: str, video_id: str) -> None:
    try:
        video = db.get_video(video_id)
        if not video:
            raise ValueError("Video record not found.")

        def cb(pct: int, stage: str, msg: str) -> None:
            db.update_job(job_id, status="running", progress=pct, stage=stage, message=msg)

        db.update_job(job_id, status="running", progress=2, stage="Starting", message="Initializing AI analysis pipeline...")
        result = analyze_video_full(video_id, Path(video["stored_path"]), video["settings"], cb)

        db.replace_highlights(video_id, result["highlights"])
        timeline = generate_story_timeline(result["highlights"], result["metadata"], video["settings"])
        db.save_timeline(video_id, timeline)
        qc_report = run_quality_control(result["highlights"], timeline, result["metadata"], video["settings"])

        summary = {**result["summary"], "qc_preview": qc_report}
        db.update_video(
            video_id,
            status="ready",
            metadata=result["metadata"],
            analysis_summary=summary,
        )
        db.update_job(
            job_id,
            status="completed",
            progress=100,
            stage="Analysis complete",
            message=f"Found {len(result['highlights'])} highlights and generated a {len(timeline)}-clip story timeline.",
            result={
                "highlight_count": len(result["highlights"]),
                "timeline_count": len(timeline),
                "detected_hero": result["metadata"].get("detected_hero"),
                "suggested_profile": result["metadata"].get("suggested_profile"),
                "qc_score": qc_report["overall_score"],
            },
        )
    except Exception as exc:
        traceback.print_exc()
        db.update_video(video_id, status="error")
        db.update_job(job_id, status="failed", progress=0, stage="Failed", message=str(exc), error=str(exc))


def submit_export_job(video_id: str, export_req: Dict[str, Any]) -> str:
    job_id = str(uuid.uuid4())[:10]
    db.create_job(job_id, video_id, "export", stage="Queued", message="Preparing FFmpeg render pipeline...")
    _EXECUTOR.submit(_run_export, job_id, video_id, export_req)
    return job_id


def _run_export(job_id: str, video_id: str, export_req: Dict[str, Any]) -> None:
    try:
        video = db.get_video(video_id)
        if not video:
            raise ValueError("Video record not found.")
        highlights = db.get_highlights(video_id)
        timeline = db.get_timeline(video_id)
        settings = export_req.get("settings") or video["settings"]
        if not timeline:
            timeline = generate_story_timeline(highlights, video["metadata"], settings)
            db.save_timeline(video_id, timeline)

        def cb(pct: int, stage: str, msg: str) -> None:
            db.update_job(job_id, status="running", progress=pct, stage=stage, message=msg)

        db.update_job(job_id, status="running", progress=5, stage="Preparing render", message="Configuring FFmpeg graph...")
        export_info = render_export(
            video_id, Path(video["stored_path"]), video["metadata"],
            highlights, timeline, settings, export_req, cb,
        )
        export_info["job_id"] = job_id
        db.insert_export(export_info)
        db.update_job(
            job_id,
            status="completed",
            progress=100,
            stage="Export complete",
            message=f"Rendered {export_info['label']} ({export_info['width']}x{export_info['height']} @ {export_info['fps']} FPS).",
            result={"export_id": export_info["id"], "download_url": export_info["download_url"], "qc_score": export_info["qc_report"]["overall_score"]},
        )
    except Exception as exc:
        traceback.print_exc()
        db.update_job(job_id, status="failed", progress=0, stage="Render failed", message=str(exc), error=str(exc))
