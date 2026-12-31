from __future__ import annotations

import logging
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Set

from . import db
from .analyzer import analyze_video_full
from .editor import render_export
from .qc import run_quality_control
from .timeline import consolidate_clips

logger = logging.getLogger("mlbb.jobs")

_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlbb-worker")
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_JOB_IDS: Set[str] = set()


def ensure_analysis_dispatched(job_id: str, video_id: str) -> bool:
    """
    Guarantee that an existing queued/running analysis job is actually scheduled on the worker
    without creating a duplicate job. Returns True if newly dispatched, False if already active.
    """
    with _ACTIVE_LOCK:
        if job_id in _ACTIVE_JOB_IDS:
            return False
        _ACTIVE_JOB_IDS.add(job_id)
    logger.info("Dispatching analysis job=%s video=%s", job_id, video_id)
    _EXECUTOR.submit(_run_analysis, job_id, video_id)
    return True


def recover_pending_jobs() -> int:
    """
    On server startup, recover any analysis jobs left in 'queued' or 'running' state in SQLite
    (e.g., after Termux restart or uvicorn reload) without creating duplicate jobs or deleting data.
    """
    pending = db.list_pending_analysis_jobs()
    recovered = 0
    for j in pending:
        job_id = j["id"]
        video_id = j["video_id"]
        if not db.get_video(video_id):
            db.update_job(job_id, status="failed", stage="Failed", message="Video record missing.", error="Video record missing.")
            continue
        db.update_job(
            job_id,
            status="queued",
            stage="Recovered",
            message="Resuming queued analysis after server startup...",
        )
        if ensure_analysis_dispatched(job_id, video_id):
            recovered += 1
    if recovered:
        logger.info("Recovered %d pending analysis job(s) on startup.", recovered)
    return recovered


def submit_analysis_job(video_id: str) -> str:
    job_id = str(uuid.uuid4())[:10]
    db.create_job(job_id, video_id, "analysis", stage="Queued", message="Waiting for analysis worker...")
    db.update_video(video_id, status="analyzing")
    ensure_analysis_dispatched(job_id, video_id)
    return job_id


def _run_analysis(job_id: str, video_id: str) -> None:
    try:
        video = db.get_video(video_id)
        if not video:
            raise ValueError("Video record not found.")

        def cb(pct: int, stage: str, msg: str) -> None:
            db.update_job(job_id, status="running", progress=pct, stage=stage, message=msg)

        logger.info("Starting analysis job=%s video=%s", job_id, video_id)
        db.update_job(job_id, status="running", progress=2, stage="Starting", message="Initializing Wanwan POV analysis...")
        result = analyze_video_full(video_id, Path(video["stored_path"]), video["settings"], cb)

        merge_gap = float(video["settings"].get("merge_gap_seconds", 10.0))
        timeline = consolidate_clips(result["raw_clips"], float(result["metadata"].get("duration") or 0.0), merge_gap_sec=merge_gap)
        db.save_timeline(video_id, timeline)
        qc_report = run_quality_control(timeline, result["metadata"], video["settings"])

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
            message=f"Prepared {len(timeline)} numbered preview clip(s) for review.",
            result={
                "timeline_count": len(timeline),
                "detected_hero": "Wanwan",
                "qc_score": qc_report["overall_score"],
            },
        )
        logger.info("Completed analysis job=%s video=%s clips=%d", job_id, video_id, len(timeline))
    except Exception as exc:
        logger.exception("Analysis job=%s video=%s failed: %s", job_id, video_id, exc)
        traceback.print_exc()
        db.update_video(video_id, status="error")
        db.update_job(job_id, status="failed", progress=0, stage="Failed", message=str(exc), error=str(exc))
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE_JOB_IDS.discard(job_id)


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
        timeline = db.get_timeline(video_id)
        settings = export_req.get("settings") or video["settings"]
        if not timeline:
            raise ValueError("No timeline clips available for export.")

        def cb(pct: int, stage: str, msg: str) -> None:
            db.update_job(job_id, status="running", progress=pct, stage=stage, message=msg)

        db.update_job(job_id, status="running", progress=5, stage="Preparing render", message="Validating chronological clips...")
        export_info = render_export(
            video_id, Path(video["stored_path"]), video["metadata"],
            timeline, settings, export_req, cb,
        )
        export_info["job_id"] = job_id
        db.insert_export(export_info)
        db.update_job(
            job_id,
            status="completed",
            progress=100,
            stage="Export complete",
            message=f"Rendered {export_info['label']} ({export_info['width']}x{export_info['height']} @ {export_info['fps']} FPS).",
            result={
                "export_id": export_info["id"],
                "download_url": export_info["download_url"],
                "qc_score": export_info["qc_report"]["overall_score"],
            },
        )
    except Exception as exc:
        logger.exception("Export job=%s video=%s failed: %s", job_id, video_id, exc)
        traceback.print_exc()
        db.update_job(job_id, status="failed", progress=0, stage="Render failed", message=str(exc), error=str(exc))
