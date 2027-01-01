from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import db
from .analyzer import cache_path_for_video, load_cached_samples
from .config import (
    BASE_DIR,
    MAX_UPLOAD_BYTES,
    SUPPORTED_EXTENSIONS,
    THUMB_DIR,
    UPLOAD_DIR,
    probe_capabilities,
)
from .jobs import ensure_analysis_dispatched, recover_pending_jobs, submit_analysis_job, submit_export_job
from .models import (
    ApprovePreviewsRequest,
    ClipCorrectionRequest,
    EditSettings,
    ExportRequest,
    TimelineUpdateRequest,
)
from .ocr_engine import reset_default_matcher
from .portrait_matcher import (
    ASSIST_PORTRAIT_ROI,
    KILLER_PORTRAIT_ROI,
    delete_reference_template,
    list_reference_templates,
    save_reference_template_bytes,
    save_reference_template_from_video,
)
from .qc import run_quality_control
from .timeline import apply_selective_correction, consolidate_clips
from .video_utils import probe_video
from .wanwan_knowledge import get_wanwan_knowledge

app = FastAPI(title="MLBB Wanwan POV AI Auto Editor", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    db.init_db()
    recover_pending_jobs()


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "mlbb-wanwan-pov-editor"}


@app.get("/api/capabilities")
def capabilities() -> Dict[str, Any]:
    return probe_capabilities()


@app.get("/api/knowledge/wanwan")
def wanwan_knowledge() -> Dict[str, Any]:
    return get_wanwan_knowledge()


@app.get("/api/calibration/templates")
def get_calibration_templates() -> Dict[str, Any]:
    return {
        "templates": list_reference_templates(),
        "killer_roi": KILLER_PORTRAIT_ROI,
        "assist_roi": ASSIST_PORTRAIT_ROI,
    }


@app.post("/api/calibration/templates/upload")
async def upload_calibration_template(
    file: UploadFile = File(...),
    label: str = Form("wanwan"),
) -> Dict[str, Any]:
    raw = await file.read()
    try:
        saved = save_reference_template_bytes(raw, label=label)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    reset_default_matcher()
    return {"saved": saved, "templates": list_reference_templates()}


@app.post("/api/calibration/templates/from-video")
def calibrate_template_from_video(body: Dict[str, Any]) -> Dict[str, Any]:
    video_id = str(body.get("video_id") or "")
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    ts = float(body.get("timestamp_sec") or 0.0)
    region = str(body.get("region") or "killer")
    label = str(body.get("label") or f"wanwan_{region}")
    custom_box = body.get("custom_box")
    box_tuple = tuple(float(x) for x in custom_box) if isinstance(custom_box, list) and len(custom_box) == 4 else None
    try:
        saved = save_reference_template_from_video(
            Path(v["stored_path"]),
            timestamp_sec=ts,
            region=region,
            label=label,
            custom_box=box_tuple,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    reset_default_matcher()
    return {"saved": saved, "templates": list_reference_templates()}


@app.delete("/api/calibration/templates/{filename}")
def remove_calibration_template(filename: str) -> Dict[str, Any]:
    if not delete_reference_template(filename):
        raise HTTPException(status_code=404, detail="Template not found.")
    reset_default_matcher()
    return {"deleted": filename, "templates": list_reference_templates()}


@app.post("/api/videos/upload")
async def upload_video(
    file: UploadFile = File(...),
    auto_analyze: bool = Form(False),
) -> Dict[str, Any]:
    orig_name = file.filename or "wanwan_match.mp4"
    ext = Path(orig_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext or 'unknown'}'. Upload MP4, MOV, or MKV.",
        )

    video_id = uuid.uuid4().hex[:10]
    stored_path = UPLOAD_DIR / f"{video_id}{ext}"
    total_bytes = 0
    try:
        with open(stored_path, "wb") as out:
            while chunk := await file.read(2 * 1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds max upload limit ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
                    )
                out.write(chunk)
        if total_bytes < 1024:
            raise ValueError("Uploaded file is empty or corrupted.")
        metadata = probe_video(stored_path)
        metadata["detected_hero"] = "Wanwan"
    except HTTPException:
        stored_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid video file: {exc}")

    settings = EditSettings().model_dump()
    db.insert_video(video_id, orig_name, str(stored_path), ext, metadata, settings)

    job_id = None
    if auto_analyze:
        job_id = submit_analysis_job(video_id)

    return {
        "video_id": video_id,
        "filename": orig_name,
        "metadata": metadata,
        "settings": settings,
        "job_id": job_id,
        "stream_url": f"/api/videos/{video_id}/stream",
    }


@app.get("/api/videos")
def list_videos() -> Dict[str, Any]:
    return {"videos": db.list_videos()}


@app.get("/api/videos/{video_id}")
def get_video_detail(video_id: str) -> Dict[str, Any]:
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    timeline = db.get_timeline(video_id)
    jobs = db.list_jobs_for_video(video_id)
    exports = db.list_exports(video_id)
    qc = run_quality_control(timeline, v["metadata"], v["settings"]) if timeline else None
    v["stream_url"] = f"/api/videos/{video_id}/stream"
    v["latest_job"] = jobs[0] if jobs else None
    return {
        "video": v,
        "timeline": timeline,
        "jobs": jobs,
        "exports": exports,
        "qc_report": qc,
    }


@app.delete("/api/videos/{video_id}")
def delete_video(video_id: str) -> Dict[str, Any]:
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    p = Path(v["stored_path"])
    if p.exists():
        p.unlink(missing_ok=True)
    cache_path_for_video(video_id).unlink(missing_ok=True)
    for exp in db.list_exports(video_id):
        ep = Path(exp["file_path"])
        if ep.exists():
            ep.unlink(missing_ok=True)
    for thumb in THUMB_DIR.glob(f"{video_id}_*.jpg"):
        thumb.unlink(missing_ok=True)
    db.delete_video(video_id)
    return {"deleted": video_id}


@app.post("/api/videos/{video_id}/analyze")
def trigger_analyze(video_id: str) -> Dict[str, Any]:
    if not db.get_video(video_id):
        raise HTTPException(status_code=404, detail="Video not found.")
    for j in db.list_jobs_for_video(video_id):
        if j.get("job_type") == "analysis" and j.get("status") in ("queued", "running"):
            ensure_analysis_dispatched(j["id"], video_id)
            return {"job_id": j["id"], "video_id": video_id, "already_running": True}
    job_id = submit_analysis_job(video_id)
    return {"job_id": job_id, "video_id": video_id, "already_running": False}


@app.post("/api/videos/{video_id}/clips/{clip_id}/correct")
def correct_clip(video_id: str, clip_id: str, body: ClipCorrectionRequest) -> Dict[str, Any]:
    """
    Selective clip correction:
    - Reprocesses only the selected clip and directly affected neighboring clips.
    - Preserves unrelated clips and cached analysis.
    - Reapplies consolidation, strict chronological order, and duplicate validation.
    """
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    timeline = db.get_timeline(video_id)
    duration = float(v["metadata"].get("duration") or 0.0)
    merge_gap = float(v["settings"].get("merge_gap_seconds", 10.0))
    cached = load_cached_samples(video_id)

    try:
        res = apply_selective_correction(
            clips=timeline,
            clip_id=clip_id,
            action=body.action,
            comment=body.comment,
            cached_samples=cached,
            duration=duration,
            merge_gap_sec=merge_gap,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    new_timeline = res["clips"]
    db.save_timeline(video_id, new_timeline)

    # Reset approval when clips are modified so user reviews before export
    settings = dict(v["settings"])
    if body.action in ("regenerate", "remove", "restore"):
        settings["previews_approved"] = False
        db.update_video(video_id, settings=settings)

    qc = run_quality_control(new_timeline, v["metadata"], settings)
    return {
        "timeline": new_timeline,
        "reprocessed_clip_ids": res["reprocessed_clip_ids"],
        "no_fights_found": bool(res.get("no_fights_found", False)),
        "message": res.get("message", ""),
        "previews_approved": settings.get("previews_approved", False),
        "qc_report": qc,
    }


@app.post("/api/videos/{video_id}/approve")
def approve_previews(video_id: str, body: ApprovePreviewsRequest) -> Dict[str, Any]:
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    settings = dict(v["settings"])
    settings["previews_approved"] = bool(body.approved)
    db.update_video(video_id, settings=settings)
    return {"video_id": video_id, "previews_approved": settings["previews_approved"]}


@app.put("/api/videos/{video_id}/timeline")
def save_timeline(video_id: str, body: TimelineUpdateRequest) -> Dict[str, Any]:
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    s_dict = body.settings.model_dump() if body.settings else v["settings"]
    if body.settings:
        db.update_video(video_id, settings=s_dict)
    duration = float(v["metadata"].get("duration") or 0.0)
    merge_gap = float(s_dict.get("merge_gap_seconds", 10.0))
    clips = consolidate_clips([c.model_dump() for c in body.clips], duration, merge_gap_sec=merge_gap)
    db.save_timeline(video_id, clips)
    qc = run_quality_control(clips, v["metadata"], s_dict)
    return {"timeline": clips, "qc_report": qc}


@app.post("/api/videos/{video_id}/qc")
def check_qc(video_id: str) -> Dict[str, Any]:
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    qc = run_quality_control(db.get_timeline(video_id), v["metadata"], v["settings"])
    return {"qc_report": qc}


@app.post("/api/exports")
def start_export(req: ExportRequest) -> Dict[str, Any]:
    v = db.get_video(req.video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    settings = req.settings.model_dump() if req.settings else v["settings"]
    if not settings.get("previews_approved", False):
        raise HTTPException(
            status_code=400,
            detail="Please review and approve the numbered previews before exporting.",
        )
    if req.settings:
        db.update_video(req.video_id, settings=settings)
    job_id = submit_export_job(req.video_id, req.model_dump())
    return {"job_id": job_id, "video_id": req.video_id, "preset": req.preset}


@app.get("/api/exports")
def list_all_exports(video_id: Optional[str] = None) -> Dict[str, Any]:
    return {"exports": db.list_exports(video_id)}


@app.get("/api/exports/{export_id}/download")
def download_export(export_id: str):
    exp = db.get_export(export_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Export not found.")
    path = Path(exp["file_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Export file missing from disk.")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    j = db.get_job(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="Job not found.")
    return j


@app.get("/api/videos/{video_id}/stream")
def stream_video(video_id: str, request: Request):
    """HTTP Range streaming so mobile browsers can scrub smoothly."""
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    path = Path(v["stored_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Source video missing.")

    file_size = path.stat().st_size
    range_header = request.headers.get("range")
    mime_map = {".mp4": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska"}
    media_type = mime_map.get(path.suffix.lower(), "video/mp4")

    if not range_header:
        return FileResponse(path, media_type=media_type)

    start = 0
    end = file_size - 1
    try:
        if file_size <= 0:
            raise ValueError()
        unit, spec = range_header.strip().split("=", 1)
        if unit != "bytes" or "," in spec:
            raise ValueError()
        first, last = spec.split("-", 1)

        if first:
            start = int(first)
            if start < 0 or start >= file_size:
                raise ValueError()
            if last:
                end = min(int(last), file_size - 1)
        else:
            suffix = int(last)
            if suffix <= 0:
                raise ValueError()
            start = max(file_size - suffix, 0)

        if end < start:
            raise ValueError()
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=416,
            detail="Invalid byte range",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    chunk_size = end - start + 1

    def iter_file():
        with open(path, "rb") as f:
            f.seek(start)
            remaining = chunk_size
            while remaining > 0:
                data = f.read(min(65536, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_size),
    }
    return StreamingResponse(iter_file(), status_code=206, headers=headers, media_type=media_type)


# Serve built React frontend in production if dist/ exists
_DIST_DIR = BASE_DIR / "frontend" / "dist"
if _DIST_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(_DIST_DIR / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        candidate = _DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_DIST_DIR / "index.html")
