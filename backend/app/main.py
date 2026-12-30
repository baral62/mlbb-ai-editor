from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import db
from .config import (
    BASE_DIR,
    BGM_DIR,
    MAX_UPLOAD_BYTES,
    SUPPORTED_BGM_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    THUMB_DIR,
    UPLOAD_DIR,
    probe_capabilities,
)
from .jobs import submit_analysis_job, submit_export_job
from .models import EditSettings, ExportRequest, HighlightPatchRequest, TimelineUpdateRequest
from .profiles import HERO_ROSTER, PROFILES
from .qc import run_quality_control
from .sfx import ensure_sfx_assets
from .timeline import generate_story_timeline
from .video_utils import probe_video

db.init_db()
ensure_sfx_assets()

app = FastAPI(title="MLBB AI Auto Editor API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": "mlbb-ai-auto-editor"}


@app.get("/api/capabilities")
def capabilities() -> Dict[str, Any]:
    return probe_capabilities()


@app.get("/api/profiles")
def get_profiles() -> Dict[str, Any]:
    return {"profiles": list(PROFILES.values()), "heroes": HERO_ROSTER}


@app.get("/api/bgm")
def list_bgm() -> Dict[str, Any]:
    files = sorted(p.name for p in BGM_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_BGM_EXTENSIONS)
    return {"files": files}


@app.post("/api/bgm/upload")
async def upload_bgm(file: UploadFile = File(...)) -> Dict[str, Any]:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_BGM_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format '{ext}'. Use MP3, WAV, M4A, OGG, or AAC.")
    safe_name = f"{uuid.uuid4().hex[:6]}_{Path(file.filename or 'bgm.mp3').name}"
    dest = BGM_DIR / safe_name
    size = 0
    with open(dest, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > 50 * 1024 * 1024:
                dest.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="BGM file exceeds 50 MB limit.")
            out.write(chunk)
    return {"filename": safe_name, "size_bytes": size}


@app.post("/api/videos/upload")
async def upload_video(
    file: UploadFile = File(...),
    mode: str = Form("automatic"),
    profile: str = Form("auto"),
    auto_analyze: bool = Form(True),
) -> Dict[str, Any]:
    orig_name = file.filename or "gameplay.mp4"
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
    except HTTPException:
        stored_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid video file: {exc}")

    settings = EditSettings(mode=mode, profile=profile).model_dump()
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
    highlights = db.get_highlights(video_id)
    timeline = db.get_timeline(video_id)
    jobs = db.list_jobs_for_video(video_id)
    exports = db.list_exports(video_id)
    qc = run_quality_control(highlights, timeline, v["metadata"], v["settings"]) if timeline else None
    v["stream_url"] = f"/api/videos/{video_id}/stream"
    return {
        "video": v,
        "highlights": highlights,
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
    job_id = submit_analysis_job(video_id)
    return {"job_id": job_id, "video_id": video_id}


@app.put("/api/videos/{video_id}/settings")
def update_settings(video_id: str, settings: EditSettings) -> Dict[str, Any]:
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    s_dict = settings.model_dump()
    db.update_video(video_id, settings=s_dict)
    return {"settings": s_dict}


@app.patch("/api/videos/{video_id}/highlights/{highlight_id}")
def update_highlight(video_id: str, highlight_id: str, patch: HighlightPatchRequest) -> Dict[str, Any]:
    updated = db.patch_highlight(video_id, highlight_id, patch.model_dump(exclude_unset=True))
    if not updated:
        raise HTTPException(status_code=404, detail="Highlight not found.")
    return {"highlight": updated}


@app.post("/api/videos/{video_id}/timeline/regenerate")
def regenerate_timeline(video_id: str, settings: Optional[EditSettings] = None) -> Dict[str, Any]:
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    s_dict = settings.model_dump() if settings else v["settings"]
    if settings:
        db.update_video(video_id, settings=s_dict)
    highlights = db.get_highlights(video_id)
    timeline = generate_story_timeline(highlights, v["metadata"], s_dict)
    db.save_timeline(video_id, timeline)
    qc = run_quality_control(highlights, timeline, v["metadata"], s_dict)
    return {"timeline": timeline, "qc_report": qc}


@app.put("/api/videos/{video_id}/timeline")
def save_timeline(video_id: str, body: TimelineUpdateRequest) -> Dict[str, Any]:
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    s_dict = body.settings.model_dump() if body.settings else v["settings"]
    if body.settings:
        db.update_video(video_id, settings=s_dict)
    clips = [c.model_dump() for c in body.clips]
    db.save_timeline(video_id, clips)
    qc = run_quality_control(db.get_highlights(video_id), clips, v["metadata"], s_dict)
    return {"timeline": clips, "qc_report": qc}


@app.post("/api/videos/{video_id}/qc")
def check_qc(video_id: str) -> Dict[str, Any]:
    v = db.get_video(video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    qc = run_quality_control(db.get_highlights(video_id), db.get_timeline(video_id), v["metadata"], v["settings"])
    return {"qc_report": qc}


@app.post("/api/exports")
def start_export(req: ExportRequest) -> Dict[str, Any]:
    v = db.get_video(req.video_id)
    if not v:
        raise HTTPException(status_code=404, detail="Video not found.")
    req_dict = req.model_dump()
    if req.settings:
        db.update_video(req.video_id, settings=req.settings.model_dump())
    job_id = submit_export_job(req.video_id, req_dict)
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
    media = "application/zip" if path.suffix == ".zip" else "video/mp4"
    return FileResponse(path, media_type=media, filename=path.name)


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    j = db.get_job(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="Job not found.")
    return j


@app.get("/api/thumbnails/{filename}")
def get_thumbnail(filename: str):
    safe = Path(filename).name
    p = THUMB_DIR / safe
    if not p.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found.")
    return FileResponse(p, media_type="image/jpeg")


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
            headers={"Content-Range": f"bytes */{file_size}"}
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
