from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional

from .config import DB_PATH

_LOCK = threading.RLock()


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    with _LOCK:
        conn = _conn()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    file_ext TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'uploaded',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    settings_json TEXT NOT NULL DEFAULT '{}',
                    analysis_summary_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    progress INTEGER NOT NULL DEFAULT 0,
                    stage TEXT NOT NULL DEFAULT 'Queued',
                    message TEXT NOT NULL DEFAULT '',
                    error TEXT,
                    result_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS highlights (
                    id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    label TEXT NOT NULL,
                    category TEXT NOT NULL,
                    start_time REAL NOT NULL,
                    end_time REAL NOT NULL,
                    peak_time REAL NOT NULL,
                    confidence REAL NOT NULL,
                    excitement_score INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    ocr_text TEXT,
                    hero_hint TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    included INTEGER NOT NULL DEFAULT 1,
                    thumbnail_url TEXT,
                    FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS timelines (
                    video_id TEXT PRIMARY KEY,
                    clips_json TEXT NOT NULL DEFAULT '[]',
                    updated_at REAL NOT NULL,
                    FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS exports (
                    id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    job_id TEXT,
                    preset TEXT NOT NULL,
                    label TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    download_url TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    duration REAL NOT NULL DEFAULT 0,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    fps REAL NOT NULL DEFAULT 0,
                    source_fps REAL NOT NULL DEFAULT 0,
                    upscaled INTEGER NOT NULL DEFAULT 0,
                    fps_converted INTEGER NOT NULL DEFAULT 0,
                    qc_report_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE
                );
                """
            )
            conn.commit()
        finally:
            conn.close()


# ---- Videos ----
def insert_video(video_id: str, filename: str, stored_path: str, file_ext: str, metadata: Dict[str, Any], settings: Dict[str, Any]) -> None:
    with _LOCK:
        conn = _conn()
        try:
            conn.execute(
                """INSERT INTO videos (id, original_filename, stored_path, file_ext, created_at, status, metadata_json, settings_json)
                   VALUES (?, ?, ?, ?, ?, 'uploaded', ?, ?)""",
                (video_id, filename, stored_path, file_ext, time.time(), json.dumps(metadata), json.dumps(settings)),
            )
            conn.commit()
        finally:
            conn.close()


def _row_to_video(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "original_filename": row["original_filename"],
        "stored_path": row["stored_path"],
        "file_ext": row["file_ext"],
        "created_at": row["created_at"],
        "status": row["status"],
        "metadata": json.loads(row["metadata_json"] or "{}"),
        "settings": json.loads(row["settings_json"] or "{}"),
        "analysis_summary": json.loads(row["analysis_summary_json"] or "{}"),
    }


def get_video(video_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        conn = _conn()
        try:
            row = conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
            return _row_to_video(row) if row else None
        finally:
            conn.close()


def list_videos() -> List[Dict[str, Any]]:
    with _LOCK:
        conn = _conn()
        try:
            rows = conn.execute("SELECT * FROM videos ORDER BY created_at DESC").fetchall()
            out = []
            for r in rows:
                v = _row_to_video(r)
                hl_count = conn.execute("SELECT COUNT(*) FROM highlights WHERE video_id = ?", (v["id"],)).fetchone()[0]
                tl_row = conn.execute("SELECT clips_json FROM timelines WHERE video_id = ?", (v["id"],)).fetchone()
                clip_count = len(json.loads(tl_row["clips_json"])) if tl_row else 0
                exp_count = conn.execute("SELECT COUNT(*) FROM exports WHERE video_id = ?", (v["id"],)).fetchone()[0]
                j_row = conn.execute(
                    "SELECT id, job_type, status, progress, stage, message, error FROM jobs WHERE video_id = ? ORDER BY created_at DESC LIMIT 1",
                    (v["id"],),
                ).fetchone()
                v["highlight_count"] = hl_count
                v["clip_count"] = clip_count
                v["export_count"] = exp_count
                v["latest_job"] = dict(j_row) if j_row else None
                v["stream_url"] = f"/api/videos/{v['id']}/stream"
                out.append(v)
            return out
        finally:
            conn.close()


def update_video(video_id: str, **fields: Any) -> None:
    allowed = {"status", "metadata_json", "settings_json", "analysis_summary_json"}
    sets = []
    vals = []
    for k, v in fields.items():
        if k == "metadata":
            sets.append("metadata_json = ?"); vals.append(json.dumps(v))
        elif k == "settings":
            sets.append("settings_json = ?"); vals.append(json.dumps(v))
        elif k == "analysis_summary":
            sets.append("analysis_summary_json = ?"); vals.append(json.dumps(v))
        elif k in allowed:
            sets.append(f"{k} = ?"); vals.append(v)
    if not sets:
        return
    vals.append(video_id)
    with _LOCK:
        conn = _conn()
        try:
            conn.execute(f"UPDATE videos SET {', '.join(sets)} WHERE id = ?", vals)
            conn.commit()
        finally:
            conn.close()


def delete_video(video_id: str) -> None:
    with _LOCK:
        conn = _conn()
        try:
            conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))
            conn.commit()
        finally:
            conn.close()


# ---- Jobs ----
def create_job(job_id: str, video_id: str, job_type: str, stage: str = "Queued", message: str = "") -> None:
    now = time.time()
    with _LOCK:
        conn = _conn()
        try:
            conn.execute(
                """INSERT INTO jobs (id, video_id, job_type, status, progress, stage, message, created_at, updated_at)
                   VALUES (?, ?, ?, 'queued', 0, ?, ?, ?, ?)""",
                (job_id, video_id, job_type, stage, message, now, now),
            )
            conn.commit()
        finally:
            conn.close()


def update_job(job_id: str, *, status: Optional[str] = None, progress: Optional[int] = None,
               stage: Optional[str] = None, message: Optional[str] = None,
               error: Optional[str] = None, result: Optional[Dict[str, Any]] = None) -> None:
    sets = ["updated_at = ?"]
    vals: List[Any] = [time.time()]
    if status is not None:
        sets.append("status = ?"); vals.append(status)
    if progress is not None:
        sets.append("progress = ?"); vals.append(max(0, min(100, int(progress))))
    if stage is not None:
        sets.append("stage = ?"); vals.append(stage)
    if message is not None:
        sets.append("message = ?"); vals.append(message)
    if error is not None:
        sets.append("error = ?"); vals.append(error)
    if result is not None:
        sets.append("result_json = ?"); vals.append(json.dumps(result))
    vals.append(job_id)
    with _LOCK:
        conn = _conn()
        try:
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", vals)
            conn.commit()
        finally:
            conn.close()


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        conn = _conn()
        try:
            r = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not r:
                return None
            return {
                "id": r["id"],
                "video_id": r["video_id"],
                "job_type": r["job_type"],
                "status": r["status"],
                "progress": r["progress"],
                "stage": r["stage"],
                "message": r["message"],
                "error": r["error"],
                "result": json.loads(r["result_json"] or "{}"),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
        finally:
            conn.close()


def list_jobs_for_video(video_id: str) -> List[Dict[str, Any]]:
    with _LOCK:
        conn = _conn()
        try:
            rows = conn.execute("SELECT * FROM jobs WHERE video_id = ? ORDER BY created_at DESC", (video_id,)).fetchall()
            return [
                {
                    "id": r["id"],
                    "video_id": r["video_id"],
                    "job_type": r["job_type"],
                    "status": r["status"],
                    "progress": r["progress"],
                    "stage": r["stage"],
                    "message": r["message"],
                    "error": r["error"],
                    "result": json.loads(r["result_json"] or "{}"),
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]
        finally:
            conn.close()


def list_pending_analysis_jobs() -> List[Dict[str, Any]]:
    """Return all analysis jobs still in queued or running state (oldest first) for recovery."""
    with _LOCK:
        conn = _conn()
        try:
            rows = conn.execute(
                """SELECT id, video_id, job_type, status, progress, stage, message, error
                   FROM jobs
                   WHERE job_type = 'analysis' AND status IN ('queued', 'running')
                   ORDER BY created_at ASC"""
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


# ---- Highlights ----
def replace_highlights(video_id: str, items: List[Dict[str, Any]]) -> None:
    with _LOCK:
        conn = _conn()
        try:
            conn.execute("DELETE FROM highlights WHERE video_id = ?", (video_id,))
            conn.executemany(
                """INSERT INTO highlights
                   (id, video_id, event_type, label, category, start_time, end_time, peak_time,
                    confidence, excitement_score, reason, sources_json, ocr_text, hero_hint,
                    metadata_json, included, thumbnail_url)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        h["id"], video_id, h["event_type"], h["label"], h["category"],
                        float(h["start_time"]), float(h["end_time"]), float(h["peak_time"]),
                        float(h["confidence"]), int(h["excitement_score"]), h["reason"],
                        json.dumps(h.get("sources", [])), h.get("ocr_text"), h.get("hero_hint"),
                        json.dumps(h.get("metadata", {})), 1 if h.get("included", True) else 0,
                        h.get("thumbnail_url"),
                    )
                    for h in items
                ],
            )
            conn.commit()
        finally:
            conn.close()


def get_highlights(video_id: str) -> List[Dict[str, Any]]:
    with _LOCK:
        conn = _conn()
        try:
            rows = conn.execute(
                "SELECT * FROM highlights WHERE video_id = ? ORDER BY start_time ASC", (video_id,)
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "video_id": r["video_id"],
                    "event_type": r["event_type"],
                    "label": r["label"],
                    "category": r["category"],
                    "start_time": r["start_time"],
                    "end_time": r["end_time"],
                    "peak_time": r["peak_time"],
                    "confidence": r["confidence"],
                    "excitement_score": r["excitement_score"],
                    "reason": r["reason"],
                    "sources": json.loads(r["sources_json"] or "[]"),
                    "ocr_text": r["ocr_text"],
                    "hero_hint": r["hero_hint"],
                    "metadata": json.loads(r["metadata_json"] or "{}"),
                    "included": bool(r["included"]),
                    "thumbnail_url": r["thumbnail_url"],
                }
                for r in rows
            ]
        finally:
            conn.close()


def patch_highlight(video_id: str, highlight_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    allowed = {"start_time", "end_time", "label", "included", "excitement_score", "event_type"}
    sets = []
    vals = []
    for k, v in updates.items():
        if k in allowed and v is not None:
            if k == "included":
                sets.append("included = ?"); vals.append(1 if v else 0)
            else:
                sets.append(f"{k} = ?"); vals.append(v)
    if not sets:
        return None
    vals.extend([video_id, highlight_id])
    with _LOCK:
        conn = _conn()
        try:
            conn.execute(f"UPDATE highlights SET {', '.join(sets)} WHERE video_id = ? AND id = ?", vals)
            conn.commit()
        finally:
            conn.close()
    for h in get_highlights(video_id):
        if h["id"] == highlight_id:
            return h
    return None


# ---- Timeline ----
def save_timeline(video_id: str, clips: List[Dict[str, Any]]) -> None:
    with _LOCK:
        conn = _conn()
        try:
            conn.execute(
                """INSERT INTO timelines (video_id, clips_json, updated_at)
                   VALUES (?, ?, ?)
                   ON CONFLICT(video_id) DO UPDATE SET clips_json=excluded.clips_json, updated_at=excluded.updated_at""",
                (video_id, json.dumps(clips), time.time()),
            )
            conn.commit()
        finally:
            conn.close()


def get_timeline(video_id: str) -> List[Dict[str, Any]]:
    with _LOCK:
        conn = _conn()
        try:
            r = conn.execute("SELECT clips_json FROM timelines WHERE video_id = ?", (video_id,)).fetchone()
            return json.loads(r["clips_json"]) if r else []
        finally:
            conn.close()


# ---- Exports ----
def insert_export(exp: Dict[str, Any]) -> None:
    with _LOCK:
        conn = _conn()
        try:
            conn.execute(
                """INSERT INTO exports
                   (id, video_id, job_id, preset, label, file_path, download_url, file_size_bytes,
                    duration, width, height, fps, source_fps, upscaled, fps_converted, qc_report_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    exp["id"], exp["video_id"], exp.get("job_id"), exp["preset"], exp["label"],
                    exp["file_path"], exp["download_url"], int(exp.get("file_size_bytes", 0)),
                    float(exp.get("duration", 0)), int(exp.get("width", 0)), int(exp.get("height", 0)),
                    float(exp.get("fps", 0)), float(exp.get("source_fps", 0)),
                    1 if exp.get("upscaled") else 0, 1 if exp.get("fps_converted") else 0,
                    json.dumps(exp.get("qc_report", {})), time.time(),
                ),
            )
            conn.commit()
        finally:
            conn.close()


def list_exports(video_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with _LOCK:
        conn = _conn()
        try:
            if video_id:
                rows = conn.execute("SELECT * FROM exports WHERE video_id = ? ORDER BY created_at DESC", (video_id,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM exports ORDER BY created_at DESC").fetchall()
            return [
                {
                    "id": r["id"],
                    "video_id": r["video_id"],
                    "job_id": r["job_id"],
                    "preset": r["preset"],
                    "label": r["label"],
                    "file_path": r["file_path"],
                    "download_url": r["download_url"],
                    "file_size_bytes": r["file_size_bytes"],
                    "duration": r["duration"],
                    "width": r["width"],
                    "height": r["height"],
                    "fps": r["fps"],
                    "source_fps": r["source_fps"],
                    "upscaled": bool(r["upscaled"]),
                    "fps_converted": bool(r["fps_converted"]),
                    "qc_report": json.loads(r["qc_report_json"] or "{}"),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
        finally:
            conn.close()


def get_export(export_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        conn = _conn()
        try:
            r = conn.execute("SELECT * FROM exports WHERE id = ?", (export_id,)).fetchone()
            if not r:
                return None
            return {
                "id": r["id"],
                "video_id": r["video_id"],
                "job_id": r["job_id"],
                "preset": r["preset"],
                "label": r["label"],
                "file_path": r["file_path"],
                "download_url": r["download_url"],
                "file_size_bytes": r["file_size_bytes"],
                "duration": r["duration"],
                "width": r["width"],
                "height": r["height"],
                "fps": r["fps"],
                "source_fps": r["source_fps"],
                "upscaled": bool(r["upscaled"]),
                "fps_converted": bool(r["fps_converted"]),
                "qc_report": json.loads(r["qc_report_json"] or "{}"),
                "created_at": r["created_at"],
            }
        finally:
            conn.close()
