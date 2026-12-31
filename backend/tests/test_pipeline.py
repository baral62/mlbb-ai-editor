from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402
from app.timeline import find_main_overlaps  # noqa: E402

client = TestClient(app)


def _wait_job(job_id: str, timeout: float = 120.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        j = r.json()
        if j["status"] in ("completed", "failed"):
            return j
        time.sleep(0.5)
    raise TimeoutError(f"Job {job_id} timed out")


def test_health_and_capabilities():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    cap = client.get("/api/capabilities")
    assert cap.status_code == 200
    assert cap.json()["max_upload_mb"] >= 1500

    kb = client.get("/api/knowledge/wanwan")
    assert kb.status_code == 200
    assert kb.json()["hero"]["name"] == "Wanwan"


def test_unsupported_upload_rejected():
    r = client.post(
        "/api/videos/upload",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert r.status_code == 400


def test_real_footage_end_to_end_pipeline():
    # Validate on available real footage clip (550a1d51fb.mp4)
    real_clip = ROOT.parent / "data" / "uploads" / "550a1d51fb.mp4"
    if not real_clip.exists():
        real_clip = ROOT.parent / "data" / "samples" / "sample_franco_gameplay.mp4"
    assert real_clip.exists(), "No test footage available"

    with open(real_clip, "rb") as f:
        up = client.post(
            "/api/videos/upload",
            files={"file": (real_clip.name, f, "video/mp4")},
            data={"auto_analyze": "true"},
        )
    assert up.status_code == 200, up.text
    payload = up.json()
    video_id = payload["video_id"]
    job_id = payload["job_id"]

    done = _wait_job(job_id, timeout=120)
    assert done["status"] == "completed", done

    detail = client.get(f"/api/videos/{video_id}").json()
    timeline = detail["timeline"]
    qc = detail["qc_report"]
    assert len(timeline) >= 1
    assert [c["index"] for c in timeline] == list(range(1, len(timeline) + 1))
    assert find_main_overlaps(timeline) == []
    assert next(c for c in qc["checks"] if c["id"] == "duplicates")["status"] == "pass"
    assert next(c for c in qc["checks"] if c["id"] == "chronological_order")["status"] == "pass"

    # Selective correction on clip 1
    c1 = timeline[0]
    corr = client.post(
        f"/api/videos/{video_id}/clips/{c1['id']}/correct",
        json={"action": "comment", "comment": "Looks clean"},
    )
    assert corr.status_code == 200, corr.text
    assert corr.json()["timeline"][0]["comment"] == "Looks clean"

    # Export must be blocked until previews are approved
    blocked = client.post(
        "/api/exports",
        json={"video_id": video_id, "preset": "youtube_16_9", "target_resolution": "source", "target_fps": "source"},
    )
    assert blocked.status_code == 400

    # Approve previews and export final chronological MP4
    ap = client.post(f"/api/videos/{video_id}/approve", json={"approved": True})
    assert ap.status_code == 200 and ap.json()["previews_approved"] is True

    exp_req = client.post(
        "/api/exports",
        json={"video_id": video_id, "preset": "youtube_16_9", "target_resolution": "source", "target_fps": "source"},
    )
    assert exp_req.status_code == 200, exp_req.text
    exp_job = _wait_job(exp_req.json()["job_id"], timeout=180)
    assert exp_job["status"] == "completed", exp_job

    dl = client.get(exp_job["result"]["download_url"])
    assert dl.status_code == 200
    assert len(dl.content) > 50_000

    # Verify HTTP Range streaming still works
    stream = client.get(f"/api/videos/{video_id}/stream", headers={"Range": "bytes=0-1023"})
    assert stream.status_code == 206
    assert len(stream.content) == 1024
