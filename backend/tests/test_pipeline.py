from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402
from scripts.generate_sample import generate  # noqa: E402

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

    c = client.get("/api/capabilities")
    assert c.status_code == 200
    caps = c.json()
    assert caps["ffmpeg"] is True
    assert caps["tesseract"] is True
    assert caps["opencv"] is True
    assert len(caps["feature_matrix"]) >= 6


def test_unsupported_upload_rejected():
    r = client.post(
        "/api/videos/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert r.status_code == 400
    assert "Unsupported" in r.json()["detail"]


def test_full_end_to_end_pipeline():
    sample_path = ROOT.parent / "data" / "samples" / "sample_franco_gameplay.mp4"
    if not sample_path.exists():
        generate(sample_path)

    with open(sample_path, "rb") as f:
        up = client.post(
            "/api/videos/upload",
            files={"file": ("sample_franco_gameplay.mp4", f, "video/mp4")},
            data={"mode": "automatic", "profile": "auto", "auto_analyze": "true"},
        )
    assert up.status_code == 200, up.text
    payload = up.json()
    video_id = payload["video_id"]
    job_id = payload["job_id"]
    assert video_id and job_id

    # Wait for analysis job
    done = _wait_job(job_id, timeout=120)
    assert done["status"] == "completed", done

    detail = client.get(f"/api/videos/{video_id}").json()
    highlights = detail["highlights"]
    timeline = detail["timeline"]
    qc = detail["qc_report"]
    meta = detail["video"]["metadata"]

    event_types = {h["event_type"] for h in highlights}
    print("Detected events:", sorted(event_types))
    print("Detected hero:", meta.get("detected_hero"), "Suggested profile:", meta.get("suggested_profile"))
    print("QC score:", qc["overall_score"])

    assert len(highlights) >= 4
    assert "first_blood" in event_types
    assert "savage" in event_types or "maniac" in event_types
    assert "victory" in event_types
    assert len(timeline) >= 3
    assert timeline[0]["slot"] in ("hook", "teaser")
    hook_clips = [c for c in timeline if c["slot"] == "hook"]
    if hook_clips:
        assert all(c["event_type"] not in ("victory", "defeat", "scoreboard") for c in hook_clips)
        assert all(not c["zoom"] and not c["flash"] and not c["shake"] for c in hook_clips)
    from app.timeline import find_main_overlaps
    assert find_main_overlaps(timeline) == []
    assert next(c for c in qc["checks"] if c["id"] == "duplicates")["status"] == "pass"
    assert qc["overall_score"] >= 60

    # Test 16:9 export (honest source res/fps)
    exp_req = client.post(
        "/api/exports",
        json={
            "video_id": video_id,
            "preset": "youtube_16_9",
            "target_resolution": "source",
            "target_fps": "source",
        },
    )
    assert exp_req.status_code == 200
    exp_job = _wait_job(exp_req.json()["job_id"], timeout=180)
    assert exp_job["status"] == "completed", exp_job

    dl = client.get(exp_job["result"]["download_url"])
    assert dl.status_code == 200
    assert len(dl.content) > 50_000

    # Test 9:16 Shorts export
    shorts_req = client.post(
        "/api/exports",
        json={
            "video_id": video_id,
            "preset": "shorts_9_16",
            "target_resolution": "720p",
            "target_fps": "source",
        },
    )
    assert shorts_req.status_code == 200
    shorts_job = _wait_job(shorts_req.json()["job_id"], timeout=180)
    assert shorts_job["status"] == "completed", shorts_job

    # Check exports list honest labels
    exports = client.get(f"/api/exports?video_id={video_id}").json()["exports"]
    assert len(exports) == 2
    for ex in exports:
        assert ex["upscaled"] is False
        assert ex["fps_converted"] is False

    # Test HTTP Range streaming
    stream = client.get(f"/api/videos/{video_id}/stream", headers={"Range": "bytes=0-1023"})
    assert stream.status_code == 206
    assert len(stream.content) == 1024
