from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402
from app.timeline import find_main_overlaps  # noqa: E402

client = TestClient(app)


def _find_optional_local_clip() -> Path | None:
    for p in (
        ROOT.parent / "data" / "uploads" / "550a1d51fb.mp4",
        ROOT.parent / "data" / "samples" / "sample_franco_gameplay.mp4",
    ):
        if p.exists():
            return p
    return None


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


def test_portrait_loading_cwd_independent_and_upload_analyze_separation():
    import os

    old_cwd = os.getcwd()
    try:
        os.chdir("/tmp")
        tpl = client.get("/api/calibration/templates")
        assert tpl.status_code == 200
        names = [t["filename"] for t in tpl.json()["templates"]]
        assert "wanwan_pov_ref.png" in names, f"Tracked Wanwan ref missing from /tmp CWD: {names}"
    finally:
        os.chdir(old_cwd)

    real_clip = _find_optional_local_clip()
    if real_clip is None:
        pytest.skip("Optional local gameplay fixture (550a1d51fb.mp4 / sample_franco_gameplay.mp4) not present")

    # Upload without auto_analyze -> must NOT start analysis automatically
    with open(real_clip, "rb") as f:
        up = client.post("/api/videos/upload", files={"file": (real_clip.name, f, "video/mp4")})
    assert up.status_code == 200, up.text
    vid = up.json()["video_id"]
    assert up.json()["job_id"] is None

    # Explicit analyze + immediate duplicate call -> must return same job_id without spawning a second job
    a1 = client.post(f"/api/videos/{vid}/analyze")
    a2 = client.post(f"/api/videos/{vid}/analyze")
    assert a1.status_code == 200 and a2.status_code == 200
    assert a1.json()["job_id"] == a2.json()["job_id"]
    assert a2.json()["already_running"] is True

    done = _wait_job(a1.json()["job_id"], timeout=120)
    assert done["status"] == "completed", done

    # History list includes clip_count and latest_job; GET /api/videos/{vid} retrieves existing previews without re-analyzing
    hist = client.get("/api/videos").json()["videos"]
    entry = next(v for v in hist if v["id"] == vid)
    assert entry["clip_count"] >= 0
    assert entry["latest_job"] is not None
    assert entry["latest_job"]["progress"] == 100
    detail = client.get(f"/api/videos/{vid}").json()
    assert len(detail["timeline"]) == entry["clip_count"]
    assert detail["video"]["latest_job"]["status"] == "completed"


def test_queued_job_recovery_after_restart():
    from app import db
    from app.jobs import recover_pending_jobs

    real_clip = _find_optional_local_clip()
    if real_clip is None:
        pytest.skip("Optional local gameplay fixture (550a1d51fb.mp4 / sample_franco_gameplay.mp4) not present")

    # Upload video without starting analysis
    with open(real_clip, "rb") as f:
        up = client.post("/api/videos/upload", files={"file": (real_clip.name, f, "video/mp4")})
    assert up.status_code == 200
    vid = up.json()["video_id"]

    # Simulate an orphaned queued job left in SQLite after a Termux server restart
    orphan_job_id = f"orphan_{uuid.uuid4().hex[:8]}"
    db.create_job(orphan_job_id, vid, "analysis", stage="Queued", message="Waiting for analysis worker...")
    db.update_video(vid, status="analyzing")

    # Startup recovery must pick up the exact orphaned job without creating a duplicate
    recovered = recover_pending_jobs()
    assert recovered >= 1
    done = _wait_job(orphan_job_id, timeout=120)
    assert done["status"] == "completed", done
    assert done["progress"] == 100
    # Confirm no duplicate job was created for this video
    jobs = db.list_jobs_for_video(vid)
    assert [j["id"] for j in jobs] == [orphan_job_id]


def test_real_footage_end_to_end_pipeline():
    # Validate on available real footage clip (550a1d51fb.mp4)
    real_clip = _find_optional_local_clip()
    if real_clip is None:
        pytest.skip("Optional local gameplay fixture (550a1d51fb.mp4 / sample_franco_gameplay.mp4) not present")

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
    if not timeline:
        pytest.skip("Optional local clip produced 0 confirmed Wanwan hero-vs-hero fights under strict P0+P1 rules")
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


def test_synthetic_mp4_api_lifecycle_recovery_and_export(tmp_path: Path):
    """
    Deterministic, self-contained API lifecycle test using a tiny 4-second FFmpeg MP4.
    Never skipped when optional local gameplay fixtures are unavailable.
    """
    import subprocess
    from app import db
    from app.jobs import recover_pending_jobs

    synth_mp4 = tmp_path / "synth_4s.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=15:d=4.0",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=4.0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", "-ac", "2",
            "-shortest", str(synth_mp4),
        ],
        check=True,
    )

    created_vids: list[str] = []
    try:
        # 1. Upload without auto_analyze -> must NOT start analysis automatically
        with open(synth_mp4, "rb") as f:
            up = client.post("/api/videos/upload", files={"file": (synth_mp4.name, f, "video/mp4")})
        assert up.status_code == 200, up.text
        vid = up.json()["video_id"]
        created_vids.append(vid)
        assert up.json()["job_id"] is None

        # 2. Duplicate /analyze request prevention
        a1 = client.post(f"/api/videos/{vid}/analyze")
        a2 = client.post(f"/api/videos/{vid}/analyze")
        assert a1.status_code == 200 and a2.status_code == 200
        assert a1.json()["job_id"] == a2.json()["job_id"]
        assert a2.json()["already_running"] is True

        done = _wait_job(a1.json()["job_id"], timeout=60)
        assert done["status"] == "completed", done

        # 3. History and latest_job retrieval
        hist = client.get("/api/videos").json()["videos"]
        entry = next(v for v in hist if v["id"] == vid)
        assert entry["latest_job"] is not None
        assert entry["latest_job"]["status"] == "completed"
        assert entry["latest_job"]["progress"] == 100
        detail = client.get(f"/api/videos/{vid}").json()
        assert detail["video"]["latest_job"]["status"] == "completed"

        # 4. Insert a synthetic timeline clip so export/approval/correction are deterministically tested
        db.save_timeline(
            vid,
            [
                {
                    "id": "synclip1",
                    "index": 1,
                    "source_start": 0.5,
                    "source_end": 3.5,
                    "combat_start": 1.0,
                    "combat_end": 3.0,
                    "banner_end": 3.0,
                    "enabled": True,
                    "comment": "",
                }
            ],
        )

        # Selective correction comment persists
        corr = client.post(
            f"/api/videos/{vid}/clips/synclip1/correct",
            json={"action": "comment", "comment": "Synthetic clip OK"},
        )
        assert corr.status_code == 200, corr.text
        assert corr.json()["timeline"][0]["comment"] == "Synthetic clip OK"

        # 5. Export must be blocked before approval (HTTP 400)
        blocked = client.post(
            "/api/exports",
            json={"video_id": vid, "preset": "youtube_16_9", "target_resolution": "source", "target_fps": "source"},
        )
        assert blocked.status_code == 400

        # 6. Approve previews and export final MP4
        ap = client.post(f"/api/videos/{vid}/approve", json={"approved": True})
        assert ap.status_code == 200 and ap.json()["previews_approved"] is True

        exp_req = client.post(
            "/api/exports",
            json={"video_id": vid, "preset": "youtube_16_9", "target_resolution": "source", "target_fps": "source"},
        )
        assert exp_req.status_code == 200, exp_req.text
        exp_job = _wait_job(exp_req.json()["job_id"], timeout=120)
        assert exp_job["status"] == "completed", exp_job

        # 7. Verify downloaded output and HTTP 206 Range streaming
        dl = client.get(exp_job["result"]["download_url"])
        assert dl.status_code == 200
        assert len(dl.content) > 5_000

        stream = client.get(f"/api/videos/{vid}/stream", headers={"Range": "bytes=0-1023"})
        assert stream.status_code == 206
        assert len(stream.content) == 1024

        # 8. Queued-job recovery using a unique job ID
        with open(synth_mp4, "rb") as f:
            up2 = client.post("/api/videos/upload", files={"file": (synth_mp4.name, f, "video/mp4")})
        assert up2.status_code == 200
        vid2 = up2.json()["video_id"]
        created_vids.append(vid2)

        orphan_job_id = f"orphan_{uuid.uuid4().hex[:8]}"
        db.create_job(orphan_job_id, vid2, "analysis", stage="Queued", message="Waiting for analysis worker...")
        db.update_video(vid2, status="analyzing")

        recovered = recover_pending_jobs()
        assert recovered >= 1
        done2 = _wait_job(orphan_job_id, timeout=60)
        assert done2["status"] == "completed", done2
        assert done2["progress"] == 100
        jobs2 = db.list_jobs_for_video(vid2)
        assert [j["id"] for j in jobs2] == [orphan_job_id]
    finally:
        for v in created_vids:
            db.delete_video(v)

