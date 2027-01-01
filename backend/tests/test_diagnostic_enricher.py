from __future__ import annotations

"""
Tests for standalone targeted diagnostic cache enrichment (diagnostic_enricher.py):
- Real MLBB death screenshot & real alive gameplay screenshot fixtures
- Honest target_type reporting ("enemy_hero" vs "unknown", never invented)
- Original cache preservation + separate versioned diagnostic file output
- SQLite latest-analysis video_id and cache path resolution
"""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.diagnostic_enricher import (  # noqa: E402
    DIAGNOSTIC_SCHEMA_VERSION,
    enrich_diagnostic_windows,
    enrich_frame_signals,
    resolve_latest_video_and_cache,
)

REAL_DEATH_SHOT = Path(
    "/home/antigravity/upload/af3ce630-cd5d-40bf-b49c-4f3224f59932/"
    "Screenshot_2027-01-01-17-11-17-876_com.google.android.apps.nbu.files.jpg"
)
REAL_ALIVE_SHOT = Path(
    "/home/antigravity/upload/3b5855a9-92c9-450d-9822-145e10099297/"
    "Screenshot_2026-12-31-11-19-07-212_com.google.android.apps.nbu.files.jpg"
)


@pytest.mark.skipif(not REAL_DEATH_SHOT.exists(), reason="Real MLBB death screenshot not present")
def test_1_enrich_real_death_screenshot():
    img = cv2.imread(str(REAL_DEATH_SHOT))
    assert img is not None
    sig, _ = enrich_frame_signals(img, t=546.0, fast_mode=True)
    assert sig["schema_version"] == DIAGNOSTIC_SCHEMA_VERSION
    assert sig["death_overlay_confirmed"] is True
    assert sig["respawn_countdown"] == 26
    assert sig["player_dead"] is True
    assert sig["player_alive"] is False
    assert sig["player_own_hp_bar_visible"] is False
    assert sig["recall_regen_active"] is False


@pytest.mark.skipif(not REAL_ALIVE_SHOT.exists(), reason="Real MLBB alive screenshot not present")
def test_2_enrich_real_alive_gameplay_screenshot():
    img = cv2.imread(str(REAL_ALIVE_SHOT))
    assert img is not None
    sig, _ = enrich_frame_signals(img, t=159.0, fast_mode=True)
    assert sig["death_overlay_confirmed"] is False
    assert sig["player_dead"] is False
    assert sig["player_alive"] is True
    assert sig["enemy_hero_count"] >= 1
    assert sig["target_type"] == "enemy_hero"


def test_3_target_type_is_unknown_when_no_enemy_hero_detected():
    # Plain green playfield with no enemy hero HP bar -> must report "unknown", never invent minion/jungle/turret
    frame = np.full((720, 1280, 3), (60, 95, 55), dtype=np.uint8)
    sig, _ = enrich_frame_signals(frame, t=10.0, fast_mode=True)
    assert sig["enemy_hero_count"] == 0
    assert sig["target_type"] == "unknown"


def test_4_enrich_diagnostic_windows_preserves_original_cache(tmp_path: Path):
    # Create a short 12s synthetic video
    vid_path = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=green:s=640x360:r=10:d=12.0",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(vid_path),
        ],
        check=True,
    )

    # Create a legacy cached sample file
    orig_cache = tmp_path / "vid123_samples.json"
    legacy_payload = [
        {"t": float(t), "combat_intensity": 0.2, "banner_active": False, "events": [], "kda": None}
        for t in range(12)
    ]
    orig_text = json.dumps(legacy_payload)
    orig_cache.write_text(orig_text, encoding="utf-8")

    res = enrich_diagnostic_windows(
        video_id="vid123",
        video_path=vid_path,
        source_cache_path=orig_cache,
        targets=[("00:05", 5.0)],
        half_window_sec=2.0,
        out_dir=tmp_path,
        fast_mode=True,
    )

    # 1. Original cache MUST be preserved byte-for-byte untouched
    assert orig_cache.read_text(encoding="utf-8") == orig_text

    # 2. Separate versioned diagnostic file MUST exist with schema_version=2
    out_path = Path(res["output_path"])
    assert out_path.name == "vid123_diagnostic_v2.json"
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    assert len(data["windows"]) == 1
    assert data["windows"][0]["frames_decoded"] >= 3
    assert data["total_elapsed_sec"] >= 0.0
    # Enriched samples inside 3..7s have target_type == "unknown" and player_alive == True
    enriched_5 = next(s for s in data["enriched_samples"] if int(round(s["t"])) == 5)
    assert enriched_5["target_type"] == "unknown"
    assert enriched_5["player_alive"] is True


def test_5_resolve_latest_video_and_cache_from_sqlite(tmp_path: Path):
    db_path = tmp_path / "test.db"
    conn = sqlite3.connect(str(db_path))
    # Exact schema from backend/app/db.py (videos.stored_path, videos.file_ext, REAL timestamps)
    conn.execute(
        """
        CREATE TABLE videos (
            id TEXT PRIMARY KEY,
            original_filename TEXT NOT NULL,
            stored_path TEXT NOT NULL,
            file_ext TEXT NOT NULL,
            created_at REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'uploaded',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            settings_json TEXT NOT NULL DEFAULT '{}',
            analysis_summary_json TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE timelines (
            video_id TEXT PRIMARY KEY,
            clips_json TEXT NOT NULL DEFAULT '[]',
            updated_at REAL NOT NULL
        )
        """
    )
    old_mp4 = tmp_path / "51c799fb74.mp4"
    old_mp4.write_bytes(b"old")
    latest_mp4 = tmp_path / "latest18id.mp4"
    latest_mp4.write_bytes(b"latest")

    conn.execute(
        "INSERT INTO videos (id, original_filename, stored_path, file_ext, created_at, status) VALUES (?, ?, ?, ?, ?, ?)",
        ("51c799fb74", "3303.mp4", str(old_mp4), ".mp4", 1700000000.0, "analyzed"),
    )
    conn.execute(
        "INSERT INTO timelines (video_id, clips_json, updated_at) VALUES (?, ?, ?)",
        ("51c799fb74", "[]", 1700000100.0),
    )
    conn.execute(
        "INSERT INTO videos (id, original_filename, stored_path, file_ext, created_at, status) VALUES (?, ?, ?, ?, ?, ?)",
        ("latest18id", "3303.mp4", str(latest_mp4), ".mp4", 1700001000.0, "analyzed"),
    )
    clips_18 = json.dumps([{"id": f"c{i}"} for i in range(18)])
    conn.execute(
        "INSERT INTO timelines (video_id, clips_json, updated_at) VALUES (?, ?, ?)",
        ("latest18id", clips_18, 1700002000.0),
    )
    conn.commit()
    conn.close()

    resolved = resolve_latest_video_and_cache(db_path=db_path, chunk_dir=tmp_path, upload_dir=tmp_path)
    assert resolved["video_id"] == "latest18id"
    assert resolved["clip_count"] == 18
    assert resolved["file_path"] == latest_mp4
    assert resolved["cache_path"] == tmp_path / "latest18id_samples.json"


def test_6_player_hp_ignores_grass_and_green_fx():
    from app.cv_analyzer import _measure_player_hp_pixels

    # Large green jungle foliage / green skill effect filling center -> MUST return 0 (not 15,000+)
    grass_frame = np.full((1080, 1920, 3), (35, 195, 45), dtype=np.uint8)
    assert _measure_player_hp_pixels(grass_frame) == 0

    # Genuine horizontal green player HP bar in center -> MUST return realistic bar pixel count
    bar_frame = np.full((1080, 1920, 3), (40, 40, 40), dtype=np.uint8)
    cv2.rectangle(bar_frame, (900, 460), (1020, 472), (35, 225, 45), -1)  # 120x12 horizontal bar
    hp_px = _measure_player_hp_pixels(bar_frame)
    assert 1000 <= hp_px <= 2000, hp_px


def test_7_colored_fx_in_countdown_roi_does_not_confirm_death():
    from app.ocr_engine import scan_death_overlay

    # Bright saturated yellow/orange spell FX in countdown ROI (no white text) -> MUST NOT confirm death
    frame = np.full((720, 1280, 3), (45, 50, 45), dtype=np.uint8)
    cv2.putText(frame, "41", (int(1280 * 0.475), int(720 * 0.735)), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 220, 255), 3)
    res = scan_death_overlay(frame, fast_mode=True)
    assert res["death_overlay_confirmed"] is False
    assert res["respawn_countdown"] is None

