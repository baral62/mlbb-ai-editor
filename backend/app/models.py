from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class VideoMetadata(BaseModel):
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 30.0
    codec: str = "unknown"
    audio_codec: Optional[str] = None
    has_audio: bool = False
    file_size_bytes: int = 0
    format_name: str = ""
    detected_hero: str = "Wanwan"


class TimelineClip(BaseModel):
    id: str
    index: int = 1  # Simple numbered preview: 1, 2, 3, 4...
    source_start: float
    source_end: float
    combat_start: float = 0.0
    combat_end: float = 0.0
    banner_end: float = 0.0
    enabled: bool = True
    comment: str = ""
    # Lightweight visual continuity signature for export transitions
    entry_signature: Dict[str, Any] = Field(default_factory=dict)
    exit_signature: Dict[str, Any] = Field(default_factory=dict)


class EditSettings(BaseModel):
    pre_combat_seconds: float = Field(default=5.0, ge=5.0, le=15.0)
    post_combat_seconds: float = Field(default=5.0, ge=5.0, le=15.0)
    merge_gap_seconds: float = Field(default=10.0, ge=0.0, le=30.0)
    keep_original_audio: bool = True
    previews_approved: bool = False


class ClipCorrectionRequest(BaseModel):
    action: str = "comment"  # comment | regenerate | remove | restore
    comment: str = ""


class ApprovePreviewsRequest(BaseModel):
    approved: bool = True


class ExportRequest(BaseModel):
    video_id: str
    preset: str = "youtube_16_9"  # youtube_16_9 | shorts_9_16
    target_resolution: str = "source"  # source | 720p | 1080p
    target_fps: str = "source"  # source | 30 | 60
    allow_upscale: bool = False
    allow_fps_conversion: bool = False
    settings: Optional[EditSettings] = None


class TimelineUpdateRequest(BaseModel):
    clips: List[TimelineClip]
    settings: Optional[EditSettings] = None
