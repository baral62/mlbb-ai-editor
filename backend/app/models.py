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
    is_already_edited_likelihood: float = 0.0
    detected_hero: Optional[str] = None
    suggested_profile: str = "marksman"


class HighlightItem(BaseModel):
    id: str
    video_id: str
    event_type: str
    label: str
    category: str  # kill | multi_kill | hook | outplay | objective | outcome | scoreboard | fail | escape
    start_time: float
    end_time: float
    peak_time: float
    confidence: float = Field(ge=0.0, le=1.0)
    excitement_score: int = Field(ge=0, le=100)
    reason: str
    sources: List[str] = Field(default_factory=list)  # ocr | cv | audio | hook_heuristic
    ocr_text: Optional[str] = None
    hero_hint: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    included: bool = True
    thumbnail_url: Optional[str] = None


class TimelineClip(BaseModel):
    id: str
    highlight_id: Optional[str] = None
    slot: str  # teaser | intro | early | first_blood | objective | mid | hook_outplay | multi_kill | late | outcome | scoreboard | outro
    label: str
    event_type: str
    source_start: float
    source_end: float
    peak_time: float
    excitement_score: int = 50
    confidence: float = 0.7
    enabled: bool = True
    # Effects
    zoom: bool = False
    zoom_factor: float = 1.18
    slow_mo: bool = False
    slow_mo_factor: float = 0.65
    instant_replay: bool = False
    freeze_frame: bool = False
    flash: bool = False
    shake: bool = False
    transition: str = "fade"  # fade | cut | zoom | flash
    overlay_text: str = ""
    sfx: str = "none"  # none | impact | whoosh | hook | bass | chime | victory
    notes: str = ""


class EditSettings(BaseModel):
    mode: str = "automatic"  # automatic | review | manual
    profile: str = "auto"  # auto | franco | wanwan | assassin | marksman | tank
    enable_teaser: bool = True
    hook_enabled: bool = True
    hook_duration_seconds: float = Field(default=15.0, ge=10.0, le=20.0)
    enable_intro: bool = True
    enable_outro: bool = True
    enable_zoom: bool = False
    enable_slow_mo: bool = False
    enable_replay: bool = False
    enable_freeze_frame: bool = False
    enable_shake_flash: bool = False
    enable_overlays: bool = False
    enable_sfx: bool = False
    keep_original_audio: bool = True
    original_audio_volume: float = Field(default=1.0, ge=0.0, le=1.5)
    sfx_volume: float = Field(default=0.75, ge=0.0, le=1.5)
    bgm_filename: Optional[str] = None
    bgm_volume: float = Field(default=0.22, ge=0.0, le=1.0)
    min_excitement: int = Field(default=35, ge=0, le=100)
    max_effect_ratio: float = Field(default=0.55, ge=0.1, le=1.0)
    respect_already_edited: bool = True
    pre_roll_seconds: float = Field(default=3.0, ge=0.5, le=8.0)
    post_roll_seconds: float = Field(default=3.0, ge=0.5, le=8.0)
    player_name: str = ""
    custom_title: str = ""


class ExportRequest(BaseModel):
    video_id: str
    preset: str = "youtube_16_9"
    # youtube_16_9 | shorts_9_16 | individual_clips | hook_compilation | savage_compilation | maniac_compilation | wipeout_compilation
    target_resolution: str = "1080p"  # source | 720p | 1080p
    target_fps: str = "source"  # source | 30 | 60
    allow_upscale: bool = False
    allow_fps_conversion: bool = False
    settings: Optional[EditSettings] = None
    highlight_id: Optional[str] = None  # used when exporting single clip


class TimelineUpdateRequest(BaseModel):
    clips: List[TimelineClip]
    settings: Optional[EditSettings] = None


class HighlightPatchRequest(BaseModel):
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    label: Optional[str] = None
    included: Optional[bool] = None
    excitement_score: Optional[int] = Field(default=None, ge=0, le=100)
    event_type: Optional[str] = None
