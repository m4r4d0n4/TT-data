"""Pydantic models for the TT-data API and persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

Handedness = Literal["right", "left"]
TableSide = Literal["near", "far"]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class Point2D(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class BBox(BaseModel):
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_order(self) -> BBox:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("BBox requires x2 > x1 and y2 > y1")
        return self

    def to_px(self, width: int, height: int) -> tuple[int, int, int, int]:
        return (
            int(round(self.x1 * width)),
            int(round(self.y1 * height)),
            int(round(self.x2 * width)),
            int(round(self.y2 * height)),
        )

    @classmethod
    def from_px(cls, box: tuple[int, int, int, int], width: int, height: int) -> BBox:
        x1, y1, x2, y2 = box
        return cls(
            x1=min(1.0, max(0.0, x1 / width)),
            y1=min(1.0, max(0.0, y1 / height)),
            x2=min(1.0, max(0.0, x2 / width)),
            y2=min(1.0, max(0.0, y2 / height)),
        )


class PlayerReference(BaseModel):
    """The player marked by the user on one frame of the proxy."""

    excluded: bool = False
    reference_time_sec: float = Field(ge=0.0)
    bbox: BBox
    side: TableSide | None = None


class PlayerSegmentCandidate(BaseModel):
    id: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    avg_score: float = Field(ge=0.0, le=1.0)
    max_score: float = Field(ge=0.0, le=1.0)
    sample_count: int = Field(ge=0)
    thumbnail_time_sec: float = Field(ge=0.0)
    review: Literal["pending", "accepted", "rejected"] = "pending"
    match_id: str | None = None

    @model_validator(mode="after")
    def validate_times(self) -> PlayerSegmentCandidate:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be greater than start_sec")
        return self


ProxyStatus = Literal["pending", "downloading", "ready", "failed"]


class SourceVideo(BaseModel):
    id: str
    kind: Literal["youtube", "local"] = "youtube"
    url: str
    video_id: str | None = None
    title: str
    duration_sec: float = Field(ge=0.0)
    thumbnail_url: str | None = None
    max_height: int | None = None
    fps: float | None = None
    proxy_status: ProxyStatus = "pending"
    proxy_ready: bool = False
    proxy_width: int | None = None
    proxy_height: int | None = None
    error: str | None = None
    player_references: list[PlayerReference] = Field(default_factory=list)
    player_handedness: Handedness = "right"
    detected_segments: list[PlayerSegmentCandidate] = Field(default_factory=list)
    scan_params: dict[str, Any] | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class CalibrationConfig(BaseModel):
    frame_time_sec: float = Field(ge=0.0)
    table_corners: list[Point2D] = Field(min_length=4, max_length=4)
    net_posts: list[Point2D] | None = Field(default=None, min_length=2, max_length=2)
    scoreboard_corners: list[Point2D] | None = Field(default=None, min_length=4, max_length=4)
    scoreboard_left_side: TableSide = "far"
    player_initial_side: TableSide = "near"
    player_handedness: Handedness = "right"
    player_reference_bbox: BBox | None = None


class CalibrationResult(BaseModel):
    """Derived values returned after saving a calibration (for display / sanity checks)."""

    reprojection_error_px: float
    net_height_px: float | None = None
    table_corners_ordered: list[Point2D]


class MatchSegment(BaseModel):
    id: str
    source_id: str
    segment_id: str | None = None
    name: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    duration_sec: float = Field(ge=0.0)
    status: Literal["extracting", "ready", "failed"] = "extracting"
    max_height: int = 1080
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    handedness: Handedness = "right"
    scenes_gaps: bool = True
    player_reference: PlayerReference | None = None
    calibration: CalibrationConfig | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    error: str | None = None


class JobStatus(BaseModel):
    job_id: str
    kind: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    message: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None


class CreateSourceRequest(BaseModel):
    url: str = Field(min_length=4, description="URL de YouTube o ruta a un fichero local")
    proxy_height: int = Field(default=360, ge=144, le=720)


class CreateSourceResponse(BaseModel):
    source: SourceVideo
    job: JobStatus


class DetectedPerson(BaseModel):
    bbox: BBox
    confidence: float


class FindPlayerRequest(BaseModel):
    references: list[PlayerReference] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def require_player(self) -> FindPlayerRequest:
        if all(r.excluded for r in self.references):
            raise ValueError("Marca al menos una vez al jugador que buscas")
        return self

    handedness: Handedness = "right"
    sample_interval_sec: float = Field(default=5.0, ge=0.5, le=30.0)
    min_segment_sec: float = Field(default=60.0, ge=2.0, le=1800.0)
    merge_gap_sec: float = Field(default=60.0, ge=1.0, le=1800.0)
    similarity_threshold: float = Field(default=0.5, ge=0.05, le=0.95)


class RecomputeSegmentsRequest(BaseModel):
    min_segment_sec: float = Field(default=60.0, ge=2.0, le=1800.0)
    merge_gap_sec: float = Field(default=60.0, ge=1.0, le=1800.0)
    similarity_threshold: float = Field(default=0.5, ge=0.05, le=0.95)


class ScanSample(BaseModel):
    t: float
    score: float
    bbox: BBox | None = None


class ScanResult(BaseModel):
    source_id: str
    sample_interval_sec: float
    detector: Literal["yolo", "sliding-window"]
    samples: list[ScanSample]


class UpdateSegmentsRequest(BaseModel):
    segments: list[PlayerSegmentCandidate]


class UpdateMatchRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    scenes_gaps: bool | None = None

    @model_validator(mode="after")
    def require_any(self) -> UpdateMatchRequest:
        if self.name is None and self.scenes_gaps is None:
            raise ValueError("Indica al menos un cambio")
        return self


RenameMatchRequest = UpdateMatchRequest


class ExtractMatchRequest(BaseModel):
    source_id: str
    name: str = Field(min_length=1, max_length=120)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    segment_id: str | None = None
    max_height: int = Field(default=1080, ge=240, le=2160)
    precise_cuts: bool = False
    handedness: Handedness = "right"
    scenes_gaps: bool = True
    player_reference: PlayerReference | None = None

    @model_validator(mode="after")
    def validate_times(self) -> ExtractMatchRequest:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be greater than start_sec")
        return self


class ExtractMatchResponse(BaseModel):
    match: MatchSegment
    job: JobStatus


class StrokeLabel(BaseModel):
    """What the user says a detected stroke really is."""

    time: float = Field(ge=0.0)
    kind: Literal["forehand", "backhand", "serve", "none"]
    mine: bool


class RallyWinner(BaseModel):
    """Who won the rally served at ``time``; null withdraws the answer."""

    time: float = Field(ge=0.0)
    winner: Literal["me", "rival", "none"] | None


class ReelClip(BaseModel):
    """One rally interval to include in an exported MP4 reel."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)

    @model_validator(mode="after")
    def check_bounds(self) -> ReelClip:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be greater than start_sec")
        return self


class ReelRequest(BaseModel):
    """Request body for POST /api/matches/{match_id}/reel."""

    title: str = Field(default="jugadas", max_length=120)
    clips: list[ReelClip] = Field(min_length=1, max_length=120)


class ExportMatchRequest(BaseModel):
    """Request body for POST /api/matches/{match_id}/export."""

    player_name: str = Field(default="Tú", max_length=32)
    rival_name: str = Field(default="Rival", max_length=32)
    show_score: bool = True
    show_trail: bool = False
    show_3d: bool = False
    style_3d: Literal["ball", "players"] = "players"
    camera_3d: Literal["orbit", "follow"] = "orbit"


class ExportHighlightsRequest(BaseModel):
    """Request body for POST /api/matches/{match_id}/highlights/export."""

    player_name: str = Field(default="Tú", max_length=32)
    rival_name: str = Field(default="Rival", max_length=32)
    show_score: bool = True
    show_trail: bool = True
    show_3d: bool = True
    style_3d: Literal["ball", "players"] = "players"
    camera_3d: Literal["orbit", "follow"] = "orbit"
    top_n: int = Field(default=8, ge=3, le=20)
    only_won: bool = True
    vertical: bool = False


class Export3DRallyRequest(BaseModel):
    """Request body for POST /api/matches/{match_id}/scenes/{rally}/export."""

    vertical: bool = False
    camera_mode: Literal["cinematic", "wide", "follow"] = "cinematic"
    show_speed: bool = True
    slow_mo: bool = False
    include_players: bool = False


class ExportPdfRequest(BaseModel):
    """Request body for POST /api/matches/{match_id}/report/pdf."""

    player_name: str = Field(default="Tú", max_length=32)
    rival_name: str = Field(default="Rival", max_length=32)
    anonymize: bool = False
    lang: Literal["es", "en"] = "es"


CoachPatternId = Literal[
    "serve_long",
    "serve_short",
    "serve_faults",
    "serve_overall",
    "receive_direct_errors",
    "receive_err_vs_short",
    "receive_err_vs_long",
    "receive_vs_short",
    "receive_vs_long",
    "receive_err_vs_back",
    "receive_err_vs_top",
    "receive_return_long",
    "receive_return_short",
    "receive_overall",
    "third_errors",
    "third_forehand_errors",
    "third_backhand_errors",
    "long_rallies",
    "stroke_forehand",
    "stroke_backhand",
    "net_misses",
    "out_misses",
    "ball_zone",
    "spin_back_open",
    "spin_back_lift_win",
    "spin_back_control",
    "spin_top_control",
]


class CoachBallZoneMeta(BaseModel):
    row: Literal["short", "mid", "long"] = "long"
    col: Literal["left", "center", "right"] = "center"


class CoachPinRequest(BaseModel):
    """Pin a match focus pattern into the weekly training plan."""

    pattern_id: CoachPatternId
    meta: CoachBallZoneMeta | None = None


class CoachSessionRequest(BaseModel):
    """Log one completed practice session for a drill."""

    hits: int = Field(ge=0, le=200)
    total: int = Field(ge=1, le=200)

    @model_validator(mode="after")
    def check_hits(self) -> CoachSessionRequest:
        if self.hits > self.total:
            raise ValueError("hits cannot exceed total")
        return self


class YouTubeCookiesRequest(BaseModel):
    """Netscape-format cookies.txt content supplied by the user for yt-dlp."""

    content: str = Field(min_length=1, max_length=524_288)


class ScoreboardSide(BaseModel):
    """End of the table whose player has the left number of the scoreboard."""

    left: Literal["near", "far"]


class HealthResponse(BaseModel):
    status: str = "ok"
    gpu_available: bool = False
    gpu_name: str | None = None
    person_detector: bool = False
