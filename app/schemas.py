"""Validated request models.

Every external input passes through these Pydantic models, which bound
numeric ranges, list lengths and string formats so malformed or hostile
payloads are rejected before any processing happens.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.navic import POSITIONING_SYSTEM, SERVICE_AREA, in_service_area

ObjectClass = Literal["person", "vehicle", "building", "boat"]

Latitude = Annotated[float, Field(ge=-90.0, le=90.0)]
Longitude = Annotated[float, Field(ge=-180.0, le=180.0)]
SafeId = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.\-]+$")]

MAX_FRAMES = 5_000
MAX_DETECTIONS_PER_FRAME = 300
# Whole-mission cap: bounds the work one request can trigger (the demo sortie has 266).
MAX_TOTAL_DETECTIONS = 20_000
MAX_GROUND_TRUTH = 10_000


class StrictModel(BaseModel):
    """Base model that rejects unknown fields."""

    model_config = ConfigDict(extra="forbid")


class CameraIntrinsics(StrictModel):
    """Pinhole camera intrinsics with Brown-Conrady radial distortion (k1, k2)."""

    fx: float = Field(1400.0, gt=0, le=100_000)
    fy: float = Field(1400.0, gt=0, le=100_000)
    cx: float = Field(960.0, ge=0, le=20_000)
    cy: float = Field(540.0, ge=0, le=20_000)
    width: int = Field(1920, ge=16, le=20_000)
    height: int = Field(1080, ge=16, le=20_000)
    k1: float = Field(0.0, ge=-1.0, le=1.0)
    k2: float = Field(0.0, ge=-1.0, le=1.0)


class Pose(StrictModel):
    """UAV NavIC position (altitude above mean sea level) and camera attitude.

    yaw: heading in degrees clockwise from true north.
    pitch: gimbal pitch in degrees; 0 = horizon, -90 = straight down (nadir).
    roll: camera roll in degrees, positive = right side down.
    """

    lat: Latitude
    lon: Longitude
    alt_m: float = Field(ge=-500.0, le=10_000.0)
    yaw_deg: float = Field(0.0, ge=-360.0, le=360.0)
    pitch_deg: float = Field(-90.0, ge=-90.0, le=30.0)
    roll_deg: float = Field(0.0, ge=-45.0, le=45.0)

    @model_validator(mode="after")
    def _inside_navic_coverage(self) -> Pose:
        if not in_service_area(self.lat, self.lon):
            lat_min, lat_max, lon_min, lon_max = SERVICE_AREA
            raise ValueError(
                f"position {self.lat:.4f}, {self.lon:.4f} is outside the NavIC service area "
                f"({lat_min}..{lat_max}° lat, {lon_min}..{lon_max}° lon)"
            )
        return self


class Detection(StrictModel):
    """A single object detection in image pixel coordinates."""

    cls: ObjectClass
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: tuple[float, float, float, float] = Field(description="x1, y1, x2, y2 in pixels")
    object_id: SafeId | None = Field(None, description="Optional ground-truth link for evaluation")

    @field_validator("bbox")
    @classmethod
    def _valid_bbox(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x1, y1, x2, y2 = v
        if not (0 <= x1 < x2 <= 20_000 and 0 <= y1 < y2 <= 20_000):
            raise ValueError("bbox must satisfy 0 <= x1 < x2 and 0 <= y1 < y2 within image bounds")
        return v


class Frame(Pose):
    """One video frame: its timestamp, NavIC fix, camera attitude and detections.

    Only NavIC fixes are accepted (``positioning`` must be "NavIC"); GPS-derived telemetry is rejected.
    """

    frame_id: int = Field(ge=0, le=10_000_000)
    timestamp: datetime
    positioning: Literal["NavIC"] = POSITIONING_SYSTEM
    navic_satellites: int | None = Field(None, ge=0, le=20, description="NavIC satellites used in the fix")
    hdop: float | None = Field(None, ge=0.0, le=99.9, description="Horizontal dilution of precision of the NavIC fix")
    detections: list[Detection] = Field(default_factory=list, max_length=MAX_DETECTIONS_PER_FRAME)


class GroundTruthObject(StrictModel):
    """Surveyed true position of an object, used to evaluate georeferencing accuracy."""

    object_id: SafeId
    cls: ObjectClass
    lat: Latitude
    lon: Longitude


class MissionInput(StrictModel):
    """A complete UAV mission submitted for analysis."""

    mission_id: SafeId = "uploaded-mission"
    camera: CameraIntrinsics = Field(default_factory=CameraIntrinsics)
    ground_elevation_m: float = Field(0.0, ge=-500.0, le=9_000.0)
    min_confidence: float = Field(0.35, ge=0.0, le=1.0)
    frames: list[Frame] = Field(min_length=1, max_length=MAX_FRAMES)
    ground_truth: list[GroundTruthObject] = Field(default_factory=list, max_length=MAX_GROUND_TRUTH)

    @model_validator(mode="after")
    def _bounded_detections(self) -> MissionInput:
        total = sum(len(frame.detections) for frame in self.frames)
        if total > MAX_TOTAL_DETECTIONS:
            raise ValueError(f"mission has {total} detections; the limit is {MAX_TOTAL_DETECTIONS}")
        return self

    @model_validator(mode="after")
    def _altitude_above_ground(self) -> MissionInput:
        for frame in self.frames:
            if frame.alt_m <= self.ground_elevation_m:
                raise ValueError(f"frame {frame.frame_id}: UAV altitude must be above ground elevation")
        return self


class GeoreferenceRequest(StrictModel):
    """Georeference a single pixel."""

    camera: CameraIntrinsics = Field(default_factory=CameraIntrinsics)
    pose: Pose
    u: float = Field(ge=0, le=20_000)
    v: float = Field(ge=0, le=20_000)
    ground_elevation_m: float = Field(0.0, ge=-500.0, le=9_000.0)
