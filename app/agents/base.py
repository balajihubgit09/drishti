"""Shared state and the agent interface.

Agents communicate only through :class:`MissionState` (a blackboard). Each
agent reads what earlier agents produced, makes decisions, writes its
findings back and logs its reasoning to the trace so every recommendation
can be explained.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.context import GeoContext
from app.geo import LatLon
from app.schemas import MissionInput


@dataclass(slots=True)
class GeoDetection:
    """A single detection with its estimated ground position."""

    frame_id: int
    timestamp: datetime
    cls: str
    confidence: float
    bbox: tuple[float, float, float, float]
    lat: float
    lon: float
    object_id: str | None = None


@dataclass(slots=True)
class TrackedObject:
    """An object fused from multiple detections across frames (multi-view fusion)."""

    track_id: str
    cls: str
    lat: float
    lon: float
    confidence: float
    observations: int
    first_seen: datetime
    last_seen: datetime
    weight: float = 0.0
    object_ids: dict[str, int] = field(default_factory=dict)
    flood_depth_m: float = 0.0
    status: str = "unassessed"

    @property
    def location(self) -> LatLon:
        return self.lat, self.lon

    @property
    def dominant_object_id(self) -> str | None:
        return max(self.object_ids, key=self.object_ids.__getitem__) if self.object_ids else None


@dataclass(slots=True)
class TraceStep:
    agent: str
    action: str
    detail: str


@dataclass(slots=True)
class MissionState:
    """Blackboard shared by all agents during one analysis run."""

    mission: MissionInput
    context: GeoContext | None
    detections: list[GeoDetection] = field(default_factory=list)
    tracks: list[TrackedObject] = field(default_factory=list)
    footprints: list[list[LatLon]] = field(default_factory=list)
    flight_path: list[LatLon] = field(default_factory=list)
    perception: dict[str, Any] = field(default_factory=dict)
    damage: dict[str, Any] = field(default_factory=dict)
    zones: list[dict[str, Any]] = field(default_factory=list)
    plan: dict[str, Any] = field(default_factory=dict)
    report: dict[str, Any] = field(default_factory=dict)
    trace: list[TraceStep] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def log(self, agent: str, action: str, detail: str) -> None:
        self.trace.append(TraceStep(agent, action, detail))


class Agent(ABC):
    """An autonomous step in the pipeline with a single responsibility."""

    name: str = "agent"
    role: str = ""

    @abstractmethod
    def run(self, state: MissionState) -> None:
        """Read from and write to ``state``."""

    def log(self, state: MissionState, action: str, detail: str) -> None:
        state.log(self.name, action, detail)
