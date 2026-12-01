"""Orchestrates the agents and serialises the result for the API."""

from __future__ import annotations

import time
from typing import Any

from app.accuracy import evaluate
from app.agents import (
    Agent,
    CoordinatorAgent,
    DamageAssessmentAgent,
    GeoreferencingAgent,
    LogisticsAgent,
    MissionState,
    PerceptionAgent,
    PrioritizationAgent,
)
from app.agents.perception import navic_fix_ok
from app.context import GeoContext
from app.navic import POSITIONING_LABEL
from app.schemas import MissionInput


def build_agents(use_llm: bool) -> list[Agent]:
    return [
        PerceptionAgent(),
        GeoreferencingAgent(),
        DamageAssessmentAgent(),
        PrioritizationAgent(),
        LogisticsAgent(),
        CoordinatorAgent(use_llm=use_llm),
    ]


def run_mission(mission: MissionInput, context: GeoContext | None, use_llm: bool = True) -> MissionState:
    """Run every agent in order over a shared blackboard."""
    state = MissionState(mission=mission, context=context)
    timings = []
    for agent in build_agents(use_llm):
        start = time.perf_counter()
        agent.run(state)
        timings.append({"agent": agent.name, "role": agent.role, "ms": round((time.perf_counter() - start) * 1000, 1)})
    state.report["timings"] = timings
    return state


def serialise(state: MissionState) -> dict[str, Any]:
    """JSON-ready view of a finished run (raw detections are exported separately)."""
    ctx = state.context
    perception = {k: v for k, v in state.perception.items() if k != "accepted_index"}
    layers: dict[str, Any] = {
        "flight_path": [[round(a, 6), round(b, 6)] for a, b in state.flight_path],
        "navic_fixes": [
            {
                "frame_id": f.frame_id,
                "time": f.timestamp.isoformat(),
                "lat": round(f.lat, 6),
                "lon": round(f.lon, 6),
                "alt_m": round(f.alt_m, 1),
                "satellites": f.navic_satellites,
                "hdop": f.hdop,
                "usable": navic_fix_ok(f.navic_satellites, f.hdop),
            }
            for f in state.mission.frames
            if f.frame_id % 5 == 0 or not navic_fix_ok(f.navic_satellites, f.hdop)
        ],
        "footprints": [[[round(a, 6), round(b, 6)] for a, b in fp] for fp in state.footprints],
        "tracks": [
            {
                "id": t.track_id,
                "cls": t.cls,
                "lat": t.lat,
                "lon": t.lon,
                "confidence": t.confidence,
                "observations": t.observations,
                "status": t.status,
                "flood_depth_m": t.flood_depth_m,
                "first_seen": t.first_seen.isoformat(),
            }
            for t in state.tracks
        ],
        "closed_roads": state.plan.get("closed_roads", []),
    }
    if ctx is not None:
        layers.update(
            {
                "flood_zones": [
                    {"id": z.zone_id, "name": z.name, "depth_m": z.depth_m, "polygon": [list(p) for p in z.polygon]}
                    for z in ctx.flood_zones
                ],
                "facilities": [
                    {
                        "id": f.facility_id,
                        "name": f.name,
                        "kind": f.kind,
                        "lat": f.location[0],
                        "lon": f.location[1],
                        "capacity": f.capacity,
                    }
                    for f in [*ctx.hospitals, *ctx.shelters]
                ],
                "depots": [
                    {
                        "id": d.depot_id,
                        "name": d.name,
                        "lat": d.location[0],
                        "lon": d.location[1],
                        "resources": d.resources,
                    }
                    for d in ctx.depots
                ],
            }
        )
    return {
        "mission_id": state.mission.mission_id,
        "area": ctx.name if ctx else None,
        "positioning": POSITIONING_LABEL,
        "perception": perception,
        "detections_count": len(state.detections),
        "damage": state.damage,
        "zones": state.zones,
        "plan": {k: v for k, v in state.plan.items() if k != "closed_roads"},
        "report": state.report,
        "accuracy": evaluate(state.detections, state.tracks, state.mission.ground_truth),
        "trace": [{"agent": s.agent, "action": s.action, "detail": s.detail} for s in state.trace],
        "layers": layers,
        "warnings": state.warnings,
    }
