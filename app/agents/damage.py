"""Damage assessment agent: flood exposure, building damage and multi-temporal change."""

from __future__ import annotations

from collections import Counter

from app.agents.base import Agent, MissionState
from app.context import GeoContext
from app.geo import haversine_m, offset_latlon, point_in_polygon, polygon_area_m2

SEVERE_DEPTH_M = 1.0
MODERATE_DEPTH_M = 0.3
MISSING_BUILDING_RADIUS_M = 15.0
AREA_SAMPLE_STEP_M = 20.0


def classify_building(depth_m: float) -> str:
    if depth_m >= SEVERE_DEPTH_M:
        return "severe"
    if depth_m >= MODERATE_DEPTH_M:
        return "moderate"
    if depth_m > 0:
        return "minor"
    return "not_affected"


def classify_object(cls: str, depth_m: float) -> str:
    if cls == "building":
        return classify_building(depth_m)
    if depth_m <= 0:
        return "safe"
    return {"person": "stranded", "vehicle": "submerged", "boat": "operating"}.get(cls, "in_flood")


class DamageAssessmentAgent(Agent):
    name = "DamageAssessment"
    role = "Overlays objects on flood extents, grades building damage and compares against the pre-event inventory."

    def run(self, state: MissionState) -> None:
        ctx = state.context
        if ctx is None:
            for t in state.tracks:
                t.status = "unassessed"
            state.damage = {"available": False}
            state.warnings.append(
                "No geospatial context covers this mission area: damage, priority and logistics are limited."
            )
            self.log(state, "skip", "No flood extent / GIS layers cover this area; reporting detections only.")
            return

        status_counts: Counter[str] = Counter()
        for t in state.tracks:
            t.flood_depth_m = ctx.flood_depth_at(t.location)
            t.status = classify_object(t.cls, t.flood_depth_m)
            status_counts[f"{t.cls}:{t.status}"] += 1

        # Multi-temporal change detection against the pre-event building inventory.
        buildings_now = [t.location for t in state.tracks if t.cls == "building"]
        missing = []
        for bid, loc in ctx.pre_event_buildings:
            if not any(point_in_polygon(loc, fp) for fp in state.footprints):
                continue  # outside the surveyed area: no evidence either way
            if all(haversine_m(loc, b) > MISSING_BUILDING_RADIUS_M for b in buildings_now):
                missing.append(
                    {"building_id": bid, "lat": loc[0], "lon": loc[1], "flood_depth_m": ctx.flood_depth_at(loc)}
                )

        inundated_m2 = _inundated_area_m2(ctx)
        exposed_population = sum(pop for cell, pop in ctx.population_cells if ctx.flood_depth_at(cell) > 0)
        zone_stats = [
            {
                "zone_id": z.zone_id,
                "name": z.name,
                "depth_m": z.depth_m,
                "area_km2": round(polygon_area_m2(z.polygon) / 1e6, 3),
            }
            for z in ctx.flood_zones
        ]

        def count(cls: str, status: str) -> int:
            return status_counts.get(f"{cls}:{status}", 0)

        state.damage = {
            "available": True,
            "inundated_area_km2": round(inundated_m2 / 1e6, 3),
            "exposed_population": exposed_population,
            "flood_zones": zone_stats,
            "buildings": {
                "severe": count("building", "severe"),
                "moderate": count("building", "moderate"),
                "minor": count("building", "minor"),
                "not_affected": count("building", "not_affected"),
                "missing_since_pre_event": len(missing),
            },
            "people": {"stranded": count("person", "stranded"), "safe": count("person", "safe")},
            "vehicles": {"submerged": count("vehicle", "submerged"), "safe": count("vehicle", "safe")},
            "missing_buildings": missing,
        }
        b = state.damage["buildings"]
        self.log(
            state,
            "flood_overlay",
            f"Inundated area ≈ {state.damage['inundated_area_km2']} km², ~{exposed_population:,} residents exposed. "
            f"{state.damage['people']['stranded']} people and {state.damage['vehicles']['submerged']} vehicles detected in flood water.",
        )
        self.log(
            state,
            "building_damage",
            f"Buildings: {b['severe']} severe (≥{SEVERE_DEPTH_M} m water), {b['moderate']} moderate, {b['minor']} minor, "
            f"{b['not_affected']} dry.",
        )
        self.log(
            state,
            "change_detection",
            f"Compared post-event imagery with the pre-event inventory: {len(missing)} surveyed buildings no longer "
            "visible — flagged as possibly collapsed or fully submerged.",
        )


def _inundated_area_m2(ctx: GeoContext) -> float:
    """Area of the union of flood zones, by grid sampling (handles overlapping zones)."""
    pts = [p for z in ctx.flood_zones for p in z.polygon]
    if not pts:
        return 0.0
    lat_min, lat_max = min(p[0] for p in pts), max(p[0] for p in pts)
    lon_min, lon_max = min(p[1] for p in pts), max(p[1] for p in pts)
    origin = (lat_min, lon_min)
    north_extent = haversine_m(origin, (lat_max, lon_min))
    east_extent = haversine_m(origin, (lat_min, lon_max))
    step = AREA_SAMPLE_STEP_M
    wet = 0
    n = 0.0
    while n <= north_extent:
        e = 0.0
        while e <= east_extent:
            if any(point_in_polygon(offset_latlon(origin, n, e), z.polygon) for z in ctx.flood_zones):
                wet += 1
            e += step
        n += step
    return wet * step * step
