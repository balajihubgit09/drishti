"""Prioritization agent: groups incidents into zones and ranks them with explainable scores."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from app.agents.base import Agent, MissionState
from app.geo import LatLon, centroid, haversine_m, to_local_ne

CLUSTER_LINK_M = 80.0
ATTACH_RADIUS_M = 150.0
POPULATION_RADIUS_M = 150.0
# Upper bound on incidents that define zones. Real sorties produce tens to hundreds; the cap keeps a
# hostile upload (tens of thousands of distinct "stranded people") from pinning the CPU. Deepest water first.
MAX_ZONE_SEEDS = 2_000
# Grid cells are slightly larger than the search radius so tangent-plane distortion can never hide a neighbour.
_GRID_MARGIN = 1.05

# (weight, normaliser, human description). Weights sum to 1.0.
FACTORS: dict[str, tuple[float, float, str]] = {
    "stranded_people": (0.40, 10.0, "people detected in flood water"),
    "flood_depth": (0.20, 2.0, "maximum water depth (m)"),
    "building_damage": (0.15, 6.0, "weighted damaged / missing buildings"),
    "population_exposure": (0.15, 3000.0, "residents within 150 m"),
    "hospital_distance": (0.10, 3000.0, "distance to nearest hospital (m)"),
}
PRIORITY_LEVELS = ((0.60, "Critical"), (0.40, "High"), (0.20, "Medium"), (0.0, "Low"))


def priority_label(score: float) -> str:
    return next(label for threshold, label in PRIORITY_LEVELS if score >= threshold)


def _grid(points: list[LatLon], cell_m: float) -> tuple[dict[tuple[int, int], list[int]], list[tuple[int, int]]]:
    """Bucket points into square cells of ``cell_m`` metres on a local tangent plane."""
    origin = points[0]
    cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    keys = []
    for i, p in enumerate(points):
        n, e = to_local_ne(origin, p)
        key = (math.floor(n / cell_m), math.floor(e / cell_m))
        cells[key].append(i)
        keys.append(key)
    return cells, keys


def _cluster(points: list[LatLon], link_m: float) -> list[list[int]]:
    """Single-linkage clustering with union-find.

    Points are bucketed into a spatial grid so only neighbouring cells are compared: the result is
    identical to comparing every pair, without the O(n²) cost on large inputs.
    """
    if not points:
        return []
    parent = list(range(len(points)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cells, keys = _grid(points, link_m * _GRID_MARGIN)
    for i, (ci, cj) in enumerate(keys):
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for j in cells.get((ci + di, cj + dj), ()):
                    if j > i and haversine_m(points[i], points[j]) <= link_m:
                        parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(points)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


class PrioritizationAgent(Agent):
    name = "Prioritization"
    role = "Clusters incidents into response zones and scores them on life-safety and vulnerability factors."

    def run(self, state: MissionState) -> None:
        ctx = state.context
        seeds: list[dict[str, Any]] = []  # life-safety incidents that define zones
        attached: list[dict[str, Any]] = []  # secondary impacts that join the nearest zone
        for t in state.tracks:
            item = {"kind": f"{t.cls}:{t.status}", "loc": t.location, "depth": t.flood_depth_m}
            if (t.cls == "person" and (t.status == "stranded" or ctx is None)) or (
                t.cls == "building" and t.status == "severe"
            ):
                seeds.append(item)
            elif (t.cls == "building" and t.status == "moderate") or (t.cls == "vehicle" and t.status == "submerged"):
                attached.append(item)
        for m in state.damage.get("missing_buildings", []):
            seeds.append({"kind": "building:missing", "loc": (m["lat"], m["lon"]), "depth": m["flood_depth_m"]})

        if not seeds:
            self.log(state, "rank", "No life-safety incidents requiring a response zone were identified.")
            return
        if len(seeds) > MAX_ZONE_SEEDS:
            seeds.sort(key=lambda i: i["depth"], reverse=True)
            state.warnings.append(
                f"{len(seeds)} life-safety incidents exceed the planning limit of {MAX_ZONE_SEEDS}: response zones "
                "were built from the deepest-water incidents only. Damage counts still include every object."
            )
            seeds = seeds[:MAX_ZONE_SEEDS]

        clusters = [[seeds[k] for k in members] for members in _cluster([i["loc"] for i in seeds], CLUSTER_LINK_M)]
        centers = [centroid([i["loc"] for i in items]) for items in clusters]
        # Attach each secondary impact to the nearest zone centre within ATTACH_RADIUS_M (grid lookup, not all pairs).
        cell_m = ATTACH_RADIUS_M * _GRID_MARGIN
        center_cells, _ = _grid(centers, cell_m)
        for item in attached:
            n, e = to_local_ne(centers[0], item["loc"])  # _grid uses its first point as the origin
            ci, cj = math.floor(n / cell_m), math.floor(e / cell_m)
            candidates = [
                (haversine_m(item["loc"], centers[c]), c)
                for di in (-1, 0, 1)
                for dj in (-1, 0, 1)
                for c in center_cells.get((ci + di, cj + dj), ())
            ]
            if candidates:
                dist, best = min(candidates)
                if dist <= ATTACH_RADIUS_M:
                    clusters[best].append(item)

        zones = []
        for items, center in zip(clusters, centers, strict=True):
            kinds = [i["kind"] for i in items]
            raw = {
                "stranded_people": sum(k in ("person:stranded", "person:unassessed") for k in kinds),
                "flood_depth": max(i["depth"] for i in items),
                "building_damage": kinds.count("building:severe")
                + 0.5 * kinds.count("building:moderate")
                + 1.5 * kinds.count("building:missing"),
                "population_exposure": 0,
                "hospital_distance": 0.0,
            }
            nearest_hospital = None
            if ctx is not None:
                raw["population_exposure"] = sum(
                    pop for cell, pop in ctx.population_cells if haversine_m(cell, center) <= POPULATION_RADIUS_M
                )
                if ctx.hospitals:
                    h = min(ctx.hospitals, key=lambda f: haversine_m(f.location, center))
                    raw["hospital_distance"] = round(haversine_m(h.location, center))
                    nearest_hospital = h.name

            factors = []
            score = 0.0
            for key, (weight, norm, desc) in FACTORS.items():
                contribution = weight * min(raw[key] / norm, 1.0)
                score += contribution
                factors.append(
                    {
                        "factor": key,
                        "description": desc,
                        "value": round(raw[key], 2),
                        "weight": weight,
                        "contribution": round(contribution, 3),
                    }
                )
            factors.sort(key=lambda f: f["contribution"], reverse=True)
            zones.append(
                {
                    "center": {"lat": round(center[0], 6), "lon": round(center[1], 6)},
                    "score": round(score, 3),
                    "priority": priority_label(score),
                    "counts": {
                        "stranded_people": raw["stranded_people"],
                        "severe_buildings": kinds.count("building:severe"),
                        "moderate_buildings": kinds.count("building:moderate"),
                        "missing_buildings": kinds.count("building:missing"),
                        "submerged_vehicles": kinds.count("vehicle:submerged"),
                    },
                    "max_flood_depth_m": raw["flood_depth"],
                    "nearest_hospital": nearest_hospital,
                    "factors": factors,
                    "radius_m": round(max(40.0, max(haversine_m(center, i["loc"]) for i in items) + 20)),
                }
            )

        zones.sort(key=lambda z: z["score"], reverse=True)
        for rank, z in enumerate(zones, start=1):
            z["zone_id"] = f"Z-{rank:02d}"
            z["rank"] = rank
        state.zones = zones

        top = zones[0]
        lead = top["factors"][0]
        self.log(
            state,
            "rank",
            f"Formed {len(zones)} response zones from {len(seeds)} life-safety incidents "
            f"(+{len(attached)} secondary impacts attached). Top: {top['zone_id']} "
            f"({top['priority']}, score {top['score']:.2f}) — driven mainly by {lead['description']} = {lead['value']}.",
        )
