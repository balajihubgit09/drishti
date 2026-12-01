"""Geospatial context: flood extents, road network, facilities, resources, population.

In production these layers come from GIS sources (e.g. ISRO Bhuvan flood
layers, OpenStreetMap roads, census population grids, district disaster
management resource registers). The bundled demo context models a flood
in Velachery, Chennai, using synthetic but realistic values.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import cached_property

from app.geo import LatLon, haversine_m, offset_latlon, point_in_polygon

ROAD_IMPASSABLE_DEPTH_M = 0.3  # standing water above ~30 cm stops ambulances and trucks
RESOURCE_TYPES = ("boat", "ambulance", "rescue_team", "relief_truck")


@dataclass(frozen=True, slots=True)
class FloodZone:
    zone_id: str
    name: str
    depth_m: float
    polygon: tuple[LatLon, ...]


@dataclass(frozen=True, slots=True)
class Facility:
    facility_id: str
    name: str
    kind: str  # "hospital" | "shelter"
    location: LatLon
    capacity: int


@dataclass(frozen=True, slots=True)
class Depot:
    depot_id: str
    name: str
    location: LatLon
    resources: dict[str, int]


@dataclass
class GeoContext:
    name: str
    center: LatLon
    flood_zones: list[FloodZone]
    road_nodes: dict[str, LatLon]
    road_edges: list[tuple[str, str]]
    hospitals: list[Facility]
    shelters: list[Facility]
    depots: list[Depot]
    population_cells: list[tuple[LatLon, int]]  # (cell centre, residents)
    population_cell_size_m: float
    pre_event_buildings: list[tuple[str, LatLon]]
    _depth_cache: dict[LatLon, float] = field(default_factory=dict, repr=False)

    def flood_depth_at(self, point: LatLon) -> float:
        """Maximum flood depth (m) of all zones containing ``point``; 0 if dry."""
        cached = self._depth_cache.get(point)
        if cached is not None:
            return cached
        depth = 0.0
        for zone in self.flood_zones:
            if zone.depth_m > depth and point_in_polygon(point, zone.polygon):
                depth = zone.depth_m
        if len(self._depth_cache) < 50_000:
            self._depth_cache[point] = depth
        return depth

    @cached_property
    def edge_passable(self) -> dict[tuple[str, str], bool]:
        """Whether each road edge is passable by road vehicles (sampled every ~20 m)."""
        result: dict[tuple[str, str], bool] = {}
        for a, b in self.road_edges:
            pa, pb = self.road_nodes[a], self.road_nodes[b]
            steps = max(2, int(haversine_m(pa, pb) // 20))
            passable = all(
                self.flood_depth_at((pa[0] + (pb[0] - pa[0]) * i / steps, pa[1] + (pb[1] - pa[1]) * i / steps))
                < ROAD_IMPASSABLE_DEPTH_M
                for i in range(steps + 1)
            )
            result[(a, b)] = passable
        return result


def _local(center: LatLon, north: float, east: float) -> LatLon:
    lat, lon = offset_latlon(center, north, east)
    return round(lat, 7), round(lon, 7)


def _poly(center: LatLon, pts: list[tuple[float, float]]) -> tuple[LatLon, ...]:
    return tuple(_local(center, n, e) for n, e in pts)


DEMO_CENTER: LatLon = (12.9791, 80.2209)  # Velachery, Chennai
DEMO_GROUND_ELEVATION_M = 6.0


def build_demo_context() -> GeoContext:
    """Deterministically build the Velachery flood demo context."""
    c = DEMO_CENTER
    flood_zones = [
        FloodZone(
            "FZ-1",
            "Lake overflow belt (deep)",
            1.6,
            _poly(c, [(320, -380), (300, -120), (180, -40), (40, -90), (60, -330), (190, -420)]),
        ),
        FloodZone(
            "FZ-2",
            "Low-lying residential (moderate)",
            0.7,
            _poly(c, [(400, -470), (380, 20), (240, 160), (-160, 140), (-200, -220), (60, -480)]),
        ),
        FloodZone(
            "FZ-3",
            "Railway underpass pocket (moderate)",
            0.5,
            _poly(c, [(-250, 200), (-260, 420), (-420, 430), (-410, 210)]),
        ),
    ]

    coords = (-600, -300, 0, 300, 600)
    road_nodes = {f"R{i}{j}": _local(c, n, e) for i, n in enumerate(coords) for j, e in enumerate(coords)}
    road_edges: list[tuple[str, str]] = []
    for i in range(5):
        for j in range(5):
            if j < 4:
                road_edges.append((f"R{i}{j}", f"R{i}{j + 1}"))
            if i < 4:
                road_edges.append((f"R{i}{j}", f"R{i + 1}{j}"))

    hospitals = [
        Facility("H-1", "Government Peripheral Hospital", "hospital", _local(c, -560, 520), 120),
        Facility("H-2", "City Multispeciality Hospital", "hospital", _local(c, 560, 560), 200),
    ]
    shelters = [
        Facility("S-1", "Corporation School Relief Camp", "shelter", _local(c, -470, -200), 400),
        Facility("S-2", "Community Hall Shelter", "shelter", _local(c, 520, 120), 250),
        Facility("S-3", "Kalyana Mandapam Relief Centre", "shelter", _local(c, 20, 520), 300),
    ]
    depots = [
        Depot("D-1", "NDRF Team Staging Point", _local(c, -620, -620), {"boat": 4, "rescue_team": 3}),
        Depot("D-2", "Fire & Rescue Station", _local(c, 620, 300), {"boat": 2, "ambulance": 2}),
        Depot(
            "D-3",
            "District Health & Relief Store",
            _local(c, -620, 620),
            {"ambulance": 4, "relief_truck": 3},
        ),
    ]

    rng = random.Random(7)
    cell = 100.0
    population_cells = []
    for n in range(-450, 451, int(cell)):
        for e in range(-450, 451, int(cell)):
            residential = -250 < n < 420 and -480 < e < 200
            population_cells.append((_local(c, n, e), rng.randint(150, 450) if residential else rng.randint(30, 150)))

    buildings: list[tuple[str, LatLon]] = []
    idx = 0
    for n in range(-420, 421, 70):
        for e in range(-420, 421, 70):
            if rng.random() < 0.55:
                idx += 1
                buildings.append((f"B-{idx:03d}", _local(c, n + rng.uniform(-12, 12), e + rng.uniform(-12, 12))))

    return GeoContext(
        name="Velachery, Chennai — northeast monsoon flood (demo)",
        center=c,
        flood_zones=flood_zones,
        road_nodes=road_nodes,
        road_edges=road_edges,
        hospitals=hospitals,
        shelters=shelters,
        depots=depots,
        population_cells=population_cells,
        population_cell_size_m=cell,
        pre_event_buildings=buildings,
    )


CONTEXT_RADIUS_M = 15_000.0


def context_for(point: LatLon, demo: GeoContext) -> GeoContext | None:
    """Return the demo context if ``point`` lies within its coverage, else ``None``."""
    return demo if haversine_m(point, demo.center) <= CONTEXT_RADIUS_M else None
