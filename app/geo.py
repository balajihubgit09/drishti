"""Small, dependency-free geodesy helpers.

All functions work in WGS84 degrees / metres. Local offsets use an
equirectangular tangent-plane approximation, which is accurate to well
under a centimetre over the few-kilometre extents of a UAV mission.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

EARTH_RADIUS_M = 6_371_008.8

LatLon = tuple[float, float]
Polygon = Sequence[LatLon]


def haversine_m(a: LatLon, b: LatLon) -> float:
    """Great-circle distance in metres between two (lat, lon) points."""
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))


def offset_latlon(origin: LatLon, north_m: float, east_m: float) -> LatLon:
    """Move ``north_m`` / ``east_m`` metres from ``origin`` on a local tangent plane."""
    lat, lon = origin
    dlat = math.degrees(north_m / EARTH_RADIUS_M)
    dlon = math.degrees(east_m / (EARTH_RADIUS_M * math.cos(math.radians(lat))))
    return lat + dlat, lon + dlon


def to_local_ne(origin: LatLon, point: LatLon) -> tuple[float, float]:
    """Inverse of :func:`offset_latlon`: (north, east) metres of ``point`` from ``origin``."""
    north = math.radians(point[0] - origin[0]) * EARTH_RADIUS_M
    east = math.radians(point[1] - origin[1]) * EARTH_RADIUS_M * math.cos(math.radians(origin[0]))
    return north, east


def point_in_polygon(point: LatLon, polygon: Polygon) -> bool:
    """Ray-casting point-in-polygon test (polygon given as (lat, lon) vertices)."""
    lat, lon = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        yi, xi = polygon[i]
        yj, xj = polygon[j]
        if (yi > lat) != (yj > lat):
            x_cross = (xj - xi) * (lat - yi) / (yj - yi) + xi
            if lon < x_cross:
                inside = not inside
        j = i
    return inside


def polygon_area_m2(polygon: Polygon) -> float:
    """Planar (shoelace) area of a small polygon in square metres."""
    if len(polygon) < 3:
        return 0.0
    origin = polygon[0]
    pts = [to_local_ne(origin, p) for p in polygon]
    area = 0.0
    for (n1, e1), (n2, e2) in zip(pts, pts[1:] + pts[:1], strict=True):
        area += e1 * n2 - e2 * n1
    return abs(area) / 2.0


def centroid(points: Sequence[LatLon]) -> LatLon:
    """Arithmetic mean of a non-empty list of points (fine for small extents)."""
    if not points:
        raise ValueError("centroid() requires at least one point")
    return (
        sum(p[0] for p in points) / len(points),
        sum(p[1] for p in points) / len(points),
    )
