"""GeoJSON and CSV exports of georeferenced detection records."""

from __future__ import annotations

import csv
import io
from typing import Any

from app.agents.base import GeoDetection
from app.navic import POSITIONING_SYSTEM

CSV_FIELDS = (
    "frame_id",
    "timestamp",
    "class",
    "confidence",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "latitude",
    "longitude",
    "uav_positioning",
)
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def detections_geojson(mission_id: str, detections: list[GeoDetection]) -> dict[str, Any]:
    """RFC 7946 FeatureCollection (coordinates are [longitude, latitude])."""
    return {
        "type": "FeatureCollection",
        "name": mission_id,
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [d.lon, d.lat]},
                "properties": {
                    "frame_id": d.frame_id,
                    "timestamp": d.timestamp.isoformat(),
                    "class": d.cls,
                    "confidence": d.confidence,
                    "bbox": list(d.bbox),
                    "uav_positioning": POSITIONING_SYSTEM,
                },
            }
            for d in detections
        ],
    }


def _safe_cell(value: Any) -> Any:
    """Neutralise spreadsheet formula injection in string cells."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def detections_csv(detections: list[GeoDetection]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_FIELDS)
    for d in detections:
        row = [d.frame_id, d.timestamp.isoformat(), d.cls, d.confidence, *d.bbox, d.lat, d.lon, POSITIONING_SYSTEM]
        writer.writerow([_safe_cell(v) for v in row])
    return buf.getvalue()
