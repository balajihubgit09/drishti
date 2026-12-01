"""Georeferencing accuracy evaluation against surveyed ground truth."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from app.agents.base import GeoDetection, TrackedObject
from app.geo import haversine_m
from app.schemas import GroundTruthObject

TARGET_MEAN_ERROR_M = 10.0


def error_stats(errors: list[float]) -> dict[str, Any]:
    """Summary statistics for a list of positional errors (metres)."""
    if not errors:
        return {"n": 0}
    s = sorted(errors)
    n = len(s)

    def pct(p: float) -> float:
        return s[min(n - 1, max(0, math.ceil(p * n) - 1))]

    mean = sum(s) / n
    return {
        "n": n,
        "mean_m": round(mean, 2),
        "median_m": round(pct(0.5), 2),
        "rmse_m": round(math.sqrt(sum(e * e for e in s) / n), 2),
        "p90_m": round(pct(0.9), 2),
        "max_m": round(s[-1], 2),
        "within_10m_pct": round(100 * sum(e <= TARGET_MEAN_ERROR_M for e in s) / n, 1),
        "meets_target": mean <= TARGET_MEAN_ERROR_M,
    }


def histogram(errors: Iterable[float], bin_m: float = 1.0, bins: int = 12) -> list[dict[str, Any]]:
    counts = [0] * bins
    for e in errors:
        counts[min(bins - 1, int(e // bin_m))] += 1
    return [
        {"label": f"{i * bin_m:g}–{(i + 1) * bin_m:g} m" if i < bins - 1 else f"≥{i * bin_m:g} m", "count": c}
        for i, c in enumerate(counts)
    ]


def evaluate(
    detections: list[GeoDetection], tracks: list[TrackedObject], truth: list[GroundTruthObject]
) -> dict[str, Any]:
    """Compare per-detection and fused positions with ground truth (linked by object_id)."""
    if not truth:
        return {"available": False, "target_mean_m": TARGET_MEAN_ERROR_M}
    gt = {t.object_id: (t.lat, t.lon) for t in truth}
    det_err = [haversine_m((d.lat, d.lon), gt[d.object_id]) for d in detections if d.object_id in gt]
    trk_err = []
    for t in tracks:
        oid = t.dominant_object_id
        if oid in gt:
            trk_err.append(haversine_m(t.location, gt[oid]))
    detected_ids = {t.dominant_object_id for t in tracks if t.dominant_object_id}
    return {
        "available": True,
        "target_mean_m": TARGET_MEAN_ERROR_M,
        "per_detection": error_stats(det_err),
        "fused_objects": error_stats(trk_err),
        "histogram": histogram(det_err),
        "recall_pct": round(100 * len(detected_ids & gt.keys()) / len(gt), 1),
    }
