"""Georeferencing agent: pixels → ground coordinates, then multi-view fusion."""

from __future__ import annotations

import math
from collections import defaultdict

from app.agents.base import Agent, GeoDetection, MissionState, TrackedObject
from app.geo import LatLon, to_local_ne
from app.georef import CameraModel, ground_reference_pixel

# Association radius per class (m): detections of the same class closer than this
# are treated as repeated views of one object.
FUSION_RADIUS_M = {"person": 3.5, "vehicle": 6.0, "boat": 6.0, "building": 10.0}
MIN_CONFIDENCE_SINGLE_VIEW = 0.5


class GeoreferencingAgent(Agent):
    name = "Georeferencing"
    role = "Projects each detection onto the ground using the NavIC fix, attitude and camera intrinsics, then fuses repeated views."

    def run(self, state: MissionState) -> None:
        mission = state.mission
        accepted = state.perception.get("accepted_index", {})
        no_hit = 0

        for frame in mission.frames:
            model = CameraModel(mission.camera, frame, mission.ground_elevation_m)
            state.flight_path.append((frame.lat, frame.lon))
            if frame.frame_id % 10 == 0:
                fp = model.footprint()
                if fp:
                    state.footprints.append(fp)
            for i in accepted.get(frame.frame_id, ()):
                det = frame.detections[i]
                ground = model.pixel_to_ground(*ground_reference_pixel(det.cls, det.bbox))
                if ground is None:
                    no_hit += 1
                    continue
                state.detections.append(
                    GeoDetection(
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        cls=det.cls,
                        confidence=det.confidence,
                        bbox=det.bbox,
                        lat=round(ground[0], 7),
                        lon=round(ground[1], 7),
                        object_id=det.object_id,
                    )
                )

        self.log(
            state,
            "georeference",
            f"Ray-cast {len(state.detections)} detections to the ground plane at "
            f"{mission.ground_elevation_m:.1f} m MSL using each frame's NavIC position + gimbal attitude "
            f"and intrinsics (fx={mission.camera.fx:.0f}, k1={mission.camera.k1:+.3f}); "
            f"{no_hit} rays missed the ground (above horizon).",
        )

        state.tracks = fuse_detections(state.detections)
        self.log(
            state,
            "multi_view_fusion",
            f"Fused {len(state.detections)} geo-detections into {len(state.tracks)} unique objects "
            "(confidence-weighted averaging reduces per-frame NavIC/IMU noise; single low-confidence "
            "sightings discarded as probable false positives).",
        )


def fuse_detections(detections: list[GeoDetection]) -> list[TrackedObject]:
    """Greedy, spatially-hashed association of detections into tracked objects."""
    if not detections:
        return []
    origin: LatLon = (detections[0].lat, detections[0].lon)
    tracks: list[TrackedObject] = []
    grids: dict[str, dict[tuple[int, int], list[int]]] = defaultdict(lambda: defaultdict(list))

    for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
        radius = FUSION_RADIUS_M.get(det.cls, 5.0)
        n, e = to_local_ne(origin, (det.lat, det.lon))
        ci, cj = math.floor(n / radius), math.floor(e / radius)
        grid = grids[det.cls]

        best, best_d = None, radius
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for t_idx in grid.get((ci + di, cj + dj), ()):
                    t = tracks[t_idx]
                    tn, te = to_local_ne(origin, (t.lat, t.lon))
                    d = math.hypot(tn - n, te - e)
                    if d < best_d:
                        best, best_d = t_idx, d

        w = det.confidence
        if best is None:
            tracks.append(
                TrackedObject(
                    track_id=f"T-{len(tracks) + 1:04d}",
                    cls=det.cls,
                    lat=det.lat,
                    lon=det.lon,
                    confidence=det.confidence,
                    observations=1,
                    first_seen=det.timestamp,
                    last_seen=det.timestamp,
                    weight=w,
                    object_ids={det.object_id: 1} if det.object_id else {},
                )
            )
            grid[(ci, cj)].append(len(tracks) - 1)
            continue

        t = tracks[best]
        total = t.weight + w
        t.lat = (t.lat * t.weight + det.lat * w) / total
        t.lon = (t.lon * t.weight + det.lon * w) / total
        t.confidence = (t.confidence * t.observations + det.confidence) / (t.observations + 1)
        t.weight = total
        t.observations += 1
        t.first_seen = min(t.first_seen, det.timestamp)
        t.last_seen = max(t.last_seen, det.timestamp)
        if det.object_id:
            t.object_ids[det.object_id] = t.object_ids.get(det.object_id, 0) + 1

    kept = [t for t in tracks if t.observations > 1 or t.confidence >= MIN_CONFIDENCE_SINGLE_VIEW]
    for i, t in enumerate(kept, start=1):
        t.track_id = f"T-{i:04d}"
        t.lat, t.lon = round(t.lat, 7), round(t.lon, 7)
        t.confidence = round(t.confidence, 3)
    return kept
