"""Synthetic UAV mission generator.

Builds a realistic post-flood survey over the demo context: true object
positions are projected into each frame with the *true* camera pose, then
the telemetry is corrupted with NavIC / IMU noise and the boxes with pixel
jitter, missed detections and low-confidence false positives. Because the
true positions are known, the georeferencing error of the pipeline can be
measured honestly.

UAV positions come only from NavIC: the simulator writes the receiver's
``$GIGGA`` NMEA log and the mission telemetry is parsed back from that log,
exactly as a real post-flight upload would be.
"""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta

from app.context import DEMO_GROUND_ELEVATION_M, GeoContext
from app.geo import LatLon, offset_latlon
from app.georef import CameraModel
from app.navic import NavicFix, format_gga, parse_nmea
from app.schemas import CameraIntrinsics, Detection, Frame, GroundTruthObject, MissionInput, Pose

FLIGHT_AGL_M = 80.0
OBJECT_SIZE_M = {"person": 0.8, "vehicle": 4.5, "boat": 5.0, "building": 12.0}

FRAME_INTERVAL_S = 2.0

# NavIC SPS (L5 + S dual-frequency) error model, 1-sigma. ISRO specifies < 20 m (2σ, 3D);
# observed horizontal accuracy over South India is typically a few metres. Errors are modelled
# as a slowly varying Gauss-Markov bias (ionosphere/ephemeris/clock) plus white receiver noise.
NAVIC_BIAS_H_SIGMA_M = 2.0
NAVIC_BIAS_V_SIGMA_M = 3.0
NAVIC_BIAS_TAU_S = 120.0
NAVIC_WHITE_H_SIGMA_M = 0.8
NAVIC_WHITE_V_SIGMA_M = 1.2
NAVIC_DEGRADED_FIX_RATE = 0.02  # brief loss of satellites behind obstructions -> fix rejected
YAW_SIGMA_DEG = 0.5
TILT_SIGMA_DEG = 0.3
PIXEL_SIGMA = 3.0
DETECTION_PROBABILITY = 0.92
FALSE_POSITIVE_RATE = 0.04


def _ground_truth(ctx: GeoContext, rng: random.Random) -> list[GroundTruthObject]:
    objects: list[GroundTruthObject] = []

    def add(cls: str, point: LatLon) -> None:
        objects.append(
            GroundTruthObject(
                object_id=f"{cls[:3].upper()}-{len(objects) + 1:04d}", cls=cls, lat=point[0], lon=point[1]
            )
        )

    # Buildings: a few in the deep-water belt have collapsed / are fully submerged (absent post-event).
    for _, loc in ctx.pre_event_buildings:
        if ctx.flood_depth_at(loc) >= 1.0 and rng.random() < 0.3:
            continue
        add("building", loc)

    # Stranded people clustered near flooded buildings (rooftops, upper floors).
    flooded = [loc for _, loc in ctx.pre_event_buildings if ctx.flood_depth_at(loc) > 0]
    rng.shuffle(flooded)
    for loc in flooded[:9]:
        for k in range(rng.randint(1, 6)):
            add("person", offset_latlon(loc, 6 * (k % 3) - 6 + rng.uniform(-1, 1), 6 * (k // 3) + rng.uniform(-1, 1)))

    # People and vehicles moving about on dry ground.
    for _ in range(14):
        p = offset_latlon(ctx.center, rng.uniform(-430, 430), rng.uniform(-430, 430))
        add("person" if rng.random() < 0.5 else "vehicle", p)

    # Vehicles caught in flood water and local fishing boats used for self-rescue.
    for loc in flooded[9:17]:
        add("vehicle", offset_latlon(loc, rng.uniform(15, 25), rng.uniform(-10, 10)))
    for loc in flooded[17:19]:
        add("boat", offset_latlon(loc, rng.uniform(-25, -18), rng.uniform(-8, 8)))
    return objects


def _flight_plan() -> list[tuple[float, float, float, float]]:
    """Lawn-mower survey: (north, east, yaw, pitch) waypoints relative to the centre."""
    waypoints = []
    for line, east in enumerate(range(-440, 441, 80)):
        norths = list(range(-450, 451, 35))
        yaw = 0.0
        if line % 2:
            norths.reverse()
            yaw = 180.0
        pitch = -90.0 if line % 3 else -78.0  # every third line flown with an oblique gimbal
        waypoints.extend((n, float(east), yaw, pitch) for n in norths)
    return waypoints


def _bbox(cls: str, uv: tuple[float, float], range_m: float, cam: CameraIntrinsics, rng: random.Random):
    size_px = OBJECT_SIZE_M[cls] * cam.fx / range_m
    u = uv[0] + rng.gauss(0, PIXEL_SIGMA)
    v = uv[1] + rng.gauss(0, PIXEL_SIGMA)
    w = max(4.0, size_px * rng.uniform(0.9, 1.1))
    # Buildings are centred on their footprint; upright objects are anchored at the bottom-centre.
    box = (u - w / 2, v - w / 2, u + w / 2, v + w / 2) if cls == "building" else (u - w / 2, v - w, u + w / 2, v)
    if box[0] < 0 or box[1] < 0 or box[2] > cam.width or box[3] > cam.height:
        return None
    return tuple(round(x, 1) for x in box)


class _NavicErrorModel:
    """First-order Gauss-Markov bias + white noise for each axis (north, east, up)."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.sigmas = (NAVIC_BIAS_H_SIGMA_M, NAVIC_BIAS_H_SIGMA_M, NAVIC_BIAS_V_SIGMA_M)
        self.bias = [rng.gauss(0, s) for s in self.sigmas]
        self.a = math.exp(-FRAME_INTERVAL_S / NAVIC_BIAS_TAU_S)

    def step(self) -> tuple[float, float, float]:
        k = math.sqrt(1 - self.a * self.a)
        self.bias = [self.a * b + k * self.rng.gauss(0, s) for b, s in zip(self.bias, self.sigmas, strict=True)]
        n, e, u = self.bias
        g = self.rng.gauss
        return n + g(0, NAVIC_WHITE_H_SIGMA_M), e + g(0, NAVIC_WHITE_H_SIGMA_M), u + g(0, NAVIC_WHITE_V_SIGMA_M)


def generate_demo_mission(ctx: GeoContext, seed: int = 42) -> MissionInput:
    """Generate the deterministic demo mission for ``ctx``."""
    return generate_demo_sortie(ctx, seed)[0]


def generate_demo_sortie(ctx: GeoContext, seed: int = 42) -> tuple[MissionInput, str]:
    """Generate the demo mission and the onboard NavIC NMEA log its telemetry was parsed from."""
    rng = random.Random(seed)
    navic = _NavicErrorModel(rng)
    nmea_lines: list[str] = []
    cam = CameraIntrinsics(fx=1400, fy=1400, cx=960, cy=540, width=1920, height=1080, k1=-0.05, k2=0.01)
    truth = _ground_truth(ctx, rng)
    start = datetime(2026, 12, 1, 6, 0, tzinfo=UTC)
    ground = DEMO_GROUND_ELEVATION_M
    frames: list[Frame] = []

    for fid, (north, east, yaw, pitch) in enumerate(_flight_plan()):
        lat, lon = offset_latlon(ctx.center, north, east)
        true_pose = Pose(lat=lat, lon=lon, alt_m=ground + FLIGHT_AGL_M, yaw_deg=yaw, pitch_deg=pitch, roll_deg=0.0)
        true_cam = CameraModel(cam, true_pose, ground)

        detections: list[Detection] = []
        for obj in truth:
            uv = true_cam.ground_to_pixel((obj.lat, obj.lon))
            if not true_cam.in_image(uv) or rng.random() > DETECTION_PROBABILITY:
                continue
            box = _bbox(obj.cls, uv, FLIGHT_AGL_M / max(0.2, abs(math.sin(math.radians(pitch)))), cam, rng)
            if box is None:
                continue
            detections.append(
                Detection(cls=obj.cls, confidence=round(rng.uniform(0.55, 0.97), 2), bbox=box, object_id=obj.object_id)
            )
        if rng.random() < FALSE_POSITIVE_RATE:
            u, v = rng.uniform(100, 1800), rng.uniform(100, 1000)
            detections.append(
                Detection(
                    cls=rng.choice(["person", "vehicle"]),
                    confidence=round(rng.uniform(0.2, 0.45), 2),
                    bbox=(u, v - 20, u + 20, v),
                )
            )

        # NavIC receiver output: true position plus NavIC error, encoded as $GIGGA and parsed back.
        timestamp = start + timedelta(seconds=FRAME_INTERVAL_S * fid)
        err_n, err_e, err_u = navic.step()
        n_lat, n_lon = offset_latlon((lat, lon), err_n, err_e)
        degraded = rng.random() < NAVIC_DEGRADED_FIX_RATE
        sentence = format_gga(
            NavicFix(
                timestamp=timestamp,
                lat=n_lat,
                lon=n_lon,
                alt_m=ground + FLIGHT_AGL_M + err_u,
                satellites=3 if degraded else rng.choice((6, 7, 7)),
                hdop=round(rng.uniform(6.0, 9.0) if degraded else rng.uniform(1.3, 2.6), 1),
                quality=1,
            )
        )
        nmea_lines.append(sentence)
        fix = parse_nmea(sentence, timestamp.date()).fixes[0]
        frames.append(
            Frame(
                frame_id=fid,
                timestamp=fix.timestamp,
                lat=fix.lat,
                lon=fix.lon,
                alt_m=fix.alt_m,
                navic_satellites=fix.satellites,
                hdop=fix.hdop,
                yaw_deg=round(yaw + rng.gauss(0, YAW_SIGMA_DEG), 3),
                pitch_deg=round(max(-90.0, pitch + rng.gauss(0, TILT_SIGMA_DEG)), 3),
                roll_deg=round(rng.gauss(0, TILT_SIGMA_DEG), 3),
                detections=detections,
            )
        )

    mission = MissionInput(
        mission_id="velachery-flood-sortie-01",
        camera=cam,
        ground_elevation_m=ground,
        frames=frames,
        ground_truth=truth,
    )
    return mission, "\n".join(nmea_lines) + "\n"
