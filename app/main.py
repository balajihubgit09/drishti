"""FastAPI application: REST API + static single-page dashboard."""

from __future__ import annotations

import logging
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.config import settings
from app.context import GeoContext, build_demo_context, context_for
from app.exporters import detections_csv, detections_geojson
from app.georef import CameraModel
from app.navic import parse_nmea
from app.pipeline import run_mission, serialise
from app.schemas import GeoreferenceRequest, MissionInput
from app.security import BodySizeLimitMiddleware, RateLimiter, SecurityHeadersMiddleware
from app.simulation import generate_demo_sortie

logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("drishti")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
ExportFormat = Literal["json", "geojson", "csv"]
NMEA_MAX_BYTES = 2 * 1024 * 1024

app = FastAPI(
    title="Drishti — Agentic Disaster Assessment & Response",
    version=__version__,
    docs_url="/docs" if settings.enable_docs else None,
    redoc_url=None,
    openapi_url="/openapi.json" if settings.enable_docs else None,
)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_body_bytes)
app.add_middleware(SecurityHeadersMiddleware)

_limiter = RateLimiter(settings.rate_limit_per_minute)


def client_key(request: Request) -> str:
    if settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()[:64]
    return request.client.host if request.client else "unknown"


def rate_limited(request: Request) -> None:
    if not _limiter.allow(client_key(request)):
        raise HTTPException(status_code=429, detail="Too many requests — please retry in a minute.")


# ---------------------------------------------------------------------------
# Demo data (generated once, deterministic, cached for the life of the instance)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def demo_context() -> GeoContext:
    return build_demo_context()


@lru_cache(maxsize=1)
def demo_sortie() -> tuple[MissionInput, str]:
    return generate_demo_sortie(demo_context())


def demo_mission() -> MissionInput:
    return demo_sortie()[0]


@lru_cache(maxsize=1)
def demo_state():
    return run_mission(demo_mission(), demo_context())


@lru_cache(maxsize=1)
def demo_result() -> dict[str, Any]:
    return serialise(demo_state())


@lru_cache(maxsize=1)
def demo_frames() -> list[dict[str, Any]]:
    """Compact per-frame telemetry + detections for the annotated mission replay."""
    mission = demo_mission()
    frames = []
    for f in mission.frames:
        fp = CameraModel(mission.camera, f, mission.ground_elevation_m).footprint() or []
        frames.append(
            {
                "id": f.frame_id,
                "t": f.timestamp.isoformat(),
                "lat": round(f.lat, 6),
                "lon": round(f.lon, 6),
                "alt": f.alt_m,
                "yaw": f.yaw_deg,
                "sats": f.navic_satellites,
                "hdop": f.hdop,
                "pitch": f.pitch_deg,
                "fp": [[round(a, 6), round(b, 6)] for a, b in fp],
                "d": [[d.cls, d.confidence, *d.bbox] for d in f.detections if d.confidence >= mission.min_confidence],
            }
        )
    return frames


def _export(mission_id: str, state, fmt: ExportFormat) -> Response:
    if fmt == "csv":
        return Response(
            detections_csv(state.detections),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{mission_id}-detections.csv"'},
        )
    if fmt == "geojson":
        return JSONResponse(
            detections_geojson(mission_id, state.detections),
            media_type="application/geo+json",
            headers={"Content-Disposition": f'attachment; filename="{mission_id}-detections.geojson"'},
        )
    return JSONResponse(serialise(state))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/api/demo")
def demo() -> dict[str, Any]:
    """Full agentic assessment of the bundled Velachery flood mission."""
    return demo_result()


@app.get("/api/demo/frames")
def demo_replay() -> dict[str, Any]:
    cam = demo_mission().camera
    return {"camera": {"width": cam.width, "height": cam.height}, "frames": demo_frames()}


@app.get("/api/demo/mission")
def demo_input() -> Response:
    """The raw demo mission (telemetry + detections) — also a template for uploads."""
    return Response(
        demo_mission().model_dump_json(),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="sample-mission.json"'},
    )


@app.get("/api/demo/navic.nmea")
def demo_navic_log() -> Response:
    """The UAV's onboard NavIC receiver log ($GIGGA sentences) that the demo telemetry was parsed from."""
    return Response(
        demo_sortie()[1],
        media_type="text/plain; charset=us-ascii",
        headers={"Content-Disposition": 'attachment; filename="sortie-01-navic.nmea"'},
    )


@app.get("/api/demo/detections.{fmt}")
def demo_detections(fmt: Literal["geojson", "csv"]) -> Response:
    return _export(demo_mission().mission_id, demo_state(), fmt)


@app.post("/api/missions/analyze", dependencies=[Depends(rate_limited)])
def analyze(mission: MissionInput, format: Annotated[ExportFormat, Query()] = "json") -> Response:
    """Run the agent pipeline on an uploaded mission."""
    first = mission.frames[0]
    state = run_mission(mission, context_for((first.lat, first.lon), demo_context()))
    logger.info("analysed mission frames=%d detections=%d", len(mission.frames), len(state.detections))
    return _export(mission.mission_id, state, format)


@app.post("/api/navic/parse", dependencies=[Depends(rate_limited)])
async def navic_parse(request: Request, log_date: Annotated[date | None, Query()] = None) -> dict[str, Any]:
    """Parse a NavIC receiver NMEA log (plain text). Only NavIC ($GI / $NC) GGA fixes are accepted;
    GPS ($GP) and multi-constellation ($GN) sentences are counted as rejected."""
    raw = await request.body()
    if len(raw) > NMEA_MAX_BYTES:
        raise HTTPException(status_code=413, detail="NMEA log too large (max 2 MB).")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="NMEA logs must be plain ASCII text.") from exc
    log = parse_nmea(text, log_date)
    if not log.fixes:
        raise HTTPException(status_code=422, detail=f"No valid NavIC fixes found (rejected: {log.rejected}).")
    return log.to_dict()


@app.post("/api/georeference", dependencies=[Depends(rate_limited)])
def georeference(req: GeoreferenceRequest) -> dict[str, float]:
    """Georeference a single pixel from pose + intrinsics."""
    point = CameraModel(req.camera, req.pose, req.ground_elevation_m).pixel_to_ground(req.u, req.v)
    if point is None:
        raise HTTPException(
            status_code=422, detail="Ray does not intersect the ground (points at or above the horizon)."
        )
    return {"lat": round(point[0], 7), "lon": round(point[1], 7)}


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
