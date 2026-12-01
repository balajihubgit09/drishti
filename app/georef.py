"""Photogrammetric georeferencing for UAV imagery.

Converts image pixels to ground coordinates (and back) using:

* UAV NavIC position (lat, lon, altitude MSL),
* camera attitude (yaw / pitch / roll),
* camera intrinsics (fx, fy, cx, cy) and radial distortion (k1, k2),
* a ground elevation (flat-terrain model; a DEM lookup can be plugged in).

Frames
------
Camera:  x → image right, y → image down, z → optical axis.
Body:    x → forward, y → right, z → down (aerospace convention).
World:   local North-East-Down (NED) tangent plane centred on the UAV.

With yaw = pitch = roll = 0 the camera looks horizontally to true north.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.geo import LatLon, offset_latlon, to_local_ne
from app.schemas import CameraIntrinsics, Pose

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

# Camera axes expressed in the body frame: body_fwd = cam_z, body_right = cam_x, body_down = cam_y.
_CAM_TO_BODY: Mat3 = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))

_UNDISTORT_ITERATIONS = 8
_MAX_RANGE_M = 5_000.0  # rays that hit the ground further than this are treated as horizon hits


def _matmul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))  # type: ignore[return-value]


def _apply(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _apply_transpose(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    )


def rotation_cam_to_ned(yaw_deg: float, pitch_deg: float, roll_deg: float) -> Mat3:
    """Rotation matrix mapping camera-frame vectors to NED, R = Rz(yaw)·Ry(pitch)·Rx(roll)·C."""
    y, p, r = (math.radians(a) for a in (yaw_deg, pitch_deg, roll_deg))
    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)
    rz: Mat3 = ((cy, -sy, 0.0), (sy, cy, 0.0), (0.0, 0.0, 1.0))
    ry: Mat3 = ((cp, 0.0, sp), (0.0, 1.0, 0.0), (-sp, 0.0, cp))
    rx: Mat3 = ((1.0, 0.0, 0.0), (0.0, cr, -sr), (0.0, sr, cr))
    return _matmul(_matmul(_matmul(rz, ry), rx), _CAM_TO_BODY)


def distort(x: float, y: float, cam: CameraIntrinsics) -> tuple[float, float]:
    """Apply radial distortion to normalised image coordinates."""
    r2 = x * x + y * y
    f = 1.0 + cam.k1 * r2 + cam.k2 * r2 * r2
    return x * f, y * f


def undistort(xd: float, yd: float, cam: CameraIntrinsics) -> tuple[float, float]:
    """Invert radial distortion by fixed-point iteration (converges for realistic k1, k2)."""
    if cam.k1 == 0.0 and cam.k2 == 0.0:
        return xd, yd
    x, y = xd, yd
    for _ in range(_UNDISTORT_ITERATIONS):
        r2 = x * x + y * y
        f = 1.0 + cam.k1 * r2 + cam.k2 * r2 * r2
        x, y = xd / f, yd / f
    return x, y


@dataclass(frozen=True, slots=True)
class CameraModel:
    """A camera at a fixed pose. The rotation matrix is computed once per frame."""

    camera: CameraIntrinsics
    pose: Pose
    ground_elevation_m: float = 0.0

    @property
    def height_agl(self) -> float:
        return self.pose.alt_m - self.ground_elevation_m

    @property
    def rotation(self) -> Mat3:
        return _rotation_cached(self.pose.yaw_deg, self.pose.pitch_deg, self.pose.roll_deg)

    def pixel_to_ground(self, u: float, v: float) -> LatLon | None:
        """Intersect the ray through pixel (u, v) with the ground plane.

        Returns ``None`` if the ray points at or above the horizon.
        """
        cam = self.camera
        x, y = undistort((u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, cam)
        d_n, d_e, d_d = _apply(self.rotation, (x, y, 1.0))
        h = self.height_agl
        if d_d <= 1e-9 or h <= 0:
            return None
        t = h / d_d
        north, east = t * d_n, t * d_e
        if math.hypot(north, east) > _MAX_RANGE_M:
            return None
        return offset_latlon((self.pose.lat, self.pose.lon), north, east)

    def ground_to_pixel(self, point: LatLon) -> tuple[float, float] | None:
        """Project a ground point into the image. Returns ``None`` if behind the camera."""
        north, east = to_local_ne((self.pose.lat, self.pose.lon), point)
        xc, yc, zc = _apply_transpose(self.rotation, (north, east, self.height_agl))
        if zc <= 1e-9:
            return None
        cam = self.camera
        xd, yd = distort(xc / zc, yc / zc, cam)
        return cam.fx * xd + cam.cx, cam.fy * yd + cam.cy

    def in_image(self, uv: tuple[float, float] | None) -> bool:
        return uv is not None and 0 <= uv[0] < self.camera.width and 0 <= uv[1] < self.camera.height

    def footprint(self) -> list[LatLon] | None:
        """Ground footprint of the image (four corners), or ``None`` if a corner sees sky."""
        w, h = self.camera.width, self.camera.height
        corners = [self.pixel_to_ground(u, v) for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
        if any(c is None for c in corners):
            return None
        return corners  # type: ignore[return-value]


_ROT_CACHE: dict[tuple[float, float, float], Mat3] = {}


def _rotation_cached(yaw: float, pitch: float, roll: float) -> Mat3:
    key = (yaw, pitch, roll)
    m = _ROT_CACHE.get(key)
    if m is None:
        if len(_ROT_CACHE) > 4096:  # bound memory on long-running instances
            _ROT_CACHE.clear()
        m = rotation_cam_to_ned(yaw, pitch, roll)
        _ROT_CACHE[key] = m
    return m


def ground_reference_pixel(cls: str, bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    """Pixel that best represents where an object touches the ground.

    Upright objects (people, vehicles, boats) are anchored at the bottom-centre
    of the box, which removes the height-parallax bias of the box centre in
    oblique views. Buildings use the box centre (roof centroid ≈ footprint centroid
    in near-nadir imagery).
    """
    x1, y1, x2, y2 = bbox
    if cls == "building":
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    return (x1 + x2) / 2.0, y2
