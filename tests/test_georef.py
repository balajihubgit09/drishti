import pytest

from app.geo import haversine_m, offset_latlon, to_local_ne
from app.georef import CameraModel, distort, ground_reference_pixel, undistort
from app.schemas import CameraIntrinsics, Pose

CAM = CameraIntrinsics(fx=1000, fy=1000, cx=960, cy=540, width=1920, height=1080)
ORIGIN = (12.9791, 80.2209)


def model(yaw=0.0, pitch=-90.0, roll=0.0, agl=100.0, cam=CAM):
    return CameraModel(
        cam, Pose(lat=ORIGIN[0], lon=ORIGIN[1], alt_m=agl + 5, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll), 5.0
    )


def test_nadir_principal_point_is_directly_below():
    p = model().pixel_to_ground(960, 540)
    assert haversine_m(p, ORIGIN) < 1e-6


def test_nadir_right_of_centre_is_east_when_heading_north():
    p = model().pixel_to_ground(960 + 100, 540)  # 100 px * (100 m / 1000 px) = 10 m
    n, e = to_local_ne(ORIGIN, p)
    assert n == pytest.approx(0, abs=1e-6)
    assert e == pytest.approx(10, abs=1e-6)


def test_nadir_top_of_image_is_forward():
    n, e = to_local_ne(ORIGIN, model(yaw=0).pixel_to_ground(960, 540 - 200))
    assert n == pytest.approx(20, abs=1e-6) and e == pytest.approx(0, abs=1e-6)


def test_heading_east_rotates_image_axes():
    # Facing east, image-right points south.
    n, e = to_local_ne(ORIGIN, model(yaw=90).pixel_to_ground(960 + 100, 540))
    assert n == pytest.approx(-10, abs=1e-6) and e == pytest.approx(0, abs=1e-6)


def test_oblique_view_projects_forward():
    # Pitch -45°: the optical axis hits the ground one altitude ahead.
    n, e = to_local_ne(ORIGIN, model(pitch=-45).pixel_to_ground(960, 540))
    assert n == pytest.approx(100, rel=1e-6) and e == pytest.approx(0, abs=1e-6)


def test_horizon_ray_returns_none():
    assert model(pitch=0).pixel_to_ground(960, 100) is None
    assert model(pitch=0).pixel_to_ground(960, 540) is None


@pytest.mark.parametrize("yaw,pitch,roll", [(0, -90, 0), (37, -70, 3), (200, -60, -5), (315, -85, 1)])
def test_projection_round_trip(yaw, pitch, roll):
    cam = CameraIntrinsics(fx=1400, fy=1400, cx=960, cy=540, width=1920, height=1080, k1=-0.05, k2=0.01)
    m = model(yaw, pitch, roll, cam=cam)
    target = offset_latlon(ORIGIN, 30, -20)
    uv = m.ground_to_pixel(target)
    assert uv is not None
    back = m.pixel_to_ground(*uv)
    assert haversine_m(back, target) < 0.01


def test_distortion_inverse():
    cam = CameraIntrinsics(k1=-0.1, k2=0.02)
    for x, y in [(0.1, 0.2), (-0.4, 0.3), (0.0, 0.0)]:
        ux, uy = undistort(*distort(x, y, cam), cam)
        assert ux == pytest.approx(x, abs=1e-6) and uy == pytest.approx(y, abs=1e-6)


def test_footprint_has_expected_size():
    fp = model().footprint()
    assert fp is not None and len(fp) == 4
    assert haversine_m(fp[0], fp[1]) == pytest.approx(192, rel=1e-3)  # 1920 px * 0.1 m/px
    assert model(pitch=-10).footprint() is None  # top corners see sky


def test_ground_reference_pixel():
    assert ground_reference_pixel("person", (10, 20, 30, 80)) == (20, 80)
    assert ground_reference_pixel("building", (10, 20, 30, 80)) == (20, 50)
