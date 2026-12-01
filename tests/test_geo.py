import math

import pytest

from app.geo import centroid, haversine_m, offset_latlon, point_in_polygon, polygon_area_m2, to_local_ne

ORIGIN = (12.9791, 80.2209)


def test_haversine_known_distance():
    # One degree of latitude ≈ 111.2 km
    assert haversine_m((0.0, 0.0), (1.0, 0.0)) == pytest.approx(111_195, rel=1e-3)


def test_haversine_zero_and_symmetric():
    a, b = ORIGIN, (13.0, 80.3)
    assert haversine_m(a, a) == 0
    assert haversine_m(a, b) == pytest.approx(haversine_m(b, a))


@pytest.mark.parametrize("north,east", [(100, 0), (0, 250), (-300, -40), (512.5, 77.7)])
def test_offset_round_trip(north, east):
    p = offset_latlon(ORIGIN, north, east)
    n2, e2 = to_local_ne(ORIGIN, p)
    assert n2 == pytest.approx(north, abs=1e-6)
    assert e2 == pytest.approx(east, abs=1e-6)
    assert haversine_m(ORIGIN, p) == pytest.approx(math.hypot(north, east), rel=1e-3)


def test_point_in_polygon():
    square = [offset_latlon(ORIGIN, n, e) for n, e in [(0, 0), (0, 100), (100, 100), (100, 0)]]
    assert point_in_polygon(offset_latlon(ORIGIN, 50, 50), square)
    assert not point_in_polygon(offset_latlon(ORIGIN, 150, 50), square)
    assert not point_in_polygon(offset_latlon(ORIGIN, 50, -1), square)


def test_polygon_area():
    square = [offset_latlon(ORIGIN, n, e) for n, e in [(0, 0), (0, 100), (100, 100), (100, 0)]]
    assert polygon_area_m2(square) == pytest.approx(10_000, rel=1e-3)
    assert polygon_area_m2(square[:2]) == 0


def test_centroid():
    assert centroid([(0, 0), (2, 4)]) == (1, 2)
    with pytest.raises(ValueError):
        centroid([])
