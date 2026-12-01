from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError

from app.agents.perception import navic_fix_ok
from app.navic import NavicFix, checksum, format_gga, in_service_area, parse_nmea
from app.schemas import Frame

FIX = NavicFix(datetime(2026, 12, 1, 6, 0, 2, 250_000, tzinfo=UTC), 12.9791234, 80.2209876, 86.4, 7, 1.6, 1)


def sentence(body: str) -> str:
    return f"${body}*{checksum(body)}"


def test_gga_round_trip_preserves_position_to_centimetres():
    line = format_gga(FIX)
    assert line.startswith("$GIGGA,060002.25,1258.")
    fix = parse_nmea(line, date(2026, 12, 1)).fixes[0]
    assert fix.timestamp == FIX.timestamp
    assert fix.lat == pytest.approx(FIX.lat, abs=2e-7)  # 5-decimal minutes ≈ 2 cm
    assert fix.lon == pytest.approx(FIX.lon, abs=2e-7)
    assert (fix.satellites, fix.hdop, fix.alt_m, fix.quality) == (7, 1.6, 86.4, 1)


def test_southern_and_western_hemispheres():
    fix = NavicFix(FIX.timestamp, -3.5, 60.25, 10, 6, 1.0, 1)
    parsed = parse_nmea(format_gga(fix), date(2026, 12, 1)).fixes[0]
    assert parsed.lat == pytest.approx(-3.5)


def test_gps_and_multi_constellation_sentences_are_rejected():
    gps = format_gga(FIX, talker="GP")
    multi = format_gga(FIX, talker="GN")
    log = parse_nmea("\n".join([gps, multi, format_gga(FIX)]), date(2026, 12, 1))
    assert len(log.fixes) == 1
    assert log.rejected == {"non_navic_talker_GP": 1, "non_navic_talker_GN": 1}


def test_unofficial_nc_talker_accepted():
    assert len(parse_nmea(format_gga(FIX, talker="NC")).fixes) == 1


def test_bad_checksum_malformed_and_other_sentences():
    good = format_gga(FIX)
    tampered = good.replace("1258.", "1259.")
    text = "\n".join(
        [
            tampered,
            "garbage",
            "$GIGGA,bad",
            sentence("GIRMC,060002,A"),
            sentence("GIGGA,99,x,N,y,E,1,7,1.0,1,M,,M,,"),
            "",
        ]
    )
    log = parse_nmea(text)
    assert log.fixes == []
    assert log.rejected == {"bad_checksum": 1, "malformed": 3, "ignored_RMC": 1}


def test_outside_navic_service_area_rejected():
    london = NavicFix(FIX.timestamp, 51.5, -0.12, 20, 7, 1.0, 1)
    assert parse_nmea(format_gga(london)).rejected == {"outside_navic_service_area": 1}
    assert in_service_area(12.97, 80.22)
    assert not in_service_area(51.5, -0.12)


def test_fix_usability_rules():
    assert FIX.usable
    assert not NavicFix(FIX.timestamp, 13, 80, 0, 3, 1.0, 1).usable
    assert not NavicFix(FIX.timestamp, 13, 80, 0, 7, 6.0, 1).usable
    assert not NavicFix(FIX.timestamp, 13, 80, 0, 7, 1.0, 0).usable
    assert navic_fix_ok(None, None)
    assert not navic_fix_ok(3, 1.0)
    assert not navic_fix_ok(7, 7.5)


def test_frame_schema_only_accepts_navic():
    base = {"frame_id": 0, "timestamp": "2026-12-01T06:00:00Z", "lat": 12.97, "lon": 80.22, "alt_m": 90}
    assert Frame(**base).positioning == "NavIC"
    with pytest.raises(ValidationError):
        Frame(**base, positioning="GPS")
    with pytest.raises(ValidationError, match="NavIC service area"):
        Frame(**{**base, "lat": 51.5, "lon": -0.12})


def test_line_limit():
    text = "\n".join([format_gga(FIX)] * 5)
    log = parse_nmea(text, max_lines=3)
    assert len(log.fixes) == 3 and log.rejected == {"too_many_lines": 1}
