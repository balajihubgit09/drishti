"""NavIC (Navigation with Indian Constellation, formerly IRNSS) positioning support.

Drishti positions the UAV with NavIC only. Fixes are ingested from a NavIC
receiver's NMEA 0183 log, recorded onboard and uploaded after the sortie, so
no cellular (GPRS) data link is needed. Sentences from other constellations
(``$GP`` GPS, ``$GN`` multi-constellation, ...) are rejected.

References
----------
* NMEA 0183 v4.11 talker ID ``GI`` = NavIC. Some receivers emit the unofficial ``NC``.
* ISRO: NavIC SPS on L5 (1176.45 MHz) and S band, position accuracy better than 20 m (2σ).
* Service area: India and about 1,500 km around it (approx. 5°S–50°N, 55°E–110°E).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time
from typing import Any

NAVIC_TALKERS = frozenset({"GI", "NC"})
POSITIONING_SYSTEM = "NavIC"
POSITIONING_LABEL = "NavIC (IRNSS) SPS, L5 + S band"
SPEC_ACCURACY_2SIGMA_M = 20.0

# Primary service area bounding box (lat_min, lat_max, lon_min, lon_max).
SERVICE_AREA = (-5.0, 50.0, 55.0, 110.0)

MAX_HDOP = 5.0  # fixes with poorer geometry are not used for georeferencing
MIN_SATELLITES = 4
MAX_SENTENCE_LEN = 120  # NMEA allows 82; be lenient with receivers that add fields


def in_service_area(lat: float, lon: float) -> bool:
    lat_min, lat_max, lon_min, lon_max = SERVICE_AREA
    return lat_min <= lat <= lat_max and lon_min <= lon <= lon_max


def checksum(body: str) -> str:
    """XOR checksum of the characters between ``$`` and ``*``."""
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"{cs:02X}"


@dataclass(frozen=True, slots=True)
class NavicFix:
    timestamp: datetime
    lat: float
    lon: float
    alt_m: float  # above mean sea level
    satellites: int
    hdop: float
    quality: int  # GGA fix quality: 0 = invalid, 1 = SPS fix, 2 = differential

    @property
    def usable(self) -> bool:
        return self.quality > 0 and self.satellites >= MIN_SATELLITES and self.hdop <= MAX_HDOP

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        d["usable"] = self.usable
        return d


def _deg(value: str, hemi: str, deg_digits: int) -> float:
    degrees = int(value[:deg_digits])
    minutes = float(value[deg_digits:])
    if not 0 <= minutes < 60:
        raise ValueError("minutes out of range")
    result = degrees + minutes / 60.0
    return -result if hemi in ("S", "W") else result


def _dm(value: float, deg_digits: int) -> str:
    v = abs(value)
    d = int(v)
    m = (v - d) * 60.0
    return f"{d:0{deg_digits}d}{m:08.5f}"


def format_gga(fix: NavicFix, talker: str = "GI") -> str:
    """Encode a fix as a NavIC ``$GIGGA`` sentence."""
    t = fix.timestamp.astimezone(UTC)
    body = ",".join(
        [
            f"{talker}GGA",
            f"{t:%H%M%S}.{t.microsecond // 10_000:02d}",
            _dm(fix.lat, 2),
            "N" if fix.lat >= 0 else "S",
            _dm(fix.lon, 3),
            "E" if fix.lon >= 0 else "W",
            str(fix.quality),
            f"{fix.satellites:02d}",
            f"{fix.hdop:.1f}",
            f"{fix.alt_m:.2f}",
            "M",
            "",
            "M",
            "",
            "",
        ]
    )
    return f"${body}*{checksum(body)}"


@dataclass(slots=True)
class NavicLog:
    fixes: list[NavicFix]
    rejected: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "positioning": POSITIONING_LABEL,
            "fixes": [f.to_dict() for f in self.fixes],
            "usable_fixes": sum(f.usable for f in self.fixes),
            "rejected": self.rejected,
        }


def parse_nmea(text: str, log_date: date | None = None, max_lines: int = 200_000) -> NavicLog:
    """Parse NavIC GGA fixes from an NMEA log; count and skip everything else.

    GGA carries only time of day, so ``log_date`` (UTC, default today) supplies the date.
    """
    day = log_date or datetime.now(UTC).date()
    fixes: list[NavicFix] = []
    rejected: dict[str, int] = {}

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for i, raw in enumerate(text.splitlines()):
        if i >= max_lines:
            reject("too_many_lines")
            break
        line = raw.strip()
        if not line:
            continue
        if len(line) > MAX_SENTENCE_LEN or not line.startswith("$") or "*" not in line:
            reject("malformed")
            continue
        body, _, cs = line[1:].partition("*")
        if checksum(body).upper() != cs.strip().upper()[:2]:
            reject("bad_checksum")
            continue
        talker, sentence = body[:2], body[2:5]
        if talker not in NAVIC_TALKERS:
            reject(f"non_navic_talker_{talker}")
            continue
        if sentence != "GGA":
            reject(f"ignored_{sentence}")
            continue
        f = body.split(",")
        try:
            hhmmss = f[1]
            ts = datetime.combine(
                day,
                time(
                    int(hhmmss[0:2]),
                    int(hhmmss[2:4]),
                    int(hhmmss[4:6]),
                    round(float("0" + hhmmss[6:]) * 1e6) % 1_000_000,
                ),
                tzinfo=UTC,
            )
            fix = NavicFix(
                timestamp=ts,
                lat=_deg(f[2], f[3], 2),
                lon=_deg(f[4], f[5], 3),
                quality=int(f[6]),
                satellites=int(f[7]),
                hdop=float(f[8]),
                alt_m=float(f[9]),
            )
        except (ValueError, IndexError):
            reject("malformed")
            continue
        if not (-90 <= fix.lat <= 90 and -180 <= fix.lon <= 180):
            reject("malformed")
            continue
        if not in_service_area(fix.lat, fix.lon):
            reject("outside_navic_service_area")
            continue
        fixes.append(fix)
    return NavicLog(fixes, rejected)
