import csv
import io
import json

from app.exporters import _safe_cell
from app.security import RateLimiter

BASE_FRAME = {
    "frame_id": 0,
    "timestamp": "2026-12-01T06:00:00Z",
    "lat": 12.9791,
    "lon": 80.2209,
    "alt_m": 86,
    "yaw_deg": 0,
    "pitch_deg": -90,
    "roll_deg": 0,
    "detections": [{"cls": "person", "confidence": 0.9, "bbox": [950, 500, 970, 540]}],
}


def mission(**overrides):
    body = {"mission_id": "test-1", "ground_elevation_m": 6, "frames": [BASE_FRAME]}
    body.update(overrides)
    return body


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_security_headers(client):
    r = client.get("/api/health")
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert "server" not in r.headers


def test_index_served_with_accessibility_landmarks(client):
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    for marker in ('lang="en"', 'class="skip-link"', "<main", 'role="tablist"', 'aria-live="polite"'):
        assert marker in html


def test_docs_disabled_by_default(client):
    assert client.get("/docs").status_code == 404


def test_demo_result_shape(client):
    r = client.get("/api/demo")
    assert r.status_code == 200
    data = r.json()
    for key in ("zones", "plan", "report", "accuracy", "trace", "layers", "damage"):
        assert key in data
    assert data["accuracy"]["fused_objects"]["meets_target"] is True
    assert "gzip" in r.headers.get("content-encoding", "")


def test_demo_frames(client):
    data = client.get("/api/demo/frames").json()
    assert data["camera"]["width"] == 1920
    assert len(data["frames"]) > 100
    assert len(data["frames"][0]["fp"]) == 4


def test_demo_geojson_export(client):
    r = client.get("/api/demo/detections.geojson")
    assert r.status_code == 200
    fc = r.json()
    assert fc["type"] == "FeatureCollection" and fc["features"]
    f = fc["features"][0]
    lon, lat = f["geometry"]["coordinates"]
    assert 80 < lon < 81 and 12 < lat < 14  # RFC 7946 order: [lon, lat]
    assert {"class", "bbox", "timestamp", "confidence", "frame_id"} <= f["properties"].keys()


def test_demo_csv_export(client):
    r = client.get("/api/demo/detections.csv")
    assert r.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert rows and {"latitude", "longitude", "class", "timestamp", "bbox_x1"} <= rows[0].keys()


def test_demo_mission_is_valid_upload(client):
    sample = client.get("/api/demo/mission").json()
    sample["frames"] = sample["frames"][:40]
    r = client.post("/api/missions/analyze", json=sample)
    assert r.status_code == 200
    assert r.json()["area"] is not None  # inside demo GIS coverage


def test_analyze_minimal_mission(client):
    r = client.post("/api/missions/analyze", json=mission())
    assert r.status_code == 200
    data = r.json()
    assert data["detections_count"] == 1
    t = data["layers"]["tracks"][0]
    assert abs(t["lat"] - 12.9791) < 0.001


def test_analyze_formats(client):
    assert client.post("/api/missions/analyze?format=csv", json=mission()).text.startswith("frame_id,")
    assert client.post("/api/missions/analyze?format=geojson", json=mission()).json()["type"] == "FeatureCollection"
    assert client.post("/api/missions/analyze?format=xml", json=mission()).status_code == 422


def test_rejects_invalid_input(client):
    bad_bbox = {**BASE_FRAME, "detections": [{"cls": "person", "confidence": 0.9, "bbox": [50, 50, 10, 10]}]}
    assert client.post("/api/missions/analyze", json=mission(frames=[bad_bbox])).status_code == 422
    assert client.post("/api/missions/analyze", json=mission(frames=[{**BASE_FRAME, "lat": 123}])).status_code == 422
    assert client.post("/api/missions/analyze", json=mission(frames=[])).status_code == 422
    assert client.post("/api/missions/analyze", json=mission(mission_id="../etc/passwd")).status_code == 422
    assert client.post("/api/missions/analyze", json=mission(unexpected=1)).status_code == 422
    underground = {**BASE_FRAME, "alt_m": 2}
    assert client.post("/api/missions/analyze", json=mission(frames=[underground])).status_code == 422
    bad_cls = {**BASE_FRAME, "detections": [{"cls": "<script>", "confidence": 0.9, "bbox": [1, 1, 2, 2]}]}
    assert client.post("/api/missions/analyze", json=mission(frames=[bad_cls])).status_code == 422


def test_rejects_too_many_detections_per_mission(client):
    """A mission within the body limit but over the whole-mission detection cap is refused before any work."""
    dets = [{"cls": "person", "confidence": 0.9, "bbox": [10 + i, 10, 12 + i, 14]} for i in range(300)]
    frames = [{**BASE_FRAME, "frame_id": i, "detections": dets} for i in range(67)]  # 20,100 detections
    r = client.post("/api/missions/analyze", json=mission(frames=frames))
    assert r.status_code == 422
    assert "limit is 20000" in r.text


def test_rejects_oversized_body(client):
    big = json.dumps(mission(padding="x" * (6 * 1024 * 1024)))
    r = client.post("/api/missions/analyze", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_georeference_endpoint(client):
    body = {
        "pose": {"lat": 12.9791, "lon": 80.2209, "alt_m": 106, "pitch_deg": -90},
        "u": 960,
        "v": 540,
        "ground_elevation_m": 6,
    }
    r = client.post("/api/georeference", json=body)
    assert r.status_code == 200
    assert abs(r.json()["lat"] - 12.9791) < 1e-6
    body["pose"]["pitch_deg"] = 0
    body["v"] = 100
    assert client.post("/api/georeference", json=body).status_code == 422


def test_rate_limiter_blocks_and_refills():
    rl = RateLimiter(per_minute=2)
    assert rl.allow("ip", now=0) and rl.allow("ip", now=0)
    assert not rl.allow("ip", now=0)
    assert rl.allow("other", now=0)
    assert rl.allow("ip", now=31)  # one token refilled after 30 s


def test_csv_formula_injection_guard():
    assert _safe_cell("=HYPERLINK(1)") == "'=HYPERLINK(1)"
    assert _safe_cell("person") == "person"
    assert _safe_cell(-3.5) == -3.5


def test_demo_navic_log_and_parse_endpoint(client):
    log = client.get("/api/demo/navic.nmea")
    assert log.status_code == 200
    lines = log.text.splitlines()
    assert lines and all(line.startswith("$GIGGA,") for line in lines)
    r = client.post("/api/navic/parse?log_date=2026-12-01", content=log.text, headers={"Content-Type": "text/plain"})
    assert r.status_code == 200
    data = r.json()
    assert len(data["fixes"]) == len(lines)
    assert data["usable_fixes"] < len(lines)  # demo includes a few weak fixes
    assert data["fixes"][0]["timestamp"].startswith("2026-12-01T06:00:00")


def test_navic_parse_rejects_gps_only_logs(client):
    gps_only = "$GPGGA,172814.0,3723.46587704,N,12202.26957864,W,2,6,1.2,18.893,M,-25.669,M,2.0,0031*4F\n"
    r = client.post("/api/navic/parse", content=gps_only, headers={"Content-Type": "text/plain"})
    assert r.status_code == 422
    assert "NavIC" in r.json()["detail"]
    assert (
        client.post("/api/navic/parse", content="café".encode(), headers={"Content-Type": "text/plain"}).status_code
        == 422
    )


def test_mission_with_gps_positioning_rejected(client):
    frame = {**BASE_FRAME, "positioning": "GPS"}
    assert client.post("/api/missions/analyze", json=mission(frames=[frame])).status_code == 422


def test_results_and_exports_report_navic(client):
    data = client.get("/api/demo").json()
    assert data["positioning"].startswith("NavIC")
    assert data["layers"]["navic_fixes"]
    assert any(not f["usable"] for f in data["layers"]["navic_fixes"])
    assert data["report"]["navic_alerts"]
    assert all(a["text"].isascii() and a["chars"] <= 140 for a in data["report"]["navic_alerts"])
    assert client.get("/api/demo/detections.csv").text.splitlines()[1].endswith(",NavIC")
    assert client.get("/api/demo/detections.geojson").json()["features"][0]["properties"]["uav_positioning"] == "NavIC"
