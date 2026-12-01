from datetime import UTC, datetime

from app.accuracy import error_stats, histogram
from app.agents import prioritization
from app.agents.base import GeoDetection
from app.agents.damage import classify_building, classify_object
from app.agents.georeferencing import fuse_detections
from app.agents.logistics import RoadNetwork, dijkstra, resource_needs
from app.agents.prioritization import CLUSTER_LINK_M, FACTORS, _cluster, priority_label
from app.geo import haversine_m, offset_latlon
from app.pipeline import run_mission, serialise
from app.schemas import Frame, MissionInput

T0 = datetime(2026, 12, 1, tzinfo=UTC)
ORIGIN = (12.9791, 80.2209)


def det(cls, n, e, conf=0.9, oid=None):
    lat, lon = offset_latlon(ORIGIN, n, e)
    return GeoDetection(0, T0, cls, conf, (0, 0, 10, 10), lat, lon, oid)


# --- Georeferencing / fusion -------------------------------------------------


def test_fusion_merges_nearby_views_of_same_class():
    tracks = fuse_detections([det("person", 0, 0), det("person", 1, 1), det("person", 0.5, -1)])
    assert len(tracks) == 1
    assert tracks[0].observations == 3


def test_fusion_keeps_different_classes_and_distant_objects_apart():
    tracks = fuse_detections([det("person", 0, 0), det("vehicle", 0, 0), det("person", 50, 0)])
    assert len(tracks) == 3


def test_fusion_drops_single_low_confidence_sighting():
    assert fuse_detections([det("person", 0, 0, conf=0.4)]) == []
    assert fuse_detections([]) == []


def test_fusion_tracks_dominant_ground_truth_id():
    t = fuse_detections([det("vehicle", 0, 0, oid="A"), det("vehicle", 1, 0, oid="A"), det("vehicle", 2, 0, oid="B")])[
        0
    ]
    assert t.dominant_object_id == "A"


# --- Damage -------------------------------------------------------------------


def test_damage_classification():
    assert classify_building(1.6) == "severe"
    assert classify_building(0.5) == "moderate"
    assert classify_building(0.1) == "minor"
    assert classify_building(0.0) == "not_affected"
    assert classify_object("person", 0.7) == "stranded"
    assert classify_object("person", 0.0) == "safe"
    assert classify_object("vehicle", 0.4) == "submerged"


# --- Prioritization -----------------------------------------------------------


def test_priority_weights_sum_to_one_and_labels():
    assert abs(sum(w for w, _, _ in FACTORS.values()) - 1.0) < 1e-9
    assert priority_label(0.9) == "Critical"
    assert priority_label(0.45) == "High"
    assert priority_label(0.25) == "Medium"
    assert priority_label(0.0) == "Low"


def test_grid_clustering_matches_all_pairs():
    """The spatial-grid clustering must give exactly the partition that comparing every pair gives."""
    import random

    rng = random.Random(7)  # noqa: S311 - seeded test data, not security
    points = [offset_latlon(ORIGIN, rng.uniform(-600, 600), rng.uniform(-600, 600)) for _ in range(400)]

    parent = list(range(len(points)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if haversine_m(points[i], points[j]) <= CLUSTER_LINK_M:
                parent[find(i)] = find(j)
    expected = {frozenset(i for i in range(len(points)) if find(i) == r) for r in {find(i) for i in range(len(points))}}

    assert {frozenset(c) for c in _cluster(points, CLUSTER_LINK_M)} == expected
    assert _cluster([], CLUSTER_LINK_M) == []


def test_zone_seed_cap_bounds_work_and_warns(monkeypatch, mission, ctx):
    monkeypatch.setattr(prioritization, "MAX_ZONE_SEEDS", 5)
    state = run_mission(mission, ctx, use_llm=False)
    assert any("planning limit of 5" in w for w in state.warnings)
    assert state.zones
    seeds_in_zones = sum(
        z["counts"]["stranded_people"] + z["counts"]["severe_buildings"] + z["counts"]["missing_buildings"]
        for z in state.zones
    )
    assert seeds_in_zones == 5
    # Damage counts are not capped: they still cover every fused object.
    assert state.damage["people"]["stranded"] > 5


# --- Logistics ----------------------------------------------------------------


def test_dijkstra_shortest_path():
    adj = {"a": [("b", 1), ("c", 5)], "b": [("c", 1)], "c": []}
    dist, prev = dijkstra(adj, "a")
    assert dist["c"] == 2 and prev["c"] == "b"


def test_road_network_excludes_flooded_segments(ctx):
    net = RoadNetwork(ctx)
    assert net.closed, "demo flood must close some roads"
    for a, b in net.closed:
        assert b not in {n for n, _ in net.adj.get(a, [])}


def test_resource_needs():
    zone = {
        "counts": {"stranded_people": 10, "severe_buildings": 1, "moderate_buildings": 2, "missing_buildings": 0},
        "max_flood_depth_m": 1.6,
    }
    assert resource_needs(zone) == {"boat": 2, "rescue_team": 1, "ambulance": 2, "relief_truck": 1}
    dry = {
        "counts": {"stranded_people": 0, "severe_buildings": 0, "moderate_buildings": 0, "missing_buildings": 1},
        "max_flood_depth_m": 0.0,
    }
    assert resource_needs(dry) == {"rescue_team": 1}


# --- Full pipeline (integration) ---------------------------------------------


def test_pipeline_meets_georeferencing_target(state):
    result = serialise(state)
    acc = result["accuracy"]
    assert acc["available"]
    assert acc["per_detection"]["mean_m"] <= 10.0
    assert acc["fused_objects"]["mean_m"] <= acc["per_detection"]["mean_m"]  # fusion helps
    assert acc["recall_pct"] > 90


def test_pipeline_produces_ranked_explainable_plan(state):
    zones = state.zones
    assert zones and [z["score"] for z in zones] == sorted((z["score"] for z in zones), reverse=True)
    recs = state.report["recommendations"]
    assert recs[0]["priority"] in ("Critical", "High")
    assert all(r["rationale"] for r in recs)
    assert {t["agent"] for t in state.report["timings"]} == {
        "Perception",
        "Georeferencing",
        "DamageAssessment",
        "Prioritization",
        "Logistics",
        "Coordinator",
    }


def test_logistics_never_overallocates(state, ctx):
    used: dict[tuple[str, str], int] = {}
    names = {d.name: d for d in ctx.depots}
    for a in state.plan["assignments"]:
        for u in a["units"]:
            key = (u["from_depot"], u["resource"])
            used[key] = used.get(key, 0) + u["count"]
    for (depot, rtype), n in used.items():
        assert n <= names[depot].resources[rtype]


def test_boat_routes_end_at_zone(state):
    for a in state.plan["assignments"]:
        zone = next(z for z in state.zones if z["zone_id"] == a["zone_id"])
        for u in a["units"]:
            if u["water_km"]:
                assert haversine_m(tuple(u["route"][-1]), (zone["center"]["lat"], zone["center"]["lon"])) < 1


def test_pipeline_without_context_degrades_gracefully(mission):
    far = MissionInput(
        mission_id="far",
        camera=mission.camera,
        frames=[Frame(**{**f.model_dump(), "lat": f.lat + 20}) for f in mission.frames[:30]],
    )
    state = run_mission(far, None, use_llm=False)
    assert state.damage == {"available": False}
    assert state.plan["available"] is False
    assert state.report["narrative"]
    assert any("context" in w for w in state.warnings)


# --- Accuracy helpers ---------------------------------------------------------


def test_error_stats():
    s = error_stats([1.0, 2.0, 3.0, 14.0])
    assert s["n"] == 4 and s["mean_m"] == 5.0 and s["max_m"] == 14.0
    assert s["within_10m_pct"] == 75.0 and s["meets_target"] is True
    assert error_stats([]) == {"n": 0}


def test_histogram_overflow_bin():
    h = histogram([0.5, 1.5, 50.0], bin_m=1.0, bins=3)
    assert [b["count"] for b in h] == [1, 1, 1]
