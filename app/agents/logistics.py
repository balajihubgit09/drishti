"""Logistics agent: road accessibility analysis and resource deployment planning."""

from __future__ import annotations

import heapq
import math
from typing import Any

from app.agents.base import Agent, MissionState
from app.context import ROAD_IMPASSABLE_DEPTH_M, GeoContext
from app.geo import LatLon, haversine_m

ROAD_SPEED_KMH = 20.0  # emergency vehicles on congested, partly flooded urban roads
BOAT_SPEED_KMH = 6.0  # inflatable rescue boat in debris-laden urban flood water
PEOPLE_PER_BOAT = 8
MAX_ACCESS_CANDIDATES = 6


def dijkstra(adj: dict[str, list[tuple[str, float]]], source: str) -> tuple[dict[str, float], dict[str, str]]:
    dist = {source: 0.0}
    prev: dict[str, str] = {}
    heap = [(0.0, source)]
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist.get(node, math.inf):
            continue
        for nbr, w in adj.get(node, ()):
            nd = d + w
            if nd < dist.get(nbr, math.inf):
                dist[nbr] = nd
                prev[nbr] = node
                heapq.heappush(heap, (nd, nbr))
    return dist, prev


def _path(prev: dict[str, str], source: str, target: str) -> list[str]:
    path = [target]
    while path[-1] != source:
        path.append(prev[path[-1]])
    return path[::-1]


class RoadNetwork:
    """Passable road graph with cached single-source shortest paths."""

    def __init__(self, ctx: GeoContext) -> None:
        self.ctx = ctx
        self.dry_nodes = {n for n, p in ctx.road_nodes.items() if ctx.flood_depth_at(p) < ROAD_IMPASSABLE_DEPTH_M}
        self.adj: dict[str, list[tuple[str, float]]] = {n: [] for n in self.dry_nodes}
        self.closed: list[tuple[str, str]] = []
        for (a, b), passable in ctx.edge_passable.items():
            if passable and a in self.dry_nodes and b in self.dry_nodes:
                w = haversine_m(ctx.road_nodes[a], ctx.road_nodes[b])
                self.adj[a].append((b, w))
                self.adj[b].append((a, w))
            else:
                self.closed.append((a, b))
        self._sp: dict[str, tuple[dict[str, float], dict[str, str]]] = {}

    def nearest_dry_nodes(self, point: LatLon, k: int) -> list[str]:
        return sorted(self.dry_nodes, key=lambda n: haversine_m(self.ctx.road_nodes[n], point))[:k]

    def shortest(self, source: str) -> tuple[dict[str, float], dict[str, str]]:
        if source not in self._sp:
            self._sp[source] = dijkstra(self.adj, source)
        return self._sp[source]

    def route(self, source: str, target: str) -> tuple[float, list[LatLon]] | None:
        dist, prev = self.shortest(source)
        if target not in dist:
            return None
        return dist[target], [self.ctx.road_nodes[n] for n in _path(prev, source, target)]


def resource_needs(zone: dict[str, Any]) -> dict[str, int]:
    c = zone["counts"]
    people = c["stranded_people"]
    wet = zone["max_flood_depth_m"] >= ROAD_IMPASSABLE_DEPTH_M
    needs: dict[str, int] = {}
    if wet and (people or c["severe_buildings"] or c["missing_buildings"]):
        needs["boat"] = min(3, max(1, math.ceil(people / PEOPLE_PER_BOAT)))
    if c["severe_buildings"] or c["missing_buildings"]:
        needs["rescue_team"] = 1
    if people:
        needs["ambulance"] = 2 if people > PEOPLE_PER_BOAT else 1
    if c["severe_buildings"] + c["moderate_buildings"] >= 2:
        needs["relief_truck"] = 1
    return needs


class LogisticsAgent(Agent):
    name = "Logistics"
    role = "Finds passable routes around flooded roads and assigns the nearest available units to each zone in priority order."

    def run(self, state: MissionState) -> None:
        ctx = state.context
        if ctx is None or not state.zones:
            state.plan = {"available": False, "assignments": [], "unmet_total": {}}
            self.log(state, "skip", "No zones or no road network available — resource planning skipped.")
            return

        net = RoadNetwork(ctx)
        inventory = {d.depot_id: dict(d.resources) for d in ctx.depots}
        depot_node = {d.depot_id: net.nearest_dry_nodes(d.location, 1)[0] for d in ctx.depots}
        depot_by_id = {d.depot_id: d for d in ctx.depots}
        self.log(
            state,
            "road_network",
            f"{len(net.closed)} of {len(ctx.road_edges)} road segments impassable (water ≥ {ROAD_IMPASSABLE_DEPTH_M} m); "
            f"routing only over the {len(ctx.road_edges) - len(net.closed)} open segments.",
        )

        assignments = []
        unmet_total: dict[str, int] = {}
        for zone in state.zones:
            center = (zone["center"]["lat"], zone["center"]["lon"])
            access = self._access_node(net, center, list(depot_node.values()))
            if access is None:
                assignments.append(
                    {"zone_id": zone["zone_id"], "reachable": False, "units": [], "unmet": resource_needs(zone)}
                )
                continue
            access_pt = ctx.road_nodes[access]
            last_leg = haversine_m(access_pt, center)
            by_boat = zone["max_flood_depth_m"] >= ROAD_IMPASSABLE_DEPTH_M

            units, unmet = [], {}
            for rtype, count in resource_needs(zone).items():
                remaining = count
                options = []
                for dep_id, node in depot_node.items():
                    if inventory[dep_id].get(rtype, 0) <= 0:
                        continue
                    r = net.route(node, access)
                    if r is not None:
                        snap = haversine_m(depot_by_id[dep_id].location, ctx.road_nodes[node])
                        options.append((r[0] + snap, dep_id, r[1]))
                for road_m, dep_id, path in sorted(options, key=lambda o: o[0]):
                    if remaining == 0:
                        break
                    take = min(remaining, inventory[dep_id][rtype])
                    inventory[dep_id][rtype] -= take
                    remaining -= take
                    water_m = last_leg if (rtype in ("boat", "rescue_team") and by_boat) else 0.0
                    eta = road_m / (ROAD_SPEED_KMH * 1000 / 60) + water_m / (BOAT_SPEED_KMH * 1000 / 60)
                    units.append(
                        {
                            "resource": rtype,
                            "count": take,
                            "from_depot": depot_by_id[dep_id].name,
                            "road_km": round(road_m / 1000, 2),
                            "water_km": round(water_m / 1000, 2),
                            "eta_min": round(eta),
                            "route": [[round(p[0], 6), round(p[1], 6)] for p in [depot_by_id[dep_id].location, *path]]
                            + ([[center[0], center[1]]] if water_m else []),
                        }
                    )
                if remaining:
                    unmet[rtype] = remaining
                    unmet_total[rtype] = unmet_total.get(rtype, 0) + remaining

            assignments.append(
                {
                    "zone_id": zone["zone_id"],
                    "reachable": True,
                    "access_mode": "boat from road edge" if by_boat else "road",
                    "staging_point": {"lat": access_pt[0], "lon": access_pt[1], "distance_to_zone_m": round(last_leg)},
                    "units": units,
                    "unmet": unmet,
                    "evacuate_to": self._nearest_by_road(net, access, ctx.shelters),
                    "hospital": self._nearest_by_road(net, access, ctx.hospitals),
                }
            )

        state.plan = {
            "available": True,
            "assignments": assignments,
            "unmet_total": unmet_total,
            "inventory_remaining": {depot_by_id[k].name: v for k, v in inventory.items()},
            "closed_roads": [[list(ctx.road_nodes[a]), list(ctx.road_nodes[b])] for a, b in net.closed],
        }
        dispatched = sum(u["count"] for a in assignments for u in a["units"])
        self.log(
            state,
            "allocate",
            f"Dispatched {dispatched} units across {len(assignments)} zones in priority order"
            + (
                f"; shortfall: {', '.join(f'{v} {k}' for k, v in unmet_total.items())}."
                if unmet_total
                else "; all needs met."
            ),
        )

    @staticmethod
    def _access_node(net: RoadNetwork, center: LatLon, depot_nodes: list[str]) -> str | None:
        """Closest dry road node to the zone that at least one depot can reach."""
        for node in net.nearest_dry_nodes(center, MAX_ACCESS_CANDIDATES):
            if any(net.route(src, node) is not None for src in depot_nodes):
                return node
        return None

    @staticmethod
    def _nearest_by_road(net: RoadNetwork, source: str, facilities: list[Any]) -> dict[str, Any] | None:
        dist, _ = net.shortest(source)
        best = None
        for f in facilities:
            node = net.nearest_dry_nodes(f.location, 1)[0]
            if node in dist and (best is None or dist[node] < best[0]):
                best = (dist[node], f)
        if best is None:
            return None
        return {
            "name": best[1].name,
            "road_km": round(best[0] / 1000, 2),
            "lat": best[1].location[0],
            "lon": best[1].location[1],
        }
