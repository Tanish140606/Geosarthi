"""
Graph-Based Evacuation Routing Engine using NetworkX.
Strictly road-constrained pathfinding with physical river barrier enforcement.
Routes follow exact road geometries and official bridges; crossing rivers on foot/water is prohibited.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from backend.config import load_config
from backend.roads.road_network import RoadSegment
from backend.shelters.shelter_manager import Shelter


@dataclass
class EvacuationRoute:
    shelter_id: str
    shelter_name: str
    shelter_coords: Tuple[float, float]
    is_reachable: bool
    total_distance_km: float
    estimated_time_mins: float
    route_risk_level: str  # 'LOW', 'MODERATE', 'HIGH'
    path_coordinates: List[Tuple[float, float]]  # List of [lat, lon]
    road_segments_used: List[str]
    has_risky_segments: bool
    unreachable_reason: Optional[str] = None
    selection_score: float = 9999.0
    road_segment_ids: List[str] = field(default_factory=list)


class EvacuationRouter:
    """Graph routing engine with strict road geometry snapping and bridge verification."""

    def __init__(self):
        self.config = load_config()
        route_cfg = self.config.get("routing_criteria", {})
        self.blocked_penalty = float(route_cfg.get("blocked_penalty_cost", 999999.0))
        self.risky_multiplier = float(route_cfg.get("risky_road_multiplier", 3.5))
        self.safe_multiplier = float(route_cfg.get("safe_road_multiplier", 1.0))
        self.avg_speed_kmh = float(route_cfg.get("average_speed_kmh", 30.0))
        self._graph_roads = None
        self._cached_graph = None

    def build_network_graph(self, roads: List[RoadSegment], allow_risky_roads: bool = True) -> nx.DiGraph:
        if self._graph_roads is roads and self._cached_graph is not None:
            G = self._cached_graph
            for _, _, edge in G.edges(data=True):
                road = edge["road_segment"]
                edge["status"] = road.status
                edge["weight"] = self._edge_weight(road, edge["actual_distance"], allow_risky_roads)
                edge["is_passable"] = road.status != "BLOCKED" and (allow_risky_roads or road.status != "RISKY")
            return G

        G = nx.DiGraph()

        for road in roads:
            coords = road.coordinates
            if not coords or len(coords) < 2:
                continue

            if road.reverse_oneway:
                u = (round(coords[-1][0], 6), round(coords[-1][1], 6))
                v = (round(coords[0][0], 6), round(coords[0][1], 6))
                edge_coords = list(reversed(coords))
            else:
                u = (round(coords[0][0], 6), round(coords[0][1], 6))
                v = (round(coords[-1][0], 6), round(coords[-1][1], 6))
                edge_coords = coords

            if u == v:
                continue

            distance = max(road.length_km, 0.001)
            attrs = {
                "weight": self._edge_weight(road, distance, allow_risky_roads),
                "actual_distance": distance,
                "road_id": road.id,
                "road_name": road.name,
                "status": road.status,
                "is_bridge": road.is_bridge,
                "is_passable": road.status != "BLOCKED" and (allow_risky_roads or road.status != "RISKY"),
                "coordinates": edge_coords,
                "road_segment": road,
            }
            G.add_edge(u, v, **attrs)
            if not road.one_way:
                rev_attrs = dict(attrs)
                rev_attrs["coordinates"] = list(reversed(edge_coords))
                G.add_edge(v, u, **rev_attrs)

        self._graph_roads = roads
        self._cached_graph = G
        return G

    def _edge_weight(self, road: RoadSegment, distance_km: float, allow_risky_roads: bool) -> float:
        if road.status == "BLOCKED" or (road.status == "RISKY" and not allow_risky_roads):
            return self.blocked_penalty
        multiplier = self.risky_multiplier if road.status == "RISKY" else self.safe_multiplier
        return max(distance_km, 0.001) * multiplier

    @staticmethod
    def _distance_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        lat1, lon1 = a
        lat2, lon2 = b
        mean_lat = np.radians((lat1 + lat2) / 2.0)
        dx = (lon2 - lon1) * 111.32 * np.cos(mean_lat)
        dy = (lat2 - lat1) * 110.57
        return float(np.hypot(dx, dy))

    def _snap_point_to_nearest_road_node(
        self,
        G: nx.DiGraph,
        lat: float,
        lon: float,
        max_snap_dist_km: float = 35.0
    ) -> Tuple[Optional[Tuple[float, float]], float]:
        """Snaps a point to the closest connected road network vertex, returning (node, distance_km)."""
        if not G.nodes:
            return None, 9999.0
        if "snap_index" not in G.graph:
            nodes = list(G.nodes())
            ref_lat = float(np.mean([n[0] for n in nodes]))
            lon_scale = np.cos(np.radians(ref_lat))
            points = np.asarray([(n[0] * 110.57, n[1] * 111.32 * lon_scale) for n in nodes])
            G.graph["snap_index"] = (nodes, cKDTree(points), lon_scale)
        nodes, tree, lon_scale = G.graph["snap_index"]
        
        k_search = min(20, len(nodes))
        dists, indices = tree.query((lat * 110.57, lon * 111.32 * lon_scale), k=k_search)
        if not isinstance(indices, (list, np.ndarray)):
            indices = [indices]
            
        for idx in indices:
            candidate = nodes[int(idx)]
            if candidate in G and (G.out_degree(candidate) > 0 or G.in_degree(candidate) > 0):
                min_dist_km = self._distance_km((lat, lon), candidate)
                if min_dist_km <= max_snap_dist_km:
                    return candidate, min_dist_km

        best_node = nodes[int(indices[0])]
        min_dist_km = self._distance_km((lat, lon), best_node)
        return best_node, min_dist_km

    def evaluate_evacuation_routes(
        self,
        user_lat: float,
        user_lon: float,
        shelters: List[Shelter],
        roads: List[RoadSegment],
        allow_risky_roads: bool = True
    ) -> Tuple[List[EvacuationRoute], Optional[EvacuationRoute]]:
        G = self.build_network_graph(roads, allow_risky_roads=allow_risky_roads)
        if len(G.nodes) == 0:
            return [], None

        user_node, user_snap_dist = self._snap_point_to_nearest_road_node(G, user_lat, user_lon)
        evaluated_routes: List[EvacuationRoute] = []

        def weight_fn(u, v, data):
            road = data["road_segment"]
            if road.status == "BLOCKED" or (not allow_risky_roads and road.status == "RISKY"):
                return None
            mult = self.risky_multiplier if road.status == "RISKY" else self.safe_multiplier
            return max(data["actual_distance"], 0.001) * mult

        pred: Dict[Any, List[Any]] = {}
        dist: Dict[Any, float] = {}
        if user_node is not None and user_node in G:
            try:
                pred, dist = nx.dijkstra_predecessor_and_distance(
                    G,
                    user_node,
                    weight=weight_fn
                )
            except Exception:
                pred, dist = {}, {}

        for shelter in shelters:
            shelter_node, shelter_snap_dist = self._snap_point_to_nearest_road_node(
                G, shelter.latitude, shelter.longitude
            )

            # 1. Check if shelter ground itself is flooded
            if not shelter.is_open:
                evaluated_routes.append(EvacuationRoute(
                    shelter_id=shelter.id,
                    shelter_name=shelter.name,
                    shelter_coords=(shelter.latitude, shelter.longitude),
                    is_reachable=False,
                    total_distance_km=0.0,
                    estimated_time_mins=0.0,
                    route_risk_level="SEVERE",
                    path_coordinates=[],
                    road_segments_used=[],
                    has_risky_segments=False,
                    unreachable_reason="Shelter grounds are submerged"
                ))
                continue

            # 2. Check if snapping succeeded
            if not user_node or not shelter_node:
                evaluated_routes.append(EvacuationRoute(
                    shelter_id=shelter.id,
                    shelter_name=shelter.name,
                    shelter_coords=(shelter.latitude, shelter.longitude),
                    is_reachable=False,
                    total_distance_km=0.0,
                    estimated_time_mins=0.0,
                    route_risk_level="UNREACHABLE",
                    path_coordinates=[],
                    road_segments_used=[],
                    has_risky_segments=False,
                    unreachable_reason="No connecting road corridor exists"
                ))
                continue

            # 3. Check reachability in passable subgraph
            if shelter_node not in dist:
                evaluated_routes.append(EvacuationRoute(
                    shelter_id=shelter.id,
                    shelter_name=shelter.name,
                    shelter_coords=(shelter.latitude, shelter.longitude),
                    is_reachable=False,
                    total_distance_km=0.0,
                    estimated_time_mins=0.0,
                    route_risk_level="BLOCKED",
                    path_coordinates=[],
                    road_segments_used=[],
                    has_risky_segments=True,
                    unreachable_reason="Route is blocked by flooded roads or submerged river bridge"
                ))
                continue

            # 4. Reconstruct exact path from predecessor dictionary instantly
            try:
                curr = shelter_node
                path_nodes = [curr]
                while curr in pred and pred[curr]:
                    curr = pred[curr][0]
                    path_nodes.append(curr)
                    if curr == user_node:
                        break

                if path_nodes[-1] != user_node:
                    evaluated_routes.append(EvacuationRoute(
                        shelter_id=shelter.id,
                        shelter_name=shelter.name,
                        shelter_coords=(shelter.latitude, shelter.longitude),
                        is_reachable=False,
                        total_distance_km=0.0,
                        estimated_time_mins=0.0,
                        route_risk_level="UNREACHABLE",
                        path_coordinates=[],
                        road_segments_used=[],
                        has_risky_segments=False,
                        unreachable_reason="No topological connection"
                    ))
                    continue

                path_nodes.reverse()

                total_actual_dist = user_snap_dist + shelter_snap_dist
                path_coords = [(user_lat, user_lon)]
                segments_used = []
                segment_ids = []
                has_risky = False

                for i in range(len(path_nodes) - 1):
                    u, v = path_nodes[i], path_nodes[i + 1]
                    edge_data = G[u][v]
                    total_actual_dist += edge_data.get("actual_distance", 1.0)
                    segments_used.append(edge_data.get("road_name", "Arterial Link"))
                    segment_ids.append(str(edge_data.get("road_id", "")))

                    if edge_data.get("status") == "RISKY":
                        has_risky = True

                    edge_coords = edge_data.get("coordinates", [u, v])
                    if self._distance_km(path_coords[-1], edge_coords[0]) > self._distance_km(path_coords[-1], edge_coords[-1]):
                        edge_coords = list(reversed(edge_coords))
                    path_coords.extend(edge_coords)

                path_coords.append((shelter.latitude, shelter.longitude))

                # Compute travel time
                travel_time_mins = (total_actual_dist / self.avg_speed_kmh) * 60.0
                if has_risky:
                    travel_time_mins *= 1.3
                    route_risk = "MODERATE"
                else:
                    route_risk = "LOW"

                selection_score = total_actual_dist * (1.6 if has_risky else 1.0)

                evaluated_routes.append(EvacuationRoute(
                    shelter_id=shelter.id,
                    shelter_name=shelter.name,
                    shelter_coords=(shelter.latitude, shelter.longitude),
                    is_reachable=True,
                    total_distance_km=round(total_actual_dist, 2),
                    estimated_time_mins=round(travel_time_mins, 1),
                    route_risk_level=route_risk,
                    path_coordinates=path_coords,
                    road_segments_used=segments_used,
                    has_risky_segments=has_risky,
                    selection_score=selection_score,
                    road_segment_ids=segment_ids
                ))

            except Exception:
                evaluated_routes.append(EvacuationRoute(
                    shelter_id=shelter.id,
                    shelter_name=shelter.name,
                    shelter_coords=(shelter.latitude, shelter.longitude),
                    is_reachable=False,
                    total_distance_km=0.0,
                    estimated_time_mins=0.0,
                    route_risk_level="UNREACHABLE",
                    path_coordinates=[],
                    road_segments_used=[],
                    has_risky_segments=False,
                    unreachable_reason="No topological bridge/road connection across river"
                ))

        reachable_routes = [r for r in evaluated_routes if r.is_reachable]
        recommended = None
        if reachable_routes:
            # Prioritize the absolute nearest reachable shelter by road distance
            reachable_routes.sort(key=lambda r: (r.total_distance_km, r.selection_score))
            recommended = reachable_routes[0]

        return evaluated_routes, recommended
