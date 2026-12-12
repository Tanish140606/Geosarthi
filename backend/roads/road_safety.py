"""
Road Safety Analyzer.
Evaluates simulated water depth along each road segment based on spatial simulation results,
taking into account terrain elevation, engineered embankments, and configured safety thresholds.
Classifies segments into SAFE, RISKY, or BLOCKED.
"""
from typing import List, Dict, Tuple, Any
import numpy as np

from backend.config import load_config
from backend.roads.road_network import RoadSegment
from backend.simulation.engine import SimulationResult


class RoadSafetyAnalyzer:
    """Calculates inundation depths and safety status for road networks."""

    def __init__(self):
        self.config = load_config()
        safety_cfg = self.config.get("road_safety_thresholds", {})
        self.safe_max_depth = float(safety_cfg.get("safe_max_depth_m", 0.15))
        self.risky_max_depth = float(safety_cfg.get("risky_max_depth_m", 0.40))
        self.blocked_min_depth = float(safety_cfg.get("blocked_min_depth_m", 0.40))

    def evaluate_roads(
        self,
        roads: List[RoadSegment],
        sim_result: SimulationResult
    ) -> Dict[str, Any]:
        """
        Evaluates every road segment against the spatial flood simulation result.
        Updates each road segment's simulated_water_depth_m, risk_score, and status.
        Returns summary statistics.
        """
        min_lon, min_lat, max_lon, max_lat = sim_result.bounds
        grid_h, grid_w = sim_result.water_depth_m.shape
        # Evaluate roads against overland flood inundation
        water_depth_m = sim_result.overland_flood_depth_m if sim_result.overland_flood_depth_m is not None else sim_result.water_depth_m
        risk_matrix = sim_result.risk_score_matrix

        safe_count = 0
        risky_count = 0
        blocked_count = 0

        lat_span = max_lat - min_lat
        lon_span = max_lon - min_lon
        inv_lat_span = (grid_h - 1) / lat_span if lat_span > 0 else 1.0
        inv_lon_span = (grid_w - 1) / lon_span if lon_span > 0 else 1.0

        for road in roads:
            if road.is_ferry:
                road.simulated_water_depth_m = 0.0
                road.risk_score = 0.75
                road.status = "RISKY"
                risky_count += 1
                continue

            coords = road.coordinates
            n_coords = len(coords)
            if n_coords <= 3:
                sample_pts = coords
            elif road.length_km > 5.0:
                step = max(1, n_coords // 5)
                sample_pts = [coords[i] for i in range(0, n_coords, step)]
                if sample_pts[-1] != coords[-1]:
                    sample_pts.append(coords[-1])
            else:
                sample_pts = (coords[0], coords[n_coords // 2], coords[-1])

            max_depth = 0.0
            total_risk = 0.0
            n_samples = 0
            embankment_offset = 3.5 if road.is_bridge else max(0.4, road.embankment_height_m * 0.5)

            for lat, lon in sample_pts:
                if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
                    r = int((max_lat - lat) * inv_lat_span)
                    c = int((lon - min_lon) * inv_lon_span)
                    r = 0 if r < 0 else (grid_h - 1 if r >= grid_h else r)
                    c = 0 if c < 0 else (grid_w - 1 if c >= grid_w else c)

                    raw_depth = float(water_depth_m[r, c])
                    risk = float(risk_matrix[r, c])
                    eff_depth = raw_depth - embankment_offset
                    if eff_depth > max_depth:
                        max_depth = eff_depth
                    total_risk += risk
                    n_samples += 1

            avg_risk = total_risk / max(1, n_samples)
            road.simulated_water_depth_m = round(max(0.0, max_depth), 2)
            road.risk_score = round(avg_risk, 3)

            # Threshold classification
            if road.simulated_water_depth_m < self.safe_max_depth:
                road.status = "SAFE"
                safe_count += 1
            elif road.simulated_water_depth_m < self.risky_max_depth:
                road.status = "RISKY"
                risky_count += 1
            else:
                road.status = "BLOCKED"
                blocked_count += 1

        return {
            "total_roads": len(roads),
            "safe_roads": safe_count,
            "risky_roads": risky_count,
            "blocked_roads": blocked_count,
            "blocked_percentage": round((blocked_count / max(1, len(roads))) * 100.0, 1)
        }
