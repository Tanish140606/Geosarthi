"""
Shelters Manager for Flood Evacuation Camps in Assam.
Loads shelter locations, verifies ground elevations, and evaluates shelter safety under flood scenarios.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional, Any
import pandas as pd
import numpy as np

from backend.config import load_config, get_absolute_path
from backend.terrain.dem_loader import DEMLoader
from backend.simulation.engine import SimulationResult


@dataclass
class Shelter:
    """Represents an emergency flood evacuation shelter."""
    id: str
    name: str
    category: str
    latitude: float
    longitude: float
    capacity: int
    elevation_m: float
    contact_number: str = "N/A"
    is_open: bool = True
    ground_water_depth_m: float = 0.0
    ground_risk_score: float = 0.0
    is_accessible: bool = True
    route_distance_km: Optional[float] = None
    route_time_mins: Optional[float] = None
    route_risk_level: str = "UNKNOWN"
    unreachable_reason: Optional[str] = None


class ShelterManager:
    """Manages evacuation shelters and coordinates."""

    def __init__(self, dem_loader: Optional[DEMLoader] = None):
        self.config = load_config()
        self.dem_loader = dem_loader or DEMLoader()
        self.csv_path = get_absolute_path(self.config["paths"]["shelters_csv"])
        self.shelters: List[Shelter] = []
        self._load_shelters()

    def _load_shelters(self) -> None:
        """Loads shelters from CSV and queries DEM for precise ground elevation."""
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Shelters file not found at: {self.csv_path}")

        df = pd.read_csv(self.csv_path)
        shelters = []
        for _, row in df.iterrows():
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            
            # If elevation is missing or generic, sample from DEM
            elev = float(row.get("elevation_est_m", 0.0))
            if elev <= 0.0:
                elev = self.dem_loader.get_elevation_at_point(lat, lon)
            
            s = Shelter(
                id=str(row.get("id", f"SHELTER_{len(shelters)+1}")),
                name=str(row.get("name", "Emergency Shelter")),
                category=str(row.get("category", "Relief Camp")),
                latitude=lat,
                longitude=lon,
                capacity=int(row.get("capacity", 1000)),
                elevation_m=round(elev, 1),
                contact_number=str(row.get("contact_number", "0361-2234000")),
                is_open=True
            )
            shelters.append(s)
        self.shelters = shelters

    def get_all_shelters(self) -> List[Shelter]:
        """Returns all loaded shelters."""
        return self.shelters

    def evaluate_shelters_under_simulation(
        self,
        sim_result: SimulationResult
    ) -> List[Shelter]:
        """
        Evaluates water depth and flood risk right at each shelter's geographic location.
        If a shelter's ground itself is severely inundated (> 0.5m), it is flagged as unsafe.
        """
        min_lon, min_lat, max_lon, max_lat = sim_result.bounds
        grid_h, grid_w = sim_result.water_depth_m.shape
        flood_depth_matrix = sim_result.overland_flood_depth_m if sim_result.overland_flood_depth_m is not None else sim_result.water_depth_m
        risk_matrix = sim_result.risk_score_matrix

        for s in self.shelters:
            if min_lat <= s.latitude <= max_lat and min_lon <= s.longitude <= max_lon:
                row = int(((max_lat - s.latitude) / (max_lat - min_lat)) * (grid_h - 1))
                col = int(((s.longitude - min_lon) / (max_lon - min_lon)) * (grid_w - 1))
                row = np.clip(row, 0, grid_h - 1)
                col = np.clip(col, 0, grid_w - 1)
                
                s.ground_water_depth_m = float(flood_depth_matrix[row, col])
                s.ground_risk_score = float(risk_matrix[row, col])
            else:
                s.ground_water_depth_m = 0.0
                s.ground_risk_score = 0.0

            # If shelter is severely flooded, mark as closed
            if s.ground_water_depth_m > 0.40:
                s.is_open = False
                s.unreachable_reason = f"Shelter grounds flooded ({s.ground_water_depth_m:.2f} m depth)"
            else:
                s.is_open = True
                s.unreachable_reason = None

        return self.shelters
