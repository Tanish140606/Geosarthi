"""Loads the locally cached OpenStreetMap road geometries for Assam."""
from dataclasses import dataclass
import gzip
import json
import math
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

from backend.config import get_absolute_path
from backend.terrain.dem_loader import DEMLoader


@dataclass
class RoadSegment:
    id: str
    name: str
    highway_type: str
    coordinates: List[Tuple[float, float]]  # (latitude, longitude)
    length_km: float
    start_node: Tuple[float, float]
    end_node: Tuple[float, float]
    base_elevation_m: float
    is_bridge: bool = False
    bridge_clearance_m: float = 0.0
    embankment_height_m: float = 0.8
    simulated_water_depth_m: float = 0.0
    status: str = "SAFE"
    risk_score: float = 0.0
    one_way: bool = False
    reverse_oneway: bool = False
    is_ferry: bool = False
    reference: str = ""
    surface: str = ""
    maxspeed: str = ""


class RoadNetworkManager:
    """Loads preprocessed road geometry; uses fast binary caching for instant load times."""

    def __init__(self, dem_loader: Optional[DEMLoader] = None):
        self.dem_loader = dem_loader
        self.pkl_segments_file = get_absolute_path("data/processed/assam_osm_segments.pkl")
        self.pkl_raw_file = get_absolute_path("data/processed/assam_osm_roads.pkl")
        self.cache_file = get_absolute_path("data/processed/assam_osm_roads.geojson.gz")
        self.segments: List[RoadSegment] = []

    def load_or_fetch_roads(self, force_refresh: bool = False) -> List[RoadSegment]:
        if not force_refresh and self.pkl_segments_file.exists():
            try:
                with open(self.pkl_segments_file, "rb") as f:
                    self.segments = pickle.load(f)
                if self.segments:
                    return self.segments
            except Exception:
                pass

        if self.pkl_raw_file.exists():
            with open(self.pkl_raw_file, "rb") as f:
                collection = pickle.load(f)
            self.segments = self._parse_features(collection.get("features", []))
        elif self.cache_file.exists():
            opener = gzip.open if self.cache_file.suffix == ".gz" else open
            with opener(self.cache_file, "rt", encoding="utf-8") as source:
                collection = json.load(source)
            self.segments = self._parse_features(collection.get("features", []))
        else:
            raise FileNotFoundError(
                f"OpenStreetMap road layer not found at {self.cache_file}. "
                "Build project geospatial assets with `python scripts/build_geospatial_assets.py`."
            )

        if not self.segments:
            raise ValueError("No valid OSM road geometries found.")

        # Cache parsed RoadSegment objects for instant sub-second loading
        try:
            with open(self.pkl_segments_file, "wb") as f:
                pickle.dump(self.segments, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            pass

        return self.segments

    def _parse_features(self, features: list) -> List[RoadSegment]:
        segments = []
        for feature in features:
            properties = feature.get("properties", {})
            geometry = feature.get("geometry", {})
            if geometry.get("type") != "LineString":
                continue
            coordinates = [(point[1], point[0]) for point in geometry.get("coordinates", [])]
            if len(coordinates) < 2:
                continue

            is_bridge = bool(properties.get("is_bridge", False))
            segments.append(RoadSegment(
                id=str(properties.get("id", f"ROAD_{len(segments)}")),
                name=str(properties.get("name") or "Unnamed road"),
                highway_type=str(properties.get("highway_type") or "road"),
                coordinates=coordinates,
                length_km=self._line_length_km(coordinates),
                start_node=coordinates[0],
                end_node=coordinates[-1],
                base_elevation_m=float(properties.get("base_elevation_m", 0.0)),
                is_bridge=is_bridge,
                bridge_clearance_m=0.0,
                embankment_height_m=3.5 if is_bridge else 0.8,
                one_way=bool(properties.get("oneway", False)),
                reverse_oneway=bool(properties.get("reverse_oneway", False)),
                is_ferry=bool(properties.get("is_ferry", False)),
                reference=str(properties.get("ref", "")),
                surface=str(properties.get("surface", "")),
                maxspeed=str(properties.get("maxspeed", "")),
            ))
        return segments

    @staticmethod
    def _line_length_km(coordinates: List[Tuple[float, float]]) -> float:
        """Measure a road geometry using a local great-circle approximation."""
        length = 0.0
        for (lat1, lon1), (lat2, lon2) in zip(coordinates, coordinates[1:]):
            mean_lat = (lat1 + lat2) / 2.0
            dx = (lon2 - lon1) * 111.32 * math.cos(math.radians(mean_lat))
            dy = (lat2 - lat1) * 110.57
            length += math.hypot(dx, dy)
        return length
