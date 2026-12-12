"""
Flood Map Visualizer and Layer Generator.
Converts simulation arrays (water depth and risk score) into transparent RGBA raster overlays
and provides point-query functions for inspecting elevation and water depth anywhere on the map.
"""
import io
import base64
from typing import Tuple, Optional, Dict, Any
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from PIL import Image

from backend.simulation.engine import SimulationResult
from backend.terrain.dem_loader import TerrainGrid


class FloodVisualizer:
    """Generates visual overlay layers and point-level elevation & water depth inspection."""

    @staticmethod
    def create_flood_overlay_image(
        result: SimulationResult,
        mode: str = "depth",
        alpha: float = 0.72
    ) -> Tuple[Optional[str], Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Creates transparent RGBA PNG image base64 data URI and returns bounds."""
        min_lon, min_lat, max_lon, max_lat = result.bounds
        folium_bounds = [[min_lat, min_lon], [max_lat, max_lon]]

        if result.max_water_depth_m < 0.05:
            return None, folium_bounds

        if mode == "depth":
            matrix = result.water_depth_m
            # Colormap: Shallow light blue (0.1m) -> Vibrant Cyan -> Deep River Blue (1.8m) -> Dark Indigo (3.0m)
            colors = [
                (0.0, "#74b9ff"),   # Shallow standing water (0.1m)
                (0.25, "#0984e3"),  # Moderate inundation (0.6m)
                (0.60, "#1e3799"),  # River channel water (1.8m)
                (1.0, "#0c2461")    # Deep deluge (>2.5m)
            ]
            cmap = mcolors.LinearSegmentedColormap.from_list("water_depth", colors)
            norm = mcolors.Normalize(vmin=0.06, vmax=3.0)
            
            rgba = cmap(norm(matrix))
            rgba[matrix < 0.06, 3] = 0.0  # Transparent for dry land
            rgba[matrix >= 0.06, 3] = alpha
        else:
            matrix = result.risk_score_matrix
            colors = [
                (0.0, "#2ecc71"),   # Green (Low)
                (0.20, "#f1c40f"),  # Yellow (Moderate)
                (0.50, "#e67e22"),  # Orange (High)
                (0.75, "#e74c3c"),  # Red (Severe)
                (1.0, "#8e44ad")    # Extreme
            ]
            cmap = mcolors.LinearSegmentedColormap.from_list("flood_risk", colors)
            norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
            rgba = cmap(norm(matrix))
            rgba[matrix < 0.15, 3] = 0.0
            rgba[matrix >= 0.15, 3] = alpha

        # Row 0 is North (max_lat)
        img_data = (rgba * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_data, mode="RGBA")

        buffer = io.BytesIO()
        pil_img.save(buffer, format="PNG")
        b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
        data_uri = f"data:image/png;base64,{b64_str}"

        return data_uri, folium_bounds

    @staticmethod
    def get_location_flood_metrics(
        lat: float,
        lon: float,
        terrain_grid: TerrainGrid,
        sim_result: SimulationResult
    ) -> Dict[str, Any]:
        """Extracts exact ground elevation, simulated water level, and risk status at any given coordinate."""
        min_lon, min_lat, max_lon, max_lat = terrain_grid.bounds
        rows, cols = terrain_grid.shape

        if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
            return {
                "latitude": lat,
                "longitude": lon,
                "ground_elevation_m": 45.0,
                "water_depth_m": 0.0,
                "water_surface_level_m": 0.0,
                "risk_score_pct": 0,
                "status": "DRY / SAFE"
            }

        row = int(((max_lat - lat) / (max_lat - min_lat)) * (rows - 1))
        col = int(((lon - min_lon) / (max_lon - min_lon)) * (cols - 1))
        row = np.clip(row, 0, rows - 1)
        col = np.clip(col, 0, cols - 1)

        ground_elev = float(terrain_grid.elevation_matrix[row, col])
        depth = float(sim_result.water_depth_m[row, col])
        risk = float(sim_result.risk_score_matrix[row, col])
        water_surface = ground_elev + depth if depth > 0 else ground_elev

        if depth < 0.10:
            status = "DRY / SAFE"
        elif depth < 0.40:
            status = "MODERATE WATER"
        elif depth < 1.0:
            status = "HEAVILY FLOODED"
        else:
            status = "DEEP SUBMERGED"

        return {
            "latitude": lat,
            "longitude": lon,
            "ground_elevation_m": round(ground_elev, 1),
            "water_depth_m": round(depth, 2),
            "water_surface_level_m": round(water_surface, 1),
            "risk_score_pct": int(risk * 100),
            "status": status
        }
