"""
Physics-Based Progressive Bathymetric Flood Simulation Engine for All Assam.
Models true gradual elevation-based inundation relative to the local river gradient:
1. Permanent baseline water in riverbeds (Brahmaputra and tributaries from East to West).
2. Uses local river elevation gradient (~120m in Upper Assam to ~26m in Lower Assam)
   so that relative height above river determines flood vulnerability across all 35 districts.
3. As rainfall increases, the local river stage rises progressively, submerging low-lying
   adjacent floodplains in Upper, Central, and Lower Assam equally.
4. Distinguishes overland flood inundation from permanent river channels so baseline state
   accurately reflects 0 km² flooded land.
"""
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely.geometry import LineString, MultiLineString
from rasterio.features import rasterize
from rasterio.transform import from_bounds as transform_from_bounds

from backend.config import load_config
from backend.terrain.dem_loader import TerrainGrid


@dataclass
class SimulationScenario:
    rainfall_mm: float
    temperature_c: float
    relative_humidity_pct: float
    wind_speed_kmh: float
    wind_direction_deg: Optional[float] = 180.0


@dataclass
class SimulationResult:
    water_depth_m: np.ndarray
    risk_score_matrix: np.ndarray
    category_matrix: np.ndarray
    bounds: Tuple[float, float, float, float]
    avg_water_depth_m: float
    max_water_depth_m: float
    flooded_area_sq_km: float
    high_risk_area_sq_km: float
    severe_risk_area_sq_km: float
    cell_area_sq_km: float
    simulated_water_surface_level_m: float = 0.0
    overland_flood_depth_m: Optional[np.ndarray] = None


class FloodSimulationEngine:
    """True progressive elevation-based flood inundation engine across all Assam districts."""

    def __init__(self):
        self.config = load_config()
        self.thresholds = self.config.get("risk_thresholds", {})
        self._river_distance_cache = {}

        # Comprehensive Assam River Course (Lon, Lat) from Sadiya/Tinsukia to Dhubri
        self.river_network = MultiLineString([
            # 1. Brahmaputra Main River (East to West across entire state)
            LineString([
                (95.65, 27.85), (95.30, 27.65), (94.95, 27.50), (94.60, 27.15),
                (94.25, 26.90), (93.85, 26.75), (93.45, 26.65), (92.80, 26.60),
                (92.40, 26.40), (92.05, 26.25), (91.75, 26.19), (91.50, 26.16),
                (91.20, 26.15), (90.62, 26.18), (90.20, 26.10), (89.98, 26.02)
            ]),
            # 2. Subansiri River (North Bank - Lakhimpur/Dhemaji)
            LineString([(94.25, 27.60), (94.10, 27.25), (93.90, 26.88)]),
            # 3. Jia Bharali / Kameng River (North Bank - Sonitpur/Tezpur)
            LineString([(92.90, 27.20), (92.85, 26.85), (92.80, 26.60)]),
            # 4. Manas & Beki River (North Bank - Barpeta/Bajali)
            LineString([(91.00, 26.80), (90.95, 26.45), (90.75, 26.20)]),
            # 5. Kopili River (South Bank - Nagaon/Morigaon/Hojai)
            LineString([(92.80, 25.80), (92.65, 26.10), (92.35, 26.25)]),
            # 6. Dhansiri River (South Bank - Golaghat)
            LineString([(93.85, 26.00), (93.75, 26.40), (93.65, 26.65)]),
            # 7. Burhidihing & Disang River (Upper Assam - Dibrugarh/Sivasagar)
            LineString([(95.40, 27.25), (94.90, 27.15), (94.55, 27.05)]),
            # 8. Barak River (Southern Assam - Cachar / Silchar / Karimganj)
            LineString([(93.10, 24.80), (92.80, 24.83), (92.50, 24.88), (92.30, 24.85)])
        ])

    def _generate_river_mask(
        self,
        bounds: Tuple[float, float, float, float],
        shape: Tuple[int, int]
    ) -> np.ndarray:
        """Rasterize river centerlines and calculate distance transform in km."""
        min_lon, min_lat, max_lon, max_lat = bounds
        rows, cols = shape
        cache_key = (tuple(round(v, 6) for v in bounds), shape)
        if cache_key in self._river_distance_cache:
            return self._river_distance_cache[cache_key]
        transform = transform_from_bounds(min_lon, min_lat, max_lon, max_lat, cols, rows)
        river_pixels = rasterize(
            [(line, 1) for line in self.river_network.geoms],
            out_shape=shape,
            transform=transform,
            fill=0,
            all_touched=True,
            dtype="uint8"
        ).astype(bool)

        lat_step_km = abs(max_lat - min_lat) * 111.0 / max(rows, 1)
        mid_lat = (min_lat + max_lat) / 2.0
        lon_step_km = abs(max_lon - min_lon) * 111.0 * np.cos(np.radians(mid_lat)) / max(cols, 1)
        result = distance_transform_edt(~river_pixels, sampling=(lat_step_km, lon_step_km)).astype(np.float32)
        self._river_distance_cache[cache_key] = result
        return result

    def run_simulation(
        self,
        scenario: SimulationScenario,
        terrain_grid: TerrainGrid
    ) -> SimulationResult:
        elev = terrain_grid.elevation_matrix
        min_lon, min_lat, max_lon, max_lat = terrain_grid.bounds
        rows, cols = terrain_grid.shape
        pixel_width_km = (
            (max_lon - min_lon) * 111.32 * np.cos(np.radians((min_lat + max_lat) / 2.0))
            / max(1, cols)
        )

        valid_mask = terrain_grid.valid_mask
        if valid_mask is None:
            valid_mask = np.ones(elev.shape, dtype=bool)

        # 1. Hydraulic River Gradient across Assam (East to West slope)
        lons = np.linspace(min_lon, max_lon, cols)
        lats = np.linspace(max_lat, min_lat, rows)
        lon_grid, lat_grid = np.meshgrid(lons, lats)

        brahmaputra_slope = 26.0 + np.maximum(0.0, lon_grid - 90.0) * (94.0 / 5.7)
        is_barak = lat_grid < 25.4
        valley_river_elev = np.where(is_barak, 24.0 + np.maximum(0.0, lon_grid - 92.0) * 3.0, brahmaputra_slope)

        # Relative height of land above the local riverbed surface
        rel_height = np.maximum(0.0, elev - valley_river_elev)

        # 2. Permanent River Channel Identification (from East to West across all Assam)
        river_dist_km = self._generate_river_mask(terrain_grid.bounds, terrain_grid.shape)
        channel_width_km = np.clip(pixel_width_km * 1.1, 1.5, 5.5)
        in_riverbed = (river_dist_km <= channel_width_km) & (rel_height <= 5.5) & valid_mask

        # 3. Progressive Storm Surge and Atmospheric Runoff Factor
        effective_rain = max(0.0, scenario.rainfall_mm - 40.0)
        rain_fraction = min(1.0, effective_rain / 260.0)

        hum_factor = min(1.0, max(0.0, scenario.relative_humidity_pct / 100.0))
        wind_factor = min(1.0, max(0.0, scenario.wind_speed_kmh / 70.0))
        temp_factor = min(1.0, max(0.0, (scenario.temperature_c - 15.0) / 30.0))

        atmospheric_intensity = (
            0.65 * rain_fraction +
            0.15 * hum_factor +
            0.12 * wind_factor +
            0.08 * temp_factor
        )

        river_proximity = np.clip(1.0 - (river_dist_km / 22.0), 0.0, 1.0)

        # 4. Overland Inundation Depth (Only rises as rainfall increases)
        if effective_rain > 0:
            flood_surge_height_m = (rain_fraction ** 1.35) * 3.8 + (atmospheric_intensity * 0.4)
            water_stage = flood_surge_height_m * (0.35 + 0.65 * river_proximity)
            depth_runoff = np.maximum(0.0, water_stage - rel_height)
            depth_runoff[rel_height > 7.0] = 0.0
            depth_runoff = gaussian_filter(depth_runoff, sigma=0.6)
            depth_runoff[rel_height > 7.0] = 0.0
            depth_runoff[~valid_mask] = 0.0
            depth_runoff[depth_runoff < 0.08] = 0.0
        else:
            flood_surge_height_m = 0.0
            depth_runoff = np.zeros_like(elev)

        # Permanent Riverbed holds baseline water depth (1.8m) throughout Assam
        permanent_river_depth = np.where(in_riverbed, 1.8, 0.0)

        # Total combined water depth for raster visualization
        total_depth = np.maximum(permanent_river_depth, depth_runoff)
        total_depth[~valid_mask] = 0.0
        total_depth[rel_height > 7.0] = 0.0

        # 5. Continuous Flood Risk Score (0.0 to 1.0) - Driven by active overland flood runoff
        if effective_rain > 0:
            risk_score = np.clip((depth_runoff / 2.0) * 0.80 + (atmospheric_intensity * river_proximity) * 0.20, 0.0, 1.0)
            risk_score[~valid_mask] = 0.0
            risk_score[depth_runoff < 0.08] = 0.0
            risk_score[rel_height > 7.0] = 0.0
        else:
            risk_score = np.zeros_like(elev)

        # 6. Categories (0=Low, 1=Moderate, 2=High, 3=Severe)
        low_t = self.thresholds.get("low_max", 0.20)
        mod_t = self.thresholds.get("moderate_max", 0.50)
        high_t = self.thresholds.get("high_max", 0.75)

        categories = np.zeros_like(risk_score, dtype=np.int32)
        categories[risk_score >= low_t] = 1
        categories[risk_score >= mod_t] = 2
        categories[risk_score >= high_t] = 3

        # Statistics - Strictly reflects Overland Flooded Land
        mean_latitude = (min_lat + max_lat) / 2.0
        width_km = (max_lon - min_lon) * 111.32 * np.cos(np.radians(mean_latitude))
        height_km = (max_lat - min_lat) * 111.0
        total_area_sq_km = width_km * height_km
        total_cells = rows * cols
        cell_area_sq_km = total_area_sq_km / max(1, total_cells)

        flooded_cells = np.sum(depth_runoff >= 0.08)
        high_risk_cells = np.sum(risk_score >= mod_t)
        severe_cells = np.sum(risk_score >= high_t)

        return SimulationResult(
            water_depth_m=total_depth,
            risk_score_matrix=risk_score,
            category_matrix=categories,
            bounds=terrain_grid.bounds,
            avg_water_depth_m=float(np.mean(depth_runoff[depth_runoff >= 0.08])) if np.any(depth_runoff >= 0.08) else 0.0,
            max_water_depth_m=float(np.max(depth_runoff)) if effective_rain > 0 else 0.0,
            flooded_area_sq_km=float(flooded_cells * cell_area_sq_km),
            high_risk_area_sq_km=float(high_risk_cells * cell_area_sq_km),
            severe_risk_area_sq_km=float(severe_cells * cell_area_sq_km),
            cell_area_sq_km=cell_area_sq_km,
            simulated_water_surface_level_m=float(flood_surge_height_m),
            overland_flood_depth_m=depth_runoff
        )
