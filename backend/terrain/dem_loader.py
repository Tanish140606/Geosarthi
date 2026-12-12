"""
Terrain / Digital Elevation Model (DEM) Loader and Spatial Processor.
Handles raster reading, elevation extraction, slope calculation, and spatial subsetting.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.transform import rowcol
from scipy.ndimage import gaussian_filter

from backend.config import load_config, get_absolute_path


@dataclass
class TerrainGrid:
    """Represents a spatial elevation grid with geospatial transform metadata."""
    elevation_matrix: np.ndarray  # 2D array of elevation values in meters
    bounds: Tuple[float, float, float, float]  # (min_lon, min_lat, max_lon, max_lat)
    shape: Tuple[int, int]  # (rows, cols)
    resolution_deg: Tuple[float, float]  # (res_x, res_y)
    min_elev: float
    max_elev: float
    mean_elev: float
    slope_matrix: Optional[np.ndarray] = None
    valid_mask: Optional[np.ndarray] = None


class DEMLoader:
    """Loads and queries Digital Elevation Model GeoTIFF rasters."""

    def __init__(self, dem_path: Optional[Union[str, Path]] = None):
        self.config = load_config()
        if dem_path is None:
            self.dem_path = get_absolute_path(self.config["paths"]["dem_raster"])
        else:
            self.dem_path = Path(dem_path)
            
        if not self.dem_path.exists():
            raise FileNotFoundError(f"DEM GeoTIFF not found at: {self.dem_path}")
            
        self._cached_grid: Optional[TerrainGrid] = None
        self._cached_bounds: Optional[Tuple[float, float, float, float]] = None

    def get_full_bounds(self) -> Tuple[float, float, float, float]:
        """Returns the total bounding box (min_lon, min_lat, max_lon, max_lat) of the DEM."""
        with rasterio.open(self.dem_path) as src:
            b = src.bounds
            return (b.left, b.bottom, b.right, b.top)

    def load_grid_by_bounds(
        self,
        min_lon: float,
        min_lat: float,
        max_lon: float,
        max_lat: float,
        target_size: Optional[Tuple[int, int]] = (200, 200),
        compute_slope: bool = True,
    ) -> TerrainGrid:
        """
        Extracts a spatial grid subset of elevation for the specified bounding box.
        Resamples smoothly to target_size for sub-second simulation cycles.
        """
        bounds_key = (round(min_lon, 4), round(min_lat, 4), round(max_lon, 4), round(max_lat, 4))
        if self._cached_bounds == bounds_key and self._cached_grid is not None:
            return self._cached_grid

        with rasterio.open(self.dem_path) as src:
            window = from_bounds(min_lon, min_lat, max_lon, max_lat, src.transform)
            
            # Read window with optional target output shape for fast interactive response
            if target_size:
                data = src.read(
                    1,
                    window=window,
                    out_shape=target_size,
                    resampling=rasterio.enums.Resampling.bilinear
                )
            else:
                data = src.read(1, window=window)

            # Clean nodata / negative invalid values
            data = data.astype(np.float32)
            if src.nodata is not None:
                data[data == src.nodata] = np.nan
            valid_mask = np.isfinite(data)
            
            # Keep the mask so cells outside Assam never contribute to flood totals.
            # A high placeholder keeps slope/filter operations stable at masked cells.
            if np.any(~valid_mask):
                fill_value = float(np.nanmedian(data)) if np.any(valid_mask) else 1000.0
                data[~valid_mask] = fill_value

            valid_values = data[valid_mask]
            min_elev = float(np.min(valid_values)) if valid_values.size else 0.0
            max_elev = float(np.max(valid_values)) if valid_values.size else 0.0
            mean_elev = float(np.mean(valid_values)) if valid_values.size else 0.0

            slope_matrix = None
            if compute_slope:
                # Compute terrain slope gradient (degrees / rate of elevation change)
                gy, gx = np.gradient(data)
                slope = np.sqrt(gx**2 + gy**2)
                # Normalize slope to a 0-1 relative factor
                max_s = np.max(slope) if np.max(slope) > 0 else 1.0
                slope_matrix = slope / max_s

            res_x = (max_lon - min_lon) / data.shape[1]
            res_y = (max_lat - min_lat) / data.shape[0]

            grid = TerrainGrid(
                elevation_matrix=data,
                bounds=(min_lon, min_lat, max_lon, max_lat),
                shape=data.shape,
                resolution_deg=(res_x, res_y),
                min_elev=min_elev,
                max_elev=max_elev,
                mean_elev=mean_elev,
                slope_matrix=slope_matrix,
                valid_mask=valid_mask
            )

            self._cached_bounds = bounds_key
            self._cached_grid = grid
            return grid

    def get_elevation_at_point(self, lat: float, lon: float) -> float:
        """Queries the elevation (in meters) at a single coordinate point."""
        with rasterio.open(self.dem_path) as src:
            try:
                row, col = rowcol(src.transform, lon, lat)
                if 0 <= row < src.height and 0 <= col < src.width:
                    val = src.read(1, window=((row, row + 1), (col, col + 1)))
                    value = float(val[0, 0])
                    if np.isfinite(value) and (src.nodata is None or value != src.nodata):
                        return value
                else:
                    return 45.0  # Safe regional valley fallback
            except Exception:
                return 45.0
        return 45.0

    def is_valid_point(self, lat: float, lon: float) -> bool:
        """Return whether a coordinate falls on the Assam DEM mask."""
        with rasterio.open(self.dem_path) as src:
            row, col = rowcol(src.transform, lon, lat)
            if not (0 <= row < src.height and 0 <= col < src.width):
                return False
            value = float(src.read(1, window=((row, row + 1), (col, col + 1)))[0, 0])
            return bool(np.isfinite(value) and (src.nodata is None or value != src.nodata))

    def get_elevations_for_points(self, points: List[Tuple[float, float]]) -> List[float]:
        """
        Batch query elevations for a list of (lat, lon) coordinates.
        Useful for roads and shelters.
        """
        elevations = []
        with rasterio.open(self.dem_path) as src:
            for lat, lon in points:
                try:
                    row, col = rowcol(src.transform, lon, lat)
                    if 0 <= row < src.height and 0 <= col < src.width:
                        val = src.read(1, window=((row, row + 1), (col, col + 1)))
                        elevations.append(float(val[0, 0]))
                    else:
                        elevations.append(45.0)
                except Exception:
                    elevations.append(45.0)
        return elevations
