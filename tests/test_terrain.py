"""
Unit test and demonstration for Phase 2: Terrain DEM Loading.
"""
import sys
from pathlib import Path

# Add PBL root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.terrain.dem_loader import DEMLoader


def test_terrain():
    print("--- Testing Phase 2: DEM Loader ---")
    loader = DEMLoader()
    
    # 1. Total bounds
    full_bounds = loader.get_full_bounds()
    print(f"Full Raster Bounds (Lon/Lat): {full_bounds}")
    assert len(full_bounds) == 4
    
    # 2. Point elevation query (Guwahati center lat 26.1445, lon 91.7362)
    guwahati_lat, guwahati_lon = 26.1445, 91.7362
    elev = loader.get_elevation_at_point(guwahati_lat, guwahati_lon)
    print(f"Guwahati Elevation at ({guwahati_lat}, {guwahati_lon}): {elev:.2f} meters")
    assert 20 <= elev <= 300
    
    # 3. Spatial bounding box slice (Kamrup Metro / Guwahati region)
    min_lon, min_lat, max_lon, max_lat = 91.55, 26.05, 91.95, 26.25
    grid = loader.load_grid_by_bounds(min_lon, min_lat, max_lon, max_lat, target_size=(100, 100))
    print(f"Grid loaded successfully:")
    print(f"  Shape: {grid.shape}")
    print(f"  Min Elevation: {grid.min_elev:.2f} m")
    print(f"  Max Elevation: {grid.max_elev:.2f} m")
    print(f"  Mean Elevation: {grid.mean_elev:.2f} m")
    print(f"  Slope Matrix shape: {grid.slope_matrix.shape if grid.slope_matrix is not None else None}")
    
    assert grid.shape == (100, 100)
    assert grid.min_elev < grid.max_elev
    print("Phase 2 Terrain test PASSED successfully!")


if __name__ == "__main__":
    test_terrain()
