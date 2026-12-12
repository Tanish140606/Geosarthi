"""
Unit test for Phase 4 & Phase 5: Flood Simulation Engine.
"""
import sys
from pathlib import Path

# Add PBL root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.terrain.dem_loader import DEMLoader
from backend.simulation.engine import FloodSimulationEngine, SimulationScenario


def test_simulation():
    print("--- Testing Phase 4 & 5: Simulation Engine ---")
    loader = DEMLoader()
    engine = FloodSimulationEngine()
    
    # Load Guwahati grid
    min_lon, min_lat, max_lon, max_lat = 91.55, 26.05, 91.95, 26.25
    grid = loader.load_grid_by_bounds(min_lon, min_lat, max_lon, max_lat, target_size=(100, 100))
    
    # Scenario 1: Low / Moderate current condition (40 mm rain)
    sc_current = SimulationScenario(
        rainfall_mm=40.0,
        temperature_c=28.0,
        relative_humidity_pct=65.0,
        wind_speed_kmh=10.0
    )
    res_current = engine.run_simulation(sc_current, grid)
    print("Current Scenario Results (40mm rain):")
    print(f"  Max Water Depth: {res_current.max_water_depth_m:.2f} m")
    print(f"  Avg Water Depth: {res_current.avg_water_depth_m:.2f} m")
    print(f"  Flooded Area: {res_current.flooded_area_sq_km:.2f} sq km")
    print(f"  Severe Risk Area: {res_current.severe_risk_area_sq_km:.2f} sq km")
    
    # Scenario 2: Severe Deluge (200 mm rain)
    sc_deluge = SimulationScenario(
        rainfall_mm=200.0,
        temperature_c=32.0,
        relative_humidity_pct=95.0,
        wind_speed_kmh=35.0
    )
    res_deluge = engine.run_simulation(sc_deluge, grid)
    print("\nSimulated Deluge Scenario (200mm rain):")
    print(f"  Max Water Depth: {res_deluge.max_water_depth_m:.2f} m")
    print(f"  Avg Water Depth: {res_deluge.avg_water_depth_m:.2f} m")
    print(f"  Flooded Area: {res_deluge.flooded_area_sq_km:.2f} sq km")
    print(f"  Severe Risk Area: {res_deluge.severe_risk_area_sq_km:.2f} sq km")
    
    # Assertions
    assert res_deluge.max_water_depth_m > res_current.max_water_depth_m
    assert res_deluge.flooded_area_sq_km > res_current.flooded_area_sq_km
    print("\nPhase 4 & 5 Simulation Engine tests PASSED successfully!")


if __name__ == "__main__":
    test_simulation()
