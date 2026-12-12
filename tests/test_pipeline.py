"""
End-to-end integration test of the full simulation, road safety, and evacuation routing pipeline.
"""
import sys
from pathlib import Path

# Add PBL root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.terrain.dem_loader import DEMLoader
from backend.weather.open_meteo import WeatherService
from backend.simulation.engine import FloodSimulationEngine, SimulationScenario
from backend.roads.road_network import RoadNetworkManager
from backend.roads.road_safety import RoadSafetyAnalyzer
from backend.shelters.shelter_manager import ShelterManager
from backend.routing.evacuation_router import EvacuationRouter


def test_full_pipeline():
    print("==================================================")
    print("TESTING FULL DISASTER SIMULATION & ROUTING PIPELINE")
    print("==================================================")

    dem_loader = DEMLoader()
    weather_svc = WeatherService()
    sim_engine = FloodSimulationEngine()
    road_mgr = RoadNetworkManager(dem_loader=dem_loader)
    road_safety = RoadSafetyAnalyzer()
    shelter_mgr = ShelterManager(dem_loader=dem_loader)
    router = EvacuationRouter()

    # User in Guwahati Paltan Bazar
    user_lat, user_lon = 26.1750, 91.7500
    print(f"User Location: ({user_lat}, {user_lon})")

    live_weather = weather_svc.get_current_weather(user_lat, user_lon)
    print(f"Live Weather: {live_weather.temperature_c}°C, Rain: {live_weather.precipitation_mm}mm, Hum: {live_weather.relative_humidity_pct}%, Wind: {live_weather.wind_speed_kmh}km/h")

    bounds = (91.50, 26.00, 91.95, 26.28)
    grid = dem_loader.load_grid_by_bounds(bounds[0], bounds[1], bounds[2], bounds[3], target_size=(100, 100))
    roads = road_mgr.load_or_fetch_roads()
    shelters = shelter_mgr.get_all_shelters()
    print(f"Road segments: {len(roads)}, Shelters: {len(shelters)}")

    # 1. Moderate Rain Scenario (65 mm)
    print("\n--------------------------------------------------")
    print("SCENARIO 1: MODERATE MONSOON RAIN (65 mm)")
    print("--------------------------------------------------")
    sc1 = SimulationScenario(65.0, 28.0, 75.0, 15.0)
    sim1 = sim_engine.run_simulation(sc1, grid)
    road_stats1 = road_safety.evaluate_roads(roads, sim1)
    shelter_mgr.evaluate_shelters_under_simulation(sim1)
    routes1, rec1 = router.evaluate_evacuation_routes(user_lat, user_lon, shelters, roads)
    reachable1 = [r for r in routes1 if r.is_reachable]
    print(f"Roads -> Safe: {road_stats1['safe_roads']} | Risky: {road_stats1['risky_roads']} | Blocked: {road_stats1['blocked_roads']}")
    print(f"Reachable Shelters: {len(reachable1)} / {len(routes1)}")
    if rec1:
        print(f"-> RECOMMENDED ROUTE: {rec1.shelter_name} | Distance: {rec1.total_distance_km} km | Time: {rec1.estimated_time_mins} mins | Risk: {rec1.route_risk_level}")

    # 2. Extreme Flood Scenario (220 mm)
    print("\n--------------------------------------------------")
    print("SCENARIO 2: EXTREME FLOOD DELUGE (220 mm)")
    print("--------------------------------------------------")
    sc2 = SimulationScenario(220.0, 32.0, 95.0, 45.0)
    sim2 = sim_engine.run_simulation(sc2, grid)
    road_stats2 = road_safety.evaluate_roads(roads, sim2)
    shelter_mgr.evaluate_shelters_under_simulation(sim2)
    routes2, rec2 = router.evaluate_evacuation_routes(user_lat, user_lon, shelters, roads)
    reachable2 = [r for r in routes2 if r.is_reachable]
    print(f"Roads -> Safe: {road_stats2['safe_roads']} | Risky: {road_stats2['risky_roads']} | Blocked: {road_stats2['blocked_roads']}")
    print(f"Reachable Shelters: {len(reachable2)} / {len(routes2)}")
    if rec2:
        print(f"-> RECOMMENDED ROUTE: {rec2.shelter_name} | Distance: {rec2.total_distance_km} km | Time: {rec2.estimated_time_mins} mins | Risk: {rec2.route_risk_level}")

    print("\n==================================================")
    print("TEST PIPELINE COMPLETED SUCCESSFULLY!")
    print("==================================================")


if __name__ == "__main__":
    test_full_pipeline()
