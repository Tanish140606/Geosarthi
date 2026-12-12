"""
Unit test for Phase 3: Open-Meteo Live Weather Integration.
"""
import sys
from pathlib import Path

# Add PBL root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.weather.open_meteo import WeatherService


def test_weather():
    print("--- Testing Phase 3: Weather Service ---")
    service = WeatherService()
    
    # Guwahati coordinates
    lat, lon = 26.1445, 91.7362
    weather = service.get_current_weather(lat, lon)
    
    print(f"Weather query for ({lat}, {lon}):")
    print(f"  Source: {weather.source_message}")
    print(f"  Live Connection: {weather.is_live}")
    print(f"  Temperature: {weather.temperature_c} °C")
    print(f"  Precipitation: {weather.precipitation_mm} mm")
    print(f"  Relative Humidity: {weather.relative_humidity_pct} %")
    print(f"  Wind Speed: {weather.wind_speed_kmh} km/h")
    print(f"  Wind Direction: {weather.wind_direction_deg}°")
    
    assert weather.temperature_c is not None
    assert weather.relative_humidity_pct >= 0
    assert weather.wind_speed_kmh >= 0
    print("Phase 3 Weather test PASSED successfully!")


if __name__ == "__main__":
    test_weather()
