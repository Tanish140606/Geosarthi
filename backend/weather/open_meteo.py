"""
Open-Meteo Weather Service Integration.
Fetches real-time environmental conditions (rain, temp, humidity, wind) for any coordinate in Assam.
Provides graceful fallbacks for offline resilience.
"""
from dataclasses import dataclass
from typing import Optional
import requests

from backend.config import load_config


@dataclass
class CurrentWeather:
    """Represents current live environmental conditions."""
    latitude: float
    longitude: float
    temperature_c: float
    precipitation_mm: float
    relative_humidity_pct: float
    wind_speed_kmh: float
    wind_direction_deg: Optional[float]
    is_live: bool
    source_message: str


class WeatherService:
    """Service to fetch live meteorological data from Open-Meteo API."""

    def __init__(self):
        self.config = load_config()
        self.api_cfg = self.config.get("weather_api", {})
        self.base_url = self.api_cfg.get("base_url", "https://api.open-meteo.com/v1/forecast")
        self.timeout = self.api_cfg.get("timeout_seconds", 10)
        self.fallback = self.api_cfg.get("fallback", {
            "temperature": 28.0,
            "precipitation": 45.0,
            "relative_humidity": 78.0,
            "wind_speed": 12.0,
            "wind_direction": 180.0
        })

    def get_current_weather(self, lat: float, lon: float) -> CurrentWeather:
        """
        Fetches live weather for given (lat, lon) from Open-Meteo.
        Returns fallback defaults if the API call fails or times out.
        """
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "wind_speed_10m",
                "wind_direction_10m"
            ],
            "timezone": "auto"
        }

        try:
            response = requests.get(self.base_url, params=params, timeout=self.timeout)
            if response.status_code == 200:
                data = response.json()
                curr = data.get("current", {})
                return CurrentWeather(
                    latitude=lat,
                    longitude=lon,
                    temperature_c=float(curr.get("temperature_2m", self.fallback["temperature"])),
                    precipitation_mm=float(curr.get("precipitation", self.fallback["precipitation"])),
                    relative_humidity_pct=float(curr.get("relative_humidity_2m", self.fallback["relative_humidity"])),
                    wind_speed_kmh=float(curr.get("wind_speed_10m", self.fallback["wind_speed"])),
                    wind_direction_deg=float(curr.get("wind_direction_10m", self.fallback["wind_direction"])),
                    is_live=True,
                    source_message="Live data from Open-Meteo API"
                )
            else:
                return self._get_fallback_weather(lat, lon, f"API returned status {response.status_code}")
        except Exception as e:
            return self._get_fallback_weather(lat, lon, f"Offline/Network notice: {str(e)}")

    def _get_fallback_weather(self, lat: float, lon: float, notice: str) -> CurrentWeather:
        """Returns standard regional baseline environmental data if live API fails."""
        return CurrentWeather(
            latitude=lat,
            longitude=lon,
            temperature_c=float(self.fallback["temperature"]),
            precipitation_mm=float(self.fallback["precipitation"]),
            relative_humidity_pct=float(self.fallback["relative_humidity"]),
            wind_speed_kmh=float(self.fallback["wind_speed"]),
            wind_direction_deg=float(self.fallback["wind_direction"]),
            is_live=False,
            source_message=f"Regional Baseline (Fallback): {notice}"
        )
