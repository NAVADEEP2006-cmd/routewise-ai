"""Weather service for RouteWise AI.

Integrates OpenWeatherMap as an optional live weather provider with graceful
handling for missing API keys, timeouts, invalid responses, and manual
weather selection. Does not represent OpenWeatherMap data as a verified local
flood-warning service.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests

from config import DEFAULT_CITY, OPENWEATHER_API_KEY

MANUAL_WEATHER_OPTIONS: tuple[str, ...] = (
    "Auto (Live API if configured)",
    "Clear / Dry",
    "Cloudy",
    "Light Rain",
    "Heavy Rain / Monsoon",
)

_MANUAL_PRESETS: dict[str, dict[str, Any]] = {
    "Clear / Dry": {
        "condition": "Clear",
        "description": "Clear sky (manual selection)",
        "temperature_c": 27.0,
        "precipitation_mm": 0.0,
        "is_raining": False,
    },
    "Cloudy": {
        "condition": "Clouds",
        "description": "Overcast clouds (manual selection)",
        "temperature_c": 24.0,
        "precipitation_mm": 0.0,
        "is_raining": False,
    },
    "Light Rain": {
        "condition": "Rain",
        "description": "Light rain (manual selection)",
        "temperature_c": 22.0,
        "precipitation_mm": 3.5,
        "is_raining": True,
    },
    "Heavy Rain / Monsoon": {
        "condition": "Thunderstorm",
        "description": "Heavy monsoon rain (manual selection)",
        "temperature_c": 20.5,
        "precipitation_mm": 18.0,
        "is_raining": True,
    },
}

_RAIN_CONDITIONS = {"rain", "drizzle", "thunderstorm", "squall"}


@dataclass
class WeatherReport:
    """Weather snapshot used by the scoring and AI context engines."""

    city: str
    condition: str
    description: str
    temperature_c: float | None
    precipitation_mm: float
    is_raining: bool
    flood_warning_status: str
    source: str
    error: str | None = None


def get_weather(
    city: str = DEFAULT_CITY,
    manual_selection: str = "Auto (Live API if configured)",
    api_key: str | None = None,
    timeout_sec: float = 5.0,
) -> WeatherReport:
    """Retrieve weather from manual preset or OpenWeatherMap with safe fallback."""
    if manual_selection in _MANUAL_PRESETS:
        preset = _MANUAL_PRESETS[manual_selection]
        return WeatherReport(
            city=city,
            condition=preset["condition"],
            description=preset["description"],
            temperature_c=preset["temperature_c"],
            precipitation_mm=preset["precipitation_mm"],
            is_raining=preset["is_raining"],
            flood_warning_status="Unavailable (No verified local flood-warning feed)",
            source="Manual Selection",
            error=None,
        )

    key = (api_key if api_key is not None else OPENWEATHER_API_KEY).strip()
    if not key:
        return WeatherReport(
            city=city,
            condition="Clear",
            description="Default dry weather (OpenWeatherMap API key not configured)",
            temperature_c=None,
            precipitation_mm=0.0,
            is_raining=False,
            flood_warning_status="Unavailable (No verified local flood-warning feed)",
            source="Fallback (No API Key)",
            error="OPENWEATHER_API_KEY is not configured.",
        )

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"q": city, "appid": key, "units": "metric"}

    try:
        resp = requests.get(url, params=params, timeout=timeout_sec)
        if resp.status_code != 200:
            return WeatherReport(
                city=city,
                condition="Clear",
                description="Weather API unavailable; using dry fallback",
                temperature_c=None,
                precipitation_mm=0.0,
                is_raining=False,
                flood_warning_status="Unavailable (No verified local flood-warning feed)",
                source="Fallback (API Error)",
                error=f"OpenWeatherMap returned HTTP {resp.status_code}.",
            )

        data = resp.json()
        weather_list = data.get("weather") or []
        if not isinstance(data, dict) or not weather_list:
            raise ValueError("Missing 'weather' field in OpenWeatherMap response.")

        main_cond = str(weather_list[0].get("main", "Clear"))
        desc = str(weather_list[0].get("description", main_cond)).capitalize()
        temp_val = data.get("main", {}).get("temp")
        temp_c = float(temp_val) if temp_val is not None else None

        rain_block = data.get("rain") or {}
        precip_mm = float(rain_block.get("1h") or rain_block.get("3h") or 0.0)
        is_raining = main_cond.lower() in _RAIN_CONDITIONS or precip_mm > 0.0

        return WeatherReport(
            city=city,
            condition=main_cond,
            description=desc,
            temperature_c=round(temp_c, 1) if temp_c is not None else None,
            precipitation_mm=round(precip_mm, 1),
            is_raining=is_raining,
            flood_warning_status="Unavailable (OpenWeatherMap does not provide verified flood warnings)",
            source="OpenWeatherMap Live",
            error=None,
        )
    except requests.Timeout:
        return WeatherReport(
            city=city,
            condition="Clear",
            description="Weather API timed out; using dry fallback",
            temperature_c=None,
            precipitation_mm=0.0,
            is_raining=False,
            flood_warning_status="Unavailable (No verified local flood-warning feed)",
            source="Fallback (Timeout)",
            error="OpenWeatherMap request timed out.",
        )
    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        return WeatherReport(
            city=city,
            condition="Clear",
            description="Invalid weather response; using dry fallback",
            temperature_c=None,
            precipitation_mm=0.0,
            is_raining=False,
            flood_warning_status="Unavailable (No verified local flood-warning feed)",
            source="Fallback (Invalid Response)",
            error=f"Weather service error: {exc}",
        )
