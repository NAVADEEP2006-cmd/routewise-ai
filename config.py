"""Configuration and constants for RouteWise AI."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _get_setting(key: str, default: str = "") -> str:
    """Read a configuration value from environment variables or Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()

    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = str(st.secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        pass

    return default


# Primary AI Configuration (Groq Free Tier)
GROQ_API_KEY: str = _get_setting("GROQ_API_KEY", "")
GROQ_MODEL: str = _get_setting("GROQ_MODEL", "openai/gpt-oss-20b")

# Optional Gemini Configuration (retained as optional, not called automatically)
GEMINI_API_KEY: str = _get_setting("GEMINI_API_KEY", "")
GEMINI_MODEL: str = _get_setting("GEMINI_MODEL", "gemini-3.8-flash")

OPENWEATHER_API_KEY: str = _get_setting("OPENWEATHER_API_KEY", "")
DEFAULT_CITY: str = _get_setting("OPENWEATHER_CITY", "Bengaluru,IN")

# Supported transport modes (matching the original Namma Commute report)
TRANSPORT_MODES: tuple[str, ...] = (
    "Namma Metro",
    "Bike",
    "Car",
    "Cab",
    "BMTC Bus",
)

# Supported user travel preferences
TRAVEL_PREFERENCES: tuple[str, ...] = (
    "Cheapest",
    "Fastest",
    "Least Stress",
    "Rain Safe",
)

# Monsoon duration/stress multipliers
# Preserved from the original Namma Commute report:
# Metro: 1.0, Bike: 1.3, Car: 1.25, BMTC: 1.15.
# Cab is not specified in the original report; it is assigned 1.20 as an enclosed
# road vehicle subject to monsoon congestion/waterlogging (similar to Car) without
# personal driving/parking fatigue.
MONSOON_MULTIPLIERS: dict[str, float] = {
    "Namma Metro": 1.0,
    "Bike": 1.3,
    "Car": 1.25,
    "Cab": 1.20,
    "BMTC Bus": 1.15,
}

# Known Bangalore landmarks/hotspots for route matching and fallback assistant
BANGALORE_LOCATIONS: tuple[str, ...] = (
    "BMSCE",
    "Whitefield",
    "Majestic",
    "Manyata Tech Park",
    "Silk Board",
    "Yeshwanthpur",
    "ORR",
    "HSR Layout",
    "Koramangala",
    "Indiranagar",
    "Electronic City",
)

SAMPLE_ROUTES_PATH: Path = BASE_DIR / "data" / "sample_routes.json"


def get_api_connection_status() -> dict[str, dict[str, str | bool]]:
    """Return non-sensitive connection status for external APIs."""
    return {
        "groq": {
            "configured": bool(GROQ_API_KEY),
            "label": f"Connected ({GROQ_MODEL})" if GROQ_API_KEY else "Fallback Mode (No Key)",
        },
        "gemini": {
            "configured": bool(GEMINI_API_KEY),
            "label": f"Optional ({GEMINI_MODEL})" if GEMINI_API_KEY else "Not Configured (Optional)",
        },
        "openweather": {
            "configured": bool(OPENWEATHER_API_KEY),
            "label": "Live API Configured" if OPENWEATHER_API_KEY else "Manual / Fallback",
        },
    }

