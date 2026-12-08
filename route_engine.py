"""Route estimation engine for RouteWise AI.

Provides illustrative Bangalore commute estimates for five transport modes
(Namma Metro, Bike, Car, Cab, BMTC Bus) from an editable JSON dataset, with a
transparent distance-based fallback for unlisted origin-destination pairs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import SAMPLE_ROUTES_PATH, TRANSPORT_MODES

# Transparent fallback assumptions (cost per km in INR, avg speed in km/h)
_FALLBACK_ASSUMPTIONS: dict[str, dict[str, Any]] = {
    "Namma Metro": {
        "speed_kmh": 28.0,
        "base_fare": 15.0,
        "per_km": 2.2,
        "base_stress": 25,
        "rain_exposure": 15,
        "advantages": ["Traffic-free rail corridor", "Weather-protected stations"],
        "disadvantages": ["First/last-mile feeder may be required"],
        "notes": "Fallback estimate assuming Metro access along major corridors.",
    },
    "Bike": {
        "speed_kmh": 22.0,
        "base_fare": 10.0,
        "per_km": 3.2,
        "base_stress": 70,
        "rain_exposure": 95,
        "advantages": ["Door-to-door flexibility", "Low fuel cost"],
        "disadvantages": ["Exposed to rain and road congestion"],
        "notes": "Fallback two-wheeler fuel & travel estimate.",
    },
    "Car": {
        "speed_kmh": 18.0,
        "base_fare": 25.0,
        "per_km": 10.0,
        "base_stress": 68,
        "rain_exposure": 20,
        "advantages": ["Enclosed cabin", "Protected from rain"],
        "disadvantages": ["Subject to road bottlenecks and parking"],
        "notes": "Fallback private car fuel & travel estimate.",
    },
    "Cab": {
        "speed_kmh": 18.5,
        "base_fare": 60.0,
        "per_km": 19.0,
        "base_stress": 42,
        "rain_exposure": 20,
        "advantages": ["No driving or parking effort", "Door-to-door AC comfort"],
        "disadvantages": ["Higher fare", "Potential rain/peak surge"],
        "notes": "Fallback non-surge cab fare estimate.",
    },
    "BMTC Bus": {
        "speed_kmh": 15.5,
        "base_fare": 15.0,
        "per_km": 1.4,
        "base_stress": 58,
        "rain_exposure": 35,
        "advantages": ["Most affordable public transit", "Wide city coverage"],
        "disadvantages": ["Slower due to stops and mixed traffic"],
        "notes": "Fallback public bus estimate.",
    },
}


@dataclass
class ModeEstimate:
    """Estimated metrics for a single transport mode."""

    mode: str
    duration_min: float
    cost_inr: float
    base_stress: float
    rain_exposure: float
    flood_risk_status: str
    advantages: list[str] = field(default_factory=list)
    disadvantages: list[str] = field(default_factory=list)
    notes: str = ""


@dataclass
class RouteEstimateResult:
    """Aggregated route estimate for all five transport modes."""

    origin: str
    destination: str
    distance_km: float
    corridor_notes: str
    estimate_source: str
    is_fallback_estimate: bool
    disclaimer: str
    modes: list[ModeEstimate]


def load_sample_routes(path: Path = SAMPLE_ROUTES_PATH) -> dict[str, Any]:
    """Load the illustrative routes dataset from JSON."""
    if not path.exists():
        return {"metadata": {"disclaimer": "Illustrative estimates only."}, "routes": []}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_known_route_pairs(path: Path = SAMPLE_ROUTES_PATH) -> list[tuple[str, str]]:
    """Return available (origin, destination) pairs from the sample dataset."""
    data = load_sample_routes(path)
    return [(r["origin"], r["destination"]) for r in data.get("routes", [])]


def validate_journey_inputs(origin: str, destination: str, budget_inr: float) -> None:
    """Validate basic journey parameters and raise ValueError on invalid inputs."""
    if not origin or not origin.strip():
        raise ValueError("Starting location cannot be empty.")
    if not destination or not destination.strip():
        raise ValueError("Destination cannot be empty.")
    if origin.strip().lower() == destination.strip().lower():
        raise ValueError("Starting location and destination must be different.")
    if budget_inr < 0:
        raise ValueError("Maximum budget cannot be negative.")


def _find_matching_route(
    routes: list[dict[str, Any]], origin: str, destination: str
) -> dict[str, Any] | None:
    """Find an exact or reverse match in the sample routes list."""
    o_norm = origin.strip().lower()
    d_norm = destination.strip().lower()

    for route in routes:
        ro = route.get("origin", "").strip().lower()
        rd = route.get("destination", "").strip().lower()
        if (ro == o_norm and rd == d_norm) or (ro == d_norm and rd == o_norm):
            return route
    return None


def _build_flood_status(route_flood_info: dict[str, Any] | None, mode: str) -> str:
    """Return flood-risk status only when verified/configured demo data exists."""
    if not route_flood_info or not route_flood_info.get("has_verified_data"):
        return "Unavailable"
    affected = route_flood_info.get("affected_modes", [])
    if mode in affected:
        return route_flood_info.get("status", "Demo Risk Reported")
    return "Low (Demo Corridor Note)"


def get_route_estimates(
    origin: str,
    destination: str,
    budget_inr: float = 100.0,
    fallback_distance_km: float = 15.0,
    user_overrides: dict[str, dict[str, float]] | None = None,
    routes_path: Path = SAMPLE_ROUTES_PATH,
) -> RouteEstimateResult:
    """Return illustrative estimates for all 5 transport modes.

    Args:
        origin: Starting location.
        destination: Target destination.
        budget_inr: User's maximum budget in INR (validated >= 0).
        fallback_distance_km: Distance used when the route is not in sample_routes.json.
        user_overrides: Optional per-mode overrides like {"Cab": {"cost_inr": 350, "duration_min": 45}}.
        routes_path: Path to sample_routes.json.
    """
    validate_journey_inputs(origin, destination, budget_inr)

    dataset = load_sample_routes(routes_path)
    disclaimer = dataset.get("metadata", {}).get(
        "disclaimer",
        "Illustrative estimates only. Not live traffic or verified ticket prices.",
    )
    matched = _find_matching_route(dataset.get("routes", []), origin, destination)

    mode_estimates: list[ModeEstimate] = []
    overrides = user_overrides or {}

    if matched:
        distance_km = float(matched.get("distance_km", fallback_distance_km))
        corridor_notes = matched.get("corridor_notes", "Sample Bangalore corridor")
        flood_info = matched.get("demo_flood_risk")
        raw_modes = matched.get("modes", {})
        is_fallback = False
        source = "Sample Dataset (Illustrative)"

        for mode in TRANSPORT_MODES:
            m_data = raw_modes.get(mode, {})
            ov = overrides.get(mode, {})
            duration = float(ov.get("duration_min", m_data.get("duration_min", 45)))
            cost = float(ov.get("cost_inr", m_data.get("cost_inr", 50)))
            stress = float(ov.get("base_stress", m_data.get("base_stress", 50)))
            rain_exp = float(m_data.get("rain_exposure", 30))

            mode_estimates.append(
                ModeEstimate(
                    mode=mode,
                    duration_min=max(1.0, round(duration, 1)),
                    cost_inr=max(0.0, round(cost, 1)),
                    base_stress=max(0.0, min(100.0, round(stress, 1))),
                    rain_exposure=max(0.0, min(100.0, round(rain_exp, 1))),
                    flood_risk_status=_build_flood_status(flood_info, mode),
                    advantages=list(m_data.get("advantages", [])),
                    disadvantages=list(m_data.get("disadvantages", [])),
                    notes=str(m_data.get("notes", "")),
                )
            )
    else:
        distance_km = max(1.0, float(fallback_distance_km))
        corridor_notes = (
            f"Unlisted route ({origin.strip()} -> {destination.strip()}): "
            f"calculated using {distance_km:.1f} km fallback estimation model."
        )
        is_fallback = True
        source = "Fallback Distance-Based Estimate (Illustrative)"

        for mode in TRANSPORT_MODES:
            assump = _FALLBACK_ASSUMPTIONS[mode]
            ov = overrides.get(mode, {})
            est_duration = (distance_km / assump["speed_kmh"]) * 60.0 + 5.0
            est_cost = assump["base_fare"] + distance_km * assump["per_km"]

            duration = float(ov.get("duration_min", est_duration))
            cost = float(ov.get("cost_inr", est_cost))
            stress = float(ov.get("base_stress", assump["base_stress"]))

            mode_estimates.append(
                ModeEstimate(
                    mode=mode,
                    duration_min=max(1.0, round(duration, 1)),
                    cost_inr=max(0.0, round(cost, 1)),
                    base_stress=max(0.0, min(100.0, round(stress, 1))),
                    rain_exposure=float(assump["rain_exposure"]),
                    flood_risk_status="Unavailable",
                    advantages=list(assump["advantages"]),
                    disadvantages=list(assump["disadvantages"]),
                    notes=str(assump["notes"]),
                )
            )

    return RouteEstimateResult(
        origin=origin.strip(),
        destination=destination.strip(),
        distance_km=round(distance_km, 1),
        corridor_notes=corridor_notes,
        estimate_source=source,
        is_fallback_estimate=is_fallback,
        disclaimer=disclaimer,
        modes=mode_estimates,
    )
