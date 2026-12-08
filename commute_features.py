"""Helper features for RouteWise AI:
- Smart Dashboard mode highlights
- Smart What-If Comparison (reusing scoring_engine)
- Recent Journeys session history
- Favourite Routes session management
- Weather Insights formatting
- Demonstration Mode presets
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Any

from route_engine import RouteEstimateResult
from scoring_engine import ScoredMode, ScoringSummary, score_transport_modes
from weather_service import WeatherReport, get_weather

DEMO_JOURNEYS: list[dict[str, Any]] = [
    {
        "label": "BMSCE → Whitefield",
        "origin": "BMSCE",
        "destination": "Whitefield",
        "budget_inr": 100,
        "preference": "Fastest",
        "weather_choice": "Clear / Dry",
        "arrival_time": time(9, 0),
        "description": "Cross-city tech corridor commute (Metro vs ORR/Marathahalli road).",
    },
    {
        "label": "BMSCE → Majestic",
        "origin": "BMSCE",
        "destination": "Majestic",
        "budget_inr": 60,
        "preference": "Cheapest",
        "weather_choice": "Clear / Dry",
        "arrival_time": time(9, 30),
        "description": "Short central Bangalore hop via National College / KR Market.",
    },
    {
        "label": "BMSCE → Manyata Tech Park",
        "origin": "BMSCE",
        "destination": "Manyata Tech Park",
        "budget_inr": 120,
        "preference": "Least Stress",
        "weather_choice": "Light Rain",
        "arrival_time": time(9, 0),
        "description": "South-to-North commute with light rain active.",
    },
    {
        "label": "HSR Layout → Manyata Tech Park",
        "origin": "HSR Layout",
        "destination": "Manyata Tech Park",
        "budget_inr": 150,
        "preference": "Rain Safe",
        "weather_choice": "Heavy Rain / Monsoon",
        "arrival_time": time(9, 15),
        "description": "ORR corridor during heavy monsoon rain (with demo waterlogging note).",
    },
]

DEFAULT_FAVOURITE_ROUTES: list[dict[str, Any]] = [
    {"origin": "BMSCE", "destination": "Whitefield", "budget_inr": 100, "preference": "Fastest"},
    {"origin": "BMSCE", "destination": "Majestic", "budget_inr": 60, "preference": "Cheapest"},
    {"origin": "BMSCE", "destination": "Manyata Tech Park", "budget_inr": 120, "preference": "Least Stress"},
]


@dataclass
class WhatIfResult:
    """Comparison between baseline scoring and a what-if scenario."""

    baseline_recommended: str
    new_summary: ScoringSummary
    new_weather: WeatherReport
    recommendation_changed: bool
    explanation: str
    deltas: list[dict[str, Any]]


def compute_mode_highlights(scoring_summary: ScoringSummary) -> dict[str, Any]:
    """Identify Best Overall, Cheapest, Fastest, Least Stress, and Rain Safe winners, preserving ties."""
    modes = scoring_summary.scored_modes
    top_score = max(m.suitability_score for m in modes)
    min_cost = min(m.estimated_cost_inr for m in modes)
    min_dur = min(m.estimated_duration_min for m in modes)
    min_stress = min(m.stress_score for m in modes)
    max_rain = max(m.weather_safety_score for m in modes)

    best_modes = [m for m in modes if abs(m.suitability_score - top_score) < 0.05]
    cheapest_modes = [m for m in modes if abs(m.estimated_cost_inr - min_cost) < 0.05]
    fastest_modes = [m for m in modes if abs(m.estimated_duration_min - min_dur) < 0.05]
    least_stress_modes = [m for m in modes if abs(m.stress_score - min_stress) < 0.05]
    rain_safe_modes = [m for m in modes if abs(m.weather_safety_score - max_rain) < 0.05]

    return {
        "best_overall": scoring_summary.recommended,
        "cheapest": cheapest_modes[0],
        "fastest": fastest_modes[0],
        "least_stress": least_stress_modes[0],
        "most_rain_safe": rain_safe_modes[0],
        "best_overall_modes": [m.mode for m in best_modes],
        "cheapest_modes": [m.mode for m in cheapest_modes],
        "fastest_modes": [m.mode for m in fastest_modes],
        "least_stress_modes": [m.mode for m in least_stress_modes],
        "rain_safe_modes": [m.mode for m in rain_safe_modes],
    }


def run_what_if_comparison(
    route_result: RouteEstimateResult,
    baseline_summary: ScoringSummary,
    new_budget_inr: float,
    new_preference: str,
    new_weather_choice: str,
) -> WhatIfResult:
    """Recalculate mode suitability under modified budget, preference, or weather."""
    new_weather = get_weather(manual_selection=new_weather_choice)
    new_summary = score_transport_modes(
        modes=route_result.modes,
        preference=new_preference,
        max_budget_inr=new_budget_inr,
        is_raining=new_weather.is_raining,
    )

    old_ranks = {m.mode: idx + 1 for idx, m in enumerate(baseline_summary.scored_modes)}
    old_scores = {m.mode: m.suitability_score for m in baseline_summary.scored_modes}

    deltas: list[dict[str, Any]] = []
    for idx, m in enumerate(new_summary.scored_modes):
        new_rank = idx + 1
        old_rank = old_ranks.get(m.mode, new_rank)
        score_diff = round(m.suitability_score - old_scores.get(m.mode, m.suitability_score), 1)
        deltas.append(
            {
                "Mode": m.mode,
                "New Rank": f"#{new_rank}",
                "Rank Shift": (
                    f"↑{old_rank - new_rank}"
                    if old_rank > new_rank
                    else (f"↓{new_rank - old_rank}" if new_rank > old_rank else "—")
                ),
                "New Score": m.suitability_score,
                "Score Δ": f"{score_diff:+.1f}",
                "Duration (min)": m.estimated_duration_min,
                "Cost (INR)": m.estimated_cost_inr,
                "Budget": "Within Budget" if m.within_budget else "Over Budget",
            }
        )

    base_rec = baseline_summary.recommended.mode
    new_rec = new_summary.recommended.mode
    changed = base_rec != new_rec

    if changed:
        explanation = (
            f"Recommendation shifted from **{base_rec}** to **{new_rec}** "
            f"(Score: {new_summary.recommended.suitability_score}/100) under budget ₹{new_budget_inr:.0f}, "
            f"preference '{new_preference}', and weather '{new_weather.condition}'."
        )
    else:
        explanation = (
            f"**{new_rec}** remains #1 (Score: {new_summary.recommended.suitability_score}/100) "
            f"under budget ₹{new_budget_inr:.0f}, preference '{new_preference}', and weather '{new_weather.condition}'."
        )

    return WhatIfResult(
        baseline_recommended=base_rec,
        new_summary=new_summary,
        new_weather=new_weather,
        recommendation_changed=changed,
        explanation=explanation,
        deltas=deltas,
    )


def record_recent_journey(
    history_list: list[dict[str, Any]],
    origin: str,
    destination: str,
    budget_inr: float,
    preference: str,
    recommended_mode: str,
    max_items: int = 8,
) -> list[dict[str, Any]]:
    """Add a journey to recent history, deduplicating identical consecutive/existing entries."""
    entry = {
        "origin": origin.strip(),
        "destination": destination.strip(),
        "budget_inr": int(budget_inr),
        "preference": preference,
        "recommended_mode": recommended_mode,
    }
    filtered = [
        item
        for item in history_list
        if not (
            item["origin"].lower() == entry["origin"].lower()
            and item["destination"].lower() == entry["destination"].lower()
            and item["budget_inr"] == entry["budget_inr"]
            and item["preference"] == entry["preference"]
        )
    ]
    return [entry] + filtered[: max_items - 1]


def is_favourite_route(
    favourites: list[dict[str, Any]], origin: str, destination: str
) -> bool:
    """Check if an origin-destination pair is in favourites."""
    o = origin.strip().lower()
    d = destination.strip().lower()
    return any(
        f["origin"].strip().lower() == o and f["destination"].strip().lower() == d
        for f in favourites
    )


def add_favourite_route(
    favourites: list[dict[str, Any]],
    origin: str,
    destination: str,
    budget_inr: int,
    preference: str,
) -> list[dict[str, Any]]:
    """Add a route to favourites if not already present."""
    if is_favourite_route(favourites, origin, destination):
        return favourites
    return favourites + [
        {
            "origin": origin.strip(),
            "destination": destination.strip(),
            "budget_inr": int(budget_inr),
            "preference": preference,
        }
    ]


def remove_favourite_route(
    favourites: list[dict[str, Any]], origin: str, destination: str
) -> list[dict[str, Any]]:
    """Remove an origin-destination pair from favourites."""
    o = origin.strip().lower()
    d = destination.strip().lower()
    return [
        f
        for f in favourites
        if not (f["origin"].strip().lower() == o and f["destination"].strip().lower() == d)
    ]


def get_weather_insights(weather: WeatherReport) -> dict[str, str]:
    """Return icon, source classification, and travel impact summary for a WeatherReport."""
    cond_lower = weather.condition.lower()
    if "thunder" in cond_lower:
        icon = "⛈️"
    elif "rain" in cond_lower or "drizzle" in cond_lower:
        icon = "🌧️"
    elif "cloud" in cond_lower:
        icon = "⛅"
    else:
        icon = "☀️"

    src_lower = weather.source.lower()
    if "live" in src_lower:
        source_badge = "Live API data"
    elif "manual" in src_lower:
        source_badge = "Manually selected data"
    else:
        source_badge = "Unavailable (Fallback dry default)"

    if weather.is_raining:
        impact = (
            "Rain active: Monsoon multipliers applied (Metro 1.0x, BMTC 1.15x, Cab 1.20x, "
            "Car 1.25x, Bike 1.30x). Enclosed or rail transit is strongly favored."
        )
    else:
        impact = (
            "Dry conditions: No monsoon delay multipliers applied. All five modes operate "
            "at baseline illustrative durations."
        )

    return {
        "icon": icon,
        "source_badge": source_badge,
        "impact": impact,
    }
