"""Transport scoring engine for RouteWise AI.

Evaluates the five transport modes on a 0-100 suitability scale based on
duration, cost, stress, weather safety (including monsoon multipliers), budget,
and user travel preference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from config import MONSOON_MULTIPLIERS, TRAVEL_PREFERENCES
from route_engine import ModeEstimate

# Preference-specific weight profiles (sum to 1.0)
PREFERENCE_WEIGHTS: dict[str, dict[str, float]] = {
    "Cheapest": {"cost": 0.50, "duration": 0.20, "stress": 0.15, "weather": 0.15},
    "Fastest": {"duration": 0.50, "cost": 0.15, "stress": 0.15, "weather": 0.20},
    "Least Stress": {"stress": 0.50, "weather": 0.25, "duration": 0.15, "cost": 0.10},
    "Rain Safe": {"weather": 0.50, "stress": 0.25, "duration": 0.15, "cost": 0.10},
}


@dataclass
class ScoredMode:
    """Scored transport option with adjusted metrics and suitability score."""

    mode: str
    estimated_duration_min: float
    estimated_cost_inr: float
    stress_score: float
    weather_safety_score: float
    suitability_score: float
    within_budget: bool
    monsoon_multiplier: float
    flood_risk_status: str
    advantages: list[str]
    disadvantages: list[str]
    notes: str


@dataclass
class ScoringSummary:
    """Complete ranked comparison and top recommendation."""

    preference: str
    is_raining: bool
    max_budget_inr: float
    scored_modes: list[ScoredMode]
    recommended: ScoredMode
    tied_top_modes: list[str]
    explanation: str


def _normalize_inverse(value: float, min_val: float, max_val: float) -> float:
    """Normalize a metric where lower is better onto [0, 100]."""
    if max_val <= min_val:
        return 100.0
    ratio = (max_val - value) / (max_val - min_val)
    return max(0.0, min(100.0, ratio * 100.0))


def score_transport_modes(
    modes: Iterable[ModeEstimate],
    preference: str = "Fastest",
    max_budget_inr: float = 100.0,
    is_raining: bool = False,
) -> ScoringSummary:
    """Score and rank transport modes on a 0-100 scale.

    Monsoon multipliers (Metro: 1.0, Bike: 1.3, Car: 1.25, BMTC Bus: 1.15,
    Cab: 1.20) scale travel duration and increase stress for rain-exposed modes
    whenever `is_raining` is True.
    """
    mode_list = list(modes)
    if not mode_list:
        raise ValueError("At least one transport mode is required for scoring.")

    if preference not in TRAVEL_PREFERENCES:
        preference = "Fastest"

    weights = PREFERENCE_WEIGHTS[preference]

    # Step 1: Apply monsoon multipliers and weather adjustments
    adjusted: list[dict] = []
    for m in mode_list:
        base_dur = max(1.0, float(m.duration_min or 1.0))
        base_cost = max(0.0, float(m.cost_inr or 0.0))
        base_stress = max(0.0, min(100.0, float(m.base_stress or 50.0)))
        rain_exp = max(0.0, min(100.0, float(m.rain_exposure or 30.0)))

        multiplier = MONSOON_MULTIPLIERS.get(m.mode, 1.15) if is_raining else 1.0
        adj_duration = round(base_dur * multiplier, 1)

        if is_raining:
            # Rain increases stress proportionally to exposure and monsoon multiplier
            stress_bump = (multiplier - 1.0) * 60.0 + (rain_exp * 0.15)
            adj_stress = min(100.0, round(base_stress + stress_bump, 1))
            weather_safety = max(0.0, min(100.0, round(100.0 - rain_exp, 1)))
        else:
            adj_stress = round(base_stress, 1)
            weather_safety = max(0.0, min(100.0, round(100.0 - rain_exp * 0.25, 1)))

        within_budget = True if max_budget_inr <= 0 else (base_cost <= max_budget_inr)

        adjusted.append(
            {
                "raw": m,
                "duration": adj_duration,
                "cost": round(base_cost, 1),
                "stress": adj_stress,
                "weather_safety": weather_safety,
                "within_budget": within_budget,
                "multiplier": multiplier,
            }
        )

    durations = [a["duration"] for a in adjusted]
    costs = [a["cost"] for a in adjusted]
    stresses = [a["stress"] for a in adjusted]

    min_dur, max_dur = min(durations), max(durations)
    min_cost, max_cost = min(costs), max(costs)
    min_stress, max_stress = min(stresses), max(stresses)

    any_within_budget = any(a["within_budget"] for a in adjusted)

    # Step 2: Compute weighted 0-100 suitability scores
    scored: list[ScoredMode] = []
    for a in adjusted:
        m: ModeEstimate = a["raw"]
        cost_score = _normalize_inverse(a["cost"], min_cost, max_cost)
        dur_score = _normalize_inverse(a["duration"], min_dur, max_dur)
        stress_score_norm = _normalize_inverse(a["stress"], min_stress, max_stress)
        weather_score = a["weather_safety"]

        raw_score = (
            weights["cost"] * cost_score
            + weights["duration"] * dur_score
            + weights["stress"] * stress_score_norm
            + weights["weather"] * weather_score
        )

        # Apply a clear budget penalty if affordable options exist and this mode is over budget
        if max_budget_inr > 0 and not a["within_budget"] and any_within_budget:
            over_ratio = min(1.0, (a["cost"] - max_budget_inr) / max(max_budget_inr, 1.0))
            penalty = 18.0 + 12.0 * over_ratio
            raw_score -= penalty

        final_score = round(max(0.0, min(100.0, raw_score)), 1)

        scored.append(
            ScoredMode(
                mode=m.mode,
                estimated_duration_min=a["duration"],
                estimated_cost_inr=a["cost"],
                stress_score=a["stress"],
                weather_safety_score=a["weather_safety"],
                suitability_score=final_score,
                within_budget=a["within_budget"],
                monsoon_multiplier=a["multiplier"],
                flood_risk_status=m.flood_risk_status,
                advantages=m.advantages,
                disadvantages=m.disadvantages,
                notes=m.notes,
            )
        )

    # Sort descending by suitability score, tie-breaking by duration then cost
    scored.sort(
        key=lambda s: (-s.suitability_score, s.estimated_duration_min, s.estimated_cost_inr)
    )
    best = scored[0]
    tied_top_modes = [
        s.mode for s in scored if abs(s.suitability_score - best.suitability_score) < 0.05
    ]

    rain_note = " with monsoon multipliers active" if is_raining else ""
    budget_note = (
        f"within your ₹{max_budget_inr:.0f} budget"
        if (max_budget_inr > 0 and best.within_budget)
        else (
            f"exceeding your ₹{max_budget_inr:.0f} budget (no mode fell under budget)"
            if max_budget_inr > 0
            else "with no budget cap"
        )
    )
    tie_note = (
        f" (tied on score with {', '.join(m for m in tied_top_modes if m != best.mode)})"
        if len(tied_top_modes) > 1
        else ""
    )
    explanation = (
        f"{best.mode} ranks #1 ({best.suitability_score}/100){tie_note} for '{preference}'{rain_note}: "
        f"~{best.estimated_duration_min:.0f} mins, ₹{best.estimated_cost_inr:.0f}, "
        f"stress {best.stress_score:.0f}/100, {budget_note}."
    )

    return ScoringSummary(
        preference=preference,
        is_raining=is_raining,
        max_budget_inr=max_budget_inr,
        scored_modes=scored,
        recommended=best,
        tied_top_modes=tied_top_modes,
        explanation=explanation,
    )
