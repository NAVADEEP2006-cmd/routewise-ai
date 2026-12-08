"""Tests for scoring_engine.py."""

from config import MONSOON_MULTIPLIERS
from route_engine import get_route_estimates
from scoring_engine import score_transport_modes


def test_cheapest_option_selection():
    """Verify 'Cheapest' preference favors low-cost transit within budget."""
    route = get_route_estimates("BMSCE", "Whitefield", budget_inr=100)
    summary = score_transport_modes(route.modes, preference="Cheapest", max_budget_inr=100, is_raining=False)
    assert summary.recommended.mode in {"BMTC Bus", "Namma Metro"}
    assert summary.recommended.within_budget is True


def test_fastest_option_selection():
    """Verify 'Fastest' preference ranks the quickest mode #1."""
    route = get_route_estimates("BMSCE", "Whitefield", budget_inr=600)
    summary = score_transport_modes(route.modes, preference="Fastest", max_budget_inr=600, is_raining=False)
    assert summary.recommended.mode == "Namma Metro"


def test_least_stress_recommendation():
    """Verify 'Least Stress' preference ranks low-stress Metro #1."""
    route = get_route_estimates("BMSCE", "Whitefield", budget_inr=600)
    summary = score_transport_modes(route.modes, preference="Least Stress", max_budget_inr=600, is_raining=False)
    assert summary.recommended.mode == "Namma Metro"


def test_rain_safe_recommendation():
    """Verify 'Rain Safe' preference recommends weather-safe Metro during rain."""
    route = get_route_estimates("BMSCE", "Whitefield", budget_inr=600)
    summary = score_transport_modes(route.modes, preference="Rain Safe", max_budget_inr=600, is_raining=True)
    assert summary.recommended.mode == "Namma Metro"
    bike = next(m for m in summary.scored_modes if m.mode == "Bike")
    assert summary.recommended.suitability_score > bike.suitability_score


def test_budget_validation_flags_expensive_modes():
    """Verify modes above max_budget_inr are flagged within_budget=False."""
    route = get_route_estimates("BMSCE", "Whitefield", budget_inr=100)
    summary = score_transport_modes(route.modes, preference="Fastest", max_budget_inr=100, is_raining=False)
    cab = next(m for m in summary.scored_modes if m.mode == "Cab")
    metro = next(m for m in summary.scored_modes if m.mode == "Namma Metro")
    assert cab.within_budget is False
    assert metro.within_budget is True


def test_scoring_boundaries():
    """Verify all suitability, stress, and weather safety scores remain within 0-100."""
    route = get_route_estimates("HSR Layout", "Manyata Tech Park", budget_inr=50)
    for pref in ("Cheapest", "Fastest", "Least Stress", "Rain Safe"):
        for rain in (False, True):
            summary = score_transport_modes(route.modes, preference=pref, max_budget_inr=50, is_raining=rain)
            for m in summary.scored_modes:
                assert 0.0 <= m.suitability_score <= 100.0
                assert 0.0 <= m.stress_score <= 100.0
                assert 0.0 <= m.weather_safety_score <= 100.0


def test_monsoon_multipliers_applied():
    """Verify monsoon multipliers scale duration when raining."""
    route = get_route_estimates("BMSCE", "Whitefield", budget_inr=600)
    dry = score_transport_modes(route.modes, preference="Fastest", max_budget_inr=600, is_raining=False)
    wet = score_transport_modes(route.modes, preference="Fastest", max_budget_inr=600, is_raining=True)

    dry_by_mode = {m.mode: m for m in dry.scored_modes}
    wet_by_mode = {m.mode: m for m in wet.scored_modes}

    for mode, expected_mult in MONSOON_MULTIPLIERS.items():
        assert wet_by_mode[mode].monsoon_multiplier == expected_mult
        assert wet_by_mode[mode].estimated_duration_min == round(
            dry_by_mode[mode].estimated_duration_min * expected_mult, 1
        )
