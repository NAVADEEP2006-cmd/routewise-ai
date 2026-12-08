"""Tests for RouteWise AI features, tie-handling, caching, .env.example, and Streamlit UI."""

from pathlib import Path
from unittest.mock import patch
from dotenv import dotenv_values
from streamlit.testing.v1 import AppTest

import config
from commute_features import (
    DEMO_JOURNEYS,
    add_favourite_route,
    compute_mode_highlights,
    get_weather_insights,
    is_favourite_route,
    record_recent_journey,
    remove_favourite_route,
    run_what_if_comparison,
)
from config import BASE_DIR, get_api_connection_status
from route_engine import get_route_estimates
from scoring_engine import score_transport_modes
from weather_service import get_weather


def test_env_example_has_blank_keys():
    """Verify .env.example exists with blank API keys and expected default models."""
    example_path = BASE_DIR / ".env.example"
    assert example_path.exists()

    vals = dotenv_values(example_path)
    assert vals.get("GROQ_API_KEY") == ""
    assert vals.get("GROQ_MODEL") == "openai/gpt-oss-20b"
    assert vals.get("GEMINI_API_KEY") == ""
    assert vals.get("GEMINI_MODEL") == "gemini-3.8-flash"
    assert vals.get("OPENWEATHER_API_KEY") == ""


def test_missing_api_key_connection_status(monkeypatch):
    """Verify API connection status reports fallback mode when keys are blank."""
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(config, "OPENWEATHER_API_KEY", "")
    status = get_api_connection_status()
    assert status["groq"]["configured"] is False
    assert "Fallback" in str(status["groq"]["label"])
    assert status["openweather"]["configured"] is False


def test_tie_handling_for_cheapest_modes():
    """Verify compute_mode_highlights preserves ties (BMSCE -> Majestic: Metro & Bus both ₹20)."""
    route = get_route_estimates("BMSCE", "Majestic", budget_inr=60)
    summary = score_transport_modes(route.modes, preference="Cheapest", max_budget_inr=60, is_raining=False)
    highlights = compute_mode_highlights(summary)

    assert "Namma Metro" in highlights["cheapest_modes"]
    assert "BMTC Bus" in highlights["cheapest_modes"]
    assert len(highlights["cheapest_modes"]) == 2
    assert "least_stress_modes" in highlights
    assert "rain_safe_modes" in highlights


def test_scoring_consistency_and_tied_top_modes():
    """Verify ScoringSummary tracks tied_top_modes and ranks remain consistent."""
    route = get_route_estimates("BMSCE", "Whitefield", budget_inr=100)
    s1 = score_transport_modes(route.modes, preference="Fastest", max_budget_inr=100, is_raining=False)
    s2 = score_transport_modes(route.modes, preference="Fastest", max_budget_inr=100, is_raining=False)
    assert [m.suitability_score for m in s1.scored_modes] == [m.suitability_score for m in s2.scored_modes]
    assert s1.recommended.mode in s1.tied_top_modes


def test_favourite_routes_crud():
    """Verify adding, checking, and removing favourite routes."""
    favs = []
    favs = add_favourite_route(favs, "BMSCE", "Whitefield", 100, "Fastest")
    assert is_favourite_route(favs, "bmsce", "whitefield") is True
    favs = add_favourite_route(favs, "BMSCE", "Whitefield", 100, "Fastest")
    assert len(favs) == 1

    favs = remove_favourite_route(favs, "BMSCE", "Whitefield")
    assert is_favourite_route(favs, "BMSCE", "Whitefield") is False
    assert len(favs) == 0


def test_recent_journey_history():
    """Verify recent journeys record, deduplicate, and cap length."""
    history = []
    history = record_recent_journey(history, "BMSCE", "Whitefield", 100, "Fastest", "Namma Metro", max_items=3)
    history = record_recent_journey(history, "BMSCE", "Majestic", 50, "Cheapest", "Namma Metro", max_items=3)
    history = record_recent_journey(history, "BMSCE", "Whitefield", 100, "Fastest", "Namma Metro", max_items=3)
    assert len(history) == 2
    assert history[0]["destination"] == "Whitefield"


def test_what_if_recalculation():
    """Verify what-if comparison recalculates scores and rank shifts under rain and budget changes."""
    route = get_route_estimates("BMSCE", "Whitefield", budget_inr=100)
    baseline = score_transport_modes(route.modes, preference="Cheapest", max_budget_inr=100, is_raining=False)

    whatif = run_what_if_comparison(
        route_result=route,
        baseline_summary=baseline,
        new_budget_inr=600,
        new_preference="Rain Safe",
        new_weather_choice="Heavy Rain / Monsoon",
    )
    assert whatif.new_weather.is_raining is True
    assert whatif.new_summary.recommended.mode == "Namma Metro"
    assert len(whatif.deltas) == 5

    bike_delta = next(d for d in whatif.deltas if d["Mode"] == "Bike")
    assert bike_delta["Score Δ"].startswith("-")
    assert bike_delta["Rank Shift"].startswith("↓")


def test_demonstration_mode_presets_work_without_api_keys():
    """Verify all 4 demonstration presets evaluate cleanly across all 5 modes."""
    assert len(DEMO_JOURNEYS) == 4
    for demo in DEMO_JOURNEYS:
        route = get_route_estimates(demo["origin"], demo["destination"], budget_inr=demo["budget_inr"])
        weather = get_weather(manual_selection=demo["weather_choice"], api_key="")
        scoring = score_transport_modes(
            route.modes,
            preference=demo["preference"],
            max_budget_inr=demo["budget_inr"],
            is_raining=weather.is_raining,
        )
        highlights = compute_mode_highlights(scoring)
        insights = get_weather_insights(weather)
        assert len(scoring.scored_modes) == 5
        assert highlights["best_overall"].mode == scoring.recommended.mode
        assert insights["icon"] in {"☀️", "⛅", "🌧️", "⛈️"}


def test_streamlit_app_startup_and_interactions():
    """Verify 5-tab Streamlit app launches and handles demo mode, planner, what-if, and AI chat."""
    app_path = Path(BASE_DIR) / "app.py"
    with patch("ai_engine.GROQ_API_KEY", ""), patch("config.GROQ_API_KEY", ""):
        at = AppTest.from_file(str(app_path), default_timeout=20)
        at.run()
        assert not at.exception
        assert len(at.tabs) == 5
        assert len(at.dataframe) >= 2  # Route Comparison table + What-If delta table

        # Trigger a Demonstration Mode button
        demo_btn = [b for b in at.button if "BMSCE → Majestic" in b.label][0]
        demo_btn.click().run()
        assert not at.exception
        assert at.session_state["demo_mode"] is True
        assert at.session_state["destination"] == "Majestic"

        # Trigger an AI suggested question chip (fallback mode)
        chip_btn = [b for b in at.button if "Explain your recommendation" in b.label][0]
        chip_btn.click().run()
        assert not at.exception
        assert len(at.chat_message) >= 2

        # Trigger follow-up via chat_input
        at.chat_input[0].set_value("What if it rains?").run()
        assert not at.exception
        assert len(at.chat_message) >= 4
