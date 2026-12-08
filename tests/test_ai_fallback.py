"""Tests for ai_engine.py (Groq AI integration, retry/rate-limit handling, and rule-based fallback)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ai_engine import ask_commute_assistant, build_journey_context
from departure_engine import calculate_departure_time
from route_engine import get_route_estimates
from scoring_engine import score_transport_modes
from weather_service import get_weather


def _sample_pipeline(rain: bool = False):
    weather_choice = "Light Rain" if rain else "Clear / Dry"
    weather = get_weather(manual_selection=weather_choice)
    route = get_route_estimates("BMSCE", "Whitefield", budget_inr=100)
    scoring = score_transport_modes(
        route.modes, preference="Fastest", max_budget_inr=100, is_raining=weather.is_raining
    )
    dep = calculate_departure_time(
        "Whitefield", "09:00", scoring.recommended.estimated_duration_min, 15
    )
    return route, scoring, dep, weather


def test_missing_groq_api_key_uses_fallback():
    """Verify missing Groq API key activates the rule-based fallback engine."""
    route, scoring, dep, weather = _sample_pipeline(rain=False)
    reply = ask_commute_assistant(
        question="Should I take a bike or Metro to Whitefield?",
        route_result=route,
        scoring_summary=scoring,
        departure_rec=dep,
        weather_report=weather,
        api_key="",
    )
    assert reply.engine == "Rule-Based Fallback"
    assert "Namma Metro" in reply.text


def test_groq_api_failure_triggers_fallback():
    """Verify Groq API exception falls back gracefully to rule-based engine."""
    route, scoring, dep, weather = _sample_pipeline(rain=True)
    with patch("ai_engine.Groq", side_effect=RuntimeError("Quota exceeded")):
        reply = ask_commute_assistant(
            question="What if it rains?",
            route_result=route,
            scoring_summary=scoring,
            departure_rec=dep,
            weather_report=weather,
            api_key="fake-groq-key",
            retry_delay_sec=0.0,
        )
    assert reply.engine == "Rule-Based Fallback"
    assert "Metro" in reply.text


def test_groq_api_success_with_retry_and_context_injection():
    """Verify Groq SDK is called with openai/gpt-oss-20b, injected context, history, and retry."""
    route, scoring, dep, weather = _sample_pipeline(rain=False)
    history = [
        {"role": "user", "content": "Compare BMSCE to Whitefield"},
        {"role": "assistant", "content": "Namma Metro is recommended."},
    ]

    mock_completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Take Namma Metro (52 mins, ₹60) for the best Fastest score of 98/100."
                )
            )
        ]
    )

    import httpx
    from groq import APITimeoutError

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        APITimeoutError(request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")),
        mock_completion,
    ]

    with patch("ai_engine.Groq", return_value=mock_client):
        reply = ask_commute_assistant(
            question="Explain your recommendation",
            route_result=route,
            scoring_summary=scoring,
            departure_rec=dep,
            weather_report=weather,
            history=history,
            api_key="gsk_test_key",
            max_retries=1,
            retry_delay_sec=0.0,
        )

    assert reply.engine == "Groq AI"
    assert reply.model_used == "openai/gpt-oss-20b"
    assert "Namma Metro" in reply.text
    assert mock_client.chat.completions.create.call_count == 2

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == "openai/gpt-oss-20b"
    msgs = call_kwargs["messages"]
    assert msgs[0]["role"] == "system"
    assert "BMSCE" in msgs[0]["content"]
    assert "Whitefield" in msgs[0]["content"]
    assert msgs[-1]["role"] == "user"
    assert msgs[-1]["content"] == "Explain your recommendation"


def test_multi_turn_context_handling():
    """Verify multi-turn follow-up queries use conversation history and journey context."""
    route, scoring, dep, weather = _sample_pipeline(rain=True)
    history = [
        {"role": "user", "content": "I need to go to Yeshwanthpur or Whitefield"},
        {"role": "assistant", "content": "Namma Metro is currently recommended."},
    ]
    reply = ask_commute_assistant(
        question="Tell me something else cheaper",
        route_result=route,
        scoring_summary=scoring,
        departure_rec=dep,
        weather_report=weather,
        history=history,
        api_key="",
    )
    assert reply.engine == "Rule-Based Fallback"
    assert "BMTC Bus" in reply.text or "₹45" in reply.text

    context_str = build_journey_context(route, scoring, dep, weather)
    assert "BMSCE" in context_str
    assert "Whitefield" in context_str
    assert "Namma Metro" in context_str
