"""Context-injected AI engine and rule-based fallback for RouteWise AI.

Primary engine: Groq API (official Groq Python SDK, default model openai/gpt-oss-20b).
Fallback engine: Deterministic Python rule-based assistant with Bangalore
location recognition, multi-turn follow-up handling, and occasional local slang.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    Groq,
    RateLimitError,
)

from config import (
    BANGALORE_LOCATIONS,
    GROQ_API_KEY,
    GROQ_MODEL,
)
from departure_engine import DepartureRecommendation
from route_engine import RouteEstimateResult
from scoring_engine import ScoringSummary
from weather_service import WeatherReport


@dataclass
class AIResponse:
    """Structured response from either Groq AI or the rule-based fallback."""

    text: str
    engine: str  # "Groq AI" or "Rule-Based Fallback"
    model_used: str
    fallback_reason: str | None = None


def build_journey_context(
    route_result: RouteEstimateResult,
    scoring_summary: ScoringSummary,
    departure_rec: DepartureRecommendation,
    weather_report: WeatherReport,
    journey_date: str = "Today",
) -> str:
    """Compile all retrieved journey data into a structured prompt context."""
    mode_lines = []
    for m in scoring_summary.scored_modes:
        budget_tag = "Within Budget" if m.within_budget else "Over Budget"
        mode_lines.append(
            f"- {m.mode}: Duration {m.estimated_duration_min:.0f} mins, "
            f"Cost ₹{m.estimated_cost_inr:.0f} ({budget_tag}), "
            f"Stress {m.stress_score:.0f}/100, "
            f"Weather Safety {m.weather_safety_score:.0f}/100, "
            f"Flood Risk: {m.flood_risk_status}, "
            f"Suitability Score: {m.suitability_score}/100. Notes: {m.notes}"
        )

    temp_str = (
        f"{weather_report.temperature_c}°C"
        if weather_report.temperature_c is not None
        else "Unavailable"
    )
    return (
        f"JOURNEY DETAILS:\n"
        f"- Origin: {route_result.origin}\n"
        f"- Destination: {route_result.destination}\n"
        f"- Date: {journey_date}\n"
        f"- Target Arrival: {departure_rec.target_arrival_time}\n"
        f"- Maximum Budget: ₹{scoring_summary.max_budget_inr:.0f}\n"
        f"- User Preference: {scoring_summary.preference}\n"
        f"- Data Source: {route_result.estimate_source} ({route_result.corridor_notes})\n\n"
        f"WEATHER CONDITIONS ({weather_report.source}):\n"
        f"- Condition: {weather_report.condition} ({weather_report.description})\n"
        f"- Temperature: {temp_str}, Precipitation: {weather_report.precipitation_mm} mm\n"
        f"- Raining: {weather_report.is_raining}\n"
        f"- Flood Warning Feed: {weather_report.flood_warning_status}\n\n"
        f"TRANSPORT OPTIONS (Ranked by Suitability Score):\n"
        + "\n".join(mode_lines)
        + f"\n\nTOP RECOMMENDATION:\n"
        f"- {scoring_summary.explanation}\n\n"
        f"DEPARTURE RECOMMENDATION:\n"
        f"- Recommended Departure: {departure_rec.recommended_departure_time} "
        f"(Window: {departure_rec.departure_window}, includes {departure_rec.buffer_min} min buffer)\n"
        f"- Note: {departure_rec.explanation}"
    )


def _build_system_instruction(context_text: str) -> str:
    """Create strict system instructions binding Gemini to the injected context."""
    return (
        "You are RouteWise AI, an intelligent urban commute assistant for Bengaluru.\n"
        "Use ONLY the structured journey context below to answer the user's question.\n"
        "Strict rules:\n"
        "1. Do NOT invent or modify any numbers, fares, durations, or suitability scores.\n"
        "2. Clearly mention when figures are illustrative estimates or when flood data is unavailable.\n"
        "3. Keep responses concise (3-5 sentences), practical, and tailored to the user's preference, budget, and weather.\n"
        "4. Handle follow-up questions using conversation history.\n\n"
        "--- INJECTED JOURNEY CONTEXT ---\n"
        f"{context_text}\n"
        "--- END CONTEXT ---"
    )


def _detect_locations(text: str) -> list[str]:
    """Identify known Bangalore locations mentioned in text."""
    lower = text.lower()
    return [loc for loc in BANGALORE_LOCATIONS if loc.lower() in lower]


def _pick_slang(query: str) -> str:
    """Select an occasional, natural Bangalore expression deterministically."""
    q_len = len(query)
    if q_len % 4 == 0:
        return "Namaskara"
    if q_len % 4 == 1:
        return "Boss"
    if q_len % 4 == 2:
        return "Guru"
    return "Maga"


def generate_fallback_response(
    question: str,
    route_result: RouteEstimateResult | None = None,
    scoring_summary: ScoringSummary | None = None,
    departure_rec: DepartureRecommendation | None = None,
    weather_report: WeatherReport | None = None,
    history: list[dict[str, str]] | None = None,
    reason: str = "Groq API unavailable",
) -> AIResponse:
    """Rule-based local fallback engine with Bangalore context & multi-turn memory."""
    q = question.strip()
    q_lower = q.lower()
    slang = _pick_slang(q)

    # Gather context from current question + prior history for follow-ups
    history_text = " ".join(m.get("content", "") for m in (history or []))
    mentioned_locs = _detect_locations(q) or _detect_locations(history_text)

    if scoring_summary is None or route_result is None:
        loc_note = (
            f" I noticed you mentioned {', '.join(mentioned_locs)}."
            if mentioned_locs
            else ""
        )
        return AIResponse(
            text=(
                f"{slang}! Please enter your starting location and destination in the "
                f"Journey Planner and click 'Find Best Route' first so I can compare all five "
                f"transport modes for you.{loc_note}"
            ),
            engine="Rule-Based Fallback",
            model_used="local-rules-v1",
            fallback_reason=reason,
        )

    best = scoring_summary.recommended
    modes_by_name = {m.mode.lower(): m for m in scoring_summary.scored_modes}
    alt = scoring_summary.scored_modes[1] if len(scoring_summary.scored_modes) > 1 else best

    # 1. Weather / Rain follow-up
    if any(w in q_lower for w in ("rain", "monsoon", "wet", "flood", "waterlog", "weather")):
        metro = modes_by_name.get("namma metro")
        bike = modes_by_name.get("bike")
        rain_state = (
            "active rain is detected/selected"
            if (weather_report and weather_report.is_raining)
            else "even if rain starts suddenly"
        )
        metro_line = (
            f"Namma Metro scores {metro.suitability_score}/100 (~{metro.estimated_duration_min:.0f} mins, ₹{metro.estimated_cost_inr:.0f}) and stays rain-proof with a 1.0x monsoon multiplier"
            if metro
            else f"{best.mode} is currently top-ranked"
        )
        bike_line = (
            f", whereas Bike takes a 1.3x monsoon penalty (stress {bike.stress_score:.0f}/100)"
            if bike
            else ""
        )
        return AIResponse(
            text=(
                f"{slang}, since {rain_state} for {route_result.origin} to {route_result.destination}, "
                f"{metro_line}{bike_line}. Flood-risk status: {best.flood_risk_status}."
            ),
            engine="Rule-Based Fallback",
            model_used="local-rules-v1",
            fallback_reason=reason,
        )

    # 2. Departure time / when to leave
    if any(w in q_lower for w in ("depart", "leave", "when", "time", "early", "late")) and departure_rec:
        return AIResponse(
            text=(
                f"{slang}, to reach {departure_rec.destination} by {departure_rec.target_arrival_time} "
                f"via {best.mode} (~{departure_rec.estimated_duration_min:.0f} mins + "
                f"{departure_rec.buffer_min} min buffer), aim to leave around "
                f"{departure_rec.recommended_departure_time} (window: {departure_rec.departure_window}). "
                f"Note that this is an illustrative schedule calculation, not live traffic."
            ),
            engine="Rule-Based Fallback",
            model_used="local-rules-v1",
            fallback_reason=reason,
        )

    # 3. Alternative / follow-up ("something else", "other option", "cheaper", "faster", "explain")
    if any(
        w in q_lower
        for w in (
            "else",
            "other",
            "alternative",
            "instead",
            "cheaper",
            "cheapest",
            "faster",
            "quick",
            "saves more time",
            "save time",
            "explain",
            "why",
        )
    ):
        if "cheaper" in q_lower or "cheapest" in q_lower or "budget" in q_lower:
            cheapest = min(scoring_summary.scored_modes, key=lambda m: m.estimated_cost_inr)
            return AIResponse(
                text=(
                    f"Looking at your budget for {route_result.origin} to {route_result.destination}, {slang}: "
                    f"{cheapest.mode} is the lowest-cost option at ₹{cheapest.estimated_cost_inr:.0f} "
                    f"(~{cheapest.estimated_duration_min:.0f} mins, suitability {cheapest.suitability_score}/100)."
                ),
                engine="Rule-Based Fallback",
                model_used="local-rules-v1",
                fallback_reason=reason,
            )
        if any(k in q_lower for k in ("faster", "quick", "saves more time", "save time", "fastest")):
            fastest = min(scoring_summary.scored_modes, key=lambda m: m.estimated_duration_min)
            return AIResponse(
                text=(
                    f"For the shortest estimated travel time to {route_result.destination}, {slang}, "
                    f"{fastest.mode} takes ~{fastest.estimated_duration_min:.0f} mins at ₹{fastest.estimated_cost_inr:.0f} "
                    f"(suitability {fastest.suitability_score}/100)."
                ),
                engine="Rule-Based Fallback",
                model_used="local-rules-v1",
                fallback_reason=reason,
            )
        if "explain" in q_lower or "why" in q_lower:
            return AIResponse(
                text=(
                    f"{slang}, {scoring_summary.explanation} "
                    f"Runner-up is {alt.mode} ({alt.suitability_score}/100, ₹{alt.estimated_cost_inr:.0f}, "
                    f"{alt.estimated_duration_min:.0f} mins)."
                ),
                engine="Rule-Based Fallback",
                model_used="local-rules-v1",
                fallback_reason=reason,
            )
        return AIResponse(
            text=(
                f"Besides {best.mode}, your next-best alternative to {route_result.destination}, {slang}, "
                f"is {alt.mode} (score {alt.suitability_score}/100): ~{alt.estimated_duration_min:.0f} mins, "
                f"₹{alt.estimated_cost_inr:.0f}, stress {alt.stress_score:.0f}/100."
            ),
            engine="Rule-Based Fallback",
            model_used="local-rules-v1",
            fallback_reason=reason,
        )

    # 4. Specific mode comparison (e.g., "bike or metro")
    mentioned_modes = [
        m for m in scoring_summary.scored_modes if m.mode.lower() in q_lower or (m.mode == "Namma Metro" and "metro" in q_lower) or (m.mode == "BMTC Bus" and ("bus" in q_lower or "bmtc" in q_lower))
    ]
    if len(mentioned_modes) >= 2:
        m1, m2 = mentioned_modes[0], mentioned_modes[1]
        winner = m1 if m1.suitability_score >= m2.suitability_score else m2
        return AIResponse(
            text=(
                f"{slang}, comparing {m1.mode} ({m1.suitability_score}/100, {m1.estimated_duration_min:.0f} mins, ₹{m1.estimated_cost_inr:.0f}) "
                f"vs {m2.mode} ({m2.suitability_score}/100, {m2.estimated_duration_min:.0f} mins, ₹{m2.estimated_cost_inr:.0f}) "
                f"for {route_result.origin} to {route_result.destination}: {winner.mode} is more suitable for your '{scoring_summary.preference}' preference."
            ),
            engine="Rule-Based Fallback",
            model_used="local-rules-v1",
            fallback_reason=reason,
        )

    # 5. Default contextual summary
    loc_context = f" ({', '.join(mentioned_locs)})" if mentioned_locs else ""
    dep_hint = (
        f" Suggested departure: {departure_rec.recommended_departure_time}."
        if departure_rec
        else ""
    )
    return AIResponse(
        text=(
            f"{slang}! For {route_result.origin} to {route_result.destination}{loc_context} "
            f"under '{scoring_summary.preference}', {best.mode} is recommended "
            f"({best.suitability_score}/100): ~{best.estimated_duration_min:.0f} mins, "
            f"₹{best.estimated_cost_inr:.0f}, stress {best.stress_score:.0f}/100.{dep_hint} "
            f"Next best: {alt.mode} ({alt.suitability_score}/100)."
        ),
        engine="Rule-Based Fallback",
        model_used="local-rules-v1",
        fallback_reason=reason,
    )


def ask_commute_assistant(
    question: str,
    route_result: RouteEstimateResult,
    scoring_summary: ScoringSummary,
    departure_rec: DepartureRecommendation,
    weather_report: WeatherReport,
    history: list[dict[str, str]] | None = None,
    journey_date: str = "Today",
    api_key: str | None = None,
    model_name: str | None = None,
    timeout_sec: float = 12.0,
    max_retries: int = 2,
    retry_delay_sec: float = 0.5,
    client: Groq | None = None,
) -> AIResponse:
    """Run context-injected Groq AI query with timeout, retry, rate-limit, and fallback handling."""
    key = (api_key if api_key is not None else GROQ_API_KEY).strip()
    if not key and client is None:
        return generate_fallback_response(
            question=question,
            route_result=route_result,
            scoring_summary=scoring_summary,
            departure_rec=departure_rec,
            weather_report=weather_report,
            history=history,
            reason="GROQ_API_KEY is not configured.",
        )

    context_text = build_journey_context(
        route_result=route_result,
        scoring_summary=scoring_summary,
        departure_rec=departure_rec,
        weather_report=weather_report,
        journey_date=journey_date,
    )
    system_instruction = _build_system_instruction(context_text)

    # Cap history to the most recent 8 turns to keep latency and token usage low
    recent_history = (history or [])[-8:]
    messages: list[dict[str, str]] = [{"role": "system", "content": system_instruction}]
    for msg in recent_history:
        role = "user" if msg.get("role") == "user" else "assistant"
        text = str(msg.get("content", "")).strip()
        if text:
            messages.append({"role": role, "content": text})
    messages.append({"role": "user", "content": question.strip()})

    selected_model = (model_name or GROQ_MODEL).strip() or "openai/gpt-oss-20b"

    if client is None:
        try:
            client = Groq(api_key=key, timeout=timeout_sec, max_retries=0)
        except Exception as exc:  # pragma: no cover - defensive client init
            return generate_fallback_response(
                question=question,
                route_result=route_result,
                scoring_summary=scoring_summary,
                departure_rec=departure_rec,
                weather_report=weather_report,
                history=history,
                reason=f"Groq client initialization failed: {exc}",
            )

    last_error = "Unknown Groq API error."
    attempts = max(1, int(max_retries) + 1)

    for attempt in range(attempts):
        try:
            completion = client.chat.completions.create(
                model=selected_model,
                messages=messages,
                max_tokens=320,
                temperature=0.4,
            )
            content = ""
            if completion and getattr(completion, "choices", None):
                msg_obj = completion.choices[0].message
                content = (getattr(msg_obj, "content", None) or "").strip()

            if content:
                return AIResponse(
                    text=content,
                    engine="Groq AI",
                    model_used=selected_model,
                    fallback_reason=None,
                )
            last_error = "Groq returned an empty response."
            break
        except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < attempts - 1:
                if retry_delay_sec > 0:
                    time.sleep(retry_delay_sec * (attempt + 1))
                continue
            break
        except APIStatusError as exc:
            last_error = f"Groq APIStatusError ({exc.status_code}): {exc}"
            if exc.status_code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                if retry_delay_sec > 0:
                    time.sleep(retry_delay_sec * (attempt + 1))
                continue
            break
        except Exception as exc:
            last_error = str(exc)
            break

    return generate_fallback_response(
        question=question,
        route_result=route_result,
        scoring_summary=scoring_summary,
        departure_rec=departure_rec,
        weather_report=weather_report,
        history=history,
        reason=last_error,
    )
