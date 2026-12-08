"""RouteWise AI – Intelligent Urban Commute Recommendation Assistant.

Presentation-ready Streamlit application featuring a warm light SaaS theme,
cached route/weather/client operations, five-section navigation, tie-aware
five-mode comparison, smart what-if simulation, departure schedule card,
guided demonstration mode, and Groq AI + rule-based fallback assistant.
"""

from __future__ import annotations

from datetime import date, datetime, time
import plotly.graph_objects as go
import streamlit as st
from groq import Groq

from ai_engine import ask_commute_assistant
from commute_features import (
    DEFAULT_FAVOURITE_ROUTES,
    DEMO_JOURNEYS,
    add_favourite_route,
    compute_mode_highlights,
    get_weather_insights,
    is_favourite_route,
    record_recent_journey,
    remove_favourite_route,
    run_what_if_comparison,
)
from config import (
    BANGALORE_LOCATIONS,
    DEFAULT_CITY,
    GROQ_API_KEY,
    TRAVEL_PREFERENCES,
    get_api_connection_status,
)
from departure_engine import calculate_departure_time
from route_engine import RouteEstimateResult, get_route_estimates, validate_journey_inputs
from scoring_engine import ScoringSummary, score_transport_modes
from weather_service import MANUAL_WEATHER_OPTIONS, WeatherReport, get_weather

st.set_page_config(
    page_title="RouteWise AI | Urban Commute Assistant",
    page_icon="🚇",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Performance-optimized cached helpers
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def _get_cached_groq_client(api_key: str) -> Groq | None:
    """Reuse a single Groq SDK client across Streamlit reruns."""
    if not api_key:
        return None
    return Groq(api_key=api_key, timeout=12.0, max_retries=0)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_weather(city: str, manual_selection: str) -> WeatherReport:
    """Cache weather lookup for 5 minutes to prevent repeated HTTP calls on reruns."""
    return get_weather(city=city, manual_selection=manual_selection)


@st.cache_data(ttl=600, show_spinner=False)
def _cached_route_estimates(
    origin: str,
    destination: str,
    budget_inr: float,
    fallback_distance_km: float,
) -> RouteEstimateResult:
    """Cache route dataset lookups and fallback distance calculations."""
    return get_route_estimates(
        origin=origin,
        destination=destination,
        budget_inr=budget_inr,
        fallback_distance_km=fallback_distance_km,
    )


@st.cache_data(ttl=600, show_spinner=False)
def _cached_scoring(
    origin: str,
    destination: str,
    budget_inr: float,
    fallback_distance_km: float,
    preference: str,
    is_raining: bool,
) -> ScoringSummary:
    """Cache transport scoring for identical route/preference/weather inputs."""
    route_res = _cached_route_estimates(origin, destination, budget_inr, fallback_distance_km)
    return score_transport_modes(
        modes=route_res.modes,
        preference=preference,
        max_budget_inr=budget_inr,
        is_raining=is_raining,
    )


# ---------------------------------------------------------------------------
# Warm Light SaaS Theme Styling
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F7F5F0;
        color: #172B4D;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1240px;
    }
    h1, h2, h3, h4, h5, p, label, span, div {
        color: #172B4D;
    }
    .rw-header {
        background: #FFFFFF;
        border: 1px solid #E3E0D8;
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 12px rgba(23, 43, 77, 0.05);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .rw-brand-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #172B4D;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .rw-brand-sub {
        font-size: 0.92rem;
        color: #596579;
        margin-top: 0.2rem;
    }
    .rw-pill-row {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .rw-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.32rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid #E3E0D8;
        background: #EFECE5;
        color: #172B4D;
    }
    .rw-pill-ok {
        background: #E8F5EE;
        border-color: #B7DFC9;
        color: #24845A;
    }
    .rw-pill-warn {
        background: #FDF4E6;
        border-color: #EED1A1;
        color: #9A6712;
    }
    .rw-card {
        background: #FFFFFF;
        border: 1px solid #E3E0D8;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 10px rgba(23, 43, 77, 0.04);
        transition: border-color 0.18s ease, box-shadow 0.18s ease;
    }
    .rw-card:hover {
        border-color: #168C83;
        box-shadow: 0 4px 14px rgba(22, 140, 131, 0.10);
    }
    .rw-card-highlight {
        background: #F2FAF9;
        border: 1.5px solid #168C83;
    }
    .rw-card-muted {
        background: #EFECE5;
        border: 1px solid #E3E0D8;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .rw-label {
        font-size: 0.73rem;
        font-weight: 700;
        color: #596579;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    .rw-value {
        font-size: 1.28rem;
        font-weight: 700;
        color: #172B4D;
        line-height: 1.25;
    }
    .rw-sub {
        font-size: 0.83rem;
        color: #596579;
        margin-top: 0.25rem;
    }
    .rw-badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.3rem;
        margin-bottom: 0.45rem;
    }
    .rw-badge {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .b-best { background: #168C83; color: #FFFFFF; }
    .b-cheap { background: #E8F5EE; color: #24845A; border: 1px solid #B7DFC9; }
    .b-fast { background: #E6F0FA; color: #172B4D; border: 1px solid #BDD4EE; }
    .b-stress { background: #EFECE5; color: #172B4D; border: 1px solid #D6D1C4; }
    .b-rain { background: #E5F5F4; color: #116D66; border: 1px solid #AEDBD7; }
    .b-groq { background: #168C83; color: #FFFFFF; }
    .b-fallback { background: #EFECE5; color: #172B4D; border: 1px solid #D4CFC2; }
    .rw-timeline {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #EFECE5;
        border: 1px solid #E3E0D8;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        margin-top: 0.5rem;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .rw-step {
        text-align: center;
        flex: 1;
        min-width: 110px;
    }
    /* High-contrast tabs and buttons */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        color: #596579 !important;
        padding: 0.6rem 1rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #168C83 !important;
        border-bottom-color: #168C83 !important;
    }
    .stButton > button {
        border-radius: 10px;
        border: 1px solid #E3E0D8;
        background-color: #FFFFFF;
        color: #172B4D;
        font-weight: 600;
    }
    .stButton > button:hover {
        border-color: #168C83;
        color: #168C83;
        background-color: #F2FAF9;
    }
    .stButton > button[kind="primary"] {
        background-color: #168C83;
        border-color: #168C83;
        color: #FFFFFF;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #11726B;
        border-color: #11726B;
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _run_commute_analysis(record_history: bool = True) -> None:
    """Execute cached route, weather, scoring, and departure calculations."""
    origin = st.session_state.origin
    destination = st.session_state.destination
    budget = float(st.session_state.budget_inr)
    fallback_km = float(st.session_state.fallback_km)

    validate_journey_inputs(origin, destination, budget)

    weather = _cached_weather(DEFAULT_CITY, st.session_state.weather_choice)
    route_res = _cached_route_estimates(origin, destination, budget, fallback_km)
    scoring = _cached_scoring(
        origin=origin,
        destination=destination,
        budget_inr=budget,
        fallback_distance_km=fallback_km,
        preference=st.session_state.preference,
        is_raining=weather.is_raining,
    )
    dep_rec = calculate_departure_time(
        destination=route_res.destination,
        desired_arrival_time=st.session_state.arrival_time,
        estimated_duration_min=scoring.recommended.estimated_duration_min,
        buffer_min=int(st.session_state.buffer_min),
    )

    st.session_state.weather_report = weather
    st.session_state.route_result = route_res
    st.session_state.scoring_summary = scoring
    st.session_state.departure_rec = dep_rec
    st.session_state.analysis_ready = True

    if record_history:
        st.session_state.recent_journeys = record_recent_journey(
            st.session_state.recent_journeys,
            origin=route_res.origin,
            destination=route_res.destination,
            budget_inr=budget,
            preference=st.session_state.preference,
            recommended_mode=scoring.recommended.mode,
        )


def _init_session_state() -> None:
    """Initialize Streamlit session state defaults and compute initial overview."""
    defaults = {
        "origin": "BMSCE",
        "destination": "Whitefield",
        "journey_date": date.today(),
        "arrival_time": time(9, 0),
        "budget_inr": 100,
        "preference": "Fastest",
        "weather_choice": MANUAL_WEATHER_OPTIONS[0],
        "buffer_min": 15,
        "fallback_km": 15.0,
        "demo_mode": False,
        "demo_step": 1,
        "analysis_ready": False,
        "route_result": None,
        "scoring_summary": None,
        "departure_rec": None,
        "weather_report": None,
        "chat_history": [],
        "recent_journeys": [],
        "favourite_routes": list(DEFAULT_FAVOURITE_ROUTES),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if not st.session_state.analysis_ready:
        _run_commute_analysis(record_history=True)


def _load_journey_preset(
    origin: str,
    destination: str,
    budget_inr: int,
    preference: str,
    weather_choice: str | None = None,
    arrival_time: time | None = None,
    demo_mode: bool = False,
) -> None:
    """Load a preset, favourite, or recent journey into state and recalculate."""
    st.session_state.origin = origin
    st.session_state.destination = destination
    st.session_state.budget_inr = int(budget_inr)
    st.session_state.preference = preference
    if weather_choice is not None:
        st.session_state.weather_choice = weather_choice
    if arrival_time is not None:
        st.session_state.arrival_time = arrival_time
    st.session_state.demo_mode = demo_mode
    _run_commute_analysis(record_history=True)


def _build_bar_chart(
    modes: list[str],
    values: list[float],
    recommended_modes: list[str],
    title: str,
    y_label: str,
    unit_prefix: str = "",
    unit_suffix: str = "",
) -> go.Figure:
    """Create a light-themed Plotly bar chart highlighting recommended mode(s)."""
    colors = ["#168C83" if m in recommended_modes else "#94A3B8" for m in modes]
    fig = go.Figure(
        data=[
            go.Bar(
                x=modes,
                y=values,
                marker_color=colors,
                marker_line_color="#E3E0D8",
                marker_line_width=1,
                text=[f"{unit_prefix}{v:.0f}{unit_suffix}" for v in values],
                textposition="outside",
                textfont=dict(color="#172B4D", size=12),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    + f"{y_label}: {unit_prefix}%{{y:.1f}}{unit_suffix}"
                    + "<extra></extra>"
                ),
            )
        ]
    )
    max_val = max(values) if values else 10
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#172B4D")),
        xaxis_title="Transport Mode",
        yaxis_title=y_label,
        xaxis=dict(tickfont=dict(color="#172B4D"), title_font=dict(color="#596579")),
        yaxis=dict(
            range=[0, max_val * 1.24],
            gridcolor="#E3E0D8",
            tickfont=dict(color="#172B4D"),
            title_font=dict(color="#596579"),
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#172B4D"),
        margin=dict(l=24, r=20, t=48, b=36),
        height=330,
    )
    return fig


def _render_header() -> None:
    """Render clean brand header and non-sensitive API status pills."""
    api_status = get_api_connection_status()
    groq_st = api_status["groq"]
    owm = api_status["openweather"]

    groq_cls = "rw-pill-ok" if groq_st["configured"] else "rw-pill-warn"
    owm_cls = "rw-pill-ok" if owm["configured"] else "rw-pill-warn"

    st.markdown(
        f"""
        <div class="rw-header">
            <div>
                <div class="rw-brand-title">🚇 RouteWise AI</div>
                <div class="rw-brand-sub">
                    Intelligent Urban Commute Recommendation Assistant &bull; Bengaluru Multi-Modal Planner
                </div>
            </div>
            <div class="rw-pill-row">
                <span class="rw-pill {groq_cls}">🤖 Groq AI: {groq_st['label']}</span>
                <span class="rw-pill {owm_cls}">🌦️ Weather: {owm['label']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_overview_dashboard() -> None:
    """Section A: Overview Dashboard + Quick-Start & Guided Demonstration Mode."""
    scoring = st.session_state.scoring_summary
    route_res = st.session_state.route_result
    weather = st.session_state.weather_report
    dep_rec = st.session_state.departure_rec
    api_status = get_api_connection_status()

    highlights = compute_mode_highlights(scoring)
    best = highlights["best_overall"]
    cheapest_names = ", ".join(highlights["cheapest_modes"])
    fastest_names = ", ".join(highlights["fastest_modes"])
    cheapest_val = highlights["cheapest"].estimated_cost_inr
    fastest_val = highlights["fastest"].estimated_duration_min
    w_info = get_weather_insights(weather)

    st.markdown("### Welcome to RouteWise AI")
    st.markdown(
        "Compare **Namma Metro**, **Bike**, **Car**, **Cab**, and **BMTC Bus** across cost, "
        "duration, stress, budget, and weather impact—backed by a transparent Python scoring engine "
        "and context-injected AI explanations."
    )

    if st.session_state.demo_mode:
        st.info(
            "**Demonstration Mode Active:** Displaying illustrative Bengaluru sample estimates. "
            "No live traffic or paid API keys are required."
        )

    # 5 Overview Metric Cards
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(
            f"""
            <div class="rw-card rw-card-highlight">
                <div class="rw-label">🏆 Best Recommended</div>
                <div class="rw-value">{best.mode}</div>
                <div class="rw-sub">Score {best.suitability_score}/100 &bull; {best.estimated_duration_min:.0f} min</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="rw-card">
                <div class="rw-label">💰 Cheapest Option</div>
                <div class="rw-value" style="font-size:1.08rem;">{cheapest_names}</div>
                <div class="rw-sub">₹{cheapest_val:.0f} estimated fare</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="rw-card">
                <div class="rw-label">⚡ Fastest Option</div>
                <div class="rw-value" style="font-size:1.08rem;">{fastest_names}</div>
                <div class="rw-sub">{fastest_val:.0f} mins estimated</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        temp_txt = f"{weather.temperature_c}°C" if weather.temperature_c is not None else "N/A"
        st.markdown(
            f"""
            <div class="rw-card">
                <div class="rw-label">{w_info['icon']} Weather Summary</div>
                <div class="rw-value">{weather.condition} ({temp_txt})</div>
                <div class="rw-sub">{w_info['source_badge']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c5:
        recent_list = st.session_state.recent_journeys
        recent_label = (
            f"{recent_list[0]['origin']} → {recent_list[0]['destination']}"
            if recent_list
            else f"{route_res.origin} → {route_res.destination}"
        )
        st.markdown(
            f"""
            <div class="rw-card">
                <div class="rw-label">🕘 Recent &amp; AI Status</div>
                <div class="rw-value" style="font-size:1.02rem;">{recent_label}</div>
                <div class="rw-sub">{api_status['groq']['label']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        f"Active Route: **{route_res.origin} → {route_res.destination}** ({route_res.distance_km} km) "
        f"| Suggested Departure: **{dep_rec.recommended_departure_time}** ({dep_rec.departure_window}) "
        f"| Source: {route_res.estimate_source}"
    )

    # Quick-Start Demo Journeys + Guided Demo Sequence & Favourite Routes
    col_demo, col_fav = st.columns([1.2, 1])
    with col_demo:
        st.markdown("#### 🎯 Quick-Start & Guided Demonstration Mode")
        st.caption(
            "Select a sample Bengaluru commute below to demonstrate the full workflow offline or with Groq AI:"
        )
        demo_cols = st.columns(2)
        for idx, demo in enumerate(DEMO_JOURNEYS):
            with demo_cols[idx % 2]:
                if st.button(
                    f"▶ {demo['label']} (₹{demo['budget_inr']} · {demo['preference']})",
                    key=f"demo_btn_{idx}",
                    width="stretch",
                    help=demo["description"],
                ):
                    _load_journey_preset(
                        origin=demo["origin"],
                        destination=demo["destination"],
                        budget_inr=demo["budget_inr"],
                        preference=demo["preference"],
                        weather_choice=demo["weather_choice"],
                        arrival_time=demo["arrival_time"],
                        demo_mode=True,
                    )
                    st.rerun()

        with st.expander("📋 Guided Presentation Walkthrough (6 Steps)", expanded=False):
            st.markdown(
                """
                1. **Journey Input:** Open **B. Journey Planner** to inspect origin, destination, budget, and arrival time.
                2. **Transport Comparison:** Open **C. Route Comparison** to show all 5 modes, tie-aware badges, and charts.
                3. **Recommendation Explanation:** Highlight why the top mode won under the active preference.
                4. **What-If Simulation:** Open **D. What-If Simulator** and toggle rain or budget to show live score shifts.
                5. **Weather Impact:** Point out monsoon multipliers and transparent data-source labels.
                6. **AI Follow-Up:** Open **E. AI Commute Assistant** and click a suggested question chip.
                """
            )

    with col_fav:
        st.markdown("#### ⭐ Favourite Routes & Shortcut")
        st.caption("Load a saved corridor directly into the planner:")
        favs = st.session_state.favourite_routes
        if not favs:
            st.info("No favourites saved yet. Use 'Save as Favourite' in Journey Planner.")
        else:
            for idx, fav in enumerate(favs):
                fc1, fc2 = st.columns([4, 1])
                with fc1:
                    if st.button(
                        f"⭐ {fav['origin']} → {fav['destination']} (₹{fav['budget_inr']}, {fav['preference']})",
                        key=f"dash_fav_load_{idx}",
                        width="stretch",
                    ):
                        _load_journey_preset(
                            origin=fav["origin"],
                            destination=fav["destination"],
                            budget_inr=fav["budget_inr"],
                            preference=fav["preference"],
                            demo_mode=False,
                        )
                        st.rerun()
                with fc2:
                    if st.button("✕", key=f"dash_fav_del_{idx}", help="Remove favourite", width="stretch"):
                        st.session_state.favourite_routes = remove_favourite_route(
                            st.session_state.favourite_routes, fav["origin"], fav["destination"]
                        )
                        st.rerun()


def _render_journey_planner() -> None:
    """Section B: Journey Planner, Weather Insights, Departure Timeline, and Recent Journeys."""
    st.subheader("Journey Planner")
    st.caption(
        "Enter your commute details. Sample routes use illustrative academic estimates (not live traffic or verified fares)."
    )

    with st.form("journey_planner_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            origin_input = st.text_input(
                "Starting Location",
                value=st.session_state.origin,
                help=f"Examples: {', '.join(BANGALORE_LOCATIONS[:6])}",
            )
            journey_date_input = st.date_input("Travel Date", value=st.session_state.journey_date)
        with col2:
            dest_input = st.text_input(
                "Destination",
                value=st.session_state.destination,
                help="Examples: Whitefield, Majestic, Manyata Tech Park",
            )
            arrival_input = st.time_input("Desired Arrival Time", value=st.session_state.arrival_time)
        with col3:
            budget_input = st.number_input(
                "Maximum Budget (INR)",
                min_value=0,
                max_value=5000,
                value=int(st.session_state.budget_inr),
                step=10,
            )
            pref_input = st.selectbox(
                "Travel Preference",
                options=list(TRAVEL_PREFERENCES),
                index=list(TRAVEL_PREFERENCES).index(st.session_state.preference),
            )

        adv1, adv2, adv3 = st.columns(3)
        with adv1:
            weather_input = st.selectbox(
                "Weather Condition",
                options=list(MANUAL_WEATHER_OPTIONS),
                index=list(MANUAL_WEATHER_OPTIONS).index(st.session_state.weather_choice),
            )
        with adv2:
            buffer_input = st.slider(
                "Departure Buffer (mins)",
                min_value=0,
                max_value=45,
                value=int(st.session_state.buffer_min),
                step=5,
            )
        with adv3:
            fallback_km_input = st.number_input(
                "Fallback Distance if Unlisted (km)",
                min_value=1.0,
                max_value=80.0,
                value=float(st.session_state.fallback_km),
                step=1.0,
            )

        submitted = st.form_submit_button("Find Best Route", type="primary", width="stretch")

    if submitted:
        st.session_state.origin = origin_input
        st.session_state.destination = dest_input
        st.session_state.journey_date = journey_date_input
        st.session_state.arrival_time = arrival_input
        st.session_state.budget_inr = int(budget_input)
        st.session_state.preference = pref_input
        st.session_state.weather_choice = weather_input
        st.session_state.buffer_min = int(buffer_input)
        st.session_state.fallback_km = float(fallback_km_input)
        st.session_state.demo_mode = False

        try:
            _run_commute_analysis(record_history=True)
        except ValueError as err:
            st.error(f"Invalid journey input: {err}")

    if st.session_state.analysis_ready and st.session_state.scoring_summary:
        route_res = st.session_state.route_result
        scoring = st.session_state.scoring_summary
        dep_rec = st.session_state.departure_rec
        weather = st.session_state.weather_report
        w_info = get_weather_insights(weather)

        fav_col1, fav_col2 = st.columns([3, 1])
        with fav_col1:
            st.markdown(f"#### Planned Route: {route_res.origin} → {route_res.destination} ({route_res.distance_km} km)")
        with fav_col2:
            already_fav = is_favourite_route(
                st.session_state.favourite_routes, route_res.origin, route_res.destination
            )
            if already_fav:
                if st.button("★ Remove Favourite", width="stretch"):
                    st.session_state.favourite_routes = remove_favourite_route(
                        st.session_state.favourite_routes, route_res.origin, route_res.destination
                    )
                    st.rerun()
            else:
                if st.button("☆ Save as Favourite", width="stretch"):
                    st.session_state.favourite_routes = add_favourite_route(
                        st.session_state.favourite_routes,
                        route_res.origin,
                        route_res.destination,
                        int(st.session_state.budget_inr),
                        st.session_state.preference,
                    )
                    st.rerun()

        # Departure Schedule Card (Part 6) + Weather Transparency Card (Part 7)
        dep_col, wi_col = st.columns(2)
        with dep_col:
            st.markdown(
                f"""
                <div class="rw-card">
                    <div class="rw-label">⏰ Departure Schedule Recommendation</div>
                    <div class="rw-value">Leave by {dep_rec.recommended_departure_time}</div>
                    <div class="rw-timeline">
                        <div class="rw-step">
                            <div class="rw-label">Suggested Window</div>
                            <b>{dep_rec.departure_window}</b>
                        </div>
                        <div class="rw-step">
                            <div class="rw-label">Est. Duration + Buffer</div>
                            <b>{dep_rec.estimated_duration_min:.0f}m + {dep_rec.buffer_min}m</b>
                        </div>
                        <div class="rw-step">
                            <div class="rw-label">Target Arrival</div>
                            <b>{dep_rec.target_arrival_time}</b>
                        </div>
                    </div>
                    <div class="rw-sub">{dep_rec.explanation}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with wi_col:
            temp_txt = f"{weather.temperature_c}°C" if weather.temperature_c is not None else "Unavailable"
            rain_txt = f"{weather.precipitation_mm} mm" if weather.is_raining else "0.0 mm (Dry)"
            st.markdown(
                f"""
                <div class="rw-card">
                    <div class="rw-label">{w_info['icon']} Weather &amp; Data Transparency</div>
                    <div class="rw-value">{weather.condition} &bull; {temp_txt}</div>
                    <div class="rw-sub"><b>Data Source:</b> {w_info['source_badge']} ({weather.source})</div>
                    <div class="rw-sub"><b>Precipitation:</b> {rain_txt}</div>
                    <div class="rw-sub"><b>Travel Impact:</b> {w_info['impact']}</div>
                    <div class="rw-sub"><b>Flood Warning Feed:</b> {weather.flood_warning_status}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Recent Journeys
        st.markdown("#### 🕘 Recent Journeys")
        recent = st.session_state.recent_journeys
        if not recent:
            st.caption("No recent journeys yet.")
        else:
            r_cols = st.columns(min(4, len(recent)))
            for idx, item in enumerate(recent[:4]):
                with r_cols[idx]:
                    st.markdown(
                        f"""
                        <div class="rw-card-muted">
                            <div style="font-weight:700;font-size:0.94rem;">{item['origin']} → {item['destination']}</div>
                            <div class="rw-sub">Budget: ₹{item['budget_inr']} &bull; {item['preference']}</div>
                            <div class="rw-sub" style="color:#24845A;font-weight:600;">Best: {item['recommended_mode']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button("Repeat Journey", key=f"repeat_recent_{idx}", width="stretch"):
                        _load_journey_preset(
                            origin=item["origin"],
                            destination=item["destination"],
                            budget_inr=item["budget_inr"],
                            preference=item["preference"],
                            demo_mode=False,
                        )
                        st.rerun()


def _render_route_comparison() -> None:
    """Section C: Five-Mode Comparison with tie-aware badges, table, and charts."""
    st.subheader("Five-Mode Route Comparison")

    if not st.session_state.analysis_ready or not st.session_state.scoring_summary:
        st.warning("Run a journey search in **Journey Planner** first.")
        return

    scoring = st.session_state.scoring_summary
    route_res = st.session_state.route_result
    highlights = compute_mode_highlights(scoring)
    rec = highlights["best_overall"]

    st.success(f"**Recommended Mode: {rec.mode}** — {scoring.explanation}")
    st.caption(f"Data Source: {route_res.estimate_source} | {route_res.disclaimer}")

    # 5 Transport Cards with tie-aware badges
    card_cols = st.columns(len(scoring.scored_modes))
    for idx, m in enumerate(scoring.scored_modes):
        is_best = m.mode in highlights["best_overall_modes"]
        is_cheap = m.mode in highlights["cheapest_modes"]
        is_fast = m.mode in highlights["fastest_modes"]
        is_least_stress = m.mode in highlights["least_stress_modes"]
        is_rain = m.mode in highlights["rain_safe_modes"]

        badges_html = ""
        if is_best:
            badges_html += '<span class="rw-badge b-best">🏆 Best Overall</span>'
        if is_cheap:
            badges_html += '<span class="rw-badge b-cheap">💰 Cheapest</span>'
        if is_fast:
            badges_html += '<span class="rw-badge b-fast">⚡ Fastest</span>'
        if is_least_stress:
            badges_html += '<span class="rw-badge b-stress">🧘 Least Stress</span>'
        if is_rain:
            badges_html += '<span class="rw-badge b-rain">☔ Rain Safe</span>'

        card_cls = "rw-card rw-card-highlight" if is_best else "rw-card"
        budget_txt = "Within Budget" if m.within_budget else "Over Budget"
        budget_color = "#24845A" if m.within_budget else "#C94C4C"

        with card_cols[idx]:
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="rw-badge-row">{badges_html or f'<span class="rw-badge b-stress">Rank #{idx+1}</span>'}</div>
                    <div style="font-weight:800;font-size:1.08rem;margin-bottom:0.2rem;">{m.mode}</div>
                    <div class="rw-value">{m.suitability_score}/100</div>
                    <div class="rw-sub">⏱️ {m.estimated_duration_min:.0f} mins &bull; 💵 ₹{m.estimated_cost_inr:.0f}</div>
                    <div class="rw-sub">😰 Stress: {m.stress_score:.0f}/100 &bull; ☔ Rain: {m.weather_safety_score:.0f}/100</div>
                    <div class="rw-sub" style="color:{budget_color};font-weight:600;">{budget_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Comparison Table (exact same values as cards & charts)
    table_rows = [
        {
            "Mode": m.mode,
            "Duration (mins)": m.estimated_duration_min,
            "Cost (INR)": m.estimated_cost_inr,
            "Budget Status": "Within Budget" if m.within_budget else "Over Budget",
            "Stress (0-100)": m.stress_score,
            "Weather Suitability (0-100)": m.weather_safety_score,
            "Flood Risk": m.flood_risk_status,
            "Suitability (0-100)": m.suitability_score,
        }
        for m in scoring.scored_modes
    ]
    st.dataframe(table_rows, width="stretch", hide_index=True)

    # Readable Light-Themed Plotly Charts
    chart_col1, chart_col2 = st.columns(2)
    mode_names = [m.mode for m in scoring.scored_modes]
    with chart_col1:
        cost_fig = _build_bar_chart(
            modes=mode_names,
            values=[m.estimated_cost_inr for m in scoring.scored_modes],
            recommended_modes=highlights["best_overall_modes"],
            title="Estimated Cost Comparison (INR)",
            y_label="Cost (INR)",
            unit_prefix="₹",
        )
        st.plotly_chart(cost_fig, width="stretch")
    with chart_col2:
        dur_fig = _build_bar_chart(
            modes=mode_names,
            values=[m.estimated_duration_min for m in scoring.scored_modes],
            recommended_modes=highlights["best_overall_modes"],
            title="Estimated Travel Duration Comparison (mins)",
            y_label="Duration (mins)",
            unit_suffix=" min",
        )
        st.plotly_chart(dur_fig, width="stretch")

    # Advantages & Disadvantages per mode
    st.markdown("#### Mode Advantages & Disadvantages")
    for m in scoring.scored_modes:
        with st.expander(
            f"{m.mode} — Suitability {m.suitability_score}/100 | ₹{m.estimated_cost_inr:.0f} | {m.estimated_duration_min:.0f} mins",
            expanded=(m.mode == rec.mode),
        ):
            p1, p2 = st.columns(2)
            with p1:
                st.markdown("**Advantages**")
                for adv in m.advantages:
                    st.markdown(f"- {adv}")
            with p2:
                st.markdown("**Disadvantages**")
                for dis in m.disadvantages:
                    st.markdown(f"- {dis}")
            st.caption(
                f"Flood Risk: {m.flood_risk_status} | Monsoon Multiplier: {m.monsoon_multiplier}x | {m.notes}"
            )


def _render_what_if_simulator() -> None:
    """Section D: Dedicated Smart What-If Simulator."""
    st.subheader("Smart What-If Simulator")
    st.caption(
        "Adjust budget, travel preference, or weather below to immediately recalculate rankings using the Python scoring engine."
    )

    if not st.session_state.analysis_ready or not st.session_state.scoring_summary:
        st.warning("Run a journey search in **Journey Planner** first.")
        return

    scoring = st.session_state.scoring_summary
    route_res = st.session_state.route_result

    w1, w2, w3 = st.columns(3)
    with w1:
        wi_budget = st.slider(
            "What-If Max Budget (INR)",
            min_value=20,
            max_value=1000,
            value=int(st.session_state.budget_inr),
            step=10,
            key="whatif_budget",
        )
    with w2:
        wi_pref = st.selectbox(
            "What-If Travel Preference",
            options=list(TRAVEL_PREFERENCES),
            index=list(TRAVEL_PREFERENCES).index(st.session_state.preference),
            key="whatif_pref",
        )
    with w3:
        wi_weather = st.selectbox(
            "What-If Weather Condition",
            options=list(MANUAL_WEATHER_OPTIONS),
            index=list(MANUAL_WEATHER_OPTIONS).index(st.session_state.weather_choice),
            key="whatif_weather",
        )

    whatif = run_what_if_comparison(
        route_result=route_res,
        baseline_summary=scoring,
        new_budget_inr=float(wi_budget),
        new_preference=wi_pref,
        new_weather_choice=wi_weather,
    )

    if whatif.recommendation_changed:
        st.warning(f"**Recommendation Changed:** {whatif.explanation}")
    else:
        st.info(f"**Scenario Result:** {whatif.explanation}")

    st.dataframe(whatif.deltas, width="stretch", hide_index=True)


def _render_ai_assistant() -> None:
    """Section E: Polished Groq AI Commute Assistant with Rule-Based Fallback."""
    st.subheader("AI Commute Assistant")
    st.caption(
        "Powered by Groq API (openai/gpt-oss-20b) with context injection and deterministic Rule-Based Fallback. "
        "All numerical estimates come strictly from the Python scoring engine."
    )

    if not st.session_state.analysis_ready or not st.session_state.scoring_summary:
        st.warning("Please plan a journey first so the assistant has your route context.")
        return

    route_res = st.session_state.route_result
    scoring = st.session_state.scoring_summary
    dep_rec = st.session_state.departure_rec
    weather = st.session_state.weather_report

    with st.expander("Injected Commute Context (Grounded Facts)", expanded=False):
        st.write(
            f"**Route:** {route_res.origin} → {route_res.destination} | "
            f"**Budget:** ₹{scoring.max_budget_inr:.0f} | "
            f"**Preference:** {scoring.preference} | "
            f"**Weather:** {weather.condition} (Raining: {weather.is_raining}) | "
            f"**Top Mode:** {scoring.recommended.mode} ({scoring.recommended.suitability_score}/100)"
        )

    suggested_chips = [
        "Find the cheapest route",
        "What if it rains?",
        "Which option saves more time?",
        "Is there a better alternative?",
        "Explain your recommendation",
    ]
    chip_cols = st.columns(len(suggested_chips) + 1)
    selected_chip = None
    for i, chip in enumerate(suggested_chips):
        with chip_cols[i]:
            if st.button(chip, key=f"ai_chip_{i}", width="stretch"):
                selected_chip = chip
    with chip_cols[-1]:
        if st.button("Clear Chat", key="ai_clear_chat", width="stretch"):
            st.session_state.chat_history = []
            st.rerun()

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            ts = msg.get("timestamp", "")
            if msg["role"] == "assistant" and msg.get("engine"):
                badge_cls = "b-groq" if msg["engine"] == "Groq AI" else "b-fallback"
                st.markdown(
                    f'<span class="rw-badge {badge_cls}">{msg["engine"]} ({msg.get("model", "")})</span> '
                    f'<span style="font-size:0.75rem;color:#596579;">{ts}</span>',
                    unsafe_allow_html=True,
                )
            elif ts:
                st.caption(f"You · {ts}")
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("reason"):
                st.caption(f"Fallback active: {msg['reason']}")

    user_prompt = st.chat_input("Ask about modes, rain impact, budget, or departure time...")
    active_query = selected_chip or user_prompt

    if active_query:
        now_str = datetime.now().strftime("%I:%M %p").lstrip("0")
        st.session_state.chat_history.append(
            {"role": "user", "content": active_query, "timestamp": now_str}
        )
        with st.chat_message("user"):
            st.caption(f"You · {now_str}")
            st.markdown(active_query)

        with st.spinner("Generating grounded commute advice..."):
            cached_client = _get_cached_groq_client(GROQ_API_KEY)
            ai_reply = ask_commute_assistant(
                question=active_query,
                route_result=route_res,
                scoring_summary=scoring,
                departure_rec=dep_rec,
                weather_report=weather,
                history=st.session_state.chat_history[:-1],
                journey_date=str(st.session_state.journey_date),
                client=cached_client,
            )

        reply_ts = datetime.now().strftime("%I:%M %p").lstrip("0")
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": ai_reply.text,
                "engine": ai_reply.engine,
                "model": ai_reply.model_used,
                "reason": ai_reply.fallback_reason,
                "timestamp": reply_ts,
            }
        )
        with st.chat_message("assistant"):
            badge_cls = "b-groq" if ai_reply.engine == "Groq AI" else "b-fallback"
            st.markdown(
                f'<span class="rw-badge {badge_cls}">{ai_reply.engine} ({ai_reply.model_used})</span> '
                f'<span style="font-size:0.75rem;color:#596579;">{reply_ts}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(ai_reply.text)
            if ai_reply.fallback_reason:
                st.caption(f"Fallback active: {ai_reply.fallback_reason}")


def main() -> None:
    _init_session_state()
    _render_header()

    tab_overview, tab_planner, tab_compare, tab_whatif, tab_assistant = st.tabs(
        [
            "A. Overview Dashboard",
            "B. Journey Planner",
            "C. Route Comparison",
            "D. Smart What-If Simulator",
            "E. AI Commute Assistant",
        ]
    )

    with tab_overview:
        _render_overview_dashboard()
    with tab_planner:
        _render_journey_planner()
    with tab_compare:
        _render_route_comparison()
    with tab_whatif:
        _render_what_if_simulator()
    with tab_assistant:
        _render_ai_assistant()


if __name__ == "__main__":
    main()
