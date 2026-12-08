"""Departure-time predictor for RouteWise AI.

Calculates a recommended departure time and window from the desired arrival
time, estimated journey duration, and an optional buffer. Does not claim to
predict live traffic congestion.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta


@dataclass
class DepartureRecommendation:
    """Calculated departure recommendation."""

    destination: str
    target_arrival_time: str
    estimated_duration_min: float
    buffer_min: int
    recommended_departure_time: str
    departure_window: str
    explanation: str


def _parse_arrival_time(arrival_time: str | time) -> time:
    """Parse an arrival time from datetime.time or HH:MM / HH:MM AM/PM string."""
    if isinstance(arrival_time, time):
        return arrival_time

    text = str(arrival_time).strip()
    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p"):
        try:
            return datetime.strptime(text, fmt).time()
        except ValueError:
            continue
    raise ValueError(
        f"Invalid arrival time '{arrival_time}'. Use HH:MM (24-hour) or HH:MM AM/PM."
    )


def calculate_departure_time(
    destination: str,
    desired_arrival_time: str | time,
    estimated_duration_min: float,
    buffer_min: int = 15,
) -> DepartureRecommendation:
    """Calculate recommended departure time and window.

    Note: This is an arithmetic schedule suggestion based on illustrative
    duration estimates and user-configured buffer time, not live traffic prediction.
    """
    if not destination or not destination.strip():
        raise ValueError("Destination cannot be empty.")
    if estimated_duration_min <= 0:
        raise ValueError("Estimated duration must be greater than 0 minutes.")
    if buffer_min < 0:
        raise ValueError("Buffer minutes cannot be negative.")

    parsed_arrival = _parse_arrival_time(desired_arrival_time)
    ref_date = datetime(2026, 1, 1)
    arrival_dt = datetime.combine(ref_date, parsed_arrival)

    total_lead_min = float(estimated_duration_min) + int(buffer_min)
    ideal_departure_dt = arrival_dt - timedelta(minutes=total_lead_min)
    early_window_dt = ideal_departure_dt - timedelta(minutes=5)

    dep_str = ideal_departure_dt.strftime("%I:%M %p").lstrip("0")
    early_str = early_window_dt.strftime("%I:%M %p").lstrip("0")
    arr_str = arrival_dt.strftime("%I:%M %p").lstrip("0")

    explanation = (
        f"To reach {destination.strip()} by {arr_str} with an estimated "
        f"{estimated_duration_min:.0f}-minute commute and a {buffer_min}-minute buffer, "
        f"plan to leave between {early_str} and {dep_str}. "
        f"(Calculated schedule suggestion based on estimated duration, not live traffic.)"
    )

    return DepartureRecommendation(
        destination=destination.strip(),
        target_arrival_time=arr_str,
        estimated_duration_min=round(float(estimated_duration_min), 1),
        buffer_min=int(buffer_min),
        recommended_departure_time=dep_str,
        departure_window=f"{early_str} – {dep_str}",
        explanation=explanation,
    )
