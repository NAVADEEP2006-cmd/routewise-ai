"""Tests for departure_engine.py."""

from datetime import time
import pytest

from departure_engine import calculate_departure_time


def test_departure_time_calculation():
    """Verify departure time subtracts duration and buffer from arrival time."""
    rec = calculate_departure_time(
        destination="Whitefield",
        desired_arrival_time=time(9, 0),
        estimated_duration_min=52,
        buffer_min=15,
    )
    # 09:00 - (52 + 15 = 67 mins) = 7:53 AM
    assert rec.recommended_departure_time == "7:53 AM"
    assert rec.target_arrival_time == "9:00 AM"
    assert "7:48 AM" in rec.departure_window


def test_departure_invalid_inputs():
    """Verify invalid duration or arrival format raises ValueError."""
    with pytest.raises(ValueError):
        calculate_departure_time("Whitefield", "09:00", 0, 15)
    with pytest.raises(ValueError):
        calculate_departure_time("Whitefield", "invalid-time", 30, 15)
