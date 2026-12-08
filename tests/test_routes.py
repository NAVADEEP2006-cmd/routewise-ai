"""Tests for route_engine.py."""

import pytest

from config import TRANSPORT_MODES
from route_engine import get_route_estimates, validate_journey_inputs


def test_five_transport_modes_available():
    """Verify all five transport modes are returned for a known route."""
    res = get_route_estimates("BMSCE", "Whitefield", budget_inr=100)
    returned_modes = [m.mode for m in res.modes]
    assert len(returned_modes) == 5
    assert set(returned_modes) == set(TRANSPORT_MODES)
    assert res.is_fallback_estimate is False


def test_unlisted_route_uses_fallback_estimator():
    """Verify unlisted routes use the clearly labelled distance fallback."""
    res = get_route_estimates("JP Nagar", "Hebbal", budget_inr=200, fallback_distance_km=18.0)
    assert len(res.modes) == 5
    assert res.is_fallback_estimate is True
    assert "Fallback" in res.estimate_source


def test_invalid_journey_inputs():
    """Verify invalid origin, destination, or negative budget raises ValueError."""
    with pytest.raises(ValueError):
        validate_journey_inputs("", "Whitefield", 100)
    with pytest.raises(ValueError):
        validate_journey_inputs("BMSCE", "", 100)
    with pytest.raises(ValueError):
        validate_journey_inputs("BMSCE", "bmsce", 100)
    with pytest.raises(ValueError):
        validate_journey_inputs("BMSCE", "Whitefield", -10)
