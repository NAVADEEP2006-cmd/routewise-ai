"""Tests for weather_service.py using mocked HTTP responses."""

from unittest.mock import MagicMock, patch
import requests

from weather_service import get_weather


def test_missing_weather_api_key():
    """Verify missing API key gracefully falls back without crashing."""
    report = get_weather(city="Bengaluru,IN", manual_selection="Auto (Live API if configured)", api_key="")
    assert report.is_raining is False
    assert "Fallback" in report.source
    assert "Unavailable" in report.flood_warning_status


def test_weather_api_timeout_fallback():
    """Verify OpenWeatherMap timeout is handled gracefully."""
    with patch("weather_service.requests.get", side_effect=requests.Timeout("timed out")):
        report = get_weather(city="Bengaluru,IN", api_key="fake-key")
    assert report.is_raining is False
    assert "Timeout" in report.source
    assert report.error is not None


def test_weather_api_http_failure_fallback():
    """Verify non-200 HTTP response from OpenWeatherMap falls back safely."""
    mock_resp = MagicMock()
    mock_resp.status_code = 401
    with patch("weather_service.requests.get", return_value=mock_resp):
        report = get_weather(city="Bengaluru,IN", api_key="bad-key")
    assert report.is_raining is False
    assert "API Error" in report.source


def test_weather_api_rain_detection_mocked():
    """Verify mocked OpenWeatherMap rain payload sets is_raining=True."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "weather": [{"main": "Rain", "description": "moderate rain"}],
        "main": {"temp": 21.4},
        "rain": {"1h": 4.2},
    }
    with patch("weather_service.requests.get", return_value=mock_resp):
        report = get_weather(city="Bengaluru,IN", api_key="valid-key")
    assert report.is_raining is True
    assert report.temperature_c == 21.4
    assert report.precipitation_mm == 4.2
    assert report.source == "OpenWeatherMap Live"
    assert "does not provide verified flood warnings" in report.flood_warning_status
