from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from astropy import units as u
import numpy as np
import pytest

from WeatherRoutingTool.algorithms.data_utils import (
    get_closest,
    get_speed_from_arrival_time,
)


def test_get_closest_exact_and_tie_break():
    arr = np.array([10.0, 20.0, 20.0, 30.0])
    assert get_closest(arr, 20.0) == 1
    assert get_closest(arr, 29.0) == 3


def test_get_closest_empty_array_raises():
    with pytest.raises(ValueError):
        get_closest(np.array([]), 5.0)


def test_get_speed_from_arrival_time_positive_duration():
    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=100)
    lons = np.array([0.0, 1.0])
    lats = np.array([0.0, 0.0])

    with patch(
        "WeatherRoutingTool.algorithms.data_utils.RouteParams.get_per_waypoint_coords",
        return_value={"dist": np.array([1000.0]) * u.meter},
    ):
        speed = get_speed_from_arrival_time(lons, lats, t0, t1)

    assert isinstance(speed, u.Quantity)
    assert speed.unit == u.meter / u.second
    assert np.isclose(speed.value, 10.0)


def test_get_speed_from_arrival_time_zero_duration_raises():
    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    lons = np.array([0.0, 1.0])
    lats = np.array([0.0, 0.0])

    with patch(
        "WeatherRoutingTool.algorithms.data_utils.RouteParams.get_per_waypoint_coords",
        return_value={"dist": np.array([1000.0]) * u.meter},
    ), pytest.raises(ValueError, match="arrival_time must be after departure_time"):
        get_speed_from_arrival_time(lons, lats, t0, t0)


def test_get_speed_from_arrival_time_negative_duration_raises():
    t0 = datetime(2026, 6, 1, 1, 0, tzinfo=timezone.utc)
    t1 = t0 - timedelta(minutes=10)
    lons = np.array([0.0, 1.0])
    lats = np.array([0.0, 0.0])

    with patch(
        "WeatherRoutingTool.algorithms.data_utils.RouteParams.get_per_waypoint_coords",
        return_value={"dist": np.array([1000.0]) * u.meter},
    ), pytest.raises(ValueError, match="arrival_time must be after departure_time"):
        get_speed_from_arrival_time(lons, lats, t0, t1)
