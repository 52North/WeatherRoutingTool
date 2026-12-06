from datetime import datetime, timedelta

import numpy as np
import pytest
from astropy import units as u

from WeatherRoutingTool.algorithms.data_utils import (
    get_closest,
    get_speed_from_arrival_time,
)


@pytest.fixture
def sample_array():
    return np.array([10.0, 20.0, 30.0, 40.0])


@pytest.fixture
def meridian_route():
    lats = np.array([0.0, 1.0])
    lons = np.array([0.0, 0.0])
    departure = datetime(2025, 1, 1, 0, 0, 0)
    return lons, lats, departure


@pytest.mark.parametrize(
    "target, expected_idx",
    [
        (10.0, 0),
        (22.0, 1),
        (25.0, 1),  # tie resolves to smallest index
        (38.5, 3),
    ],
)
def test_get_closest(sample_array, target, expected_idx):
    assert get_closest(sample_array, target) == expected_idx


@pytest.mark.parametrize("hours", [1.0, 2.0, 5.0])
def test_get_speed_from_arrival_time(meridian_route, hours):
    lons, lats, departure = meridian_route
    arrival = departure + timedelta(hours=hours)

    speed = get_speed_from_arrival_time(lons, lats, departure, arrival)

    assert isinstance(speed, u.Quantity)
    assert speed.unit == u.meter / u.second
    # 1 degree of latitude at the equator is ~110.57 km
    expected_mps = 110574.388 / (hours * 3600.0)
    assert np.isclose(speed.value, expected_mps, rtol=1e-3)
