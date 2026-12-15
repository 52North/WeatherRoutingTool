from datetime import datetime

import numpy as np
import pytest

from WeatherRoutingTool.utils.maps import Map
from WeatherRoutingTool.weather import FakeWeather, WeatherCond

@pytest.mark.parametrize("u,v,theta_res", [(-1, -1, 45), (1, -1, 315), (1, 1, 225), (-1, 1, 135)])
def test_theta_from_uv(u, v, theta_res):
    theta_test = WeatherCond.get_theta_from_uv(u, v)

    assert theta_test == pytest.approx(theta_res)


# wind components (u, v) = (+-1, +-1) correspond to a wind speed of sqrt(2)
@pytest.mark.parametrize("theta,windspeed,u_res",
                         [(45, np.sqrt(2), -1), (315, np.sqrt(2), 1), (225, np.sqrt(2), 1), (135, np.sqrt(2), -1)])
def test_get_u(theta, windspeed, u_res):
    u_test = WeatherCond.get_u(theta, windspeed)

    assert u_test == pytest.approx(u_res)


@pytest.mark.parametrize("theta,windspeed,v_res",
                         [(45, np.sqrt(2), -1), (315, np.sqrt(2), -1), (225, np.sqrt(2), 1), (135, np.sqrt(2), 1)])
def test_get_v(theta, windspeed, v_res):
    v_test = WeatherCond.get_v(theta, windspeed)

    assert v_test == pytest.approx(v_res)


def test_fake_weather_coordinates_respect_map_bounds():
    weather = FakeWeather(
        time=datetime(2024, 1, 1),
        hours=6,
        time_res=3,
        coord_res=0.3
    )

    weather.set_map_size(Map(10, 20, 11, 21))
    weather.read_dataset()

    latitudes = weather.ds.latitude.values
    longitudes = weather.ds.longitude.values

    # Check latitude boundaries
    assert latitudes.min() == pytest.approx(10)
    assert latitudes.max() == pytest.approx(11)

    # Check longitude boundaries
    assert longitudes.min() == pytest.approx(20)
    assert longitudes.max() == pytest.approx(21)

    # Check coordinate spacing
    assert np.all(np.diff(latitudes) <= 0.3 + 1e-9)
    assert np.all(np.diff(longitudes) <= 0.3 + 1e-9)