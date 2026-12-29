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


@pytest.mark.parametrize(
    "lat1,lon1,lat2,lon2,coord_res",
    [
        (10.0, 20.0, 11.0, 21.5, 0.3),
        (10.0, 20.0, 11.0, 21.0, 0.5),
    ],
)
def test_fake_weather_coordinates_within_map_bounds(lat1, lon1, lat2, lon2, coord_res):
    fw = FakeWeather(time=datetime(2025, 1, 1), hours=6, time_res=3, coord_res=coord_res)
    fw.set_map_size(Map(lat1=lat1, lon1=lon1, lat2=lat2, lon2=lon2))
    fw.read_dataset()

    lats = fw.ds["latitude"].values
    lons = fw.ds["longitude"].values

    assert lats[0] == pytest.approx(lat1)
    assert lats[-1] == pytest.approx(lat2)
    assert lons[0] == pytest.approx(lon1)
    assert lons[-1] == pytest.approx(lon2)
    assert np.all((lats >= lat1) & (lats <= lat2))
    assert np.all((lons >= lon1) & (lons <= lon2))
    assert np.all(np.diff(lats) <= coord_res + 1e-12)
    assert np.all(np.diff(lons) <= coord_res + 1e-12)
