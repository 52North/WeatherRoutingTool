import numpy as np
import pytest
import xarray as xr

from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError
from WeatherRoutingTool.weather import WeatherCond, WeatherCondEnvAutomatic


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


def _make_time_ds(timestamps):
    return xr.Dataset(coords={'time': np.array(timestamps, dtype='datetime64[ns]'),
                              'latitude': [54.0, 55.0],
                              'longitude': [6.0, 7.0]})


def _aligned_datasets():
    wave = _make_time_ds(['2026-01-01T00:00', '2026-01-01T03:00', '2026-01-01T06:00'])
    gfs = _make_time_ds(['2026-01-01T00:00', '2026-01-01T03:00', '2026-01-01T06:00'])
    # CMEMS physics (PT1H-m) is centered on :30 and buffered to N + 1 steps
    phys = _make_time_ds(['2025-12-31T23:30', '2026-01-01T02:30', '2026-01-01T05:30', '2026-01-01T08:30'])
    # CMEMS currents (PT1H-i) is instantaneous on :00 and buffered to N + 1 steps
    curr = _make_time_ds(['2026-01-01T00:00', '2026-01-01T03:00', '2026-01-01T06:00', '2026-01-01T09:00'])
    return phys, wave, curr, gfs


def test_check_data_consistency_valid():
    phys, wave, curr, gfs = _aligned_datasets()
    weather = WeatherCondEnvAutomatic(None, None, None)

    weather.check_data_consistency(phys, wave, curr, gfs)


def test_check_data_consistency_misaligned_gfs():
    phys, wave, curr, _ = _aligned_datasets()
    bad_gfs = _make_time_ds(['2026-02-01T00:00', '2026-02-01T03:00', '2026-02-01T06:00'])
    weather = WeatherCondEnvAutomatic(None, None, None)

    with pytest.raises(WRTEnvironmentalDataError, match='GFS timestamps do not match'):
        weather.check_data_consistency(phys, wave, curr, bad_gfs)


def test_check_data_consistency_misaligned_phys():
    _, wave, curr, gfs = _aligned_datasets()
    bad_phys = _make_time_ds(['2026-01-01T00:00', '2026-01-01T03:00', '2026-01-01T06:00', '2026-01-01T09:00'])
    weather = WeatherCondEnvAutomatic(None, None, None)

    with pytest.raises(WRTEnvironmentalDataError, match='CMEMS physics timestamps do not match'):
        weather.check_data_consistency(bad_phys, wave, curr, gfs)


def test_check_data_consistency_misaligned_curr():
    phys, wave, _, gfs = _aligned_datasets()
    bad_curr = _make_time_ds(['2025-12-31T23:30', '2026-01-01T02:30', '2026-01-01T05:30', '2026-01-01T08:30'])
    weather = WeatherCondEnvAutomatic(None, None, None)

    with pytest.raises(WRTEnvironmentalDataError, match='CMEMS currents timestamps do not match'):
        weather.check_data_consistency(phys, wave, bad_curr, gfs)


def test_check_data_consistency_mismatched_lengths():
    phys, wave, curr, gfs = _aligned_datasets()
    weather = WeatherCondEnvAutomatic(None, None, None)

    short_phys = _make_time_ds(['2025-12-31T23:30', '2026-01-01T02:30', '2026-01-01T05:30'])
    with pytest.raises(WRTEnvironmentalDataError, match='CMEMS physics must contain 1 more time step'):
        weather.check_data_consistency(short_phys, wave, curr, gfs)

    short_curr = _make_time_ds(['2026-01-01T00:00', '2026-01-01T03:00', '2026-01-01T06:00'])
    with pytest.raises(WRTEnvironmentalDataError, match='CMEMS currents must contain 1 more time step'):
        weather.check_data_consistency(phys, wave, short_curr, gfs)

    short_gfs = _make_time_ds(['2026-01-01T00:00', '2026-01-01T03:00'])
    with pytest.raises(WRTEnvironmentalDataError, match='GFS and CMEMS wave must contain the same number'):
        weather.check_data_consistency(phys, wave, curr, short_gfs)
