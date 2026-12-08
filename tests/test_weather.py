from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import WeatherRoutingTool.weather.combinator as combinator_module
from WeatherRoutingTool.utils.errors import WRTAPIError
from WeatherRoutingTool.utils.maps import Map
from WeatherRoutingTool.weather import WeatherCombinator, WeatherCommunicator
from WeatherRoutingTool.weather.utils import get_theta_from_uv, get_u, get_v


@pytest.mark.parametrize("u,v,theta_res", [(-1, -1, 45), (1, -1, 315), (1, 1, 225), (-1, 1, 135)])
def test_theta_from_uv(u, v, theta_res):
    theta_test = get_theta_from_uv(u, v)

    assert theta_test == pytest.approx(theta_res)


# wind components (u, v) = (+-1, +-1) correspond to a wind speed of sqrt(2)
@pytest.mark.parametrize("theta,windspeed,u_res",
                         [(45, np.sqrt(2), -1), (315, np.sqrt(2), 1), (225, np.sqrt(2), 1), (135, np.sqrt(2), -1)])
def test_get_u(theta, windspeed, u_res):
    u_test = get_u(theta, windspeed)

    assert u_test == pytest.approx(u_res)


@pytest.mark.parametrize("theta,windspeed,v_res",
                         [(45, np.sqrt(2), -1), (315, np.sqrt(2), -1), (225, np.sqrt(2), 1), (135, np.sqrt(2), 1)])
def test_get_v(theta, windspeed, v_res):
    v_test = get_v(theta, windspeed)

    assert v_test == pytest.approx(v_res)


# ---------------------------------------------------------------------------------------------------------------------
# WeatherCombinator
# ---------------------------------------------------------------------------------------------------------------------
def make_dataset(var, value, lat, lon, times, lat_name='latitude', lon_name='longitude'):
    data = np.full((len(times), len(lat), len(lon)), value, dtype=float)
    return xr.Dataset(
        {var: (['time', lat_name, lon_name], data, {'units': 'm'})},
        coords={'time': times, lat_name: lat, lon_name: lon},
    )


@pytest.fixture
def provider_datasets():
    times_3h = pd.date_range('2025-01-01', periods=3, freq='3h')
    times_1h = pd.date_range('2025-01-01', periods=7, freq='1h')
    return {
        'cmems_wave': make_dataset('VHM0', 2.0, np.arange(50, 52.01, 0.5), np.arange(0, 2.01, 0.5), times_3h),
        'cmems_phys': make_dataset('thetao', 10.0, np.arange(50, 52.01, 0.25), np.arange(0, 2.01, 0.25), times_1h),
        # GFS-like: lat descending, longitudes in [0, 360), short coordinate names
        'gfs': make_dataset('Temperature_surface', 280.0, np.arange(53, 49, -1.0), np.array([0.0, 1.0, 2.0, 359.0]),
                            times_3h, lat_name='lat', lon_name='lon'),
    }


def test_combine_datasets_uses_reference_grid(provider_datasets):
    ds = WeatherCombinator().combine_datasets(provider_datasets)

    ref = provider_datasets['cmems_wave']
    np.testing.assert_array_equal(ds['latitude'], ref['latitude'])
    np.testing.assert_array_equal(ds['longitude'], ref['longitude'])
    np.testing.assert_array_equal(ds['time'], ref['time'])
    assert set(ds.data_vars) == {'VHM0', 'thetao', 'Temperature_surface'}
    assert float(ds['thetao'].mean()) == pytest.approx(10.0)
    assert float(ds['Temperature_surface'].mean()) == pytest.approx(280.0)


def test_combine_datasets_missing_reference(provider_datasets):
    del provider_datasets['cmems_wave']
    with pytest.raises(WRTAPIError):
        WeatherCombinator().combine_datasets(provider_datasets)


def test_harmonise_converts_coordinates(provider_datasets):
    ds = WeatherCombinator._harmonise(provider_datasets['gfs'])

    assert 'latitude' in ds.coords and 'longitude' in ds.coords
    np.testing.assert_array_equal(ds['longitude'], [-1.0, 0.0, 1.0, 2.0])
    assert (np.diff(ds['latitude']) > 0).all()


def test_harmonise_applies_scaling():
    ds = make_dataset('VHM0', 100, np.array([50.0, 51.0]), np.array([0.0, 1.0]),
                      pd.date_range('2025-01-01', periods=2, freq='3h'))
    ds['VHM0'].attrs['scale_factor'] = 0.01
    ds = WeatherCombinator._harmonise(ds)

    assert float(ds['VHM0'].mean()) == pytest.approx(1.0)


def test_resolve_providers_selects_variables():
    specs = WeatherCombinator()._resolve_providers({'cmems_wave': ['VHM0'], 'gfs': None})

    assert specs['cmems_wave']['variables'] == ['VHM0']
    assert specs['gfs']['variables'] == WeatherCombinator.PROVIDERS['gfs']['variables']
    # class-level definitions stay untouched
    assert WeatherCombinator.PROVIDERS['cmems_wave']['variables'] == ['VMDR', 'VHM0', 'VTPK']


@pytest.mark.parametrize("providers", [{'unknown': None}, {'cmems_wave': ['not_a_variable']}, {'gfs': None}])
def test_resolve_providers_invalid(providers):
    with pytest.raises(WRTAPIError):
        WeatherCombinator()._resolve_providers(providers)


def test_build_subset_applies_buffer_and_extra(monkeypatch):
    # capture the arguments instead of building a real BoxSubset
    monkeypatch.setattr(combinator_module, 'BoxSubset', lambda **kwargs: kwargs)
    start, end = datetime(2025, 1, 1, 0), datetime(2025, 1, 1, 12)
    bbox = Map(50, 0, 52, 2)

    subset_phys = WeatherCombinator._build_subset(WeatherCombinator.PROVIDERS['cmems_phys'], start, end, bbox)
    assert subset_phys['time'] == slice('2024-12-31T23:30:00', '2025-01-01T15:00:00', 3)
    assert subset_phys['latitude'] == slice(50, 52)
    assert 'extra' not in subset_phys

    subset_gfs = WeatherCombinator._build_subset(WeatherCombinator.PROVIDERS['gfs'], start, end, bbox)
    assert subset_gfs['time'] == slice('2025-01-01T00:00:00', '2025-01-01T12:00:00', None)
    assert subset_gfs['extra'] == {'height_above_ground': 10}


def test_combine_downloads_all_providers(monkeypatch, provider_datasets):
    provider_datasets['cmems_curr'] = make_dataset('utotal', 0.5, np.arange(50, 52.01, 0.25),
                                                   np.arange(0, 2.01, 0.25),
                                                   pd.date_range('2025-01-01', periods=7, freq='1h'))
    requested = []

    def fake_fetch(self, spec, time_start, time_end, bbox):
        name = next(n for n, s in WeatherCombinator.PROVIDERS.items() if s['downloader'] == spec['downloader']
                    and s.get('dataset_id') == spec.get('dataset_id'))
        requested.append(name)
        return provider_datasets[name]

    monkeypatch.setattr(WeatherCombinator, '_fetch', fake_fetch)
    ds = WeatherCombinator().combine(datetime(2025, 1, 1), datetime(2025, 1, 1, 6), Map(50, 0, 52, 2))

    assert sorted(requested) == sorted(WeatherCombinator.PROVIDERS)
    assert {'VHM0', 'thetao', 'utotal', 'Temperature_surface'} <= set(ds.data_vars)


# ---------------------------------------------------------------------------------------------------------------------
# WeatherCommunicator
# ---------------------------------------------------------------------------------------------------------------------
def test_communicator_fake_writes_and_reads_file(tmp_path):
    file_path = tmp_path / 'fake_weather.nc'
    wt = WeatherCommunicator('fake', file_path, datetime(2025, 1, 1, 0), 12, 3, Map(50, 0, 51, 1),
                             var_dict={'VHM0': 1.5})

    assert file_path.exists()
    assert (tmp_path / 'fake_weather_reduced.nc').exists()
    assert len(wt.ds['time']) == wt.time_steps + 1
    assert float(wt.ds['VHM0'].mean()) == pytest.approx(1.5)


def test_communicator_from_file(tmp_path):
    file_path = tmp_path / 'weather.nc'
    WeatherCommunicator('fake', file_path, datetime(2025, 1, 1, 0), 12, 3, Map(50, 0, 51, 1))

    wt = WeatherCommunicator('from_file', file_path, datetime(2025, 1, 1, 0), 12, 3, Map(50, 0, 51, 1))
    assert 'VHM0' in wt.ds


def test_communicator_automatic_uses_combinator(monkeypatch, tmp_path, provider_datasets):
    calls = {}

    def fake_combine(self, time_start, time_end, bbox, providers=None):
        calls['bbox'] = bbox
        calls['providers'] = providers
        return self.combine_datasets(provider_datasets)

    monkeypatch.setattr(WeatherCombinator, 'combine', fake_combine)
    file_path = tmp_path / 'weather.nc'
    wt = WeatherCommunicator('automatic', file_path, datetime(2025, 1, 1, 0), 6, 3, Map(50, 0, 52, 2),
                             providers={'cmems_wave': None, 'gfs': None})

    assert file_path.exists()
    assert calls['bbox'].get_var_tuple() == (49, 53, -1, 3)  # map widened by 1°
    assert calls['providers'] == {'cmems_wave': None, 'gfs': None}
    assert 'VHM0' in wt.ds


@pytest.mark.parametrize("data_mode", ['skip', 'unknown'])
def test_communicator_unknown_mode(tmp_path, data_mode):
    with pytest.raises(WRTAPIError):
        WeatherCommunicator(data_mode, tmp_path / 'weather.nc', datetime(2025, 1, 1), 12, 3, Map(50, 0, 51, 1))


def test_communicator_time_resolution_too_small(tmp_path):
    with pytest.raises(WRTAPIError):
        WeatherCommunicator('fake', tmp_path / 'weather.nc', datetime(2025, 1, 1), 12, 1, Map(50, 0, 51, 1))
