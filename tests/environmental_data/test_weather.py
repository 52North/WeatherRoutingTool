import os
import shutil
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import WeatherRoutingTool.environmental_data.combinator as combinator_module
from WeatherRoutingTool.ship.ship import ENVIRONMENT_VARIABLES
from WeatherRoutingTool.utils.errors import WRTAPIError
from WeatherRoutingTool.utils.maps import Map
from WeatherRoutingTool.environmental_data import WeatherCombinator, WeatherCommunicator
from WeatherRoutingTool.environmental_data.utils import get_theta_from_uv, get_u, get_v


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
@pytest.fixture
def provider_datasets():
    times_3h = pd.date_range('2025-01-01', periods=3, freq='3h')
    times_1h = pd.date_range('2025-01-01', periods=7, freq='1h')
    return {
        'cmems_wave': make_dataset('VHM0', 2.0, np.arange(50, 52.01, 0.5), np.arange(0, 2.01, 0.5), times_3h),
        'cmems_physics': make_dataset('thetao', 10.0, np.arange(50, 52.01, 0.25), np.arange(0, 2.01, 0.25), times_1h,
                                      units='degrees_C'),
        # GFS-like: lat descending, longitudes in [0, 360), short coordinate names
        'gfs': make_dataset('Temperature_surface', 280.0, np.arange(53, 49, -1.0), np.array([0.0, 1.0, 2.0, 359.0]),
                            times_3h, lat_name='lat', lon_name='lon', units='K'),
    }


def make_dataset(var, value, lat, lon, times, lat_name='latitude', lon_name='longitude', units='m'):
    data = np.full((len(times), len(lat), len(lon)), value, dtype=float)
    return xr.Dataset(
        {var: (['time', lat_name, lon_name], data, {'units': units})},
        coords={'time': times, lat_name: lat, lon_name: lon},
    )


def linear_field(offset, lat, lon, times, t0):
    """
    Field that is linear in time, latitude and longitude (in [-180, 180)). The time is counted in hours from ``t0``;
    datasets that are combined must use the same ``t0`` to describe the same field.
    """
    hours = np.asarray((pd.DatetimeIndex(times) - t0) / pd.Timedelta(hours=1))
    lon = (np.asarray(lon) + 180) % 360 - 180
    return offset + 0.5 * hours[:, None, None] + 1.0 * np.asarray(lat)[None, :, None] + 2.0 * lon[None, None, :]


def make_linear_dataset(var, offset, lat, lon, times, t0, lat_name='latitude', lon_name='longitude'):
    return xr.Dataset(
        {var: (['time', lat_name, lon_name], linear_field(offset, lat, lon, times, t0), {'units': 'm'})},
        coords={'time': times, lat_name: lat, lon_name: lon},
    )


def test_combine_datasets_uses_reference_grid():
    """
    Test whether:
       - resulting dataset uses the reference grid
       - other datasets are correctly interpolated to the reference grid

    All fields are linear in time, latitude and longitude, so linear interpolation must reproduce them exactly. The
    grids of the other providers are offset to the reference grid so that every value has to be interpolated.
    """
    ref_lat = np.arange(50, 52.01, 0.5)
    ref_lon = np.arange(0, 2.01, 0.5)
    ref_times = pd.date_range('2025-01-01', periods=3, freq='3h')
    t0 = ref_times[0]
    datasets = {
        'cmems_wave': make_linear_dataset('VHM0', 0.0, ref_lat, ref_lon, ref_times, t0),
        'cmems_physics': make_linear_dataset('thetao', 10.0, np.arange(49.8, 52.3, 0.3), np.arange(-0.1, 2.2, 0.3),
                                             pd.date_range(t0 - pd.Timedelta(minutes=30), periods=8, freq='1h'), t0),
        # GFS-like: lat descending, longitudes in [0, 360) crossing the 0° meridian, short coordinate names
        'gfs': make_linear_dataset('Temperature_surface', 280.0, np.arange(52.75, 49, -1.0),
                                   np.array([0.75, 1.75, 2.75, 359.75]), ref_times, t0, lat_name='lat',
                                   lon_name='lon'),
    }

    ds = WeatherCombinator().combine_datasets(datasets)

    np.testing.assert_array_equal(ds['latitude'], ref_lat)
    np.testing.assert_array_equal(ds['longitude'], ref_lon)
    np.testing.assert_array_equal(ds['time'], ref_times)
    assert set(ds.data_vars) == {'VHM0', 'thetao', 'Temperature_surface'}
    for var, offset in (('VHM0', 0.0), ('thetao', 10.0), ('Temperature_surface', 280.0)):
        assert not ds[var].isnull().any(), f'{var} contains NaN'
        np.testing.assert_allclose(ds[var].transpose('time', 'latitude', 'longitude'),
                                   linear_field(offset, ref_lat, ref_lon, ref_times, t0), rtol=1e-10, atol=1e-8)


def test_combine_datasets_missing_reference(provider_datasets):
    """
    Test whether missing reference provider raises WRTAPIError
    """
    del provider_datasets['cmems_wave']
    with pytest.raises(WRTAPIError):
        WeatherCombinator().combine_datasets(provider_datasets)


def test_harmonise_converts_coordinates(provider_datasets):
    """
    Test whether GFS-style dataset is correctly harmonised to WRT standards.

    Test whether:
      - lat and lon -> latitude and longitude
      - longitudes in range [-180°, 180°]
      - decending latitudes -> ascending latitudes
    """
    ds = WeatherCombinator._harmonise(provider_datasets['gfs'])

    assert 'latitude' in ds.coords and 'longitude' in ds.coords
    np.testing.assert_array_equal(ds['longitude'], [-1.0, 0.0, 1.0, 2.0])
    assert (np.diff(ds['latitude']) > 0).all()


def test_harmonise_applies_scaling():
    """
    Test whether variable scaling is correctly applied to harmonised datasets.
    """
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
    """
    Test wheather WeatherCombinator_build_subset correctly applies time buffers and fills the extra argument.

    """
    # capture the arguments instead of building a real BoxSubset
    monkeypatch.setattr(combinator_module, 'BoxSubset', lambda **kwargs: kwargs)
    start, end = datetime(2025, 1, 1, 0), datetime(2025, 1, 1, 12)
    bbox = Map(50, 0, 52, 2)

    subset_phys = WeatherCombinator._build_subset(WeatherCombinator.PROVIDERS['cmems_physics'], start, end, bbox)
    assert subset_phys['time'] == slice('2024-12-31T23:30:00', '2025-01-01T15:00:00', 3)
    assert subset_phys['latitude'] == slice(50, 52)
    assert 'extra' not in subset_phys

    subset_gfs = WeatherCombinator._build_subset(WeatherCombinator.PROVIDERS['gfs'], start, end, bbox)
    assert subset_gfs['time'] == slice('2025-01-01T00:00:00', '2025-01-01T12:00:00', None)
    assert subset_gfs['extra'] == {'height_above_ground': 10}


def test_combine_downloads_all_providers(monkeypatch, provider_datasets):
    """
      Test whether:
        - WeatherCombinator.combine calls the function 'WeatherCombinator._fetch' only once for every provider
        - all requested parameters are added to the final dataset

    """
    provider_datasets['cmems_current'] = make_dataset('utotal', 0.5, np.arange(50, 52.01, 0.25),
                                                      np.arange(0, 2.01, 0.25),
                                                      pd.date_range('2025-01-01', periods=7, freq='1h'))
    requested = []

    def fake_fetch(self, spec, time_start, time_end, bbox):
        """
        Add provider name to requested, if function is called with corresponding specification.
        Returns provider specification.

        :param spec: provider definition/specification
        :type spec: dict
        :param time_start: start time
        :type time_start: pd.Timestamp
        :param time_end: end time
        :type time_end: pd.Timestamp
        :param bbox: map
        :type bbox: Map
        :return: provider specification for provider with 'name'
        """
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
    """
    Test that fake weather data is written with its mapping and provided as canonical variables.
    """
    file_path = tmp_path / 'fake_weather.nc'
    wt = WeatherCommunicator('fake', file_path, datetime(2025, 1, 1, 0), 12, 3, Map(50, 0, 51, 1),
                             var_dict={'VHM0': 1.5, 'Temperature_surface': 283.15})

    assert file_path.exists()
    assert (tmp_path / 'fake_weather.mapping.yaml').exists()
    assert (tmp_path / 'fake_weather_reduced.nc').exists()
    assert len(wt.ds['time']) == wt.time_steps + 1
    assert set(wt.ds.data_vars) == set(ENVIRONMENT_VARIABLES)
    assert float(wt.ds['sea_surface_wave_significant_height'].mean()) == pytest.approx(1.5)
    assert float(wt.ds['surface_temperature'].mean()) == pytest.approx(10.0, abs=1e-4)  # K -> °C
    assert wt.ds['sea_surface_wave_significant_height'].dims == ('time', 'latitude', 'longitude')


def test_communicator_from_file(tmp_path):
    """
    Test that a file written by the WRT is read again with the mapping next to it (no legacy fallback).
    """
    file_path = tmp_path / 'weather.nc'
    WeatherCommunicator('fake', file_path, datetime(2025, 1, 1, 0), 12, 3, Map(50, 0, 51, 1))

    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        wt = WeatherCommunicator('from_file', file_path, datetime(2025, 1, 1, 0), 12, 3, Map(50, 0, 51, 1))
    assert set(wt.ds.data_vars) == set(ENVIRONMENT_VARIABLES)


def test_communicator_from_file_without_mapping(data_dir, tmp_path):
    """
    Test that a weather file in the former WRT layout without a mapping is read with the deprecated fallback.
    """
    file_path = shutil.copy(os.path.join(data_dir, 'tests_weather_data.nc'), tmp_path)  # without the mapping
    with pytest.warns(DeprecationWarning, match='deprecated mapping'):
        wt = WeatherCommunicator('from_file', file_path, datetime(2025, 4, 1, 12), 12, 3, Map(38, 2, 40, 10))
    assert set(wt.ds.data_vars) == set(ENVIRONMENT_VARIABLES)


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
    assert (tmp_path / 'weather.mapping.yaml').exists()
    # only the variables of the requested providers (thetao of cmems_physics is dropped)
    assert set(wt.ds.data_vars) == {'sea_surface_wave_significant_height', 'surface_temperature'}
    assert float(wt.ds['surface_temperature'].mean()) == pytest.approx(280.0 - 273.15, abs=1e-4)


def test_combinator_mapping():
    """
    Test that every provider of the combinator has a built-in mapping with the same name.
    """
    mapping = WeatherCombinator.mapping()
    for name, spec in WeatherCombinator.PROVIDERS.items():
        provider_mapping = WeatherCombinator.mapping([name])
        assert set(spec['variables']) <= set(provider_mapping.variables), name
        assert set(provider_mapping.variables) <= set(mapping.variables)


@pytest.mark.parametrize("data_mode", ['skip', 'unknown'])
def test_communicator_unknown_mode(tmp_path, data_mode):
    with pytest.raises(WRTAPIError):
        WeatherCommunicator(data_mode, tmp_path / 'weather.nc', datetime(2025, 1, 1), 12, 3, Map(50, 0, 51, 1))


def test_communicator_time_resolution_too_small(tmp_path):
    with pytest.raises(WRTAPIError):
        WeatherCommunicator('fake', tmp_path / 'weather.nc', datetime(2025, 1, 1), 12, 1, Map(50, 0, 51, 1))
