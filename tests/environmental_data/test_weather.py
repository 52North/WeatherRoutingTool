from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import maridatadownloader
from WeatherRoutingTool.environmental_data.combinator import combine_datasets, harmonise
from WeatherRoutingTool.environmental_data.downloads import (REFERENCE_SOURCES, SOURCES, WEATHER_SOURCES,
                                                             DownloadSource, reference_source, select_sources,
                                                             sources_mapping)
from WeatherRoutingTool.utils.errors import WRTAPIError, WRTConfigError, WRTEnvironmentalDataError
from WeatherRoutingTool.utils.maps import Map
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
# combination of datasets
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

    ds = combine_datasets(datasets, 'cmems_wave')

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
    Test whether missing reference source raises WRTAPIError
    """
    del provider_datasets['cmems_wave']
    with pytest.raises(WRTAPIError):
        combine_datasets(provider_datasets, 'cmems_wave')


def test_harmonise_converts_coordinates(provider_datasets):
    """
    Test whether GFS-style dataset is correctly harmonised to WRT standards.

    Test whether:
      - lat and lon -> latitude and longitude
      - longitudes in range [-180°, 180°]
      - decending latitudes -> ascending latitudes
    """
    ds = harmonise(provider_datasets['gfs'])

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
    ds = harmonise(ds)

    assert float(ds['VHM0'].mean()) == pytest.approx(1.0)


@pytest.mark.parametrize("fill_attr", ['_FillValue', 'missing_value'])
def test_harmonise_masks_fill_value_of_packed_data(fill_attr):
    """Test that the fill value of packed integer data becomes NaN and is not scaled like a value."""
    ds = xr.Dataset({'VHM0': (('latitude', 'longitude'), np.array([[100, -32767]], dtype='int16'),
                              {'scale_factor': 0.01, 'add_offset': 0.0, fill_attr: np.int16(-32767)})},
                    coords={'latitude': [50.0], 'longitude': [0.0, 1.0]})
    values = harmonise(ds)['VHM0'].values
    assert values[0, 0] == pytest.approx(1.0)
    assert np.isnan(values[0, 1])


def test_harmonise_rejects_packed_data_without_fill_value():
    """Test that packed integer data without fill value is rejected instead of scaling its fill value."""
    ds = xr.Dataset({'VHM0': (('latitude', 'longitude'), np.array([[100, -32767]], dtype='int16'),
                              {'scale_factor': 0.01, 'add_offset': 0.0})},
                    coords={'latitude': [50.0], 'longitude': [0.0, 1.0]})
    with pytest.raises(WRTEnvironmentalDataError, match="no '_FillValue' or 'missing_value'"):
        harmonise(ds)


# ---------------------------------------------------------------------------------------------------------------------
# download sources
# ---------------------------------------------------------------------------------------------------------------------
def test_select_sources():
    """Test that a selection gives the variables of every source and leaves the source definitions untouched."""
    selected = select_sources({'cmems_wave': ['VHM0'], 'gfs': None})
    assert selected == {'cmems_wave': ['VHM0'], 'gfs': list(SOURCES['gfs'].variables)}
    assert select_sources(['gfs']) == {'gfs': list(SOURCES['gfs'].variables)}
    assert list(select_sources(None)) == list(WEATHER_SOURCES)
    assert SOURCES['cmems_wave'].variables == ('VMDR', 'VHM0', 'VTPK')


@pytest.mark.parametrize("selection", [{'unknown': None}, {'cmems_wave': ['not_a_variable']}, ['etopo'], []])
def test_select_sources_invalid(selection):
    with pytest.raises(WRTEnvironmentalDataError):
        select_sources(selection)


@pytest.mark.parametrize("names,reference", [
    (WEATHER_SOURCES, 'cmems_wave'),
    (['gfs', 'cmems_physics'], 'cmems_physics'),
    (['cmems_physics', 'gfs'], 'cmems_physics'),
    (['gfs', 'cmems_physics', 'cmems_current'], 'cmems_current'),
    (['gfs'], 'gfs'),
])
def test_reference_source_follows_priority(names, reference):
    """Test that the reference grid is chosen by the fixed priority, independent of the order of the selection."""
    assert reference_source(names) == reference


def test_reference_source_covers_weather_sources():
    """Test that every weather source can be the reference, and that a selection without one is rejected."""
    assert set(REFERENCE_SOURCES) == set(WEATHER_SOURCES)
    with pytest.raises(WRTEnvironmentalDataError, match='reference grid'):
        reference_source(['etopo'])


def test_subset_applies_step_bracketing_and_extra(monkeypatch):
    """
    Test that the subset of a source requests the time range with the step of the time resolution, includes the
    grid points beyond the bounds (bracketing) and fills the extra argument; static sources have no time.
    """
    # capture the arguments instead of building a real BoxSubset
    monkeypatch.setattr(maridatadownloader, 'BoxSubset', lambda **kwargs: kwargs)
    start, end = datetime(2025, 1, 1, 0), datetime(2025, 1, 1, 12)
    bbox = Map(50, 0, 52, 2)

    subset_phys = SOURCES['cmems_physics'].subset(bbox, start, end, timedelta(hours=3))
    assert subset_phys['time'] == slice('2025-01-01T00:00:00', '2025-01-01T12:00:00', 3)
    assert subset_phys['latitude'] == slice(50, 52)
    assert subset_phys['bracket'] is True
    assert 'extra' not in subset_phys

    subset_gfs = SOURCES['gfs'].subset(bbox, start, end, timedelta(hours=6))
    assert subset_gfs['time'] == slice('2025-01-01T00:00:00', '2025-01-01T12:00:00', 2)
    assert subset_gfs['extra'] == {'height_above_ground': 10}

    subset_depth = SOURCES['etopo'].subset(bbox)
    assert 'time' not in subset_depth
    with pytest.raises(WRTEnvironmentalDataError, match='needs a time range'):
        SOURCES['gfs'].subset(bbox)


def test_subset_covers_time_range_of_offset_grid():
    """
    Test that the subset of an hourly source covers the requested time range with the step of the time resolution
    if its time grid is offset from full hours (e.g. hourly means at :30): from the grid point before the start to a
    point beyond the end.
    """
    times = pd.date_range('2024-12-31T18:30', '2025-01-01T20:30', freq='h')
    ds = xr.Dataset({'thetao': (('time', 'latitude', 'longitude'), np.zeros((len(times), 3, 3)))},
                    coords={'time': times, 'latitude': [50.0, 51.0, 52.0], 'longitude': [0.0, 1.0, 2.0]})
    subset = SOURCES['cmems_physics'].subset(Map(50, 0, 52, 2), datetime(2025, 1, 1, 0), datetime(2025, 1, 1, 12),
                                             timedelta(hours=3))
    result = subset.apply(ds)
    expected = pd.to_datetime(['2024-12-31T23:30', '2025-01-01T02:30', '2025-01-01T05:30', '2025-01-01T08:30',
                               '2025-01-01T11:30', '2025-01-01T14:30'])
    np.testing.assert_array_equal(result.time.values, expected)


@pytest.mark.parametrize("hours,steps", [
    (3, {'gfs': 1, 'cmems_wave': 1, 'cmems_physics': 3, 'cmems_current': 3, 'etopo': None}),
    (6, {'gfs': 2, 'cmems_wave': 2, 'cmems_physics': 6, 'cmems_current': 6, 'etopo': None}),
    (None, {'gfs': None, 'cmems_wave': None, 'cmems_physics': None, 'cmems_current': None, 'etopo': None}),
])
def test_time_step_follows_time_resolution(hours, steps):
    """
    Test that the step of the time slice is the time resolution divided by the time step of the source (from the
    metadata of maridatadownloader); static sources get every time.
    """
    time_res = None if hours is None else timedelta(hours=hours)
    assert {name: source.time_step(time_res) for name, source in SOURCES.items()} == steps


@pytest.mark.parametrize("hours", [4, 1, 0.5])
def test_time_step_rejects_time_resolution_that_does_not_fit(hours):
    """Test that a time resolution that is not a multiple of the time step of the source is rejected."""
    with pytest.raises(WRTConfigError, match="not a multiple of the time step"):
        SOURCES['cmems_wave'].time_step(timedelta(hours=hours))


def test_native_step_of_source_without_metadata(caplog):
    """Test that a dataset without metadata in maridatadownloader has no time step, so every time is requested."""
    source = DownloadSource('cmems_physics', 'cmems', {'dataset_id': 'not_described'})
    assert source.native_step is None
    assert source.time_step(timedelta(hours=3)) is None
    assert "No time step known for source 'cmems_physics'" in caplog.text


def test_native_step_rejects_different_time_steps(monkeypatch):
    """Test that a source whose variables have different time steps is rejected."""
    from maridatadownloader import Axis, VariableInfo

    class _Downloader:
        def describe(self):
            return {name: VariableInfo(name, axes={'time': Axis(step=timedelta(hours=hours))})
                    for name, hours in (('thetao', 1), ('so', 3))}

    monkeypatch.setattr(maridatadownloader, 'get_downloader', lambda name, **kwargs: _Downloader())
    with pytest.raises(WRTEnvironmentalDataError, match="different time steps"):
        DownloadSource('cmems_physics', 'cmems').native_step


def test_fetch_uses_downloader(monkeypatch):
    """
    Test that a source creates its downloader with its arguments and the credentials from the environment, and
    requests the given variables with its subset.
    """
    created = {}

    class FakeDownloader:
        def get_xarray_dataset(self, parameters, subset):
            created['parameters'] = parameters
            created['subset'] = subset
            return xr.Dataset()

    def get_downloader(name, **kwargs):
        created['name'], created['kwargs'] = name, kwargs
        return FakeDownloader()

    monkeypatch.setattr(maridatadownloader, 'get_downloader', get_downloader)
    monkeypatch.setattr(maridatadownloader, 'BoxSubset', lambda **kwargs: kwargs)
    monkeypatch.setenv('CMEMS_USERNAME', 'user')
    monkeypatch.setenv('CMEMS_PASSWORD', 'secret')

    SOURCES['cmems_wave'].fetch(Map(50, 0, 52, 2), datetime(2025, 1, 1), datetime(2025, 1, 1, 6), ['VHM0'])
    assert created['name'] == 'cmems'
    assert created['kwargs'] == {'dataset_id': 'cmems_mod_glo_wav_anfc_0.083deg_PT3H-i', 'username': 'user',
                                 'password': 'secret'}
    assert created['parameters'] == ['VHM0']
    assert created['subset']['latitude'] == slice(50, 52)

    SOURCES['gfs'].fetch(Map(50, 0, 52, 2), datetime(2025, 1, 1), datetime(2025, 1, 1, 6))
    assert (created['name'], created['kwargs']) == ('gfs', {})
    assert created['parameters'] == list(SOURCES['gfs'].variables)


def test_sources_match_their_mappings():
    """
    Test that every source has a built-in mapping with the same name whose downloader and dataset id agree with the
    source, and that its default variables are part of the mapping.
    """
    combined = sources_mapping()
    for name, source in SOURCES.items():
        mapping = source.mapping()
        assert isinstance(source, DownloadSource)
        assert mapping.source == source.downloader, name
        assert mapping.dataset_id == source.downloader_kwargs.get('dataset_id'), name
        assert set(source.default_variables()) <= set(mapping.variables), name
        if name in WEATHER_SOURCES:
            assert set(mapping.variables) <= set(combined.variables), name
