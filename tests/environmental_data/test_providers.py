import json
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from importlib.metadata import EntryPoint

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import WeatherRoutingTool.environmental_data.providers as providers_module
from WeatherRoutingTool.environmental_data.downloads import SOURCES, WEATHER_SOURCES, DownloadSource
import WeatherRoutingTool.utils.plugins as plugins_module
from WeatherRoutingTool.environmental_data.fake import FakeWeatherGenerator
from WeatherRoutingTool.environmental_data.files import open_environmental_file
from WeatherRoutingTool.environmental_data.interface import (Coverage, EnvironmentalDataConfig,
                                                             EnvironmentalDataProvider, VariableRequest)
from WeatherRoutingTool.environmental_data.mapping import mapping_path_for_file
from WeatherRoutingTool.environmental_data.normaliser import validate
from WeatherRoutingTool.environmental_data.catalogue import variable_catalogue
from WeatherRoutingTool.environmental_data.providers import (DOWNLOAD_SETTINGS_ATTR, DownloadProvider, FileProvider,
                                                             SyntheticProvider, forecast_time_range, get_provider,
                                                             provider_from_config)
from WeatherRoutingTool.utils.errors import WRTConfigError, WRTEnvironmentalDataError
from WeatherRoutingTool.utils.maps import Map

# all weather variables of the catalogue (time-dependent), as contained in the test weather files
WEATHER_VARIABLES = [name for name, spec in variable_catalogue().items() if 'time' in spec.dims]

DATA = os.path.join(os.path.dirname(__file__), '..', 'data')
WEATHER_FILE = os.path.join(DATA, 'reduced_testdata_weather.nc')
DEPTH_FILE = os.path.join(DATA, 'reduced_testdata_depth.nc')


def _copy_with_mapping(path, directory):
    target = os.path.join(directory, os.path.basename(path))
    shutil.copy(path, target)
    shutil.copy(mapping_path_for_file(path), mapping_path_for_file(target))
    return target


def _record_download_settings(path, provider):
    """Write the download settings of ``provider`` into the weather file, as ``DownloadProvider`` does."""
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    ds.attrs[DOWNLOAD_SETTINGS_ATTR] = json.dumps(provider._download_settings())
    ds.to_netcdf(path)


def test_variable_request_canonicalises_alias():
    """
    Test that a request by alias is stored with the canonical name.
    """
    request = VariableRequest('water_depth', 'test')
    assert request.name == 'sea_floor_depth_below_geoid'
    assert request.requested_by == 'test'


def test_coverage_intersection_and_contains():
    """
    Test that a static coverage does not limit the time range of the intersection and that ``contains`` checks area
    and time.
    """
    weather = Coverage(50, 55, 0, 10, datetime(2025, 1, 1), datetime(2025, 1, 2))
    depth = Coverage(51, 56, -1, 9)
    both = weather.intersection(depth)
    assert both == Coverage(51, 55, 0, 9, datetime(2025, 1, 1), datetime(2025, 1, 2))
    times = np.array(['2025-01-01T12', '2025-01-03', '2025-01-01'], dtype='datetime64[ns]')
    inside = both.contains([52, 52, 50], [1, 1, 1], times)
    assert inside.tolist() == [True, False, False]
    assert depth.contains(52, 1, np.datetime64('2030-01-01'))


def test_coverage_covers():
    """
    Test that ``covers`` checks the area and the time range, and that static coverages are only compared by area.
    """
    weather = Coverage(50, 55, 0, 10, datetime(2025, 1, 1), datetime(2025, 1, 3))
    route = Coverage(51, 54, 1, 9, datetime(2025, 1, 1, 12), datetime(2025, 1, 2))
    assert weather.covers(route)
    assert not weather.covers(Coverage(51, 56, 1, 9, route.time_start, route.time_end))  # area
    assert not weather.covers(Coverage(51, 54, 1, 9, datetime(2024, 12, 31), route.time_end))  # time
    assert Coverage(50, 55, 0, 10).covers(route)  # static data covers every time range
    assert weather.covers(Coverage(51, 54, 1, 9))
    assert str(route) == 'lat 51…54, lon 1…9, time 2025-01-01 12:00…2025-01-02 00:00'


def test_forecast_time_range():
    """
    Test that the time range is widened by half a resolution step and rounded to the resolution.
    """
    start, end = forecast_time_range(datetime(2025, 4, 1, 10, 0), time_forecast=24, time_res=3)
    assert start == datetime(2025, 4, 1, 9)
    assert end == datetime(2025, 4, 2, 12)


def test_file_provider():
    """
    Test that the file provider offers the variables of both files and loads exactly the requested ones.
    """
    provider = FileProvider(WEATHER_FILE, DEPTH_FILE)
    assert {'sea_floor_depth_below_geoid', 'eastward_wind', 'sea_surface_wave_significant_height'} <= \
        provider.available_variables()
    assert provider.coverage('sea_floor_depth_below_geoid').time_start is None
    assert provider.coverage('eastward_wind').time_start == datetime(2023, 7, 20, 10)

    loaded = provider.load(['eastward_wind', 'northward_wind', 'sea_floor_depth_below_geoid'])
    assert [sorted(ds.data_vars) for ds in loaded] == [['eastward_wind', 'northward_wind'],
                                                       ['sea_floor_depth_below_geoid']]
    for ds in loaded:
        validate(ds, variable_catalogue())
        assert all(isinstance(ds[name].data, np.ndarray) for name in ds.data_vars)


def test_file_provider_errors():
    """
    Test the errors for missing files and unavailable variables.
    """
    with pytest.raises(WRTEnvironmentalDataError, match='at least one file'):
        FileProvider()
    with pytest.raises(WRTEnvironmentalDataError, match='do not exist'):
        FileProvider('does_not_exist.nc')
    with pytest.raises(WRTEnvironmentalDataError, match="not available from provider 'file'"):
        FileProvider(WEATHER_FILE).load(['sea_floor_depth_below_geoid'])


def test_download_provider_reads_existing_files(tmp_path, monkeypatch):
    """
    Test that existing files are read and nothing is downloaded.
    """
    def fail(*args, **kwargs):
        raise AssertionError('must not download')

    monkeypatch.setattr(DownloadProvider, '_download_weather', fail)
    monkeypatch.setattr(DownloadProvider, '_download_depth', fail)
    args = (Map(54, 13, 55, 14), datetime(2023, 7, 20, 10), datetime(2023, 7, 21, 13))
    weather_path = _copy_with_mapping(WEATHER_FILE, tmp_path)
    _record_download_settings(weather_path, DownloadProvider(None, 'depth.nc', *args))
    provider = DownloadProvider(weather_path, _copy_with_mapping(DEPTH_FILE, tmp_path), *args)
    assert 'sea_floor_depth_below_geoid' in provider.available_variables()
    loaded = provider.load(['sea_floor_depth_below_geoid', 'eastward_wind'])
    assert sorted(name for ds in loaded for name in ds.data_vars) == ['eastward_wind', 'sea_floor_depth_below_geoid']


def test_download_provider_downloads_missing_file(tmp_path, monkeypatch):
    """
    Test that a missing file is downloaded once, written with its mapping and then read; before the download, the
    variables and the coverage are derived from the mapping and the requested area and time range.
    """
    calls = []
    resolutions = set()

    def fetch(self, area, time_start=None, time_end=None, variables=None, time_res=None):
        # raw data of the source: the variables of the source from the fake data (same source names)
        calls.append((self.name, time_start, time_end, area.get_var_tuple()))
        resolutions.add(time_res)
        ds = FakeWeatherGenerator(time_start, 8, timedelta(hours=3), area, coord_res=0.5).generate()
        return ds[list(variables)]

    monkeypatch.setattr(DownloadSource, 'fetch', fetch)
    path = tmp_path / 'weather.nc'
    start, end = datetime(2025, 1, 1), datetime(2025, 1, 2)
    provider = DownloadProvider(weather_path=path, map_size=Map(54, 13, 55, 14), time_start=start, time_end=end)

    assert 'eastward_wind' in provider.available_variables()
    assert 'sea_floor_depth_below_geoid' not in provider.available_variables()
    assert provider.coverage('eastward_wind') == Coverage(53, 56, 12, 15, start, end)

    loaded = provider.load(['eastward_wind'])
    assert calls == [(name, start, end, (53, 56, 12, 15)) for name in WEATHER_SOURCES]
    assert path.exists() and mapping_path_for_file(path).exists()
    assert list(loaded[0].data_vars) == ['eastward_wind']
    assert 'sea_surface_wave_significant_height' in open_environmental_file(path).data_vars

    provider.load(['eastward_wind'])
    assert len(calls) == len(WEATHER_SOURCES)
    assert resolutions == {timedelta(hours=3)}  # default time resolution

    # a later run with the same settings reuses the file
    DownloadProvider(weather_path=path, map_size=Map(54, 13, 55, 14), time_start=start, time_end=end).load(
        ['eastward_wind'])
    assert len(calls) == len(WEATHER_SOURCES)


@pytest.mark.parametrize('settings, found', [
    ({'time_res': 6}, 'the download settings'),  # coarser DELTA_TIME_FORECAST: fewer time steps
    ({'weather_sources': ['gfs']}, 'the download settings'),  # other sources: other variables and grid
    (None, 'no download settings'),  # not written by the download provider
])
def test_download_provider_rejects_weather_file_with_other_settings(tmp_path, settings, found):
    """
    Test that an existing weather file is rejected if it was downloaded with another time resolution or other sources,
    or has no recorded settings.
    """
    args = (Map(54, 13, 55, 14), datetime(2023, 7, 20, 10), datetime(2023, 7, 21, 13))
    path = _copy_with_mapping(WEATHER_FILE, tmp_path)
    if settings is not None:
        _record_download_settings(path, DownloadProvider(None, 'depth.nc', *args, **settings))
    with pytest.raises(WRTEnvironmentalDataError, match=f"has {found}.*Delete the file"):
        DownloadProvider(path, None, *args)


def test_file_provider_without_mapping(tmp_path):
    """
    Test that a weather file in the former WRT layout without a mapping is read with the deprecated fallback.
    """
    path = shutil.copy(os.path.join(DATA, 'tests_weather_data.nc'), tmp_path)  # without the mapping
    with pytest.warns(DeprecationWarning, match='deprecated mapping'):
        provider = FileProvider(path)
    assert set(WEATHER_VARIABLES) <= provider.available_variables()


def test_download_provider_with_selected_weather_sources(tmp_path, monkeypatch):
    """
    Test that only the variables of the selected weather sources are offered and downloaded, converted to the
    catalogue units.
    """
    times = pd.date_range('2025-01-01', periods=3, freq='3h')
    coords = {'time': times, 'latitude': [50.0, 51.0], 'longitude': [0.0, 1.0]}
    raw = {'cmems_wave': xr.Dataset({'VHM0': (['time', 'latitude', 'longitude'], np.full((3, 2, 2), 2.0),
                                              {'units': 'm'})}, coords=coords),
           # GFS-like coordinates: descending latitudes, short names
           'gfs': xr.Dataset({'Temperature_surface': (['time', 'lat', 'lon'], np.full((3, 2, 2), 280.0),
                                                      {'units': 'K'})},
                             coords={'time': times, 'lat': [51.0, 50.0], 'lon': [0.0, 1.0]})}
    calls = {}

    def fetch(self, area, time_start=None, time_end=None, variables=None, time_res=None):
        calls[self.name] = variables
        return raw[self.name]

    monkeypatch.setattr(DownloadSource, 'fetch', fetch)
    provider = DownloadProvider(tmp_path / 'weather.nc', None, Map(50, 0, 51, 1), datetime(2025, 1, 1),
                                datetime(2025, 1, 1, 6), weather_sources={'cmems_wave': ['VHM0'], 'gfs': None})
    assert 'sea_water_temperature' not in provider.available_variables()  # cmems_physics not selected

    loaded, = provider.load(['sea_surface_wave_significant_height', 'surface_temperature'])
    assert calls == {'cmems_wave': ['VHM0'], 'gfs': list(SOURCES['gfs'].default_variables())}
    assert float(loaded['surface_temperature'].mean()) == pytest.approx(280.0 - 273.15, abs=1e-4)


def test_download_provider_combines_on_reference_grid(tmp_path, monkeypatch):
    """
    Test that the weather data is combined on the grid of the reference source by priority, not of the first source of
    the selection.
    """
    combined = {}

    def fetch(self, area, time_start=None, time_end=None, variables=None, time_res=None):
        return xr.Dataset()

    def combine_datasets(datasets, reference):
        combined['sources'], combined['reference'] = list(datasets), reference
        raise RuntimeError('stop after combining')

    monkeypatch.setattr(DownloadSource, 'fetch', fetch)
    monkeypatch.setattr(providers_module, 'combine_datasets', combine_datasets)
    provider = DownloadProvider(tmp_path / 'weather.nc', None, Map(50, 0, 51, 1), datetime(2025, 1, 1),
                                datetime(2025, 1, 1, 6), weather_sources=['gfs', 'cmems_physics'])
    with pytest.raises(RuntimeError, match='stop after combining'):
        provider.load(['surface_temperature'])
    assert combined == {'sources': ['gfs', 'cmems_physics'], 'reference': 'cmems_physics'}


def test_download_provider_rejects_time_resolution_that_does_not_fit():
    """Test that a time resolution that is not a multiple of the time step of a selected source is rejected."""
    args = ('weather.nc', None, Map(50, 0, 51, 1), datetime(2025, 1, 1), datetime(2025, 1, 2))
    DownloadProvider(*args, time_res=6)
    with pytest.raises(WRTConfigError, match="not a multiple of the time step 3:00:00 of the source 'gfs'"):
        DownloadProvider(*args, time_res=4)
    with pytest.raises(WRTConfigError, match="not a multiple of the time step 3:00:00 of the source 'cmems_wave'"):
        DownloadProvider(*args, time_res=4, weather_sources=['cmems_wave', 'cmems_current'])
    # the hourly sources accept 4 h
    DownloadProvider(*args, time_res=4, weather_sources=['cmems_physics', 'cmems_current'])


def test_download_provider_invalid_weather_sources():
    """Test that unknown or wrong sources and unknown variables are rejected when the provider is created."""
    args = ('weather.nc', None, Map(50, 0, 51, 1), datetime(2025, 1, 1), datetime(2025, 1, 1, 6))
    for sources, match in ((['unknown'], 'Unknown download source'), (['etopo'], 'cannot be used here'),
                           ({'cmems_wave': ['not_a_variable']}, 'not available from source'),
                           ([], 'No download source')):
        with pytest.raises(WRTEnvironmentalDataError, match=match):
            DownloadProvider(*args, weather_sources=sources)


def test_download_provider_downloads_depth(tmp_path, monkeypatch):
    """Test that the depth file is downloaded from the depth source for the widened area and written with its
    mapping."""
    calls = []

    def save_to_file(self, path, area, time_start=None, time_end=None, variables=None):
        calls.append((self.name, area.get_var_tuple()))
        xr.Dataset({'z': (['lat', 'lon'], np.full((2, 2), -50.0))},
                   coords={'lat': [53.0, 56.0], 'lon': [12.0, 15.0]}).to_netcdf(path)

    monkeypatch.setattr(DownloadSource, 'save_to_file', save_to_file)
    path = tmp_path / 'depth.nc'
    provider = DownloadProvider(None, path, Map(54, 13, 55, 14))
    loaded, = provider.load(['sea_floor_depth_below_geoid'])
    assert calls == [('etopo', (53, 56, 12, 15))]
    assert mapping_path_for_file(path).exists()
    assert float(loaded['sea_floor_depth_below_geoid'].mean()) == pytest.approx(50.0)


class _Config:
    """Minimal configuration for provider_from_config."""
    ENVIRONMENTAL_DATA = EnvironmentalDataConfig(provider='download', weather='weather.nc', depth='depth.nc')
    ALGORITHM_TYPE = 'isofuel'
    DEFAULT_MAP = (50, 0, 51, 1)
    DEPARTURE_TIME = datetime(2025, 1, 1, 10)
    TIME_FORECAST = 24
    DELTA_TIME_FORECAST = 3


def test_provider_from_config_download():
    """Test that the download provider gets the files, the area and the time range of the run."""
    provider = provider_from_config(_Config())
    assert isinstance(provider, DownloadProvider)
    assert (provider.weather_path, provider.depth_path) == (Path('weather.nc'), Path('depth.nc'))
    assert (provider.time_start, provider.time_end) == (datetime(2025, 1, 1, 9), datetime(2025, 1, 2, 12))
    assert provider.map_size.get_var_tuple() == (50, 51, 0, 1)
    assert provider.time_res == timedelta(hours=3)  # DELTA_TIME_FORECAST


def test_provider_from_config_file_and_synthetic():
    """Test that the file provider reads the configured files and the synthetic provider gets its options."""
    config = _Config()
    config.ENVIRONMENTAL_DATA = EnvironmentalDataConfig(provider='file', weather=WEATHER_FILE)
    provider = provider_from_config(config)
    assert isinstance(provider, FileProvider)
    assert 'sea_floor_depth_below_geoid' not in provider.available_variables()

    config.ENVIRONMENTAL_DATA = EnvironmentalDataConfig(provider='synthetic',
                                                        options={'sea_floor_depth': 40, 'coord_res': 0.5})
    provider = provider_from_config(config)
    assert isinstance(provider, SyntheticProvider)
    assert (provider.sea_floor_depth, provider.coord_res, provider.time_res) == (40, 0.5, timedelta(hours=3))


def test_provider_from_config_without_environmental_data():
    """Test that no provider is created without configuration or for algorithms that do not use the data."""
    config = _Config()
    config.ALGORITHM_TYPE = 'dijkstra'
    assert provider_from_config(config) is None
    config = _Config()
    config.ENVIRONMENTAL_DATA = None
    assert provider_from_config(config) is None


@pytest.mark.parametrize('settings, message', [
    (EnvironmentalDataConfig(provider='unknown_provider'), 'unknown_provider'),
    (EnvironmentalDataConfig(provider='synthetic', options={'unknown_option': 1}), 'Invalid options'),
])
def test_provider_from_config_errors(settings, message):
    config = _Config()
    config.ENVIRONMENTAL_DATA = settings
    with pytest.raises(WRTConfigError, match=message):
        provider_from_config(config)


def test_environmental_data_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match='extra'):
        EnvironmentalDataConfig(provider='file', wether='weather.nc')


def test_provider_from_config_time_resolution_too_small():
    config = _Config()
    config.DELTA_TIME_FORECAST = 1
    with pytest.raises(WRTConfigError, match='below 3 h'):
        provider_from_config(config)


def test_synthetic_provider():
    """
    Test that the synthetic provider generates canonical data with constant values and an optional constant depth.
    """
    provider = SyntheticProvider(Map(50, 0, 51, 1), datetime(2025, 1, 1), datetime(2025, 1, 1, 12), coord_res=0.5,
                                 var_dict={'VHM0': 2.5}, sea_floor_depth=40)
    assert 'sea_floor_depth_below_geoid' in provider.available_variables()
    weather, depth = provider.load(['sea_surface_wave_significant_height', 'sea_floor_depth_below_geoid'])
    assert np.allclose(weather['sea_surface_wave_significant_height'], 2.5)
    assert np.allclose(depth['sea_floor_depth_below_geoid'], 40)
    assert depth['sea_floor_depth_below_geoid'].attrs['units'] == 'm'
    assert provider.coverage('sea_floor_depth_below_geoid').time_start is None

    without_depth = SyntheticProvider(Map(50, 0, 51, 1), datetime(2025, 1, 1), datetime(2025, 1, 1, 12))
    assert 'sea_floor_depth_below_geoid' not in without_depth.available_variables()


def test_synthetic_provider_writes_files(tmp_path):
    """
    Test that the synthetic data is written to files with their mappings, that the files can be read by the file
    provider and give the same data as the synthetic provider in memory.
    """
    args = (Map(50, 0, 51, 1), datetime(2025, 1, 1), datetime(2025, 1, 1, 12))
    kwargs = dict(coord_res=0.5, var_dict={'VHM0': 2.5}, sea_floor_depth=40)
    weather_path, depth_path = tmp_path / 'weather.nc', tmp_path / 'depth.nc'
    written = SyntheticProvider(*args, **kwargs, weather_path=weather_path, depth_path=depth_path)
    variables = ['sea_surface_wave_significant_height', 'eastward_wind', 'sea_floor_depth_below_geoid']
    loaded = written.load(variables)

    for path in (weather_path, depth_path):
        assert path.exists() and mapping_path_for_file(path).exists()
    from_file = FileProvider(weather_path, depth_path).load(variables)
    in_memory = SyntheticProvider(*args, **kwargs).load(variables)
    for ds, ds_file, ds_memory in zip(loaded, from_file, in_memory):
        xr.testing.assert_identical(ds, ds_file)
        xr.testing.assert_allclose(ds, ds_memory)

    with pytest.raises(WRTEnvironmentalDataError, match='needs sea_floor_depth'):
        SyntheticProvider(*args, depth_path=depth_path)


def test_get_provider_builtin_and_unknown():
    """
    Test that built-in providers are created by name and unknown names give a configuration error.
    """
    assert isinstance(get_provider('file', weather_path=WEATHER_FILE), FileProvider)
    with pytest.raises(WRTConfigError, match="Could not load environmental data provider 'nope'"):
        get_provider('nope')


class _PluginProvider(EnvironmentalDataProvider):
    name = 'plugin'

    def available_variables(self):
        return set()

    def coverage(self, variable):
        raise NotImplementedError

    def load(self, variables):
        return []


def test_get_provider_plugin(monkeypatch):
    """
    Test that providers are found in the provider entry point group and must be subclasses of
    EnvironmentalDataProvider.
    """
    group = plugins_module.PROVIDER_ENTRY_POINT_GROUP
    installed = [EntryPoint('plugin', f'{__name__}:_PluginProvider', group), EntryPoint('bad', 'builtins:dict', group)]
    monkeypatch.setattr(plugins_module, 'entry_points', lambda group: [ep for ep in installed if ep.group == group])
    assert isinstance(get_provider('plugin'), _PluginProvider)
    with pytest.raises(WRTConfigError, match='not a subclass of EnvironmentalDataProvider'):
        get_provider('bad')
