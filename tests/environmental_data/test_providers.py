import os
import shutil
from datetime import datetime, timedelta
from importlib.metadata import EntryPoint

import numpy as np
import pytest
import xarray as xr

import WeatherRoutingTool.environmental_data.providers as providers_module
import WeatherRoutingTool.utils.plugins as plugins_module
from WeatherRoutingTool.environmental_data.fake import FakeWeatherGenerator
from WeatherRoutingTool.environmental_data.files import open_environmental_file
from WeatherRoutingTool.environmental_data.interface import Coverage, EnvironmentalDataProvider, VariableRequest
from WeatherRoutingTool.environmental_data.mapping import mapping_path_for_file
from WeatherRoutingTool.environmental_data.normaliser import validate
from WeatherRoutingTool.environmental_data.catalogue import variable_catalogue
from WeatherRoutingTool.environmental_data.providers import (DownloadProvider, FileProvider, SyntheticProvider,
                                                             forecast_time_range, get_provider)
from WeatherRoutingTool.utils.errors import WRTConfigError, WRTEnvironmentalDataError
from WeatherRoutingTool.utils.maps import Map

DATA = os.path.join(os.path.dirname(__file__), '..', 'data')
WEATHER_FILE = os.path.join(DATA, 'reduced_testdata_weather.nc')
DEPTH_FILE = os.path.join(DATA, 'reduced_testdata_depth.nc')


def _copy_with_mapping(path, directory):
    target = os.path.join(directory, os.path.basename(path))
    shutil.copy(path, target)
    shutil.copy(mapping_path_for_file(path), mapping_path_for_file(target))
    return target


def test_variable_request_canonicalises_alias():
    """
    Test that a request by alias is stored with the canonical name.
    """
    request = VariableRequest('water_depth', 'test')
    assert request.name == 'sea_floor_depth'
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
    assert {'sea_floor_depth', 'eastward_wind', 'sea_surface_wave_significant_height'} <= \
        provider.available_variables()
    assert provider.coverage('sea_floor_depth').time_start is None
    assert provider.coverage('eastward_wind').time_start == datetime(2023, 7, 20, 10)

    loaded = provider.load(['eastward_wind', 'northward_wind', 'sea_floor_depth'])
    assert [sorted(ds.data_vars) for ds in loaded] == [['eastward_wind', 'northward_wind'], ['sea_floor_depth']]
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
        FileProvider(WEATHER_FILE).load(['sea_floor_depth'])


def test_download_provider_reads_existing_files(tmp_path, monkeypatch):
    """
    Test that existing files are read and nothing is downloaded.
    """
    def fail(*args, **kwargs):
        raise AssertionError('must not download')

    monkeypatch.setattr(DownloadProvider, '_download_weather', fail)
    monkeypatch.setattr(DownloadProvider, '_download_depth', fail)
    provider = DownloadProvider(_copy_with_mapping(WEATHER_FILE, tmp_path), _copy_with_mapping(DEPTH_FILE, tmp_path),
                                Map(54, 13, 55, 14), datetime(2023, 7, 20, 10), datetime(2023, 7, 21, 13))
    assert 'sea_floor_depth' in provider.available_variables()
    loaded = provider.load(['sea_floor_depth', 'eastward_wind'])
    assert sorted(name for ds in loaded for name in ds.data_vars) == ['eastward_wind', 'sea_floor_depth']


def test_download_provider_downloads_missing_file(tmp_path, monkeypatch):
    """
    Test that a missing file is downloaded once, written with its mapping and then read; before the download, the
    variables and the coverage are derived from the mapping and the requested area and time range.
    """
    calls = []

    def combine(self, time_start, time_end, map_size, providers=None):
        # raw data in the format of the combined downloads (same source names as the fake data)
        calls.append((time_start, time_end, map_size.get_var_tuple()))
        return FakeWeatherGenerator(time_start, 8, timedelta(hours=3), map_size, coord_res=0.5).generate()

    monkeypatch.setattr(providers_module.WeatherCombinator, 'combine', combine)
    path = tmp_path / 'weather.nc'
    start, end = datetime(2025, 1, 1), datetime(2025, 1, 2)
    provider = DownloadProvider(weather_path=path, map_size=Map(54, 13, 55, 14), time_start=start, time_end=end)

    assert 'eastward_wind' in provider.available_variables()
    assert 'sea_floor_depth' not in provider.available_variables()
    assert provider.coverage('eastward_wind') == Coverage(53, 56, 12, 15, start, end)

    loaded = provider.load(['eastward_wind'])
    assert calls == [(start, end, (53, 56, 12, 15))]
    assert path.exists() and mapping_path_for_file(path).exists()
    assert list(loaded[0].data_vars) == ['eastward_wind']
    assert 'sea_surface_wave_significant_height' in open_environmental_file(path).data_vars

    provider.load(['eastward_wind'])
    assert len(calls) == 1


def test_synthetic_provider():
    """
    Test that the synthetic provider generates canonical data with constant values and an optional constant depth.
    """
    provider = SyntheticProvider(Map(50, 0, 51, 1), datetime(2025, 1, 1), datetime(2025, 1, 1, 12), coord_res=0.5,
                                 var_dict={'VHM0': 2.5}, sea_floor_depth=40)
    assert 'sea_floor_depth' in provider.available_variables()
    weather, depth = provider.load(['sea_surface_wave_significant_height', 'sea_floor_depth'])
    assert np.allclose(weather['sea_surface_wave_significant_height'], 2.5)
    assert np.allclose(depth['sea_floor_depth'], 40)
    assert depth['sea_floor_depth'].attrs['units'] == 'm'
    assert provider.coverage('sea_floor_depth').time_start is None

    without_depth = SyntheticProvider(Map(50, 0, 51, 1), datetime(2025, 1, 1), datetime(2025, 1, 1, 12))
    assert 'sea_floor_depth' not in without_depth.available_variables()


def test_synthetic_provider_writes_files(tmp_path):
    """
    Test that the synthetic data is written to files with their mappings, that the files can be read by the file
    provider and give the same data as the synthetic provider in memory.
    """
    args = (Map(50, 0, 51, 1), datetime(2025, 1, 1), datetime(2025, 1, 1, 12))
    kwargs = dict(coord_res=0.5, var_dict={'VHM0': 2.5}, sea_floor_depth=40)
    weather_path, depth_path = tmp_path / 'weather.nc', tmp_path / 'depth.nc'
    written = SyntheticProvider(*args, **kwargs, weather_path=weather_path, depth_path=depth_path)
    variables = ['sea_surface_wave_significant_height', 'eastward_wind', 'sea_floor_depth']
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
