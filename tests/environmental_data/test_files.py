import os
import shutil
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from WeatherRoutingTool.environmental_data.catalogue import variable_catalogue
from WeatherRoutingTool.environmental_data.files import open_environmental_file, write_environmental_file
from WeatherRoutingTool.environmental_data.mapping import (builtin_mapping, load_mapping, mapping_path_for_file,
                                                           merge_mappings, parse_mapping, write_mapping)
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError

# all weather variables of the catalogue (time-dependent), as contained in the test weather files
WEATHER_VARIABLES = [name for name, spec in variable_catalogue().items() if 'time' in spec.dims]


def _gfs_dataset():
    times = pd.date_range('2025-01-01', periods=2, freq='3h')
    data = np.full((2, 2, 3), 290.0)
    return xr.Dataset({'Temperature_surface': (['time', 'lat', 'lon'], data, {'units': 'K'})},
                      coords={'time': times, 'lat': [51.0, 50.0], 'lon': [0.0, 1.0, 359.0]})


def test_merge_mappings():
    """
    Test that the mappings of several sources are combined into one.
    """
    merged = merge_mappings([builtin_mapping('cmems_wave'), builtin_mapping('gfs')], description='wave and wind')
    assert merged.description == 'wave and wind'
    assert set(merged.variables) == set(builtin_mapping('cmems_wave').variables) | set(builtin_mapping('gfs').variables)
    assert merged.variables['VHM0'] == builtin_mapping('cmems_wave').variables['VHM0']


@pytest.mark.parametrize('second, message', [
    ({'variables': {'VHM0': {'to': 'sea_surface_wave_significant_height', 'units': 'cm'}}}, 'mapped differently'),
    ({'variables': {'swh': {'to': 'sea_surface_wave_significant_height'}}}, 'more than one source variable'),
    ({'coords': {'rename': {'y': 'longitude'}}, 'variables': {}}, 'renamed differently'),
])
def test_merge_mappings_conflicts(second, message):
    """
    Test that conflicting mappings cannot be combined.
    """
    first = parse_mapping({'coords': {'rename': {'y': 'latitude'}},
                           'variables': {'VHM0': {'to': 'sea_surface_wave_significant_height'}}}, 'first')
    with pytest.raises(WRTEnvironmentalDataError, match=message):
        merge_mappings([first, parse_mapping(second, 'second')])


def test_write_mapping_roundtrip(tmp_path):
    """
    Test that a written mapping is read back unchanged and contains only values that differ from the defaults.
    """
    mapping = merge_mappings([builtin_mapping('cmems_physics'), builtin_mapping('etopo')], description='test')
    path = write_mapping(mapping, tmp_path / 'data.mapping.yaml')
    assert load_mapping(path) == mapping
    text = path.read_text()
    assert 'scale' not in text and 'offset' not in text


def test_write_and_open_environmental_file(tmp_path):
    """
    Test that a file is written with its mapping next to it and read back as canonical variables without the legacy
    fallback, lazily (dask) by default and in memory with lazy=False.
    """
    path = write_environmental_file(_gfs_dataset(), tmp_path / 'gfs.nc', builtin_mapping('gfs'))
    assert mapping_path_for_file(path).exists()

    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        lazy = open_environmental_file(path)
        loaded = open_environmental_file(path, lazy=False)

    assert lazy['surface_temperature'].chunks is not None
    assert loaded['surface_temperature'].chunks is None
    assert list(loaded.data_vars) == ['surface_temperature']
    np.testing.assert_array_equal(loaded['longitude'], [-1.0, 0.0, 1.0])
    np.testing.assert_array_equal(loaded['latitude'], [50.0, 51.0])
    np.testing.assert_allclose(loaded['surface_temperature'], 290.0 - 273.15, rtol=1e-6)
    xr.testing.assert_equal(lazy.compute(), loaded)


def test_open_environmental_file_with_explicit_mapping(tmp_path):
    """
    Test that an explicit mapping is used instead of the mapping next to the file.
    """
    path = tmp_path / 'gfs.nc'
    _gfs_dataset().to_netcdf(path)
    ds = open_environmental_file(path, ['surface_temperature'], mapping=builtin_mapping('gfs'))
    assert list(ds.data_vars) == ['surface_temperature']


def test_open_environmental_file_errors(tmp_path):
    """
    Test that a missing file and a variable that is not in the file raise errors that name the file.
    """
    with pytest.raises(WRTEnvironmentalDataError, match='Cannot open'):
        open_environmental_file(tmp_path / 'missing.nc', mapping=builtin_mapping('gfs'))

    path = write_environmental_file(_gfs_dataset(), tmp_path / 'gfs.nc', builtin_mapping('gfs'))
    with pytest.raises(WRTEnvironmentalDataError, match='gfs.nc'):
        open_environmental_file(path, ['eastward_wind'])


def test_open_legacy_depth_file(data_dir, tmp_path):
    """
    Test that a depth file in the former WRT layout without mapping is read as sea floor depth with the deprecated
    fallback.
    """
    path = shutil.copy(os.path.join(data_dir, 'tests_depth_data.nc'), tmp_path)  # without the mapping
    with pytest.warns(DeprecationWarning):
        ds = open_environmental_file(path, ['sea_floor_depth_below_geoid'], lazy=False)
    raw = xr.open_dataset(path)
    np.testing.assert_array_equal(ds['sea_floor_depth_below_geoid'].values, -raw['z'].values)


@pytest.mark.parametrize('filename, variables', [
    ('tests_weather_data.nc', WEATHER_VARIABLES),
    ('reduced_testdata_weather.nc', WEATHER_VARIABLES),
    ('tests_depth_data.nc', ['sea_floor_depth_below_geoid']),
    ('reduced_testdata_depth.nc', ['sea_floor_depth_below_geoid']),
])
def test_test_data_has_mapping(data_dir, filename, variables):
    """
    Test that every environmental test data file has a mapping next to it, so the tests do not depend on the
    deprecated fallback.
    """
    path = os.path.join(data_dir, filename)
    assert mapping_path_for_file(path).exists()
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        ds = open_environmental_file(path)
    assert set(ds.data_vars) == set(variables)
