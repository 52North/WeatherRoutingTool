import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from WeatherRoutingTool.environmental_data.catalogue import variable_catalogue
from WeatherRoutingTool.environmental_data.mapping import LEGACY_MAPPING, builtin_mapping, parse_mapping
from WeatherRoutingTool.environmental_data.normaliser import normalise, validate
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError
from WeatherRoutingTool.utils.maps import Map
from WeatherRoutingTool.environmental_data.fake import FakeWeatherGenerator

TIMES = pd.date_range('2025-01-01', periods=3, freq='3h')
CATALOGUE = variable_catalogue()


def _field(values_shape=(3, 2, 4), dims=('time', 'latitude', 'longitude'), units='m', fill=1.0, **coords):
    """Return a DataArray with constant values on a small grid."""
    default_coords = {'time': TIMES, 'latitude': [50.0, 51.0], 'longitude': [0.0, 1.0, 2.0, 3.0]}
    default_coords.update(coords)
    data = np.full(values_shape, fill)
    da = xr.DataArray(data, dims=dims, coords={dim: default_coords[dim] for dim in dims})
    if units is not None:
        da.attrs['units'] = units
    return da


def _mapping(variables, **kwargs):
    return parse_mapping({'variables': variables, **kwargs}, 'test')


def _check_canonical(ds):
    """Check names, dims, dtype and attributes of a normalised dataset against the catalogue."""
    catalogue = variable_catalogue()
    for name, da in ds.data_vars.items():
        spec = catalogue[name]
        assert da.dims == spec.dims, name
        assert da.dtype == np.float32, name
        assert da.attrs['units'] == spec.unit.to_string(), name
        assert da.attrs['standard_name'] == name
    assert set(ds.coords) <= {'time', 'latitude', 'longitude'}


def test_legacy_weather_file(data_dir):
    """
    Test that the weather test file in the former WRT layout is normalised with the legacy mapping: canonical names,
    level selection (depth 0.5 m, 10 m above ground), units (K -> °C, 1e-3 -> kg/kg) and float32.
    """
    raw = xr.open_dataset(os.path.join(data_dir, 'tests_weather_data.nc'))
    ds = normalise(raw, builtin_mapping(LEGACY_MAPPING), CATALOGUE)
    _check_canonical(ds)
    assert len(ds.data_vars) == 11

    thetao = raw['thetao'].sel(depth=0.5, method='nearest').transpose('time', 'latitude', 'longitude')
    np.testing.assert_allclose(ds['sea_water_temperature'], thetao, rtol=1e-6)
    np.testing.assert_allclose(ds['sea_water_salinity'], 1e-3 * raw['so'].sel(depth=0.5, method='nearest'), rtol=1e-6)
    np.testing.assert_allclose(ds['eastward_wind'],
                               raw['u-component_of_wind_height_above_ground'].sel(height_above_ground=10), rtol=1e-6)
    np.testing.assert_allclose(ds['surface_temperature'], raw['Temperature_surface'] - 273.15, rtol=1e-5)
    np.testing.assert_allclose(ds['sea_surface_wave_significant_height'], raw['VHM0'], rtol=1e-6)


def test_legacy_depth_file(data_dir):
    """
    Test that the ETOPO elevation 'z' (positive up) of the depth test file becomes 'sea_floor_depth_below_geoid'
    (positive down).
    """
    raw = xr.open_dataset(os.path.join(data_dir, 'tests_depth_data.nc'))
    ds = normalise(raw, builtin_mapping(LEGACY_MAPPING), CATALOGUE)
    _check_canonical(ds)
    assert list(ds.data_vars) == ['sea_floor_depth_below_geoid']
    np.testing.assert_array_equal(ds['sea_floor_depth_below_geoid'].values, -raw['z'].values)


def test_fake_weather():
    """
    Test that synthetic weather data of FakeWeatherGenerator is normalised with the legacy mapping.
    """
    raw = FakeWeatherGenerator(datetime(2025, 1, 1), 4, timedelta(hours=3), Map(50, 0, 51, 1), coord_res=0.5,
                               var_dict={'VHM0': 2.0, 'Temperature_surface': 283.15, 'so': 35.0}).generate()
    ds = normalise(raw, builtin_mapping(LEGACY_MAPPING), CATALOGUE)
    _check_canonical(ds)
    np.testing.assert_allclose(ds['sea_surface_wave_significant_height'], 2.0)
    np.testing.assert_allclose(ds['surface_temperature'], 10.0, atol=1e-5)
    np.testing.assert_allclose(ds['sea_water_salinity'], 0.035, rtol=1e-6)


def test_gfs_like_dataset():
    """
    Test the GFS conventions: lat/lon renamed, longitude 0..360 -> -180..180 and sorted, latitude descending ->
    ascending, wind level selected from several heights.
    """
    wind = _field((3, 2, 2, 4), ('time', 'height_above_ground', 'lat', 'lon'), units='m/s',
                  height_above_ground=[10.0, 80.0], lat=[51.0, 50.0], lon=[0.0, 90.0, 180.0, 270.0])
    wind.loc[{'height_above_ground': 10.0, 'lat': 51.0, 'lon': 270.0}] = 7.0
    raw = xr.Dataset({'u-component_of_wind_height_above_ground': wind})

    ds = normalise(raw, builtin_mapping('gfs'), CATALOGUE, ['eastward_wind'])
    _check_canonical(ds)
    np.testing.assert_array_equal(ds['longitude'], [-180.0, -90.0, 0.0, 90.0])
    np.testing.assert_array_equal(ds['latitude'], [50.0, 51.0])
    assert float(ds['eastward_wind'].sel(time=TIMES[0], latitude=51.0, longitude=-90.0)) == 7.0
    assert float(ds['eastward_wind'].sel(time=TIMES[0], latitude=50.0, longitude=-90.0)) == 1.0


def test_level_selection_nearest():
    """
    Test that the nearest level is selected (CMEMS: 0.494 m for the requested 0.5 m) and the dimension is removed.
    """
    thetao = _field((3, 2, 2, 4), ('time', 'depth', 'latitude', 'longitude'), units='degrees_C', depth=[0.494, 1.54])
    thetao.loc[{'depth': 1.54}] = 5.0
    ds = normalise(xr.Dataset({'thetao': thetao}), builtin_mapping('cmems_physics'), CATALOGUE,
                   ['sea_water_temperature'])
    _check_canonical(ds)
    np.testing.assert_allclose(ds['sea_water_temperature'], 1.0)


def test_level_already_selected():
    """
    Test that a level that is already reduced to a scalar coordinate is accepted.
    """
    thetao = _field(units='degrees_C').assign_coords(depth=0.494)
    ds = normalise(xr.Dataset({'thetao': thetao}), builtin_mapping('cmems_physics'), CATALOGUE,
                   ['sea_water_temperature'])
    _check_canonical(ds)


def test_scale_offset_and_unit_override():
    """
    Test that scale and offset are applied before the conversion from the unit of the mapping (which overrides the
    unit attribute of the file).
    """
    raw = xr.Dataset({'hs': _field(units='m', fill=10.0)})
    mapping = _mapping({'hs': {'to': 'sea_surface_wave_significant_height', 'units': 'cm', 'scale': 2.0,
                               'offset': 5.0}})
    ds = normalise(raw, mapping, CATALOGUE)
    np.testing.assert_allclose(ds['sea_surface_wave_significant_height'], 0.25)


def test_custom_coordinate_names():
    """
    Test the renaming of coordinates given in the mapping.
    """
    da = _field((3, 2, 4), ('valid_time', 'y', 'x'), valid_time=TIMES, y=[50.0, 51.0], x=[0.0, 1.0, 2.0, 3.0])
    mapping = _mapping({'swh': {'to': 'sea_surface_wave_significant_height'}},
                       coords={'rename': {'valid_time': 'time', 'y': 'latitude', 'x': 'longitude'}})
    ds = normalise(xr.Dataset({'swh': da}), mapping, CATALOGUE)
    _check_canonical(ds)


def test_variables_without_mapping_are_dropped():
    """
    Test that only mapped variables are converted when no variables are requested.
    """
    raw = xr.Dataset({'VHM0': _field(), 'other': _field()})
    ds = normalise(raw, builtin_mapping('cmems_wave'), CATALOGUE)
    assert list(ds.data_vars) == ['sea_surface_wave_significant_height']


def test_lazy_dataset_stays_lazy():
    """
    Test that a dask-backed dataset is not loaded by the normaliser.
    """
    raw = xr.Dataset({'Temperature_surface': _field(units='K', fill=300.0)}).chunk({'time': 1})
    ds = normalise(raw, builtin_mapping('gfs'), CATALOGUE, ['surface_temperature'])
    assert ds['surface_temperature'].chunks is not None
    np.testing.assert_allclose(ds['surface_temperature'].compute(), 26.85, rtol=1e-6)


@pytest.mark.parametrize('raw, variables, message', [
    (xr.Dataset({'VHM0': _field()}), ['sea_surface_wave_from_direction'], 'not part of the dataset'),
    (xr.Dataset({'VHM0': _field()}), ['eastward_wind'], 'not part of the mapping'),
    (xr.Dataset({'VHM0': _field()}), ['unknown_variable'], 'Unknown canonical variables'),
    (xr.Dataset({'other': _field()}), None, 'None of the variables'),
    (xr.Dataset({'VHM0': _field(units=None)}), None, "no 'units' attribute"),
    (xr.Dataset({'VHM0': _field(units='K')}), None, 'cannot be converted'),
    (xr.Dataset({'VHM0': _field((3, 2, 2, 4), ('time', 'depth', 'latitude', 'longitude'), depth=[0, 1])}), None,
     'do not match the catalogue dimensions'),
    (xr.Dataset({'VHM0': _field(longitude=[0.0, 1.0, 360.0, 3.0])}), None, 'duplicate'),
    (xr.Dataset({'VHM0': _field(time=[1, 2, 3])}), None, 'datetime64'),
])
def test_normalise_errors(raw, variables, message):
    """
    Test that missing variables, units or levels and wrong dimensions or coordinates raise an error.
    """
    with pytest.raises(WRTEnvironmentalDataError, match=message):
        normalise(raw, builtin_mapping('cmems_wave'), CATALOGUE, variables)


def test_select_unknown_dimension():
    """
    Test that a level selection for a dimension that the variable does not have raises an error.
    """
    raw = xr.Dataset({'thetao': _field(units='degrees_C')})
    with pytest.raises(WRTEnvironmentalDataError, match="cannot select 'depth'"):
        normalise(raw, builtin_mapping('cmems_physics'), CATALOGUE, ['sea_water_temperature'])


def _canonical_dataset():
    raw = xr.Dataset({'VHM0': _field(), 'VMDR': _field(units='degree', fill=90.0)})
    return normalise(raw, builtin_mapping('cmems_wave'), CATALOGUE)


def test_validate_canonical_dataset():
    """
    Test that a normalised dataset passes the validation, also when requested variables are given.
    """
    ds = _canonical_dataset()
    assert validate(ds, CATALOGUE) is ds
    validate(ds, CATALOGUE, ['sea_surface_wave_significant_height'])


@pytest.mark.parametrize('modify, message', [
    (lambda ds: ds.rename({'sea_surface_wave_significant_height': 'VHM0'}), 'not a canonical name'),
    (lambda ds: ds.transpose('latitude', 'longitude', 'time'), 'do not match the catalogue dimensions'),
    (lambda ds: ds.astype('float64'), 'data type float64'),
    (lambda ds: ds.assign(sea_surface_wave_significant_height=ds['sea_surface_wave_significant_height']
                          .assign_attrs(units='cm')), 'is not the catalogue unit'),
    (lambda ds: ds.assign(sea_surface_wave_significant_height=ds['sea_surface_wave_significant_height']
                          .drop_attrs()), "no 'units' attribute"),
    (lambda ds: ds.isel(latitude=[1, 0]), "'latitude' is not in ascending order"),
    (lambda ds: ds.assign_coords(longitude=ds['longitude'] + 178), "must be in \\[-180, 180\\]"),
    (lambda ds: ds.isel(time=[0, 0, 1]), "'time' contains duplicate values"),
    (lambda ds: ds.assign_coords(depth=0.5), 'Unexpected coordinates'),
    (lambda ds: ds.drop_vars(list(ds.data_vars)), 'no variables'),
])
def test_validate_errors(modify, message):
    """
    Test that datasets that are not canonical are rejected by the validation.
    """
    with pytest.raises(WRTEnvironmentalDataError, match=message):
        validate(modify(_canonical_dataset()), CATALOGUE)


def test_validate_requested_variable_missing():
    """
    Test that the validation fails if a requested variable is missing.
    """
    with pytest.raises(WRTEnvironmentalDataError, match='not part of the dataset'):
        validate(_canonical_dataset(), CATALOGUE, ['eastward_wind'])


def test_normalise_checks_mapping_against_target():
    """
    Test that a mapping whose targets are not part of the target catalogue is rejected, and that a different target
    catalogue can be used (the normaliser does not depend on the WRT catalogue).
    """
    raw = xr.Dataset({'VHM0': _field(units='m'), 'VMDR': _field(units='degree')})
    target = {'sea_surface_wave_significant_height': CATALOGUE['sea_surface_wave_significant_height']}
    ds = normalise(raw, builtin_mapping('cmems_wave'), target, ['sea_surface_wave_significant_height'])
    assert list(ds.data_vars) == ['sea_surface_wave_significant_height']

    # VMDR is part of the dataset and the mapping, but its target is not part of the target catalogue
    with pytest.raises(WRTEnvironmentalDataError, match="'VMDR'.*not a canonical name of the target catalogue"):
        normalise(raw, builtin_mapping('cmems_wave'), target)
