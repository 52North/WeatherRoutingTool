import warnings

import pytest
from astropy import units as u

from WeatherRoutingTool.environmental_data.catalogue import get_variable, variable_catalogue
from WeatherRoutingTool.environmental_data.mapping import (LEGACY_MAPPING, SourceMapping, builtin_mapping,
                                                           builtin_mapping_names, check_mapping, load_mapping,
                                                           mapping_for_file, mapping_path_for_file, parse_mapping,
                                                           parse_source_unit)
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError


def test_catalogue_sea_floor_depth_below_geoid():
    """
    Test that the catalogue contains the sea floor depth as static field with the convention 'positive down'.
    """
    spec = get_variable('water_depth')
    assert spec is variable_catalogue()['sea_floor_depth_below_geoid']
    assert spec.unit == u.m
    assert spec.dims == ('latitude', 'longitude')
    assert spec.positive == 'down'
    assert get_variable('wave_height').positive is None


@pytest.mark.parametrize('name', builtin_mapping_names())
def test_builtin_mappings_are_valid(name):
    """
    Test that every built-in mapping fits the schema and the variable catalogue.
    """
    mapping = builtin_mapping(name)
    assert isinstance(mapping, SourceMapping)
    assert mapping.variables
    assert check_mapping(mapping, variable_catalogue(), name) is mapping


def test_builtin_mapping_names():
    """
    Test that the mappings of all built-in sources and the legacy fallback are part of the package.
    """
    names = builtin_mapping_names()
    for name in ('cmems_wave', 'cmems_physics', 'cmems_current', 'gfs', 'etopo', LEGACY_MAPPING):
        assert name in names


def test_builtin_mapping_unknown():
    """
    Test that an unknown built-in mapping raises an error.
    """
    with pytest.raises(WRTEnvironmentalDataError, match='Unknown built-in mapping'):
        builtin_mapping('unknown_source')


def test_legacy_mapping_covers_builtin_sources():
    """
    Test that the legacy mapping contains every variable of the built-in source mappings with the same settings, so
    that the former combined weather file and the depth file can be read with it.
    """
    legacy = builtin_mapping(LEGACY_MAPPING)
    for name in ('cmems_wave', 'cmems_physics', 'cmems_current', 'gfs', 'etopo'):
        for source_name, entry in builtin_mapping(name).variables.items():
            assert legacy.variables[source_name] == entry, f'{name}: {source_name}'


def test_source_name():
    """
    Test the lookup of the source variable of a canonical variable.
    """
    mapping = builtin_mapping('cmems_wave')
    assert mapping.source_name('sea_surface_wave_significant_height') == 'VHM0'
    assert mapping.source_name('eastward_wind') is None


@pytest.mark.parametrize('raw, message', [
    ({'variables': {'a': {'to': 'eastward_wind'}, 'b': {'to': 'eastward_wind'}}}, 'more than one source variable'),
    ({'variables': {'a': {'to': 'eastward_wind', 'units': 'not_a_unit'}}}, 'Unknown unit'),
    ({'variables': {'a': {'to': 'eastward_wind', 'unknown_key': 1}}}, 'Extra inputs'),
    ({'unknown_key': 1, 'variables': {}}, 'Extra inputs'),
    ({}, 'variables'),
])
def test_invalid_mapping(raw, message):
    """
    Test that mappings that do not fit the schema raise a WRTEnvironmentalDataError with a helpful message.
    """
    with pytest.raises(WRTEnvironmentalDataError, match=message):
        parse_mapping(raw, 'test')


@pytest.mark.parametrize('raw, message', [
    ({'variables': {'a': {'to': 'unknown_variable'}}}, 'not a canonical name'),
    ({'variables': {'a': {'to': 'wave_height'}}}, 'not a canonical name'),  # alias instead of canonical name
    ({'variables': {'a': {'to': 'eastward_wind', 'units': 'K'}}}, 'cannot be converted'),
    ({'variables': {'a': {'to': 'eastward_wind', 'positive': 'up'}}}, 'only allowed for vertical quantities'),
])
def test_mapping_does_not_fit_catalogue(raw, message):
    """
    Test that mappings that fit the schema but not the variable catalogue are rejected by check_mapping.
    """
    mapping = parse_mapping(raw, 'test')
    with pytest.raises(WRTEnvironmentalDataError, match=message):
        check_mapping(mapping, variable_catalogue(), 'test')


@pytest.mark.parametrize('unit_string, expected', [
    ('degrees_C', u.deg_C),
    ('degC', u.deg_C),
    ('K', u.K),
    ('m s-1', u.m / u.s),
    ('m/s', u.m / u.s),
    ('meters', u.m),
    ('degree', u.deg),
    ('degrees', u.deg),
    ('1e-3', u.Unit(1e-3)),
    ('PSU', u.Unit(1e-3)),
    ('0.001', u.Unit(1e-3)),
    ('', u.dimensionless_unscaled),
])
def test_parse_source_unit(unit_string, expected):
    """
    Test that unit spellings of netCDF files are parsed, including CF spellings that astropy does not know.
    """
    assert parse_source_unit(unit_string) == expected


def test_parse_source_unit_unknown():
    """
    Test that an unknown unit raises an error that points to the mapping.
    """
    with pytest.raises(WRTEnvironmentalDataError, match="Set 'units' in the mapping"):
        parse_source_unit('furlongs_per_fortnight')


def test_load_mapping(tmp_path):
    """
    Test that a mapping is read from a YAML file and that an invalid file raises an error with the file name.
    """
    path = tmp_path / 'my.yaml'
    path.write_text('variables:\n  hs: {to: sea_surface_wave_significant_height, units: cm}\n')
    mapping = load_mapping(path)
    assert mapping.variables['hs'].to == 'sea_surface_wave_significant_height'

    path.write_text('variables:\n  hs: {to: sea_surface_wave_significant_height, units: not_a_unit}\n')
    with pytest.raises(WRTEnvironmentalDataError, match="(?s)my.yaml.*Unknown unit 'not_a_unit'"):
        load_mapping(path)

    with pytest.raises(WRTEnvironmentalDataError, match='Cannot read mapping'):
        load_mapping(tmp_path / 'missing.yaml')


def test_mapping_for_file_uses_mapping_next_to_data_file(tmp_path):
    """
    Test that the mapping '<stem>.mapping.yaml' next to the data file is used, without a deprecation warning.
    """
    data_path = tmp_path / 'weather.nc'
    assert mapping_path_for_file(data_path) == tmp_path / 'weather.mapping.yaml'
    mapping_path_for_file(data_path).write_text('variables:\n  hs: {to: sea_surface_wave_significant_height}\n')

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        mapping = mapping_for_file(data_path)
    assert list(mapping.variables) == ['hs']


def test_mapping_for_file_legacy_fallback(tmp_path):
    """
    Test that the deprecated mapping of the former WRT file layout is used, with a deprecation warning, if there is no
    mapping next to the data file.
    """
    with pytest.warns(DeprecationWarning, match='deprecated mapping'):
        mapping = mapping_for_file(tmp_path / 'weather.nc')
    assert mapping == builtin_mapping(LEGACY_MAPPING)


def test_mapping_for_file_without_fallback(tmp_path, monkeypatch):
    """
    Test the behaviour after the legacy fallback has been removed: a missing mapping raises an error.
    """
    monkeypatch.setattr('WeatherRoutingTool.environmental_data.mapping.LEGACY_MAPPING', None)
    with pytest.raises(WRTEnvironmentalDataError, match='weather.mapping.yaml'):
        mapping_for_file(tmp_path / 'weather.nc')
