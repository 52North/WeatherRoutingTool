import numpy as np
import pytest
from astropy import units as u

from WeatherRoutingTool.environmental_data.catalogue import get_variable, variable_catalogue
from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError
from WeatherRoutingTool.utils.quantity_table import QuantitySpec, QuantityTable


def _table():
    return QuantityTable({
        'a': np.array([[1., 2.], [3., 4.], [5., 6.]]) * u.m,
        'b': np.array([[1, 2], [3, 4], [5, 6]]),
        'c': np.array([['x', 'y'], ['z', 'w'], ['u', 'v']], dtype=object),
    }, meta={'fuel_type': 'HFO'})


def test_shapes_need_to_match():
    with pytest.raises(ValueError):
        QuantityTable({'a': np.zeros(3), 'b': np.zeros(4)})
    table = QuantityTable({'a': np.zeros(3)})
    with pytest.raises(ValueError):
        table['b'] = np.zeros(4)


def test_access():
    table = _table()
    assert table.shape == (3, 2)
    assert set(table.names()) == {'a', 'b', 'c'}
    assert 'a' in table and 'd' not in table
    assert table.get('d') is None
    assert table['a'].unit == u.m


def test_select_and_element():
    table = _table()
    selected = table.select(1)
    assert type(selected) is QuantityTable
    assert selected.meta == {'fuel_type': 'HFO'}
    np.testing.assert_array_equal(selected['a'].value, [2., 4., 6.])
    np.testing.assert_array_equal(selected['c'], ['y', 'w', 'v'])
    np.testing.assert_array_equal(table.element(0)['b'], [1, 2])
    assert table.element(slice(1, 3)).shape == (2, 2)


def test_map_returns_new_table():
    table = _table()
    flipped = table.map(lambda a: np.flip(a, 0))
    np.testing.assert_array_equal(flipped['b'][:, 0], [5, 3, 1])
    np.testing.assert_array_equal(table['b'][:, 0], [1, 3, 5])


def test_vstack():
    table = _table()
    stacked = QuantityTable.vstack(table.element(slice(0, 1)), table)
    assert stacked.shape == (4, 2)
    np.testing.assert_array_equal(stacked['a'][:, 0].value, [1., 1., 3., 5.])
    with pytest.raises(ValueError):
        QuantityTable.vstack(table, QuantityTable({'a': table['a']}))


def test_empty_and_missing_like():
    specs = [QuantitySpec('a', u.m), QuantitySpec('b', None, 'int'), QuantitySpec('c', None, 'str')]
    empty = QuantityTable.empty(specs, (2, 3))
    assert empty.shape == (2, 3)
    assert empty['a'].unit == u.m and np.all(np.isnan(empty['a']))
    assert np.all(np.isnan(empty['b']))
    assert np.all(empty['c'] == '')

    missing = _table().missing_like((1, 2))
    assert missing.shape == (1, 2)
    assert missing['a'].unit == u.m and np.all(np.isnan(missing['a']))
    assert np.all(missing['c'] == '')


def test_equality():
    table = _table()
    assert table == table.copy()
    other = table.copy()
    other['a'] = other['a'].to(u.km)  # same values in another unit
    assert table == other
    other['b'] = other['b'] + 1
    assert table != other
    nan_table = QuantityTable({'a': np.array([np.nan, 1.])})
    assert nan_table == nan_table.copy()


def test_variable_catalogue():
    catalogue = variable_catalogue()
    assert get_variable('wave_height') is catalogue['sea_surface_wave_significant_height']
    assert get_variable('sea_surface_wave_from_direction').unit == u.degree
    assert get_variable('sea_surface_wave_from_direction').circular
    with pytest.raises(WRTEnvironmentalDataError):
        get_variable('unknown_variable')


def test_environment_check_variables():
    env = EnvironmentAlongRoute({
        'surface_temperature': np.array([273.15]) * u.K,
        'sea_water_salinity': np.array([35.]) * u.Unit(0.001),
    }).check_variables()
    assert env['surface_temperature'].unit == u.deg_C
    np.testing.assert_allclose(env['surface_temperature'].value, [0.])
    np.testing.assert_allclose(env['sea_water_salinity'].to_value(u.dimensionless_unscaled), [0.035])

    with pytest.raises(WRTEnvironmentalDataError):
        EnvironmentAlongRoute({'wave_height': np.array([1.]) * u.m}).check_variables()  # alias instead of name
    with pytest.raises(WRTEnvironmentalDataError):
        EnvironmentAlongRoute({'sea_surface_wave_significant_height': np.array([1.]) * u.s}).check_variables()
