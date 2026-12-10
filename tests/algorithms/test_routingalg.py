from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
from astropy import units as u
from geovectorslib import geod

from WeatherRoutingTool.algorithms.routingalg import RoutingAlg
from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.ship.ship_state import ShipState


def _single_step():
    ship_state = ShipState({
        'fuel_rate': np.array([0.01, 0.02, 0.03]) * u.kg / u.s,
        'speed': np.array([3.01, 3.02, 3.03]) * u.m / u.s,
        'power': np.array([1.01, 1.02, 1.03]) * u.W,
        'status': np.array([1, 3, 2]),
        'message': np.array(['OK', 'OK', 'OK'], dtype=object),
    })
    env = EnvironmentAlongRoute({
        'sea_surface_wave_significant_height': np.array([4.01, 4.02, 4.03]) * u.m,
    })
    return ship_state, env


#
# test whether ship parameters for current routing step are correctly merged to previous arrays
#
def test_update_ship_params(isofuel_algorithm):
    sp = ShipState({
        'fuel_rate': np.array([[0, 1, 2], [0.1, 1.1, 2.1], [0.2, 1.2, 2.2]]) * u.kg / u.s,
        'speed': np.array([[8, 9, 8], [8.1, 9.1, 8.1], [8.2, 9.2, 8.2]]) * u.m / u.s,
        'power': np.array([[3, 4, 5], [3.1, 4.1, 5.1], [3.2, 4.2, 5.2]]) * u.W,
        'status': np.array([[1, 2, 3], [2, 3, 1], [3, 2, 1]]),
        'message': np.array([['OK', 'OK', 'Error'], ['OK', 'Error', 'Error'], ['OK', 'Error', 'OK']], dtype=object),
    })
    env = EnvironmentAlongRoute({
        'sea_surface_wave_significant_height': np.array([[4.1, 4.2, 4.3], [4.11, 4.12, 4.13],
                                                         [4.21, 4.22, 4.23]]) * u.m,
    })
    sp_single, env_single = _single_step()

    isofuel_algorithm.shipparams_per_step = sp
    isofuel_algorithm.environment_per_step = env
    isofuel_algorithm.update_shipparams(sp_single, env_single)

    fuel_test = np.array([[0.01, 0.02, 0.03], [0, 1, 2], [0.1, 1.1, 2.1], [0.2, 1.2, 2.2]])
    power_test = np.array([[1.01, 1.02, 1.03], [3, 4, 5], [3.1, 4.1, 5.1], [3.2, 4.2, 5.2]])
    speed_test = np.array([[3.01, 3.02, 3.03], [8, 9, 8], [8.1, 9.1, 8.1], [8.2, 9.2, 8.2]])
    status_test = np.array([[1, 3, 2], [1, 2, 3], [2, 3, 1], [3, 2, 1]])
    message_test = np.array([['OK', 'OK', 'OK'], ['OK', 'OK', 'Error'], ['OK', 'Error', 'Error'],
                             ['OK', 'Error', 'OK']])
    wave_height_test = np.array([[4.01, 4.02, 4.03], [4.1, 4.2, 4.3], [4.11, 4.12, 4.13], [4.21, 4.22, 4.23]])

    result = isofuel_algorithm.shipparams_per_step
    assert np.array_equal(fuel_test, result['fuel_rate'].value)
    assert np.array_equal(power_test, result['power'].value)
    assert np.array_equal(speed_test, result['speed'].value)
    assert np.array_equal(status_test, result['status'])
    assert np.array_equal(message_test, result['message'])
    assert np.array_equal(wave_height_test,
                          isofuel_algorithm.environment_per_step['sea_surface_wave_significant_height'].value)


#
# test whether the routing history is filled with missing values in the first routing step
#
def test_update_ship_params_first_step(isofuel_algorithm):
    # dist_per_step already contains the new routing step: two history rows (initial row and one earlier step)
    isofuel_algorithm.dist_per_step = np.zeros((3, 3)) * u.meter
    sp_single, env_single = _single_step()

    isofuel_algorithm.update_shipparams(sp_single, env_single)

    result = isofuel_algorithm.shipparams_per_step
    assert result.shape == (3, 3)
    assert set(result.names()) == set(sp_single.names())
    assert np.array_equal(result['fuel_rate'][0].value, [0.01, 0.02, 0.03])
    assert np.all(np.isnan(result['fuel_rate'][1:]))
    assert result['fuel_rate'].unit == u.kg / u.s
    assert np.all(result['message'][1:] == '')
    env = isofuel_algorithm.environment_per_step
    assert env.shape == (3, 3)
    assert np.all(np.isnan(env['sea_surface_wave_significant_height'][1:]))


def test_flip_step_table(isofuel_algorithm):
    # routing history of one route: latest step first, initial missing values last
    history = ShipState({'fuel_rate': np.array([3., 2., 1., np.nan]) * u.kg / u.s,
                         'speed': np.array([6., 5., 4., np.nan]) * u.m / u.s})
    route = isofuel_algorithm.flip_step_table(history)
    # FIXME: why is nan removed? Should it be removed?
    assert np.array_equal(route['fuel_rate'].value, [1., 2., 3.])
    assert np.array_equal(route['speed'].value, [4., 5., 6.])


def test_get_constant_speed_timing():
    '''
    Test that routes found without consumption model (Dijkstra, gcrslider) get the configured speed, the distances
    between the waypoints and start times that follow from both.
    '''
    departure = datetime(2025, 4, 1, 12)
    alg = SimpleNamespace(boat_speed=5 * u.meter / u.second, departure_time=departure, arrival_time=None)
    lats, lons = (54., 54.5, 55.), (10., 10.5, 11.)
    speed, dists, start_times = RoutingAlg.get_constant_speed_timing(alg, lats, lons)

    expected_dists = geod.inverse([54., 54.5], [10., 10.5], [54.5, 55.], [10.5, 11.])['s12']
    np.testing.assert_allclose(speed.to_value(u.meter / u.second), [5., 5.])
    np.testing.assert_allclose(dists.to_value(u.meter), expected_dists)
    assert len(start_times) == 3
    assert start_times[0] == departure
    assert abs((start_times[-1] - departure) - timedelta(seconds=expected_dists.sum() / 5.)) < timedelta(seconds=1)
