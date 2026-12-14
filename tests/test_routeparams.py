import json
from datetime import datetime, timedelta

from geovectorslib import geod
import numpy as np
import pytest
from astropy import units as u

from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.routeparams import RouteParams
from WeatherRoutingTool.ship.ship_state import ShipState


def test_get_acc_variables(tmp_path):
    lats = np.array([40, 50, 60, 70])
    lons = np.array([4, 5, 6, 7])
    fuel_rate = np.array([1.12, 1.13, 1.15]) * u.kg / u.s
    dist = np.array([100, 200, 150]) * u.meter
    start_time = np.array([datetime(2022, 12, 19),
                           datetime(2022, 12, 19) + timedelta(hours=1),
                           datetime(2022, 12, 19) + timedelta(hours=2),
                           datetime(2022, 12, 19) + timedelta(hours=3)
                           ])
    dummy = np.array([0, 0, 0, 0])

    sp = ShipState({'fuel_rate': fuel_rate, 'speed': np.full(3, 6.) * u.m / u.s}, meta={'fuel_type': 'HFO'})

    rp = RouteParams(
        count=2,
        start=(lons[0], lats[0]),
        finish=(lons[-1], lats[-1]),
        gcr=None,
        route_type='test',
        time=dummy,
        lats_per_step=lats,
        lons_per_step=lons,
        course_per_step=dummy,
        dists_per_step=dist,
        starttime_per_step=start_time,
        ship_state_per_step=sp
    )
    filename = tmp_path / 'min_fuel_route_test.json'

    rp.write_to_geojson(filename)
    rp_test = RouteParams.from_file(filename)

    test_fuel = (1.12 + 1.13 + 1.15) * 3600 * u.kg
    test_dist = 3344981 * u.meter
    test_time = timedelta(hours=3)

    assert test_fuel == rp_test.get_full_fuel()
    assert np.allclose(test_dist, rp_test.get_full_dist())
    assert test_time == rp_test.get_full_travel_time()


def _route_with_results():
    lats = np.array([40., 50., 60.])
    lons = np.array([4., 5., 6.])
    start_time = np.array([datetime(2022, 12, 19) + timedelta(hours=i) for i in range(3)])
    ship_state = ShipState({
        'fuel_rate': np.array([1.1, 1.2]) * u.kg / u.s,
        'speed': np.array([6., 7.]) * u.m / u.s,
        'power': np.array([5000., np.nan]) * u.W,
        'status': np.array([1, 2]),
        'message': np.array(['OK', 'warning'], dtype=object),
        'r_ice': np.array([10., 20.]) * u.N,  # model-specific output, not part of the output catalogue
        'ice_note': np.array(['thin ice', 'open water'], dtype=object),  # model-specific text output
    }, meta={'fuel_type': 'MGO'})
    environment = EnvironmentAlongRoute({
        'sea_surface_wave_significant_height': np.array([1.5, 2.5]) * u.m,
        'surface_temperature': np.array([15., 16.]) * u.deg_C,
    })
    return RouteParams(count=1, start=(lats[0], lons[0]), finish=(lats[-1], lons[-1]), gcr=None, route_type='test',
                       time=timedelta(hours=2), lats_per_step=lats, lons_per_step=lons,
                       course_per_step=np.array([0., 0.]) * u.degree, dists_per_step=np.array([1., 1.]) * u.m,
                       starttime_per_step=start_time, ship_state_per_step=ship_state,
                       environment_per_step=environment)


def test_geojson_format(tmp_path):
    '''
    Test that ship states are written with the names and units of the output catalogue, environmental values with
    their canonical names, and that all values of the destination are null.
    '''
    filename = tmp_path / 'route.json'
    _route_with_results().write_to_geojson(filename)
    features = json.loads(filename.read_text())['features']

    first = features[0]['properties']
    assert first['fuel_type'] == 'MGO'
    assert first['fuel_consumption'] == {'value': pytest.approx(1.1 * 3.6), 'unit': 't / h'}
    assert first['engine_power'] == {'value': 5.0, 'unit': 'kW'}
    assert first['speed'] == {'value': 6.0, 'unit': 'm / s'}
    assert first['status'] == {'value': 1}
    assert first['message'] == {'value': 'OK'}
    assert first['r_ice'] == {'value': 10.0, 'unit': 'N'}
    assert first['ice_note'] == {'value': 'thin ice'}
    assert first['sea_surface_wave_significant_height'] == {'value': 1.5, 'unit': 'm'}
    assert first['surface_temperature'] == {'value': 15.0, 'unit': 'deg_C'}
    assert 'propeller_revolution' not in first
    assert 'sea_water_salinity' not in first

    assert features[1]['properties']['engine_power']['value'] is None
    last = features[-1]['properties']
    for name, prop in last.items():
        if isinstance(prop, dict):
            assert prop['value'] is None, name


def test_geojson_derived_speed_and_no_fuel_type(tmp_path):
    '''
    Test that the speed is written also if the consumption model does not provide it (derived from the waypoints),
    and that the fuel type is only written if it is set.
    '''
    route = _route_with_results()
    route.ship_state_per_step = ShipState({'fuel_rate': np.array([1.1, 1.2]) * u.kg / u.s})
    filename = tmp_path / 'route.json'
    route.write_to_geojson(filename)
    features = json.loads(filename.read_text())['features']

    expected_speed = route.get_speed_per_step().to_value(u.m / u.s)
    for i, feature in enumerate(features):
        properties = feature['properties']
        assert 'fuel_type' not in properties
        if i < len(expected_speed):
            assert properties['speed'] == {'value': pytest.approx(expected_speed[i]), 'unit': 'm / s'}
        else:
            assert properties['speed'] == {'value': None, 'unit': 'm / s'}
    assert 'speed' not in route.ship_state_per_step  # the ship state is not changed

    route_read = RouteParams.from_file(filename)
    assert route_read.ship_state_per_step.fuel_type is None
    np.testing.assert_allclose(route_read.ship_state_per_step['speed'].to_value(u.m / u.s), expected_speed)


def test_geojson_roundtrip(tmp_path):
    '''Test that a route read from file contains the same ship states and environmental values.'''
    route = _route_with_results()
    filename = tmp_path / 'route.json'
    route.write_to_geojson(filename)
    route_read = RouteParams.from_file(filename)

    assert route_read.ship_state_per_step.fuel_type == 'MGO'
    assert set(route_read.ship_state_per_step.names()) == set(route.ship_state_per_step.names())
    assert route_read.environment_per_step == route.environment_per_step
    for name, values in route.ship_state_per_step.items():
        read = route_read.ship_state_per_step[name]
        if isinstance(values, u.Quantity):
            assert read.unit == values.unit
            np.testing.assert_allclose(read.value, values.value, equal_nan=True)
        else:
            np.testing.assert_array_equal(read, values)


def test_has_output_warns_once(caplog):
    '''Test that a missing output is reported once per route and name, not on every call.'''
    route = _route_with_results()
    with caplog.at_level('WARNING', logger='WRT'):
        assert route.has_output('power')
        assert not route.has_output('r_wind')
        assert not route.has_output('r_wind')
        assert not route.has_output('r_waves')
    messages = [record.getMessage() for record in caplog.records]
    assert sum("'r_wind'" in m for m in messages) == 1
    assert sum("'r_waves'" in m for m in messages) == 1
    assert not any("'power'" in m for m in messages)


def test_fuel_without_fuel_rate():
    '''Test that fuel sums are None for a route without fuel rate (fuel_rate is an optional output).'''
    route = _route_with_results()
    route.ship_state_per_step = ShipState({'speed': route.ship_state_per_step['speed']})
    assert route.get_full_fuel() is None
    assert route.get_fuel_per_dist() is None
    assert route.get_power_type('fuel') is None


def test_get_speed_per_step():
    '''
    Test that the speed is taken from the ship state if provided and otherwise derived from the distance and time
    between waypoints (speed is an optional output of the consumption model).
    '''
    route = _route_with_results()
    np.testing.assert_allclose(route.get_speed_per_step().value, [6., 7.])

    route.ship_state_per_step = ShipState({'fuel_rate': route.ship_state_per_step['fuel_rate']})
    assert route.ship_state_per_step.get('speed') is None
    dists = geod.inverse(route.lats_per_step[:-1], route.lons_per_step[:-1], route.lats_per_step[1:],
                         route.lons_per_step[1:])['s12']
    speed = route.get_speed_per_step()
    assert speed.unit == u.m / u.s
    np.testing.assert_allclose(speed.value, dists / 3600.)


'''
    Test whether parameters in `RouteParams.get_per_waypoint_coords` are calculated correctly.
'''


def test_get_waypoint_coords():
    bs = 6 * u.meter / u.second
    start_time = datetime.strptime("2023-07-20T10:00Z", '%Y-%m-%dT%H:%MZ')
    route_lats = np.array([54.9, 54.7, 54.5, 54.2])
    route_lons = np.array([13.2, 13.4, 13.7, 13.9])

    start_lats_test = np.array([54.9, 54.7, 54.5])
    start_lons_test = np.array([13.2, 13.4, 13.7])
    dists_test = np.full(route_lats.shape[0] - 1, -99.)
    start_times_test = np.full(route_lats.shape[0] - 1, start_time)
    start_times_test[0] = start_time
    travel_times_test = np.full(route_lats.shape[0] - 1, timedelta(seconds=0.))

    for ipoint in range(3):
        start_lat = route_lats[ipoint]
        start_lon = route_lons[ipoint]
        end_lat = route_lats[ipoint + 1]
        end_lon = route_lons[ipoint + 1]

        dists_test[ipoint] = geod.inverse(
            [start_lat],
            [start_lon],
            [end_lat],
            [end_lon]
        )['s12'][0]
        travel_times_test[ipoint] = (dists_test[ipoint] * u.meter / bs).value
        if ipoint < 2:
            start_times_test[ipoint + 1] = start_times_test[ipoint] + timedelta(seconds=travel_times_test[ipoint])

    waypoint_dict = RouteParams.get_per_waypoint_coords(route_lons, route_lats, start_time, bs)

    assert np.all(start_lats_test == waypoint_dict['start_lats'])
    assert np.all(start_lons_test == waypoint_dict['start_lons'])
    assert np.all(dists_test == waypoint_dict['dist'].value)
    assert np.all(start_times_test == waypoint_dict['start_times'])
    assert np.all(travel_times_test == waypoint_dict['travel_times'].value)


'''
    Test whether parameters in `RouteParams.get_per_waypoint_coords` are calculated correctly for boat speed array.
'''


def test_get_waypoint_coords_bsarray():
    bs = np.array([6, 7, 8]) * u.meter / u.second
    start_time = datetime.strptime("2023-07-20T10:00Z", '%Y-%m-%dT%H:%MZ')
    route_lats = np.array([54.9, 54.7, 54.5, 54.2])
    route_lons = np.array([13.2, 13.4, 13.7, 13.9])

    start_lats_test = np.array([54.9, 54.7, 54.5])
    start_lons_test = np.array([13.2, 13.4, 13.7])
    dists_test = np.full(route_lats.shape[0] - 1, -99.)
    start_times_test = np.full(route_lats.shape[0] - 1, start_time)
    start_times_test[0] = start_time
    travel_times_test = np.full(route_lats.shape[0] - 1, timedelta(seconds=0.))

    for ipoint in range(3):
        start_lat = route_lats[ipoint]
        start_lon = route_lons[ipoint]
        end_lat = route_lats[ipoint + 1]
        end_lon = route_lons[ipoint + 1]

        dists_test[ipoint] = geod.inverse(
            [start_lat],
            [start_lon],
            [end_lat],
            [end_lon]
        )['s12'][0]
        travel_times_test[ipoint] = (dists_test[ipoint] * u.meter / bs[ipoint]).value
        if ipoint < 2:
            start_times_test[ipoint + 1] = start_times_test[ipoint] + timedelta(seconds=travel_times_test[ipoint])

    waypoint_dict = RouteParams.get_per_waypoint_coords(route_lons, route_lats, start_time, bs)

    assert np.all(start_lats_test == waypoint_dict['start_lats'])
    assert np.all(start_lons_test == waypoint_dict['start_lons'])
    assert np.all(dists_test == waypoint_dict['dist'].value)
    assert np.all(start_times_test == waypoint_dict['start_times'])
    assert np.all(travel_times_test == waypoint_dict['travel_times'].value)
