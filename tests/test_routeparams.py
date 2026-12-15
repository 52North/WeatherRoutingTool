import os
from datetime import datetime, timedelta

from geovectorslib import geod
import numpy as np
import pandas as pd
import pytest
from astropy import units as u

from WeatherRoutingTool.routeparams import RouteParams
from WeatherRoutingTool.ship.shipparams import ShipParams


def test_get_acc_variables(data_dir):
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

    sp = ShipParams(
        fuel_rate=fuel_rate,
        power=dummy * u.Watt,
        rpm=dummy * u.Hz,
        speed=dummy * u.m / u.s,
        r_calm=dummy * u.N,
        r_wind=dummy * u.N,
        r_waves=dummy * u.N,
        r_shallow=dummy * u.N,
        r_roughness=dummy * u.N,
        wave_height=dummy * u.m,
        wave_direction=dummy * u.rad,
        wave_period=dummy * u.second,
        u_currents=dummy * u.m / u.s,
        v_currents=dummy * u.m / u.s,
        u_wind_speed=dummy * u.m / u.s,
        v_wind_speed=dummy * u.m / u.s,
        pressure=dummy * u.kg / u.meter / u.second ** 2,
        air_temperature=dummy * u.deg_C,
        salinity=dummy * u.dimensionless_unscaled,
        water_temperature=dummy * u.deg_C,
        message=dummy,
        status=dummy

    )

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
        ship_params_per_step=sp
    )
    filename = os.path.join(data_dir, 'min_fuel_route_test.json')

    rp.write_to_geojson(filename)
    rp_test = RouteParams.from_file(filename)

    test_fuel = (1.12 + 1.13 + 1.15) * 3600 * u.kg
    test_dist = 3344981 * u.meter
    test_time = timedelta(hours=3)

    assert test_fuel == rp_test.get_full_fuel()
    assert np.allclose(test_dist, rp_test.get_full_dist())
    assert test_time == rp_test.get_full_travel_time()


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


def test_from_gzip_file(tmp_path):
    pytest.importorskip("pyarrow")  # parquet engine; skip if not installed

    times = pd.DatetimeIndex(['2022-12-19T00:00:00', '2022-12-19T01:00:00',
                              '2022-12-19T02:00:00', '2022-12-19T03:00:00'])
    df = pd.DataFrame({
        'Latitude': [40.0, 41.0, 42.0, 43.0],
        'Longitude': [4.0, 5.0, 6.0, 7.0],
        'SOG': [10.0, 10.5, 11.0, 11.5],
        'ME_LOAD': [50.0, 55.0, 60.0, 65.0],
        'ME_FUEL_OIL_CONSUMPTION_CALCULATED': [100.0, 110.0, 120.0, 130.0],
        'FORE_DRAUGHT_LEVEL': [6.0] * 4,
        'AFTER_DRAUGHT_LEVEL': [7.0] * 4,
        'POSITION': ['a', 'b', 'c', 'd'],
    }, index=times)
    filename = str(tmp_path / 'route.parquet')  # str: from_gzip_file concatenates it into a log message
    df.to_parquet(filename)

    lat, lon, time, sog, fore_draught, aft_draught, power, fuel_rate = RouteParams.from_gzip_file(filename)

    assert time == [datetime(2022, 12, 19, h) for h in range(4)]
    assert all(type(t) is datetime for t in time)
    assert np.allclose(lat, [40, 41, 42, 43])
    assert np.allclose(lon, [4, 5, 6, 7])
