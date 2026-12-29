import os
from datetime import datetime

import numpy as np
import pytest
from astropy import units as u
from geovectorslib import geod

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.algorithms.isobased import RoutingStep
from WeatherRoutingTool.config import set_up_logging
from WeatherRoutingTool.constraints.constraints import LandCrossing, PositiveConstraintPoint
from WeatherRoutingTool.ship.shipparams import ShipParams

set_up_logging()

'''
    test whether IsoBased.update_position() updates current_azimuth, lats/lons_per_step, dist_per_step correctly
        - boat crosses land
'''


def test_update_position_fail(isobased_algorithm, constraint_list):
    lat_start = 51.289444
    lon_start = 6.766667
    lat_end = 60.293333
    lon_end = 5.218056
    dist_travel = 1007.091 * 1000
    az = 355.113
    az_till_start = 330.558

    isobased_algorithm.lats_per_step = np.array([[lat_start, lat_start, lat_start, lat_start]])
    isobased_algorithm.lons_per_step = np.array([[lon_start, lon_start, lon_start, lon_start]])
    isobased_algorithm.course_per_step = np.array([[0, 0, 0, 0]]) * u.degree
    isobased_algorithm.dist_per_step = np.array([[0, 0, 0, 0]]) * u.meter

    isobased_algorithm.routing_step.init_step(
        lats_start=np.array([lat_start, lat_start, lat_start, lat_start]),
        lons_start=np.array([lon_start, lon_start, lon_start, lon_start]),
        courses=np.array([az, az, az, az]) * u.degree,
        time=None
    )
    isobased_algorithm.routing_step.delta_dist = np.array(
        [dist_travel, dist_travel, dist_travel, dist_travel]) * u.meter
    isobased_algorithm.current_course = np.array([az, az, az, az]) * u.degree

    land_crossing = LandCrossing()

    # is_constrained = [False for i in range(0, lat.shape[1])]
    constraint_list.add_neg_constraint(land_crossing)
    isobased_algorithm.check_bearing()
    isobased_algorithm.check_constraints(constraint_list)
    isobased_algorithm.update_position()
    lats_test = np.array([[lat_end, lat_end, lat_end, lat_end], [lat_start, lat_start, lat_start, lat_start]])
    lons_test = np.array([[lon_end, lon_end, lon_end, lon_end], [lon_start, lon_start, lon_start, lon_start]])
    dist_test = np.array([[dist_travel, dist_travel, dist_travel, dist_travel], [0, 0, 0, 0]]) * u.meter
    az_test = np.array([[az, az, az, az], [0, 0, 0, 0]]) * u.degree
    current_course_test = np.array([az_till_start, az_till_start, az_till_start, az_till_start]) * u.degree

    assert np.allclose(lats_test, isobased_algorithm.lats_per_step, 0.01)
    assert np.allclose(lons_test, isobased_algorithm.lons_per_step, 0.01)
    assert np.allclose(isobased_algorithm.current_course, current_course_test, 0.1)
    assert np.array_equal(isobased_algorithm.dist_per_step, dist_test)
    assert np.array_equal(isobased_algorithm.course_per_step, az_test)

    assert np.array_equal(isobased_algorithm.full_dist_traveled, np.array([0, 0, 0, 0]))


'''
    test whether IsoBased.update_position() updates current_azimuth, lats/lons_per_step, dist_per_step correctly
        - no land crossing
'''


def test_update_position_success(isobased_algorithm, constraint_list):
    lat_start = 53.55
    lon_start = 5.45
    # lat_end = 53.45
    # lon_end = 3.72
    dist_travel = 1007.091 * 1000
    az = 355.113
    # az_till_start = 330.558

    isobased_algorithm.lats_per_step = np.array([[lat_start, lat_start, lat_start, lat_start]])
    isobased_algorithm.lons_per_step = np.array([[lon_start, lon_start, lon_start, lon_start]])
    isobased_algorithm.course_per_step = np.array([[0, 0, 0, 0]]) * u.degree
    isobased_algorithm.dist_per_step = np.array([[0, 0, 0, 0]]) * u.meter
    isobased_algorithm.current_course = np.array([az, az, az, az]) * u.degree

    isobased_algorithm.routing_step.init_step(
        lats_start=np.array([lat_start, lat_start, lat_start, lat_start]),
        lons_start=np.array([lon_start, lon_start, lon_start, lon_start]),
        courses=np.array([az, az, az, az]) * u.degree,
        time=None
    )
    isobased_algorithm.routing_step.delta_dist = np.array(
        [dist_travel, dist_travel, dist_travel, dist_travel]) * u.meter

    land_crossing = LandCrossing()

    # is_constrained = [False for i in range(0, lat.shape[1])]
    constraint_list.add_neg_constraint(land_crossing)

    isobased_algorithm.check_bearing()
    isobased_algorithm.check_constraints(constraint_list)
    isobased_algorithm.update_position()

    no_constraints = isobased_algorithm.full_dist_traveled > 0
    assert np.array_equal(no_constraints, np.array([1, 1, 1, 1]))


##
# test wheather IsoBased::checkbearing correcly sets route_reached_destination to True and whether the returned
# variables are correct
def test_check_bearing_true(isobased_algorithm):
    lat_start = 54.87
    lon_start = 13.33
    lat_end = 54.9
    lon_end = 13.46

    az = 68.087
    az_test = np.array([az, az, az, az]) * u.degree
    lon_test = np.array([lon_end, lon_end, lon_end, lon_end])
    lat_test = np.array([lat_end, lat_end, lat_end, lat_end])

    isobased_algorithm.lats_per_step = np.array([[lat_start, lat_start, lat_start, lat_start]])
    isobased_algorithm.lons_per_step = np.array([[lon_start, lon_start, lon_start, lon_start]])
    isobased_algorithm.course_per_step = np.array([[0, 0, 0, 0]]) * u.degree
    isobased_algorithm.dist_per_step = np.array([[0, 0, 0, 0]]) * u.meter
    isobased_algorithm.current_course = np.array([az, az, az, az]) * u.degree

    isobased_algorithm.routing_step.init_step(
        lats_start=np.array([lat_start, lat_start, lat_start, lat_start]),
        lons_start=np.array([lon_start, lon_start, lon_start, lon_start]),
        courses=np.array([az, az, az, az]) * u.degree,
        time=None
    )
    isobased_algorithm.routing_step.delta_dist = np.array([10000000, 10000000, 10000000, 10000]) * u.meter

    isobased_algorithm.finish = (lat_end, lon_end)
    isobased_algorithm.finish_temp = isobased_algorithm.finish

    isobased_algorithm.check_bearing()

    assert isobased_algorithm.status.state == "some_reached_destination"
    assert np.allclose(isobased_algorithm.routing_step.get_courses(), az_test, 0.1)
    assert np.array_equal(isobased_algorithm.routing_step.get_end_point('lon'), lon_test)
    assert np.array_equal(isobased_algorithm.routing_step.get_end_point('lat'), lat_test)


##
# test wheather IsoBased::checkbearing correcly leaves route_reached_destination untouched if travelled distance is
# small enough
def test_check_bearing_false(isobased_algorithm):
    lat_start = 54.87
    lon_start = 13.33
    # lat_end = 54.9
    # lon_end = 13.46

    az = 355.113
    # az_till_start = 330.558

    isobased_algorithm.routing_step.init_step(
        lats_start=np.array([lat_start, lat_start, lat_start, lat_start]),
        lons_start=np.array([lon_start, lon_start, lon_start, lon_start]),
        courses=np.array([az, az, az, az]) * u.degree,
        time=None
    )
    isobased_algorithm.routing_step.delta_dist = np.array([10000, 10000, 10000, 10000]) * u.meter
    isobased_algorithm.check_bearing()

    assert isobased_algorithm.status.state == "routing"


##
# test whether IsoFuel::get_delta_variables_netCDF_last_step returns correct dist and delta_time. delta_fuel can't be
# tested
# with sensible amount of work
def test_get_delta_variables_last_step(config_dir, isofuel_algorithm):
    lat_start = 54.87
    lon_start = 13.33
    lat_end = 54.9
    lon_end = 13.46
    boat_speed = 20 * u.meter / u.second

    az = 68.087
    dist_test = np.array([8987, 8987, 8987, 8987]) * u.meter
    time_test = dist_test / boat_speed

    ##
    # initialise routing alg
    isofuel_algorithm.lats_per_step = np.array([[lat_start, lat_start, lat_start, lat_start]])
    isofuel_algorithm.lons_per_step = np.array([[lon_start, lon_start, lon_start, lon_start]])
    isofuel_algorithm.course_per_step = np.array([[0, 0, 0, 0]]) * u.degree
    isofuel_algorithm.dist_per_step = np.array([[0, 0, 0, 0]]) * u.meter
    isofuel_algorithm.time = np.array(
        [datetime.now(), datetime.now(), datetime.now(), datetime.now()])
    isofuel_algorithm.current_course = np.array([az, az, az, az]) * u.degree
    isofuel_algorithm.finish = (lat_end, lon_end)
    isofuel_algorithm.finish_temp = (lat_end, lon_end)

    ship_params = ShipParams.set_default_array()
    delta_time, delta_fuel, dist = isofuel_algorithm.get_delta_variables_netCDF_last_step(ship_params, boat_speed)

    assert np.allclose(dist, dist_test, 0.1)
    assert np.allclose(delta_time, time_test, 0.1)


'''
    Test whether shapes of arrays are sensible after define_courses()
'''


def test_define_courses_array_shapes(isobased_algorithm):
    nof_hdgs_segments = 4
    hdgs_increments = 1

    # current_var = isobased_algorithm.get_current_azimuth()
    isobased_algorithm.set_course_segments(nof_hdgs_segments, hdgs_increments)

    isobased_algorithm.define_courses()
    # checking 2D arrays
    assert isobased_algorithm.lats_per_step.shape[1] == nof_hdgs_segments + 1
    assert isobased_algorithm.dist_per_step.shape == isobased_algorithm.lats_per_step.shape
    assert isobased_algorithm.course_per_step.shape == isobased_algorithm.lats_per_step.shape
    assert isobased_algorithm.shipparams_per_step.speed.shape == isobased_algorithm.lats_per_step.shape
    assert isobased_algorithm.shipparams_per_step.fuel_rate.shape == isobased_algorithm.lats_per_step.shape
    assert isobased_algorithm.absolutefuel_per_step.shape == isobased_algorithm.lats_per_step.shape

    # checking 1D arrays
    assert isobased_algorithm.full_time_traveled.shape[0] == nof_hdgs_segments + 1
    assert isobased_algorithm.full_dist_traveled.shape == isobased_algorithm.full_time_traveled.shape
    assert isobased_algorithm.time.shape == isobased_algorithm.full_time_traveled.shape


'''
    test whether routing step variables at the start of a routing procedure are correctly filled
'''


def test_define_courses_current_course_filling(isobased_algorithm):
    start = (38.192, 13.392)
    finish = (41.349, 2.188)

    new_course = geod.inverse([start[0]], [start[1]], [finish[0]], [finish[1]])
    new_course['azi1'] = new_course['azi1']

    isobased_algorithm.define_courses()

    # checking current_course
    reference_shape = isobased_algorithm.lats_per_step.shape[1]
    assert isobased_algorithm.routing_step.get_courses().shape[0] == reference_shape
    assert isobased_algorithm.routing_step.get_start_point('lat').shape[0] == reference_shape
    assert isobased_algorithm.routing_step.get_start_point('lon').shape[0] == reference_shape

    test_current_course = np.array(
        [new_course['azi1'] + 2, new_course['azi1'] + 1, new_course['azi1'],
         new_course['azi1'] - 1, new_course['azi1'] - 2]) * u.degree

    for i in range(0, test_current_course.shape[0]):
        assert test_current_course[i] == isobased_algorithm.routing_step.get_courses()[i]
        assert start[1] == isobased_algorithm.routing_step.get_start_point('lon')[i]
        assert start[0] == isobased_algorithm.routing_step.get_start_point('lat')[i]


'''
    test whether indices survive the pruning which maximise the total distance traveled
'''


def test_pruning_select_correct_idxs(isobased_algorithm):
    nof_hdgs_segments = 8
    hdgs_increments = 1

    isobased_algorithm.set_course_segments(nof_hdgs_segments, hdgs_increments)
    isobased_algorithm.define_courses()

    courses = np.array([15, 16, 22, 23, 44, 45, 71, 72, 74]) * u.degree
    isobased_algorithm.routing_step.update_start_step(
        lats=isobased_algorithm.routing_step.get_start_point('lat'),
        lons=isobased_algorithm.routing_step.get_start_point('lon'),
        courses=courses,
        time=isobased_algorithm.routing_step.get_time()
    )

    pruning_bins = np.array([10, 20, 40, 60, 80]) * u.degree
    isobased_algorithm.full_time_traveled = np.random.rand(9)
    fuel_rate = np.random.rand(1, 9)
    speed_per_step = np.random.rand(1, 9)
    isobased_algorithm.full_dist_traveled = np.array([1, 5, 6, 1, 2, 7, 10, 1, 8])
    isobased_algorithm.dist_per_step = np.array([isobased_algorithm.full_dist_traveled])
    isobased_algorithm.course_per_step = np.array([isobased_algorithm.routing_step.get_courses()]) * u.degree

    sp = ShipParams(
        fuel_rate=fuel_rate * u.kg / u.second,
        power=np.full(fuel_rate.shape, 0) * u.Watt,
        rpm=np.full(fuel_rate.shape, 0) * u.Hz,
        speed=speed_per_step * u.meter / u.second,
        r_calm=np.full(fuel_rate.shape, 0) * u.newton,
        r_wind=np.full(fuel_rate.shape, 0) * u.newton,
        r_waves=np.full(fuel_rate.shape, 0) * u.newton,
        r_shallow=np.full(fuel_rate.shape, 0) * u.newton,
        r_roughness=np.full(fuel_rate.shape, 0) * u.newton,
        wave_height=np.full(fuel_rate.shape, 0) * u.meter,
        wave_direction=np.full(fuel_rate.shape, 0) * u.radian,
        wave_period=np.full(fuel_rate.shape, 0) * u.second,
        u_currents=np.full(fuel_rate.shape, 0) * u.meter / u.second,
        v_currents=np.full(fuel_rate.shape, 0) * u.meter / u.second,
        u_wind_speed=np.full(fuel_rate.shape, 0) * u.meter / u.second,
        v_wind_speed=np.full(fuel_rate.shape, 0) * u.meter / u.second,
        pressure=np.full(fuel_rate.shape, 0) * u.kg / u.meter / u.second ** 2,
        air_temperature=np.full(fuel_rate.shape, 0) * u.deg_C,
        salinity=np.full(fuel_rate.shape, 0) * u.dimensionless_unscaled,
        water_temperature=np.full(fuel_rate.shape, 0) * u.deg_C,
        status=np.full(fuel_rate.shape, 0),
        message=np.full(fuel_rate.shape, 0)
    )
    isobased_algorithm.shipparams_per_step = sp

    cur_course_test = np.array([16, 22, 45, 71]) * u.degree
    full_dist_test = np.array([5, 6, 7, 10])
    full_time_test = np.array(
        [isobased_algorithm.full_time_traveled[1], isobased_algorithm.full_time_traveled[2],
         isobased_algorithm.full_time_traveled[5], isobased_algorithm.full_time_traveled[6]])

    full_fuel_test = np.array(
        [fuel_rate[0, 1], fuel_rate[0, 2], fuel_rate[0, 5], fuel_rate[0, 6]]) * u.kg / u.second
    speed_ps_test = np.array([speed_per_step[0, 1], speed_per_step[0, 2],
                              speed_per_step[0, 5], speed_per_step[0, 6]]) * u.meter / u.second
    lat_test = np.array([[38.192, 38.192, 38.192, 38.192]])
    lon_test = np.array([[13.392, 13.392, 13.392, 13.392]])
    time_single = datetime(2025, 4, 1, 11, 11)
    time_test = np.array([time_single, time_single, time_single, time_single])

    isobased_algorithm.prune_groups = 'courses'
    isobased_algorithm.pruning(True, pruning_bins)

    assert np.array_equal(cur_course_test, isobased_algorithm.routing_step.courses)
    assert np.array_equal(full_time_test, isobased_algorithm.full_time_traveled)
    assert np.array_equal(full_dist_test, isobased_algorithm.full_dist_traveled)

    assert np.array_equal(cur_course_test, isobased_algorithm.course_per_step[0])
    assert np.array_equal(full_dist_test, isobased_algorithm.dist_per_step[0])
    assert np.array_equal(full_fuel_test, isobased_algorithm.shipparams_per_step.fuel_rate[0])
    assert np.array_equal(speed_ps_test, isobased_algorithm.shipparams_per_step.speed[0])
    assert np.array_equal(lat_test, isobased_algorithm.lats_per_step)
    assert np.array_equal(lon_test, isobased_algorithm.lons_per_step)
    assert np.array_equal(time_test, isobased_algorithm.time)


'''
    test shape and content of 'move' for known distance, start and end points
'''


def test_check_bearing(isobased_algorithm):
    lat_start = 51.289444
    lon_start = 6.766667
    lat_end = 60.293333
    lon_end = 5.218056
    dist_travel = 1007.091 * 1000
    az = 355.113

    isobased_algorithm.lats_per_step = np.array([[lat_start, lat_start, lat_start, lat_start]])
    isobased_algorithm.lons_per_step = np.array([[lon_start, lon_start, lon_start, lon_start]])
    isobased_algorithm.current_course = np.array([az, az, az, az]) * u.degree

    isobased_algorithm.routing_step.init_step(
        lats_start=np.array([lat_start, lat_start, lat_start, lat_start]),
        lons_start=np.array([lon_start, lon_start, lon_start, lon_start]),
        courses=np.array([az, az, az, az]) * u.degree,
        time=None
    )
    isobased_algorithm.routing_step.delta_dist = np.array(
        [dist_travel, dist_travel, dist_travel, dist_travel]) * u.meter

    lats_test = np.array([[lat_end, lat_end, lat_end, lat_end], [lat_start, lat_start, lat_start, lat_start]])
    lons_test = np.array([[lon_end, lon_end, lon_end, lon_end], [lon_start, lon_start, lon_start, lon_start]])

    isobased_algorithm.check_bearing()

    # print('lats_test[0]', lats_test[0])
    # print('lons_test[0]', lons_test[0])

    print('end_point_lat: ', type(isobased_algorithm.routing_step.lats[1][0]))

    assert np.allclose(lats_test[0], isobased_algorithm.routing_step.lats[1], 0.01)
    assert np.allclose(lons_test[0], isobased_algorithm.routing_step.get_end_point('lon'), 0.01)


'''
    For a test case with two branches each with 2 route segments, routes of both branches are reaching the
    destination (dist > dist_to_dest). Test whether the routes reaching the destination are found for every branch.
'''


def test_find_every_route_reaching_destination_testtwobranches(isobased_algorithm):
    isobased_algorithm.lats_per_step = np.array([[37.67, 37.67, 37.66, 37.66], [37.42, 37.42, 37.43, 37.43]])
    isobased_algorithm.lons_per_step = np.array(
        [[-123.76, -123.50, -123.32, -123.09], [-123.61, -123.61, -123.23, -123.23]])
    isobased_algorithm.finish = (37.53, -123.24)
    isobased_algorithm.current_last_step_dist = np.array([2, 2, 2, 0]) * u.meter
    isobased_algorithm.current_last_step_dist_to_dest = np.array([1, 1, 1, 1]) * u.meter
    isobased_algorithm.shipparams_per_step = ShipParams.set_default_array()
    isobased_algorithm.absolutefuel_per_step = np.array([[1, 0, 1, 1], [1, 1, 1, 1]]) * u.kg

    isobased_algorithm.find_every_route_reaching_destination()
    assert isobased_algorithm.current_step_routes['st_index'][0] == 1
    assert isobased_algorithm.current_step_routes['st_index'][1] == 2
    assert isobased_algorithm.current_step_routes.shape[0] == 2
    assert isobased_algorithm.next_step_routes.shape[0] == 0


'''
    For a test case with two branches each with 2 route segments, routes of only one branch are reaching the
    destination (dist > dist_to_dest). Test whether the routes reaching the destination are found and written to
    current_step_routes and the routes from the branch of which none reaches the destination are passed to
    next_step_routes.
'''


def test_find_every_route_reaching_destination_testonebranch(isobased_algorithm):
    isobased_algorithm.lats_per_step = np.array([[37.67, 37.67, 37.66, 37.66], [37.42, 37.42, 37.43, 37.43]])
    isobased_algorithm.lons_per_step = np.array(
        [[-123.76, -123.50, -123.32, -123.09], [-123.61, -123.61, -123.23, -123.23]])
    isobased_algorithm.finish = (37.53, -123.24)
    isobased_algorithm.current_last_step_dist = np.array([2, 2, 0, 0]) * u.meter
    isobased_algorithm.current_last_step_dist_to_dest = np.array([1, 1, 1, 1]) * u.meter
    isobased_algorithm.shipparams_per_step = ShipParams.set_default_array()
    isobased_algorithm.absolutefuel_per_step = np.array([[1, 0, 1, 1], [1, 1, 1, 1]]) * u.kg

    isobased_algorithm.find_every_route_reaching_destination()
    assert isobased_algorithm.current_step_routes['st_index'][0] == 1
    assert isobased_algorithm.current_step_routes.shape[0] == 1
    assert isobased_algorithm.next_step_routes.shape[0] == 2
    assert isobased_algorithm.next_step_routes['st_index'][0] == 2
    assert isobased_algorithm.next_step_routes['st_index'][1] == 3


'''
    For a test case with two branches each with 2 route segments, routes of both branches are reaching the
    destination (dist > dist_to_dest). As the routes of the first branch split only in the last routing step and
    have been propagated to the destination, they constitute duplicates. Test whether only one of the duplicates is
    selected for the final route_list. Test also, whether the remaining routes are sorted correctly according to fuel.
'''


def test_find_routes_testduplicates(isobased_algorithm):
    isobased_algorithm.lats_per_step = np.array([[37.67, 37.67, 37.66, 37.66], [37.42, 37.42, 37.43, 37.43]])
    isobased_algorithm.lons_per_step = np.array(
        [[-123.76, -123.76, -123.32, -123.09], [-123.61, -123.61, -123.23, -123.23]])

    isobased_algorithm.finish = (37.53, -123.24)
    isobased_algorithm.current_last_step_dist = np.array([2, 2, 2, 0]) * u.meter
    isobased_algorithm.current_last_step_dist_to_dest = np.array([1, 1, 1, 1]) * u.meter
    isobased_algorithm.shipparams_per_step = ShipParams.set_default_array()
    isobased_algorithm.shipparams_per_step.fuel_rate = np.array([[2, 2, 1, 1], [1, 1, 1, 1]]) * u.kg / u.second
    isobased_algorithm.absolutefuel_per_step = np.array([[2, 2, 1, 1], [1, 1, 1, 1]]) * u.kg

    # definitions necessary only for completness
    isobased_algorithm.shipparams_per_step.speed = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.meter / u.second
    isobased_algorithm.shipparams_per_step.power = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.Watt
    isobased_algorithm.shipparams_per_step.rpm = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.Hz
    isobased_algorithm.shipparams_per_step.r_wind = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.newton
    isobased_algorithm.shipparams_per_step.r_calm = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.newton
    isobased_algorithm.shipparams_per_step.r_waves = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.newton
    isobased_algorithm.shipparams_per_step.r_shallow = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.newton
    isobased_algorithm.shipparams_per_step.r_roughness = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.newton
    isobased_algorithm.shipparams_per_step.wave_height = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.meter
    isobased_algorithm.shipparams_per_step.wave_direction = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.radian
    isobased_algorithm.shipparams_per_step.wave_period = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.second
    isobased_algorithm.shipparams_per_step.u_currents = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.meter / u.second
    isobased_algorithm.shipparams_per_step.v_currents = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.meter / u.second
    isobased_algorithm.shipparams_per_step.u_wind_speed = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.meter / u.second
    isobased_algorithm.shipparams_per_step.v_wind_speed = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.meter / u.second
    isobased_algorithm.shipparams_per_step.pressure = np.array(
        [[0, 0, 0, 0], [0, 0, 0, 0]]) * u.kg / u.meter / u.second ** 2
    isobased_algorithm.shipparams_per_step.air_temperature = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.deg_C
    isobased_algorithm.shipparams_per_step.salinity = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.dimensionless_unscaled
    isobased_algorithm.shipparams_per_step.water_temperature = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.deg_C
    isobased_algorithm.shipparams_per_step.status = np.array([[0, 0, 0, 0], [0, 0, 0, 0]])
    isobased_algorithm.shipparams_per_step.message = np.array([[0, 0, 0], [0, 0, 0]])
    isobased_algorithm.course_per_step = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.degree
    isobased_algorithm.dist_per_step = np.array([[0, 0, 0, 0], [0, 0, 0, 0]]) * u.meter

    isobased_algorithm.starttime_per_step = np.array([[0, 0, 0, 0], [0, 0, 0, 0]])
    isobased_algorithm.time = np.array([0, 0, 0, 0])
    isobased_algorithm.path_to_route_folder = None
    isobased_algorithm.figure_path = None

    isobased_algorithm.find_every_route_reaching_destination()
    isobased_algorithm.find_routes_reaching_destination_in_current_step(2)
    assert isobased_algorithm.current_step_routes['st_index'][0] == 0
    assert isobased_algorithm.current_step_routes['st_index'][1] == 2
    assert isobased_algorithm.current_step_routes.shape[0] == 2
    assert isobased_algorithm.next_step_routes.shape[0] == 0
    assert isobased_algorithm.route_list[0].lons_per_step[1] == -123.32
    assert isobased_algorithm.route_list[1].lons_per_step[1] == -123.76


def test_branch_based_pruning(isobased_algorithm):
    isobased_algorithm.lats_per_step = np.array([[37.68, 37.67, 37.66, 37.65, 37.64, 37.63],
                                                 [37.42, 37.42, 37.42, 37.43, 37.43, 37.43]])
    isobased_algorithm.lons_per_step = np.array([[-123.10, -123.76, -123.32, -123.09, -123.07, -123.06],
                                                 [-123.61, -123.61, -123.61, -123.23, -123.23, -123.23]])
    isobased_algorithm.full_dist_traveled = np.array([1, 2, 3, 2, 3, 1])

    isobased_algorithm.prune_groups = 'branch'

    idxs = isobased_algorithm.branch_based_pruning()
    idxs_test = [2, 4]

    assert np.array_equal(np.array(idxs), np.array(idxs_test))


def test_routing_init_step():
    lats = np.array([1.2, 1.3, 1.4, 1.5])
    lons = np.array([2.2, 2.3, 2.4, 2.5])
    courses = np.array([3.2, 3.3, 3.4, 3.5]) * u.degree
    time = np.full(4, datetime(2025, 5, 1, 11, 11))

    rs = RoutingStep()
    rs.init_step(
        lats_start=lats,
        lons_start=lons,
        courses=courses,
        time=time
    )
    dummy_end = np.full(4, -99)

    assert np.array_equal(rs.lats[0], lats)
    assert np.array_equal(rs.lons[0], lons)
    assert np.array_equal(rs.courses, courses)
    assert np.array_equal(rs.departure_time, time)
    assert np.array_equal(rs.lats[1], dummy_end)
    assert np.array_equal(rs.lons[1], dummy_end)


def test_routing_step_update_start_step():
    lats_new = np.array([1.2, 1.3, 1.4, 1.5])
    lons_new = np.array([2.2, 2.3, 2.4, 2.5])
    courses_new = np.array([3.2, 3.3, 3.4, 3.5]) * u.degree
    time_new = np.full(4, datetime(2025, 5, 1, 11, 11))

    rs = RoutingStep()
    lats_start = np.array([4.2, 4.3, 4.4, 4.5])
    lons_start = np.array([5.2, 5.3, 5.4, 5.5])
    courses_start = np.array([6.2, 6.3, 6.4, 6.5]) * u.degree
    time_start = np.full(4, datetime(2025, 4, 1, 11, 11))

    rs.init_step(
        lats_start=lats_start,
        lons_start=lons_start,
        courses=courses_start,
        time=time_start
    )
    rs.print()
    rs.update_start_step(
        lats=lats_new,
        lons=lons_new,
        courses=courses_new,
        time=time_new
    )

    dummy_end = np.full(4, -99)

    assert np.array_equal(rs.lats[0], lats_new)
    assert np.array_equal(rs.lons[0], lons_new)
    assert np.array_equal(rs.courses, courses_new)
    assert np.array_equal(rs.departure_time, time_new)
    assert np.array_equal(rs.lats[1], dummy_end)
    assert np.array_equal(rs.lons[1], dummy_end)


def test_routing_step_update_end_step():
    lats_new = np.array([1.2, 1.3, 1.4, 1.5])
    lons_new = np.array([2.2, 2.3, 2.4, 2.5])

    rs = RoutingStep()
    lats_start = np.array([4.2, 4.3, 4.4, 4.5])
    lons_start = np.array([5.2, 5.3, 5.4, 5.5])
    courses_start = np.array([6.2, 6.3, 6.4, 6.5]) * u.degree
    time_start = np.full(4, datetime(2025, 4, 1, 11, 11))

    rs.init_step(
        lats_start=lats_start,
        lons_start=lons_start,
        courses=courses_start,
        time=time_start
    )
    rs.print()
    rs.update_end_step(
        lats=lats_new,
        lons=lons_new
    )

    assert np.array_equal(rs.lats[1], lats_new)
    assert np.array_equal(rs.lons[1], lons_new)
    assert np.array_equal(rs.departure_time, time_start)
    assert np.array_equal(rs.lats[0], lats_start)
    assert np.array_equal(rs.lons[0], lons_start)
    assert np.array_equal(rs.courses, courses_start)


def test_check_for_positive_constraints_unpacks_gcr_course_temp(isobased_algorithm, constraint_list):
    start = (38.192, 13.392)
    waypoint = (40.0, 8.0)
    finish = (41.349, 2.188)

    isobased_algorithm.start = start
    isobased_algorithm.finish = finish
    constraint_list.add_pos_constraint(PositiveConstraintPoint(*waypoint))

    isobased_algorithm.check_for_positive_constraints(constraint_list)

    expected_azi, _ = isobased_algorithm.calculate_gcr(start, waypoint)
    assert isobased_algorithm.start_temp == start
    assert isobased_algorithm.finish_temp == waypoint
    assert isobased_algorithm.gcr_course_temp.unit == u.degree
    assert isobased_algorithm.gcr_course_temp.shape == isobased_algorithm.gcr_course.shape
    assert np.allclose(isobased_algorithm.gcr_course_temp.value, expected_azi)


def test_depart_from_waypoint_unpacks_gcr_course_temp(isobased_algorithm, constraint_list):
    start = (38.192, 13.392)
    waypoint = (40.0, 8.0)
    finish = (41.349, 2.188)

    isobased_algorithm.figure_path = None
    isobased_algorithm.start = start
    isobased_algorithm.finish = finish
    isobased_algorithm.define_courses()
    isobased_algorithm.lats_per_step = np.array([[waypoint[0]]])
    isobased_algorithm.lons_per_step = np.array([[waypoint[1]]])
    isobased_algorithm.course_per_step = np.array([[0]]) * u.degree
    isobased_algorithm.dist_per_step = np.array([[0]]) * u.meter
    isobased_algorithm.starttime_per_step = np.array([[isobased_algorithm.departure_time]])
    isobased_algorithm.absolutefuel_per_step = np.array([[0]]) * u.kg
    isobased_algorithm.shipparams_per_step = ShipParams.set_default_array()

    constraint_list.add_pos_constraint(PositiveConstraintPoint(*waypoint))
    isobased_algorithm.check_for_positive_constraints(constraint_list)
    isobased_algorithm.depart_from_waypoint(constraint_list)

    expected_azi, _ = isobased_algorithm.calculate_gcr(waypoint, finish)
    assert isobased_algorithm.start_temp == waypoint
    assert isobased_algorithm.finish_temp == finish
    assert isobased_algorithm.gcr_course_temp.unit == u.degree
    assert isobased_algorithm.gcr_course_temp.shape == isobased_algorithm.gcr_course.shape
    assert np.allclose(isobased_algorithm.gcr_course_temp.value, expected_azi)


def test_pruning_gcr_centered_with_positive_constraint(isobased_algorithm, constraint_list):
    start = (38.192, 13.392)
    waypoint = (40.0, 8.0)
    finish = (41.349, 2.188)

    isobased_algorithm.start = start
    isobased_algorithm.finish = finish
    isobased_algorithm.set_pruning_settings(
        sector_deg_half=90,
        seg=4,
        prune_groups='courses',
        prune_symmetry_axis='gcr'
    )
    constraint_list.add_pos_constraint(PositiveConstraintPoint(*waypoint))
    isobased_algorithm.check_for_positive_constraints(constraint_list)

    expected_azi = isobased_algorithm.gcr_course_temp.value[0]
    p_winner = geod.direct([start[0]], [start[1]], [expected_azi + 5], [100000])
    p_shorter = geod.direct([start[0]], [start[1]], [expected_azi + 10], [50000])
    lats = np.array([p_winner['lat2'][0], p_shorter['lat2'][0]])
    lons = np.array([p_winner['lon2'][0], p_shorter['lon2'][0]])
    courses = np.array([expected_azi + 5, expected_azi + 10]) * u.degree

    isobased_algorithm.lats_per_step = np.array([lats])
    isobased_algorithm.lons_per_step = np.array([lons])
    isobased_algorithm.course_per_step = np.array([courses.value]) * u.degree
    isobased_algorithm.dist_per_step = np.array([[100000.0, 50000.0]]) * u.meter
    isobased_algorithm.full_dist_traveled = np.array([100000.0, 50000.0])
    isobased_algorithm.full_time_traveled = np.array([10000.0, 10000.0]) * u.s
    isobased_algorithm.time = np.array([isobased_algorithm.departure_time, isobased_algorithm.departure_time])
    isobased_algorithm.routing_step.init_step(
        lats_start=np.array([start[0], start[0]]),
        lons_start=np.array([start[1], start[1]]),
        courses=courses,
        time=isobased_algorithm.time
    )
    isobased_algorithm.shipparams_per_step = ShipParams.set_default_array()
    isobased_algorithm.shipparams_per_step.speed = np.array([[5.0, 5.0]]) * u.meter / u.second
    isobased_algorithm.shipparams_per_step.fuel_rate = np.array([[1.0, 1.0]]) * u.kg / u.second
    isobased_algorithm.shipparams_per_step.power = np.array([[1.0, 1.0]]) * u.Watt
    isobased_algorithm.shipparams_per_step.rpm = np.array([[1.0, 1.0]]) * u.Hz
    isobased_algorithm.shipparams_per_step.r_calm = np.array([[0.0, 0.0]]) * u.newton
    isobased_algorithm.shipparams_per_step.r_wind = np.array([[0.0, 0.0]]) * u.newton
    isobased_algorithm.shipparams_per_step.r_waves = np.array([[0.0, 0.0]]) * u.newton
    isobased_algorithm.shipparams_per_step.r_shallow = np.array([[0.0, 0.0]]) * u.newton
    isobased_algorithm.shipparams_per_step.r_roughness = np.array([[0.0, 0.0]]) * u.newton
    isobased_algorithm.shipparams_per_step.wave_height = np.array([[0.0, 0.0]]) * u.meter
    isobased_algorithm.shipparams_per_step.wave_direction = np.array([[0.0, 0.0]]) * u.radian
    isobased_algorithm.shipparams_per_step.wave_period = np.array([[0.0, 0.0]]) * u.second
    isobased_algorithm.shipparams_per_step.u_currents = np.array([[0.0, 0.0]]) * u.meter / u.second
    isobased_algorithm.shipparams_per_step.v_currents = np.array([[0.0, 0.0]]) * u.meter / u.second
    isobased_algorithm.shipparams_per_step.u_wind_speed = np.array([[0.0, 0.0]]) * u.meter / u.second
    isobased_algorithm.shipparams_per_step.v_wind_speed = np.array([[0.0, 0.0]]) * u.meter / u.second
    isobased_algorithm.shipparams_per_step.pressure = np.array([[0.0, 0.0]]) * u.kg / u.meter / u.second ** 2
    isobased_algorithm.shipparams_per_step.air_temperature = np.array([[0.0, 0.0]]) * u.deg_C
    isobased_algorithm.shipparams_per_step.salinity = np.array([[0.0, 0.0]]) * u.dimensionless_unscaled
    isobased_algorithm.shipparams_per_step.water_temperature = np.array([[0.0, 0.0]]) * u.deg_C
    isobased_algorithm.shipparams_per_step.status = np.array([[0, 0]])
    isobased_algorithm.shipparams_per_step.message = np.array([['', '']])

    isobased_algorithm.pruning_gcr_centered(trim=True)

    assert isobased_algorithm.status.error != 'pruning_error'
    assert isobased_algorithm.lats_per_step.shape[1] == 1
    assert np.isclose(isobased_algorithm.full_dist_traveled[0], 100000.0)
    assert np.isclose(isobased_algorithm.course_per_step[0, 0].value, expected_azi + 5)
