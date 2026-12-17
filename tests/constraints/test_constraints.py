import os
from datetime import datetime

import numpy as np
import xarray as xr
from astropy import units as u

from WeatherRoutingTool.config import set_up_logging
from WeatherRoutingTool.environmental_data.providers import FileProvider
from WeatherRoutingTool.environmental_data.service import EnvironmentalDataService
from WeatherRoutingTool.constraints.constraints import (ConstraintsList, ConstraintPars, LandCrossing,
                                                        RunTestContinuousChecks, WaterDepth,
                                                        StatusCodeError, StayInTime)
from WeatherRoutingTool.utils.maps import Map

set_up_logging()

'''
    test adding of negative constraint to ConstraintsList.negativ_constraints
'''


def test_add_neg_constraint(constraint_list):
    land_crossing = LandCrossing()

    constraint_list.add_neg_constraint(land_crossing, 'continuous')
    assert len(constraint_list.negative_constraints_continuous) == 1
    assert constraint_list.neg_cont_size == 1


'''
    test elements of is_constrained for single end point on land and in sea
'''


def test_safe_endpoint_land_crossing(constraint_list):
    lat = np.array([52.7, 53.04])
    lon = np.array([4.04, 5.66])
    time = 0

    land_crossing = LandCrossing()

    is_constrained = [False for i in range(0, lat.shape[0])]
    constraint_list.add_neg_constraint(land_crossing)
    is_constrained = constraint_list.safe_endpoint(lat, lon, time, is_constrained)
    assert is_constrained[0] == 0
    assert is_constrained[1] == 1


'''
    test elements of is_constrained for investigation of crossing land
'''


def test_safe_crossing_land_crossing(constraint_list):
    lat = np.array([[52.70, 53.55], [52.76, 53.45], ])
    lon = np.array([[4.04, 5.45], [5.40, 3.72]])
    time = 0

    land_crossing = LandCrossing()

    is_constrained = [False for i in range(0, lat.shape[1])]
    constraint_list.add_neg_constraint(land_crossing)
    is_constrained = constraint_list.safe_crossing(lat[1, :], lon[1, :], lat[0, :], lon[0, :], time, is_constrained)
    assert is_constrained[0] == 1
    assert is_constrained[1] == 0


def _water_depth(depthfile, min_depth=20):
    """Return the WaterDepth constraint with the depth data of ``depthfile``."""
    env = EnvironmentalDataService(FileProvider(depth_path=depthfile))
    water_depth = WaterDepth(env, min_depth, Map(50, 0, 55, 5))
    env.setup()
    return water_depth


def test_safe_waterdepth(data_dir, constraint_list):
    lat = np.array([[51.16, 52.5], [52, 52], ])
    lon = np.array([[2.5, 2.5], [2.05, 2.5], ])
    time = 0
    depthfile = os.path.join(data_dir, 'reduced_testdata_depth.nc')
    waterdepth = _water_depth(depthfile)
    # waterdepth.plot_depth_map_from_file(depthfile, 50,0,55,5)

    is_constrained = [False for i in range(0, lat.shape[1])]
    constraint_list.add_neg_constraint(waterdepth)
    is_constrained = constraint_list.safe_crossing(lat[1, :], lon[1, :], lat[0, :], lon[0, :], time, is_constrained)
    assert is_constrained[0] == 1
    assert is_constrained[1] == 0


def test_waterdepth_values(data_dir):
    """
    Test that the water depth is the bilinear interpolation of the sea floor depth (positive below sea level, i.e. the
    negative ETOPO elevation 'z'), NaN outside the data, and that points with less depth than required and points
    without depth (NaN) are constrained.
    """
    depthfile = os.path.join(data_dir, 'reduced_testdata_depth.nc')
    waterdepth = _water_depth(depthfile)

    lat = np.array([51.16, 52.0, 52.5, 51.5, 60.0])
    lon = np.array([2.5, 2.05, 2.5, 2.2, 2.5])
    # The WRT interpolates in float64. Depending on the version, xarray interpolates float32 data in float32, so the
    # reference is computed from float64 data.
    raw = xr.open_dataset(depthfile)['z'].astype('float64')
    expected = -raw.interp(latitude=xr.DataArray(lat, dims='p'), longitude=xr.DataArray(lon, dims='p'),
                           method='linear').to_numpy()

    depth = waterdepth.get_current_depth(lat, lon)
    np.testing.assert_allclose(depth, expected, rtol=1e-12)
    assert np.isnan(depth[-1])
    np.testing.assert_array_equal(waterdepth.constraint_on_point(lat, lon, None), np.isnan(expected) | (expected < 20))
    assert waterdepth.constraint_on_point(lat, lon, None)[-1]


'''
    test shape of is_constrained
'''


def test_safe_crossing_shape_return(constraint_list):
    lat = np.array([[54.07, 53.55], [54.11, 53.45], ])
    lon = np.array([[4.80, 5.45], [7.43, 3.72]])
    time = 0

    land_crossing = LandCrossing()

    is_constrained = [False for i in range(0, lat.shape[1])]
    constraint_list.add_neg_constraint(land_crossing)
    is_constrained = constraint_list.safe_crossing_discrete(lat[1, :], lat[0, :], lon[1, :], lon[0, :], time,
                                                            is_constrained)

    assert is_constrained.shape[0] == lat.shape[1]


'''
    test results for elements of is_constrained
'''


def test_check_constraints_land_crossing(config_dir, constraint_list, isobased_algorithm):
    isobased_algorithm.routing_step.init_step(
        lats_start=np.array([52.76, 53.45]),
        lons_start=np.array([5.40, 3.72]),
        courses=np.array([99, 99]) * u.degree,
        time=None
    )
    isobased_algorithm.routing_step.update_end_step(
        lats=np.array([52.70, 53.55]),
        lons=np.array([4.04, 5.45]),
    )

    land_crossing = LandCrossing()

    # is_constrained = [False for i in range(0, lat.shape[1])]
    constraint_list.add_neg_constraint(land_crossing)
    isobased_algorithm.check_constraints(constraint_list)
    assert isobased_algorithm.routing_step.is_constrained[0] == 1
    assert isobased_algorithm.routing_step.is_constrained[1] == 0


def test_safe_crossing_continuous(constraint_list):
    test_case1 = [False, False, True, True, False, False, True, False, False, False]
    test_case2 = [False, False, True, False, False, False, False, False, True, False]
    is_constrained_test = [True, False, True, True, True]
    is_constrained_input = [False, False, False, False, False]

    weather_time_start = datetime(2023, 1, 1, 0, 0)
    weather_time_end = datetime(2023, 1, 2, 0, 0)

    # first start time is before the weather data, last one is after it, the middle one is within the timeframe
    time_start = np.array([datetime(2022, 12, 31, 23, 0),
                           datetime(2023, 1, 1, 12, 0),
                           datetime(2023, 1, 1, 12, 0),
                           datetime(2023, 1, 2, 12, 0),
                           datetime(2023, 1, 3, 0, 0)])

    test_mod1 = RunTestContinuousChecks(test_case1)
    test_mod2 = RunTestContinuousChecks(test_case2)
    stay_in_time = StayInTime()
    stay_in_time.set_time(weather_time_start, weather_time_end)
    dummy_lats = [0, 0, 0, 0, 0]

    constraint_list.add_neg_constraint(test_mod1, "continuous")
    constraint_list.add_neg_constraint(test_mod2, "continuous")
    constraint_list.add_neg_constraint(stay_in_time, "continuous")
    is_constrained = constraint_list.safe_crossing_continuous(dummy_lats, dummy_lats, dummy_lats, dummy_lats,
                                                              time_start, is_constrained_input)

    assert np.array_equal(is_constrained_test, is_constrained)


'''
    test elements of is_constrained for status error of the status values = [1, 2, 3, 2, 3, 1]
    where 3 is the the error value
'''


def test_check_crossing_status_errror(data_dir, constraint_list):
    ref_is_constrained = np.array([False, False, True, False, True, False])
    ref_lat = [1, 1, 1, 2, 2, 2]
    ref_lon = [4, 4, 4, 3, 3, 3]

    coursesfile = os.path.join(data_dir, 'CoursesRouteStatus.nc')
    statusCodeError = StatusCodeError(coursesfile)

    constraint_list.add_neg_constraint(statusCodeError, 'continuous')

    is_constrained = constraint_list.negative_constraints_continuous[0].check_crossing(ref_lat, ref_lon)

    assert np.array_equal(ref_is_constrained, is_constrained)


'''
    test StayInTime.check_crossing for the case that the start times of all route segments lie within the
    timeframe of the weather data -> no segment shall be constrained
'''


def test_check_crossing_stay_in_time_within_range():
    weather_time_start = datetime(2023, 1, 1, 0, 0)
    weather_time_end = datetime(2023, 1, 2, 0, 0)

    stay_in_time = StayInTime()
    stay_in_time.set_time(weather_time_start, weather_time_end)

    # start times of all route segments are within [weather_time_start, weather_time_end]
    time_start = np.array([datetime(2023, 1, 1, 3, 0),
                           datetime(2023, 1, 1, 12, 0),
                           datetime(2023, 1, 1, 23, 0)])
    lat_start = np.array([10., 11., 12.])
    lon_start = np.array([4., 5., 6.])
    lat_end = np.array([11., 12., 13.])
    lon_end = np.array([5., 6., 7.])

    ref_is_constrained = np.array([False, False, False])
    is_constrained = stay_in_time.check_crossing(lat_start, lon_start, lat_end, lon_end, time_start)

    assert np.array_equal(ref_is_constrained, is_constrained)


'''
    test StayInTime.check_crossing for the case that the start times of the route segments lie partly outside the
    timeframe of the weather data -> only the segments outside the timeframe shall be constrained
'''


def test_check_crossing_stay_in_time_partly_out_of_range():
    weather_time_start = datetime(2023, 1, 1, 0, 0)
    weather_time_end = datetime(2023, 1, 2, 0, 0)

    stay_in_time = StayInTime()
    stay_in_time.set_time(weather_time_start, weather_time_end)

    # first start time is before the weather data, last one is after it, the middle one is within the timeframe
    time_start = np.array([datetime(2022, 12, 31, 23, 0),
                           datetime(2023, 1, 1, 12, 0),
                           datetime(2023, 1, 3, 0, 0)])
    lat_start = np.array([10., 11., 12.])
    lon_start = np.array([4., 5., 6.])
    lat_end = np.array([11., 12., 13.])
    lon_end = np.array([5., 6., 7.])

    ref_is_constrained = np.array([True, False, True])
    is_constrained = stay_in_time.check_crossing(lat_start, lon_start, lat_end, lon_end, time_start)

    assert np.array_equal(ref_is_constrained, is_constrained)
