import copy
import json
import logging
from datetime import datetime
from typing import Optional

import numpy as np
from astropy import units as u
from geographiclib.geodesic import Geodesic
from geovectorslib import geod
from pymoo.core.duplicate import ElementwiseDuplicateElimination

import WeatherRoutingTool.utils.graphics as graphics
from WeatherRoutingTool.utils.errors import GeneticOptimisationError
from WeatherRoutingTool.constraints.constraints import ConstraintsList
from WeatherRoutingTool.routeparams import RouteParams
from WeatherRoutingTool.config import Config

logger = logging.getLogger("WRT.genetic")


def get_rng(config: Config) -> np.random.Generator:
    """Return a NumPy random generator for genetic operations.

    :param config: Application configuration that controls reproducibility.
    :type config: Config
    :return: A NumPy ``Generator`` instance.
    :rtype: np.random.Generator
    """

    return np.random.default_rng(config.GENETIC_RANDOM_SEED)


def gcr_distance(src, dst) -> float:
    """Return the Great Circle distance between src and dst

    :param src: Source coords as (lat, lon)
    :type src: tuple[float, float]
    :param dst: Destination coords as (lat, lon)
    :type dst: tuple[float, float]
    :return: Distance between src and dst in meters
    :rtype: float
    """

    geod = Geodesic.WGS84

    rs = geod.Inverse(*src[:-1], *dst[:-1])
    return rs["s12"]


def get_constraints_array(route: np.ndarray, constraint_list: ConstraintsList,
                          start_times: np.ndarray = None) -> np.ndarray:
    """Return constraint violation per waypoint in a route.

    This function calls the constraint evaluation method of the constraint module for every waypoint of a route.

    :param route: Candidate array of waypoints
    :type route: np.ndarray
    :param constraint_list: List of constraints that need to be evaluated
    :type constraint_list: ConstraintsList
    :param start_times: array of start times from every waypoint
    :type start_times: np.ndarray
    :return: Array of constraint violations
    :rtype: np.ndarray
    """

    lat = route[:, 0]
    lon = route[:, 1]
    is_constrained = [False for i in range(0, lat.shape[0] - 1)]

    lat_start = lat[:-1]
    lat_end = lat[1:]
    lon_start = lon[:-1]
    lon_end = lon[1:]

    is_constrained = constraint_list.safe_crossing(
        lat_start=lat_start,
        lon_start=lon_start,
        lat_end=lat_end,
        lon_end=lon_end,
        start_times=start_times,
        is_constrained=is_constrained
    )
    return is_constrained


def get_constraints(route: np.ndarray, constraint_list: ConstraintsList, start_times: np.ndarray = None) -> np.ndarray:
    """Get sum of constraint violations of all waypoints of the provided route.

    Currently, the start times from a waypoint are only passed by RoutingProblem._evaluate. This means that restrictions
    with respect to arrival time are only enforced in the evaluation process and not in the Mutation, Crossover or
    Population classes.
    # TODO enable support of constraints with a time dependence also in Mutation, Crossover and Population classes

    :param route: List of waypoints
    :type route: np.ndarray
    :param constraint_list: List of constraints that need to be evaluated
    :type constraint_list: ConstraintsList
    :param start_times: array of start times from every waypoint
    :type start_times: np.ndarray
    :return: Array of constraint violations
    :rtype: np.ndarray
    """

    constraints = np.sum(get_constraints_array(
        route=route,
        constraint_list=constraint_list,
        start_times=start_times)
    )
    return constraints


def route_from_geojson(dt: dict) -> np.ndarray:
    """Parse the route array of the genetic algorithm from a GeoJSON dict.

    The speed of every step is read from the property ``speed`` (converted to m/s). If a step has no speed (the
    consumption model that wrote the file does not provide it), the speeds of all steps are derived from the distance
    and the time between consecutive waypoints instead (property ``time``, format ``'%Y-%m-%d %H:%M:%S'``). The
    speed of the last waypoint is a placeholder (-99), as in the other populations.

    :param dt: Geojson dictionary
    :type dt: dict
    :return: route array with one row ``(lat, lon, speed in m/s)`` per waypoint
    :rtype: np.ndarray
    """
    features = dt["features"]
    waypoints = np.array([ft["geometry"]["coordinates"][::-1] for ft in features], dtype=float)

    speed_props = [ft["properties"].get("speed") for ft in features[:-1]]
    if all(isinstance(prop, dict) and prop.get("value") is not None for prop in speed_props):
        speeds = np.array([(prop["value"] * u.Unit(prop.get("unit", "m/s"))).to_value(u.meter / u.second)
                           for prop in speed_props])
    else:
        lats, lons = waypoints[:, 0], waypoints[:, 1]
        dists = geod.inverse(lats[:-1], lons[:-1], lats[1:], lons[1:])['s12']
        times = np.array([datetime.strptime(ft["properties"]["time"], '%Y-%m-%d %H:%M:%S') for ft in features],
                         dtype='datetime64[s]')
        speeds = dists / (np.diff(times) / np.timedelta64(1, 's'))

    return np.column_stack((waypoints, np.append(speeds, -99.)))


def route_from_geojson_file(path: str) -> np.ndarray:
    """Parse route from geojson file

    :param path: Path to geojson file
    :type path: str
    :return: route array with one row ``(lat, lon, speed in m/s)`` per waypoint, see ``route_from_geojson``
    :rtype: np.ndarray
    """

    with open(path) as fp:
        dt = json.load(fp)

    return route_from_geojson(dt)


def get_speed_values_from_route(route: np.array, departure_time):
    lats = route[:, 0]
    lons = route[:, 1]
    speed = route[:, 2]
    speed = speed[:-1] * u.meter / u.second

    waypoint_coords = RouteParams.get_per_waypoint_coords(
        route_lons=lons,
        route_lats=lats,
        start_time=departure_time,
        bs=speed, )
    dist = waypoint_coords['dist']

    hist_values = graphics.get_hist_values_from_widths(dist, speed, "speed")
    return hist_values


def check_speed_dif(speed_arr: np.ndarray, max_diff: float) -> list[int]:
    """
    Identify indices where the speed difference between consecutive points exceeds a limit.

    This function iterates through the speed array and compares each element
    with the previous one. If the absolute difference is greater than the
    specified threshold, both the current and previous indices are added to the output list.

    :param speed_arr: array containing speed values
    :type speed_arr: np.ndarray
    :param max_diff: the maximum allowed difference between consecutive speeds
    :return: a sorted list of unique indice pairs for which speed violations occurred
    """

    viol_list = []
    debug = False

    previous = speed_arr[0]
    for i in range(speed_arr.shape[0] - 1):
        speed = speed_arr[i]
        diff = abs(previous - speed)
        if debug:
            print('diff:', diff)
        if diff > max_diff:
            viol_list.append(i)
            viol_list.append(i - 1)
        previous = speed

    if debug:
        print("before duplicate removal viol_list: ", viol_list)
    viol_list = list(set(viol_list))
    if debug:
        print("returning viol_list: ", viol_list)

    return viol_list


def smoothen_speed_rec(speed_arr: np.ndarray, viol_list: list[int], n_calls: int) -> tuple[np.ndarray, int]:
    r"""
        Perform a single pass of weighted averaging on consecutive speed values violating the maximum speed difference.

        Updates values at the provided indices by averaging them with their
        immediate neighbors. It uses a weighted formula:
        $$(2 \times current + lower + upper) / n\_smooth$$

        :param speed_arr: the original array of speed values
        :param viol_list: list of indices identified as having excessive speed differences
        :param n_calls: the current recursion/iteration count
        :raises Exception: if ``n_calls`` exceeds the hardcoded limit of 40
        :return: a tuple containing the updated (smoothened) array and the incremented call count
    """
    arr_smooth = copy.deepcopy(speed_arr)
    max_calls = 100
    debug = False

    if debug:
        print('Call: ', n_calls)

    if n_calls > max_calls:
        raise GeneticOptimisationError("Too many calls to utils.smoothen_speed_rec.")

    for ispeed in viol_list:
        lower = 0.
        upper = 0.
        n_smooth = 4

        if ispeed > 0:
            lower = speed_arr[ispeed - 1]
        else:
            n_smooth -= 1
        if (ispeed < speed_arr.shape[0] - 1) and (speed_arr[ispeed + 1] != -99):
            upper = speed_arr[ispeed + 1]
        else:
            n_smooth -= 1
        arr_smooth[ispeed] = (speed_arr[ispeed] * 2 + lower + upper) / n_smooth

        if debug:
            print('    lower: ', lower)
            print('    upper: ', upper)
            print('    orig: ', speed_arr[ispeed])
            print('    av: ', arr_smooth[ispeed])

    n_calls += 1
    return arr_smooth, n_calls


def smoothen_speed(speed_arr: np.ndarray, max_diff: float) -> np.ndarray:
    """
        Iteratively smoothen a speed array until all consecutive differences are within limits.

        This acts as the main controller that repeatedly checks for violations
        and applies the smoothing algorithm until all consecutive differences are within limits or
        the maximum iteration limit is reached.

        :param speed_arr: the initial array of speed values to be processed
        :param max_diff: the allowed difference for speed consecutive speed values
        :return: the final smoothened array where no differences exceed ``max_diff``
    """
    viol_list = check_speed_dif(speed_arr, max_diff)
    n_calls = 0

    while viol_list != []:
        speed_arr, n_calls = smoothen_speed_rec(speed_arr, viol_list, n_calls)
        viol_list = check_speed_dif(speed_arr, max_diff)

    return speed_arr


# ----------
class RouteDuplicateElimination(ElementwiseDuplicateElimination):
    """Custom duplicate elimination strategy for routing problem."""

    def is_equal(self, a, b):
        return np.array_equal(a.X[0], b.X[0])
