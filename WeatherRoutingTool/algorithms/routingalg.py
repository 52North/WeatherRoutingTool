import logging
from datetime import datetime, timedelta

import numpy as np
from astropy import units as u
from geovectorslib import geod
from matplotlib import figure, pyplot

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.algorithms.data_utils import get_speed_from_arrival_time
from WeatherRoutingTool.constraints.constraints import ConstraintsList
from WeatherRoutingTool.routeparams import RouteParams
from WeatherRoutingTool.ship.ship import Boat
from WeatherRoutingTool.utils.graphics import get_figure_path
from WeatherRoutingTool.utils.maps import Map
from WeatherRoutingTool.environmental_data.service import EnvironmentalDataService

logger = logging.getLogger('WRT.routingalg')


class RoutingAlg:
    """
    Mother class of all routing algorithms defining basic attributes and methods
    """

    start: tuple[float, float]  # (lat, lon) at start
    finish: tuple[float, float]  # (lat, lon) at end
    departure_time: datetime
    arrival_time: datetime
    gcr_course: float  # azimuthal angle of great circle route (0 - 360°)
    gcr_dist: float  # distance of great circle route

    fig: figure.Figure
    route_ensemble: list
    figure_path: str
    map_ext: Map

    boat_speed: float

    def __init__(self, config):
        lat_start, lon_start, lat_end, lon_end = config.DEFAULT_ROUTE

        lat_1, lon1, lat2, lon2 = config.DEFAULT_MAP
        self.map_ext = Map(lat_1, lon1, lat2, lon2)
        self.start = (lat_start, lon_start)
        self.finish = (lat_end, lon_end)
        self.departure_time = config.DEPARTURE_TIME
        self.arrival_time = config.ARRIVAL_TIME

        self.gcr_course, self.gcr_dist = self.calculate_gcr(self.start, self.finish)
        self.gcr_course = self.gcr_course * u.degree

        self.figure_path = get_figure_path()
        pyplot.switch_backend("Agg")

        self.boat_speed = config.BOAT_SPEED
        if self.boat_speed is not None:
            self.boat_speed = self.boat_speed * u.meter/u.second

    def get_boat_speed(self):
        return self.boat_speed

    def get_constant_speed_timing(self, lats, lons):
        """
        Return speed, distance and start time per step for a route sailed at constant speed.

        The speed is the configured boat speed or, if it is not set, the speed needed to reach the destination at
        the arrival time. Used by algorithms that find a route without evaluating the consumption model.

        :param lats: latitudes of the waypoints
        :type lats: Sequence[float]
        :param lons: longitudes of the waypoints, same length as ``lats``
        :type lons: Sequence[float]
        :return: speed per step, distance per step (one value less than waypoints), start time per waypoint (the
            last one is the arrival time)
        :rtype: tuple[astropy.units.Quantity, astropy.units.Quantity, list[datetime.datetime]]
        """
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        nsteps = len(lats) - 1
        if self.boat_speed is not None:
            speed = self.boat_speed * np.ones(nsteps)
        else:
            bs = get_speed_from_arrival_time(lons=lons, lats=lats, departure_time=self.departure_time,
                                             arrival_time=self.arrival_time)
            speed = np.full(nsteps, bs.value) * bs.unit
        distances = geod.inverse(lats[:-1], lons[:-1], lats[1:], lons[1:])['s12'] * u.meter
        times_per_step = distances / speed
        start_times = ([self.departure_time] +
                       [self.departure_time + timedelta(seconds=t.value) for t in np.cumsum(times_per_step)])
        return speed, distances, start_times

    def init_fig(self, **kwargs):
        pass

    def update_fig(self):
        pass

    def clear_figure_path(self):
        self.figure_path = None

    def set_figure_path(self, path: str):
        self.figure_path = path

    def print_init(self):
        logger.info('Initialising routing:')
        logger.info(form.get_log_step('route from ' + str(self.start) + ' to ' + str(self.finish), 1))
        logger.info(form.get_log_step('start time ' + str(self.departure_time), 1))

    def print_current_status(self):
        pass

    def calculate_gcr(self, start, finish):
        """
        Calculate distance between start and end according to Vincenty's approach, return dictionary
        """
        gcr = geod.inverse([start[0]], [start[1]], [finish[0]], [
            finish[1]])
        return gcr['azi1'], gcr['s12']

    def request_environment(self, env: EnvironmentalDataService):
        """
        Request the environmental variables the algorithm needs itself (in addition to those of the ship and the
        constraints). Called before ``env.setup()``; by default nothing is requested.

        :param env: environmental data service of the run
        :type env: EnvironmentalDataService
        """
        pass

    def execute_routing(
            self,
            boat: Boat,
            env: EnvironmentalDataService,
            constraints_list: ConstraintsList,
            verbose=False
    ) -> RouteParams:
        pass

    def check_for_positive_constraints(self, constraint_list):
        pass

    def terminate(self, **kwargs):
        logger.info(form.get_line_string())
        logger.info('Terminating...')

        self.check_destination()
        self.check_positive_power()
        pass

    def check_destination(self):
        pass

    def check_positive_power(self):
        pass
