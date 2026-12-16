import logging
import os
from math import ceil
from pathlib import Path
from re import match

import numpy as np
import xarray as xr
from astropy import units as u
from geographiclib.geodesic import Geodesic
from pymoo.core.sampling import Sampling
from skimage.graph import route_through_array

from WeatherRoutingTool.weather import WeatherCond
from WeatherRoutingTool.ship.ship import Boat
from WeatherRoutingTool.config import Config
from WeatherRoutingTool.constraints.constraints import ConstraintsList
from WeatherRoutingTool.algorithms.data_utils import get_closest, get_speed_from_arrival_time
from WeatherRoutingTool.algorithms.genetic import utils
from WeatherRoutingTool.utils.errors import WRTConfigError, GeneticInitialPopulationError
from WeatherRoutingTool.algorithms.genetic.patcher import PatchFactory
from WeatherRoutingTool.algorithms.gcrslider import GcrSliderAlgorithm

logger = logging.getLogger("WRT.genetic.population")

geod = Geodesic.WGS84


class Population(Sampling):
    """Base Class for generating the initial population."""

    def __init__(self, config: Config, default_route: list, constraints_list: ConstraintsList, pop_size: int):
        super().__init__()

        self.constraints_list = constraints_list
        self.n_constrained_routes = 0
        self.pop_size = pop_size
        self.rng = utils.get_rng(config)

        self.src: tuple[float, float] = tuple(default_route[:-2])
        self.dst: tuple[float, float] = tuple(default_route[-2:])

        self.departure_time = config.DEPARTURE_TIME
        self.arrival_time = config.ARRIVAL_TIME
        self.boat_speed_from_arrival_time = True
        self.boat_speed = config.BOAT_SPEED
        self.min_boat_speed = config.BOAT_SPEED_BOUNDARIES[0]
        self.max_boat_speed = config.BOAT_SPEED_BOUNDARIES[1]

        if self.boat_speed is not None:
            self.boat_speed = self.boat_speed * u.meter / u.second
            self.boat_speed_from_arrival_time = False

        if "arrival_time" in config.GENETIC_OBJECTIVES:
            self.boat_speed_from_arrival_time = True

        self.speed_optimisation = (config.GENETIC_MUTATION_TYPE != "waypoints") and (
                config.GENETIC_CROSSOVER_TYPE != "waypoints")

    def _do(self, problem, n_samples, **kw):
        X = self.generate(problem, n_samples, **kw)
        quantiles = None

        # mutate velocity in case of speed optimisation
        if self.speed_optimisation:
            v_std = np.array([rt_arr[0, -1] for rt_arr in X[:, 0]])

            if np.std(v_std) < 2:
                mean_boat_speed = np.vstack(X[:, 0])[:, -1].mean()
                if mean_boat_speed < self.min_boat_speed or mean_boat_speed > self.max_boat_speed:
                    raise WRTConfigError("The mean boat speed of the initial popluation which is calculated from "
                                         "the arrival time is smaller than the minimum or larger than the maximum "
                                         "specified boat speed. Please adjust either the arrival time or the boat "
                                         "speed boundaries.")

                quantiles = self.spread_velocity(
                    max(mean_boat_speed - 2, self.min_boat_speed),
                    min(mean_boat_speed + 2, self.max_boat_speed),
                    mean_boat_speed,
                    self.pop_size
                )
                self.rng.shuffle(quantiles)

                for i, rt_arr in enumerate(X[:, 0]):
                    rt_arr[:, -1] = quantiles[i]
                    rt_arr[-1, -1] = -99.0

        for rt, in X:
            if tuple(rt[0, :-1]) != self.src:
                raise GeneticInitialPopulationError("Starting point of route not matching global starting point. ")
            if tuple(rt[-1, :-1]) != self.dst:
                raise GeneticInitialPopulationError("Destination of route not matching global destination.")

        self.X = X
        return self.X

    def generate(self, problem, n_samples, **kw):
        raise NotImplementedError("Has to be implemented by child class!")

    def check_validity(self, routes):
        """
        Check whether the waypoints of the routes violate constraints. Raise a warning for each single route that
        violates constraints. Raise an error, if more than 50% of all routes violate constraints.

        :param routes: array of routes for initial population
        """

        logger.debug("Validating generated routes")

        for i, route in enumerate(routes):
            constraints = utils.get_constraints(route[0], self.constraints_list)

            if constraints:
                logger.warning(f"Initial Route route_{i + 1} is constrained.")
                self.n_constrained_routes += 1

        percentage_constrained = self.n_constrained_routes / self.pop_size

        if percentage_constrained > 0.5:
            raise GeneticInitialPopulationError(f"{self.n_constrained_routes} / {self.pop_size} constrained — "
                                                "More than 50% of the initial routes are constrained")

    def recalculate_speed_for_route(self, rt):
        """
        Recalculate speed at the waypoints if no `BOAT_SPEED` but an `ARRIVAL_TIME` is specified.
        """
        bs = get_speed_from_arrival_time(
            lons=rt[:, 1],
            lats=rt[:, 0],
            departure_time=self.departure_time,
            arrival_time=self.arrival_time,
        )
        rt[:, 2] = np.full(rt[:, 1].shape, bs)
        return rt

    def spread_velocity(self, min_boat_speed: float, max_boat_speed: float,
                        boat_speed: float, pop_size: float) -> np.ndarray:
        """
        Calculate velocity spread for individuals in case of pure speed optimisation.

        The following steps are performed to obtain values for the boat speed that are accumulated around the original
        boat speed:
            - sample a numpy array from a gaussian distribution (mean = original boat speed,
              sigma = 1/4 possible value range of boat speed)
            - cut values below the minimum velocity and above the maximum velocity
            - determine `pop_size` quantiles with equally spaced probabilities

        :param min_boat_speed: Minimum boat speed
        :type min_boat_speed: float
        :param max_boat_speed: Maximum boat speed
        :type max_boat_speed: float
        :param boat_speed: Boat speed
        :type boat_speed: float
        :param pop_size: Population size
        :type pop_size: int
        :return: array of quantiles
        :rtype: np.ndarray
        """
        std_dev = (max_boat_speed - min_boat_speed) / 4
        gaussian_sample = self.rng.normal(boat_speed, std_dev, 1000)
        gaussian_sample[gaussian_sample < min_boat_speed] = np.nan
        gaussian_sample[gaussian_sample > max_boat_speed] = np.nan
        gaussian_sample = gaussian_sample[~np.isnan(gaussian_sample)]

        quant_size = 100. / pop_size * 0.01

        quantiles = np.full(pop_size, np.nan)
        quant_sum = 0
        for q in range(pop_size):
            quantiles[q] = np.quantile(gaussian_sample, q=quant_sum)
            quant_sum += quant_size

        return quantiles


class GridBasedPopulation(Population):
    """
    Make initial population for genetic algorithm based on a grid and associated cost values
    """

    grid: xr.Dataset

    def __init__(self, config: Config, default_route, grid, constraints_list, pop_size):
        super().__init__(
            config=config,
            default_route=default_route,
            constraints_list=constraints_list,
            pop_size=pop_size
        )
        self.grid = grid
        self.rng = utils.get_rng(config)

        # update nan_mask with constraints_list
        nan_mask = np.isnan(self.grid)

        xs, ys = np.where(~nan_mask)
        fs = np.stack([grid.latitude[xs], grid.longitude[ys]], axis=1)

        rf = fs[
            np.where(utils.get_constraints_array(fs, constraints_list))]

        for lat, lon in rf:
            (latindex,), = np.where(lat == grid.latitude.values)
            (lonindex,), = np.where(lon == grid.longitude.values)
            nan_mask[latindex, lonindex] = True
        self.grid.data[nan_mask] = np.nan
        # ----------

    def index_to_coords(self, points_as_indices):
        lats = self.grid.coords['latitude'][[lat_index for lat_index, lon_index in points_as_indices]].values.tolist()
        lons = self.grid.coords['longitude'][[lon_index for lat_index, lon_index in points_as_indices]].values.tolist()
        route = [[x, y] for x, y in zip(lats, lons)]
        return lats, lons, route

    def coords_to_index(self, points_as_coords):
        lats = [get_closest(self.grid.latitude.data, lat) for lat, lon in points_as_coords]
        lons = [get_closest(self.grid.longitude.data, lon) for lat, lon in points_as_coords]
        route = [[x, y] for x, y in zip(lats, lons)]
        return lats, lons, route

    def get_shuffled_cost(self):
        cost = self.grid.data
        shuffled_cost = cost.copy()
        nan_mask = np.isnan(shuffled_cost)  # corresponds, e.g., to land pixels
        shuffled_cost[nan_mask] = np.nanmean(cost)

        # shuffle first along South-North (latitude), then along West-East (longitude) axis
        shuffled_cost = self.rng.permutation(shuffled_cost, axis=0)
        shuffled_cost = self.rng.permutation(shuffled_cost, axis=1)

        # assign very high weights to nan values (land pixels)
        shuffled_cost[nan_mask] = 1e20
        return shuffled_cost

    def generate(self, problem, n_samples, **kw):
        X = np.full((n_samples, 1), None, dtype=object)

        _, _, start_indices = self.coords_to_index([self.src])
        _, _, end_indices = self.coords_to_index([self.dst])

        boat_speed = self.boat_speed
        if self.boat_speed_from_arrival_time:
            boat_speed = 6 * u.meter / u.second  # dummy boat speed

        for i in range(n_samples):
            shuffled_cost = self.get_shuffled_cost()

            route, _ = route_through_array(
                array=shuffled_cost,
                start=start_indices[0],
                end=end_indices[0],
                fully_connected=True,
                geometric=False, )

            # logger.debug(f"GridBasedPopulation._do: type(route)={type(route)}, route={route}")
            _, _, route = self.index_to_coords(route)
            route = np.array(route)
            speed_arr = np.full((route.shape[0], 1), boat_speed.value)
            route = np.hstack((route, speed_arr))

            # match first and last points to src and dst
            src_speed = np.array(self.src + (boat_speed.value,))
            dst_speed = np.array(self.dst + (boat_speed.value,))
            if self.boat_speed_from_arrival_time:
                route = self.recalculate_speed_for_route(route)

            X[i, 0] = np.array([
                src_speed, *route[1:-1], dst_speed])

        return X


class FromGeojsonPopulation(Population):
    """Genetic population from a directory of routes

    NOTE:
        Routes are expected to be named in the following format: `route_{1..N}.json`

        example: `route_1.json, route_2.json, route_3.json, ...`

    :param routes_dir: Directory pointing to the routes folder
    :type routes_dir: pathlib.Path
    """

    def __init__(self, config: Config, routes_dir: Path, default_route, constraints_list, pop_size):
        super().__init__(
            config=config,
            default_route=default_route,
            constraints_list=constraints_list,
            pop_size=pop_size
        )

        if not routes_dir.exists() or not routes_dir.is_dir():
            raise GeneticInitialPopulationError("Directory for reading initial population from Geojson does not exist.")
        self.routes_dir = routes_dir

    def generate(self, problem, n_samples, **kw):
        logger.debug(f"Population from geojson routes: {self.routes_dir}")

        # routes are expected to be named in the following format:
        # route_{1..N}.json (geojson extension is also possible)
        # example: route_1.json, route_2.json, route_3.json, ...

        # FIXME: add test in config.py and raise exception depending on configuration (not only speed optimization...)

        X = np.full((n_samples, 1), None, dtype=object)

        # obtain list of filenames
        files = []
        for file in os.listdir(self.routes_dir):
            if match(r"route_[0-9]+\.(json|geojson)$", file.lower()):
                files.append(file)
        if len(files) == 0:
            raise GeneticInitialPopulationError(
                f"Couldn't find any route in {self.routes_dir} for the initial population.")

        # read route(s) from file
        for i, file in enumerate(files):
            path = os.path.join(self.routes_dir, file)
            if not os.path.exists(path):
                raise GeneticInitialPopulationError(
                    "Directory for reading initial population from Geojson does not exist.")
            else:
                route = np.array(utils.route_from_geojson_file(path))

                speeds = route[:-1, 2]
                if np.any((speeds < self.min_boat_speed) | (speeds > self.max_boat_speed)):
                    logger.warning(
                        f"Route {path} contains speed values outside of 'BOAT_SPEED_BOUNDARIES' "
                        f"[{self.min_boat_speed}, {self.max_boat_speed}] m/s "
                        f"(min: {speeds.min()} m/s, max: {speeds.max()} m/s).")

                X[i, 0] = route

        added_routes = len(files)
        while added_routes < n_samples:
            X[added_routes, 0] = np.copy(X[0, 0])
            added_routes += 1

        return X


class IsoFuelPopulation(Population):
    """Population generation using the IsoFuel algorithm

    Produces initial routes using the IsoFuel algorithm's
    ISOCHRONE_NUMBER_OF_STEPS configuration. If the number of generated routes
    is lesser than the expected n_samples number of individuals, remaining
    individuals are created by perturbing copies of the generated routes to
    preserve initial population diversity.
    """

    def __init__(self, config: Config, default_route, constraints_list, pop_size):
        super().__init__(
            config=config,
            default_route=default_route,
            constraints_list=constraints_list,
            pop_size=pop_size,
        )

        self.patcher = PatchFactory.get_patcher(config=config, patch_type="isofuel_multiple_routes",
                                                application="initial population")

    def _perturb_route(
            self,
            route: np.ndarray,
            max_attempts: int = 10,
            min_dist: float = 1e3,
            max_dist: float = 1e4,
    ) -> np.ndarray:
        """Return a perturbed copy of ``route`` that satisfies constraints.

        Interior waypoints are shifted along a random geodesic bearing and
        distance while keeping the start and destination waypoints fixed. If
        no constraint-free perturbation is found within ``max_attempts``, an
        unperturbed copy of ``route`` is returned.

        :param route: Route array of shape ``(n_waypoints, 3)``.
        :type route: np.ndarray
        :param max_attempts: Maximum perturbation attempts before falling back.
        :type max_attempts: int
        :param min_dist: Minimum perturbation distance in meters.
        :type min_dist: float
        :param max_dist: Maximum perturbation distance in meters.
        :type max_dist: float
        :return: Perturbed (or fallback copied) route array.
        :rtype: np.ndarray
        """
        if route.shape[0] <= 2:
            return np.copy(route)

        n_interior = route.shape[0] - 2
        n_perturb = max(1, min(n_interior, max(1, n_interior // 3)))

        for _ in range(max_attempts):
            candidate = np.copy(route)
            indices = self.rng.choice(np.arange(1, route.shape[0] - 1), size=n_perturb, replace=False)
            for idx in indices:
                bearing = float(self.rng.uniform(0.0, 360.0))
                dist = float(self.rng.uniform(min_dist, max_dist))
                moved = geod.Direct(candidate[idx, 0], candidate[idx, 1], bearing, dist)
                candidate[idx, 0] = moved["lat2"]
                candidate[idx, 1] = moved["lon2"]

            if not self.constraints_list or not utils.get_constraints(candidate, self.constraints_list):
                return candidate

        return np.copy(route)

    def generate(self, problem, n_samples, **kw):
        """Generate the initial population.

        Calls the :py:class:`IsofuelPatcher<WeatherRoutingTool.algorithms.genetic.patcher.IsofuelPatcher>` to patch
        routes from the start coordinates to the destination. In case an `ARRIVAL_TIME` is specified, a dummy boat speed
        is passed that is later on recalculated by `recalculate_speed_for_route`. If the number `n_samples` of routes
        can not be provided by the patcher, remaining individuals are filled with constraint-validated perturbed copies
        of the generated routes.

        :params problem: routing problem
        :type problem: Problem
        :params n_samples: number of routes for the initial population
        :type n_samples: int
        :return: Route matrix in the form of ``np.array([[route_0], [route_1], ...])`` with
            ``route_i=np.array([[lat_0, lon_0, v_0], [lat_1,lon_1, v_1], ...])``.
            X.shape = (n_routes, 1, n_waypoints, 3).
            Access i'th route as ``X[i,0]`` and the j'th coordinate pair off the i'th route as ``X[i,0][j, :]``.
        :rtype: np.array
        """

        boat_speed = self.boat_speed
        if self.boat_speed_from_arrival_time:
            boat_speed = 6 * u.meter / u.second  # add dummy speed, will be recalculated
        routes = self.patcher.patch(self.src + (boat_speed.value,), self.dst + (boat_speed.value,), self.departure_time)

        if not routes:
            raise GeneticInitialPopulationError("Could not generate any initial routes using IsofuelPatcher.")

        X = np.full((n_samples, 1), None, dtype=object)

        n_valid = min(len(routes), n_samples)
        for i, rt in enumerate(routes[:n_valid]):
            if self.boat_speed_from_arrival_time:
                rt = self.recalculate_speed_for_route(rt)

            X[i, 0] = rt

        # fallback: fill remaining individuals with perturbed copies of valid routes
        for j in range(n_valid, n_samples):
            base_route = X[j % n_valid, 0]
            X[j, 0] = self._perturb_route(base_route)
        return X


class GcrSliderPopulation(Population):

    def __init__(self, config: Config, default_route, constraints_list, pop_size):
        super().__init__(
            config=config,
            default_route=default_route,
            constraints_list=constraints_list,
            pop_size=pop_size
        )

        self.algo = GcrSliderAlgorithm(config)

    def generate(self, problem, n_samples, **kw):
        """
        Create an initial population with good variety of routes by calculating routes using the GCR Slider Algorithm
        with different waypoints. Each route is created with only one waypoint.
        Waypoints are created in two steps:
        1) Find the point(s) which splits the segment(s) into two new segments of equal distance.
           These points will be located at fractions of 0.5 (1st split), 0.25|0.75 (2nd split),
           0.125|0.625|0.375|0.875 (3rd split) and so forth.
        2) For each point move the point in orthogonal direction (clockwise and counter-clockwise). Increase the
           distance used to move the point incrementally.
        """
        # FIXME: how to handle already existing waypoints specified for the genetic algorithm?
        route = self.create_route()
        routes = []
        if route is not None:
            routes.append(route)
            logger.info(f"Found {len(routes)} of {n_samples} routes for initial population.")
        line = geod.InverseLine(self.algo.start[0], self.algo.start[1], self.algo.finish[0], self.algo.finish[1])
        wpt_increment_max = 0.5 * line.s13
        wpt_increment = 0.05 * line.s13
        wpt_increment_steps_max = ceil(wpt_increment_max / wpt_increment)

        element = 1
        clockwise = True
        wpt_increment_step = 1
        while len(routes) < n_samples:
            dist_fraction = self.van_der_corput_sequence(element)
            g = line.Position(dist_fraction * line.s13, Geodesic.STANDARD | Geodesic.LONG_UNROLL)
            dist_orthogonal = wpt_increment_step * wpt_increment
            lat, lon = self.algo.move_point_orthogonally(g, dist_orthogonal, clockwise=clockwise)
            if not self.algo.is_land(lat, lon):
                route = self.create_route(lat, lon)
                if route is not None:
                    routes.append(route)
                    logger.info(f"Found {len(routes)} of {n_samples} routes for initial population.")
                else:
                    logger.info(f"Could not find a new route (dist_fraction={dist_fraction}, "
                                f"dist_orthogonal={dist_orthogonal}, clockwise={clockwise}).")
            if not clockwise:
                wpt_increment_step += 1
            clockwise = not clockwise
            if wpt_increment_step > wpt_increment_steps_max:
                element += 1
                wpt_increment_step = 1
            if element > 7:
                break

        X = np.full((n_samples, 1), None, dtype=object)
        for i, rt in enumerate(routes):
            X[i, 0] = rt

        # fallback: fill all other individuals with the same population as the last one
        for j in range(i + 1, n_samples):
            X[j, 0] = np.copy(X[j - 1, 0])
        return X

    def create_route(self, lat: float = None, lon: float = None):
        """
        :param lat: latitude of the waypoint
        :type lat: float
        :param lon: longitude of the waypoint
        :type lon: float
        """
        route = None
        if lat and lon:
            self.algo.waypoints = [[lat, lon]]
        try:
            route = self.algo.execute()
            # import uuid
            # filename = f"{str(uuid.uuid4())}.geojson"
            # route.write_to_geojson(filename)
            # np.append creates a copy of the original array
            speed = np.append(route.ship_params_per_step.speed, -99 * u.meter / u.second)
            route = [[route.lats_per_step[i], route.lons_per_step[i], speed[i]] for i in
                     range(0, len(route.lats_per_step))]
            route = np.array(route)
        except Exception:
            raise GeneticInitialPopulationError("Error in generating a route using the GCRSlider.")
        return route

    @staticmethod
    def van_der_corput_sequence(n: int, base: int = 2):
        """
        Returns the n-th element of the van der Corput sequence in a given base.
        Can be used to produce the sequence 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, ...
        Based on https://en.wikipedia.org/wiki/Van_der_Corput_sequence.
        """
        result = 0.0
        result_increment = 1 / base
        while n > 0:
            least_significant_digit = n % base
            result += least_significant_digit * result_increment
            n //= base
            result_increment /= base
        return result


class PopulationFactory:
    @staticmethod
    def get_population(
            config: Config,
            boat: Boat,
            constraints_list: ConstraintsList,
            wt: WeatherCond,
    ) -> Population:

        # wave height grid
        lat_res, lon_res = 1, 1
        wave_height = wt.ds.VHM0.isel(time=0)
        wave_height = wave_height[::lat_res, ::lon_res]

        # population
        population_type = config.GENETIC_POPULATION_TYPE
        population_size = config.GENETIC_POPULATION_SIZE

        match population_type:
            case "grid_based":
                return GridBasedPopulation(
                    config=config,
                    grid=wave_height,
                    default_route=config.DEFAULT_ROUTE,
                    constraints_list=constraints_list,
                    pop_size=population_size, )

            case "isofuel":
                return IsoFuelPopulation(
                    config=config,
                    default_route=config.DEFAULT_ROUTE,
                    constraints_list=constraints_list,
                    pop_size=population_size, )

            case "from_geojson":
                return FromGeojsonPopulation(
                    config=config,
                    routes_dir=config.GENETIC_POPULATION_PATH,
                    default_route=config.DEFAULT_ROUTE,
                    constraints_list=constraints_list,
                    pop_size=population_size, )

            case "gcrslider":
                return GcrSliderPopulation(
                    config=config,
                    default_route=config.DEFAULT_ROUTE,
                    constraints_list=constraints_list,
                    pop_size=population_size, )

            case _:
                raise NotImplementedError(f'The population type {population_type} is not implemented.')
