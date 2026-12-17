"""
Setup of the components of a routing run: environmental data, ship and constraints.
"""
import logging
from datetime import timedelta
from typing import Optional

from WeatherRoutingTool.constraints.constraints import ConstraintsListFactory, WaterDepth
from WeatherRoutingTool.environmental_data.catalogue import variable_catalogue
from WeatherRoutingTool.environmental_data.interface import Coverage
from WeatherRoutingTool.environmental_data.providers import forecast_time_range, provider_from_config
from WeatherRoutingTool.environmental_data.service import EnvironmentalDataService
from WeatherRoutingTool.ship.ship_factory import ShipFactory
from WeatherRoutingTool.utils.maps import Map

logger = logging.getLogger('WRT.execute_routing')


def routing_coverage(config) -> Coverage:
    """
    Return the area and time range that the environmental data of a routing run has to cover: ``DEFAULT_MAP`` and
    ``DEPARTURE_TIME`` to ``DEPARTURE_TIME + TIME_FORECAST``.

    :param config: validated configuration
    :type config: WeatherRoutingTool.config.Config
    :return: required coverage
    :rtype: Coverage
    """
    lat_min, lon_min, lat_max, lon_max = config.DEFAULT_MAP
    return Coverage(lat_min, lat_max, lon_min, lon_max, config.DEPARTURE_TIME,
                    config.DEPARTURE_TIME + timedelta(hours=config.TIME_FORECAST))


def setup_routing(config, ship_config, env: Optional[EnvironmentalDataService] = None):
    """
    Create the environmental data service, the ship and the constraints of a routing run.

    The ship and the constraints request the environmental variables they need from the service. A new service checks
    at setup that the data covers the area and time range of the run (see ``routing_coverage``); it is not set up
    yet: further modules (e.g. the routing algorithm) can still request variables before ``env.setup()``
    is called. An existing service can be passed (e.g. by the Isofuel patcher of the genetic algorithm) so that the
    data is loaded only once; if it is already set up, only variables that it has loaded can be requested.

    The water depth constraint is created if the provider offers ``sea_floor_depth_below_geoid``, the time frame of
    the constraint ``'in_time'`` if it offers time-dependent (weather) variables. If environmental data is used
    without the constraints ``'on_map'`` or (for weather data) ``'in_time'``, a warning is logged: outside
    ``DEFAULT_MAP`` and after the time range of the weather data, the sampled values are those of the border cells or
    of the last time step.

    :param config: validated configuration
    :type config: WeatherRoutingTool.config.Config
    :param ship_config: validated ship configuration
    :type ship_config: WeatherRoutingTool.ship.ship_config.ShipConfig
    :param env: existing environmental data service, or None to create one from the configuration
    :type env: EnvironmentalDataService or None
    :return: environmental data service, ship, water depth constraint (None without depth data) and constraints
    :rtype: tuple[EnvironmentalDataService, WeatherRoutingTool.ship.ship.Boat, WaterDepth or None,
        WeatherRoutingTool.constraints.constraints.ConstraintsList]
    """
    default_map = Map(*config.DEFAULT_MAP)
    if env is None:
        env = EnvironmentalDataService(provider_from_config(config), required_coverage=routing_coverage(config))

    available = env.available_variables()
    catalogue = variable_catalogue()

    # time frame of the weather data for the constraint 'in_time'
    constraints = list(config.CONSTRAINTS_LIST)
    time_frame = None
    if any('time' in catalogue[name].dims for name in available):
        time_frame = forecast_time_range(config.DEPARTURE_TIME, config.TIME_FORECAST, config.DELTA_TIME_FORECAST)
    elif "in_time" in constraints:
        logger.warning("No weather data used. Ignoring constraint 'in_time'.")
        constraints.remove("in_time")
    _warn_about_missing_bounds(constraints, available, time_frame is not None)

    boat = ShipFactory.get_ship(config.BOAT_TYPE, ship_config, env)

    water_depth = None
    if WaterDepth.DEPTH_VARIABLE in available:
        water_depth = WaterDepth(env, boat.get_required_water_depth(), default_map)
    constraint_list = ConstraintsListFactory.get_constraints_list(
        constraints_string_list=constraints, map_size=default_map, water_depth=water_depth,
        waypoints=config.INTERMEDIATE_WAYPOINTS, courses_path=config.COURSES_FILE, time_frame=time_frame)
    return env, boat, water_depth, constraint_list


def _warn_about_missing_bounds(constraints, available, uses_weather):
    """
    Warn if environmental data is used, but routes may leave the area or the time range of the data.

    The data covers at least ``DEFAULT_MAP`` and the time range of the weather data (checked when the data is set up),
    but points outside get the values of the border cells or of the last time step without notice.
    """
    if available and "on_map" not in constraints:
        logger.warning("Environmental data is used without the constraint 'on_map': routes may leave DEFAULT_MAP, "
                       "where the environmental values are those of the border of the data.")
    if uses_weather and "in_time" not in constraints:
        logger.warning("Weather data is used without the constraint 'in_time': routes may end after the time range "
                       "of the weather data (DEPARTURE_TIME + TIME_FORECAST), where the values of the last time step "
                       "are used.")
