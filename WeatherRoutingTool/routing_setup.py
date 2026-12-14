"""
Setup of the components of a routing run: environmental data, ship and constraints.
"""
import logging
from datetime import timedelta
from typing import Optional

from WeatherRoutingTool.constraints.constraints import ConstraintsListFactory, WaterDepth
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

    # time frame of the weather data for the constraint 'in_time'
    time_frame = None
    if config._DATA_MODE_WEATHER == "skip":
        if "in_time" in config.CONSTRAINTS_LIST:
            logger.warning("No weather data used. Ignoring constraint 'in_time'.")
    else:
        time_frame = forecast_time_range(config.DEPARTURE_TIME, config.TIME_FORECAST, config.DELTA_TIME_FORECAST)

    boat = ShipFactory.get_ship(config.BOAT_TYPE, ship_config, env)

    water_depth = None
    if config._DATA_MODE_DEPTH != "skip":
        water_depth = WaterDepth(env, boat.get_required_water_depth(), default_map)
    constraint_list = ConstraintsListFactory.get_constraints_list(
        constraints_string_list=config.CONSTRAINTS_LIST, map_size=default_map, water_depth=water_depth,
        waypoints=config.INTERMEDIATE_WAYPOINTS, courses_path=config.COURSES_FILE, time_frame=time_frame)
    return env, boat, water_depth, constraint_list
