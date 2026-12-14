# import cProfile
import logging

import WeatherRoutingTool.utils.graphics as graphics
from WeatherRoutingTool.constraints.route_postprocessing import RoutePostprocessing
from WeatherRoutingTool.algorithms.routingalg_factory import RoutingAlgFactory
from WeatherRoutingTool.routing_setup import setup_routing
from WeatherRoutingTool.utils.errors import IsobasedRoutingError
from WeatherRoutingTool.utils.maps import Map

logger = logging.getLogger('WRT.execute_routing')


def merge_figures_to_gif(path, nof_figures):
    graphics.merge_figs(path, nof_figures)


def execute_routing(config, ship_config):
    """
    Execute route optimization based on the user-defined configuration.

    Initialises the environmental data, the ship, the constraints and the routing algorithm from the configuration
    and runs the routing (see ``setup_routing``). The resulting route is written to
    ``<ROUTE_PATH>/<route_type>.json`` in GeoJSON format. If ``ROUTE_POSTPROCESSING`` is enabled, the postprocessed
    route is additionally written to ``<ROUTE_PATH>/<route_type>_postprocessed.json``. If no weather data is used,
    the constraint ``'in_time'`` is ignored.

    :param config: validated configuration
    :type config: WeatherRoutingTool.config.Config
    :param ship_config: validated ship configuration
    :type ship_config: WeatherRoutingTool.ship.ship_config.ShipConfig
    :return: resulting route
    :rtype: WeatherRoutingTool.routeparams.RouteParams
    :raises WRTError: if the routing fails. If an isochrone-based algorithm terminates with an error
        (``IsobasedRoutingError``), the best route found up to this point is written before the error is raised.
    """
    # prof = cProfile.Profile()
    # prof.enable()

    routepath = config.ROUTE_PATH
    env, boat, water_depth, constraint_list = setup_routing(config, ship_config)

    # *******************************************
    # initialise route
    alg = RoutingAlgFactory.get_routing_alg(config)
    alg.request_environment(env)
    env.setup()
    alg.init_fig(water_depth=water_depth, map_size=Map(*config.DEFAULT_MAP))

    # *******************************************
    # routing
    try:
        min_fuel_route = alg.execute_routing(boat, env, constraint_list)
    except IsobasedRoutingError as err:
        # The routing terminated regularly but with an error. Write the best route that was found before the error
        # is passed on.
        write_route(err.route, routepath, boat, env, config.ROUTE_POSTPROCESSING)
        raise
    write_route(min_fuel_route, routepath, boat, env, config.ROUTE_POSTPROCESSING)

    # prof.disable()
    # prof.dump_stats('wrt_run.prof')
    return min_fuel_route


def write_route(route, routepath, boat, env, postprocessing):
    """
    Write a route to ``<routepath>/<route_type>.json`` in GeoJSON format. If ``postprocessing`` is True, the
    postprocessed route is additionally written to ``<routepath>/<route_type>_postprocessed.json``. Nothing is
    written if ``route`` is None.

    :param route: route to be written
    :type route: WeatherRoutingTool.routeparams.RouteParams or None
    :param routepath: path to the output folder
    :type routepath: pathlib.Path or str
    :param boat: ship object, required for the postprocessing
    :type boat: WeatherRoutingTool.ship.ship.Boat
    :param env: environmental data service of the run; all its variables are written along the route (see
        ``RouteParams.complete_environment``)
    :type env: WeatherRoutingTool.environmental_data.service.EnvironmentalDataService
    :param postprocessing: whether to postprocess the route
    :type postprocessing: bool
    """
    if not route:
        return
    route.complete_environment(env)
    route.write_to_geojson(str(routepath) + '/' + str(route.route_type) + ".json")

    if postprocessing:
        postprocessed_route = RoutePostprocessing(route, boat, env).post_process_route()
        postprocessed_route.complete_environment(env)
        postprocessed_route.write_to_geojson(
            str(routepath) + '/' + str(postprocessed_route.route_type) + "_postprocessed.json")
