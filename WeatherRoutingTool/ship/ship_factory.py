import logging

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.ship.direct_power_boat import DirectPowerBoat
from WeatherRoutingTool.ship.ship import ConstantFuelBoat
from WeatherRoutingTool.ship.maripower_tanker import MariPowerTanker
from WeatherRoutingTool.utils.errors import WRTConfigError
from WeatherRoutingTool.utils.plugins import SHIP_ENTRY_POINT_GROUP, load_plugin

logger = logging.getLogger("WRT")


class ShipFactory:

    @staticmethod
    def get_ship(boat_type: str, ship_config, env=None):
        """
        Create the ship model.

        :param boat_type: built-in ship type or name of a ship plugin
        :type boat_type: str
        :param ship_config: ship configuration
        :type ship_config: WeatherRoutingTool.ship.ship_config.ShipConfig
        :param env: environmental data service of the run; the variables of ``Boat.required_environment`` are
            requested from it. It must be set up before the ship is used.
        :type env: WeatherRoutingTool.environmental_data.service.EnvironmentalDataService or None
        :return: ship model
        :rtype: WeatherRoutingTool.ship.ship.Boat
        """
        ship = None

        form.print_line()
        logger.info("Initialising ship")

        # Built-in ship models
        if boat_type == "speedy_isobased":
            logger.info("Use speedy isobased model for modeling fuel consumption.")
            ship = ConstantFuelBoat(ship_config)
        elif boat_type == "direct_power_method":
            logger.info("Use direct power method for modeling fuel consumption.")
            ship = DirectPowerBoat(ship_config)
        # ---
        # DEPRECATED: should be removed once the ship is available in the new plugin structure
        elif boat_type == "CBT":
            logger.info("Use maripower for modeling fuel consumption.")
            ship = MariPowerTanker(ship_config)
        # ---

        # Ship models dynamically provided via Entry Points
        # https://setuptools.pypa.io/en/latest/userguide/entry_point.html
        else:
            ship_class = load_plugin(boat_type, SHIP_ENTRY_POINT_GROUP, 'ship type')
            ship = ship_class(ship_config)

        if not ship:
            raise WRTConfigError(f"The ship type '{boat_type}' is not available.")
        # check the declared outputs against the output catalogue
        logger.info(f"Outputs of the consumption model: {', '.join(ship.output_specs)}")
        variables = ship.required_environment()
        if env is not None and variables:
            env.request(variables, f"ship model '{boat_type}'")
        ship.load_data()
        ship.check_data_meaningful()
        ship.print_init()
        return ship
