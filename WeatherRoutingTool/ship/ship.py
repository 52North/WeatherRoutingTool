import logging
from abc import ABC, abstractmethod
from functools import cached_property
from typing import Iterable, Mapping, Union

import numpy as np
from astropy import units as u

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.environmental_data.service import EnvironmentalDataService
from WeatherRoutingTool.ship.output_catalogue import OutputSpec, resolve_outputs
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.ship.ship_state import ShipState
from WeatherRoutingTool.utils.errors import WRTConfigError, WRTInternalError

logger = logging.getLogger('WRT.ship')

# Canonical variables (variable catalogue) that a consumption model needs by default (see
# Boat.required_environment).
# ToDo: let every consumption model declare its own variables (migration step 3)
ENVIRONMENT_VARIABLES = (
    'sea_surface_wave_from_direction',
    'sea_surface_wave_period_at_variance_spectral_density_maximum',
    'sea_surface_wave_significant_height',
    'northward_sea_water_velocity',
    'eastward_sea_water_velocity',
    'air_pressure_at_mean_sea_level',
    'sea_water_temperature',
    'sea_water_salinity',
    'surface_temperature',
    'eastward_wind',
    'northward_wind',
)


class Boat(ABC):
    """
    Base class representing a vessel used by the Weather Routing Tool.

    - Sub-classes (for example `MariPowerTanker`, `DirectPowerBoat` or `SailingBoat`) implement
        vessel-specific power and fuel estimation methods. This class provides shared
        functionality used by all boat types such as keeping basic ship parameters
        (draught, under-keel clearance) and sampling environmental data along the route.
    - Sub-classes should implement vessel-specific behaviour by overriding
        ``get_ship_parameters``. Individual methods are documented on the method
        itself.
    - Environmental data is provided by the ``EnvironmentalDataService`` that is set with ``set_environment``;
        the variables it has to provide are declared by ``required_environment``.

    :param under_keel_clearance: Minimum clearance below the hull as defined in
        the ship configuration.
    :type under_keel_clearance: astropy.units.Quantity
    :param draught_aft: Aft draught read from the ship configuration.
    :type draught_aft: astropy.units.Quantity
    :param draught_fore: Fore draught read from the ship configuration.
    :type draught_fore: astropy.units.Quantity
    """
    env: EnvironmentalDataService = None

    def __init__(self, ship_config: ShipConfig):
        self.under_keel_clearance = ship_config.BOAT_UNDER_KEEL_CLEARANCE * u.meter
        self.draught_aft = ship_config.BOAT_DRAUGHT_AFT * u.meter
        self.draught_fore = ship_config.BOAT_DRAUGHT_FORE * u.meter
        self.fuel_type = ship_config.BOAT_FUEL_TYPE

    def required_environment(self) -> tuple[str, ...]:
        """Return the canonical names of the environmental variables the consumption model needs.

        They are requested from the ``EnvironmentalDataService`` in ``set_environment`` and sampled along the
        route by ``evaluate_weather``. Override this in models that need other variables or none.

        :return: canonical names (variable catalogue)
        :rtype: tuple[str, ...]
        """
        return ENVIRONMENT_VARIABLES

    def set_environment(self, env: EnvironmentalDataService, requested_by: str = None):
        """Set the environmental data service and request the variables of ``required_environment``.

        Must be called before ``env.setup()``.

        :param env: environmental data service of the run
        :type env: EnvironmentalDataService
        :param requested_by: name of the ship model in error messages; default: class name
        :type requested_by: str or None
        """
        self.env = env
        variables = self.required_environment()
        if variables:
            env.request(variables, requested_by or f"ship model '{type(self).__name__}'")

    def get_required_water_depth(self):
        """Return required water depth in metres.

        The required water depth is computed as the maximum of fore and aft
        draught plus the under-keel clearance.

        :return: required water depth in metres (float)
        :rtype: float
        """
        needs_water_depth = max(self.draught_aft, self.draught_fore) + self.under_keel_clearance
        return needs_water_depth.value

    @abstractmethod
    def provided_outputs(self) -> list[Union[str, OutputSpec]]:
        """Return the outputs the consumption model provides.

        Outputs are names from the output catalogue (``ship/output_catalogue.yaml``) or ``OutputSpec`` objects for
        model-specific outputs that are not part of the catalogue. All outputs are optional; algorithms that
        need an output check for it (see ``require_outputs``).

        :return: provided outputs
        :rtype: list[str | OutputSpec]
        """
        raise NotImplementedError()

    @cached_property
    def output_specs(self) -> dict[str, OutputSpec]:
        """Declared outputs by name; checked against the output catalogue (see ``ShipFactory``)."""
        return resolve_outputs(self.provided_outputs())

    def require_outputs(self, names: Iterable[str], purpose: str):
        """Check that the consumption model provides the outputs ``names``, which ``purpose`` needs.

        :param names: names of outputs
        :type names: Iterable[str]
        :param purpose: what needs the outputs, used in the error message (e.g. ``'the isofuel algorithm'``)
        :type purpose: str
        :raises WRTConfigError: if an output is not provided
        """
        missing = [name for name in names if name not in self.output_specs]
        if missing:
            raise WRTConfigError(f"{purpose[0].upper()}{purpose[1:]} needs the outputs {', '.join(missing)}, but the "
                                 f"consumption model '{type(self).__name__}' does not provide them.")

    def make_ship_state(self, data: Mapping[str, u.Quantity]) -> ShipState:
        """Create the ``ShipState`` of the consumption model.

        The result is checked against the declared outputs (``provided_outputs``) and converted to the units of
        the output catalogue. The fuel type from the ship configuration is added as metadata.

        :param data: outputs by name
        :type data: Mapping[str, astropy.units.Quantity]
        :return: checked ship state
        :rtype: ShipState
        """
        result = ShipState(data, meta={'fuel_type': self.fuel_type})
        return result.check_outputs(self.output_specs, type(self).__name__)

    @abstractmethod
    def get_ship_parameters(self, courses, lats, lons, time, speed,
                            unique_coords=False) -> tuple[ShipState, EnvironmentAlongRoute]:
        """Return the ship states and the environmental values for the requested positions and times.

        Sub-classes must override this method to provide vessel-specific power,
        RPM and fuel estimations. The ship state needs to contain exactly the
        outputs declared by ``provided_outputs`` (use ``make_ship_state``).

        :param courses: course angles for each routing segment (radians or degrees
            depending on caller conventions).
        :type courses: array-like
        :param lats: latitudes of start points for each routing segment.
        :type lats: array-like
        :param lons: longitudes of start points for each routing segment.
        :type lons: array-like
        :param time: start times for each routing segment (array of datetimes).
        :type time: array-like
        :param speed: speeds to evaluate at (one per segment).
        :type speed: array-like
        :param unique_coords: if True, the implementation may assume coordinates
            are unique and optimise lookups accordingly.
        :type unique_coords: bool
        :return: ship state and environmental values, one value per requested segment
        :rtype: tuple[ShipState, EnvironmentAlongRoute]
        """
        raise NotImplementedError()

    def print_init(self):
        """Log basic boat initialisation information.

        Implementations should use the project's logging/formatting helpers to
        print relevant initialisation values (e.g. fuel rate or geometry).
        """
        return None

    def evaluate_weather(self, lats, lons, time) -> EnvironmentAlongRoute:
        """Sample the environmental values at the given positions and times.

        The variables of ``required_environment`` are taken from the nearest grid point in time and space (see
        ``EnvironmentalDataService.sample``). Values that are missing in the weather data are NaN.

        :param lats: latitudes for the lookups.
        :type lats: array-like
        :param lons: longitudes for the lookups.
        :type lons: array-like
        :param time: times for the lookups (array-like, datetime-like objects).
        :type time: array-like
        :return: environmental values with canonical names and catalogue units
        :rtype: EnvironmentAlongRoute
        """
        if self.env is None:
            raise WRTInternalError(f"No environmental data set for ship model '{type(self).__name__}' "
                                   "(see Boat.set_environment)")
        return self.env.sample(self.required_environment(), lats, lons, time)

    def load_data(self):
        """Optional hook to (re)load vessel-specific data.

        Child classes may implement this to load auxiliary data (e.g. lookup
        tables) required for power/fuel computations.
        """
        return None

    def check_data_meaningful(self):
        """
        This is an optional method to check if default boat variables have been changed into meaningful values.
        It can be implemented in Child classes.
        """
        pass


class ConstantFuelBoat(Boat):
    fuel_rate: float  # dummy value for fuel_rate that is returned

    def __init__(self, ship_config: ShipConfig):
        super().__init__(ship_config)

        # mandatory variables
        self.fuel_rate = ship_config.BOAT_FUEL_RATE * u.kg / u.second

    def print_init(self):
        logger.info(form.get_log_step('boat fuel rate' + str(self.fuel_rate), 1))
        form.print_line()

    def required_environment(self):
        return ()

    def provided_outputs(self):
        return ['fuel_rate', 'speed']

    def get_ship_parameters(self, courses, lats, lons, time, speed, unique_coords=False):
        n_requests = len(courses)
        ship_state = self.make_ship_state({
            'fuel_rate': np.full(n_requests, self.fuel_rate.value) * self.fuel_rate.unit,
            'speed': speed,
        })
        return ship_state, EnvironmentAlongRoute()
