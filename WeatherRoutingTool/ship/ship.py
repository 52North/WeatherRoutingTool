import logging
from abc import ABC, abstractmethod
from functools import cached_property
from typing import Iterable, Mapping, Union

import numpy as np
import xarray as xr
from astropy import units as u

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.environmental_data.catalogue import get_variable
from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.environmental_data.files import open_environmental_file
from WeatherRoutingTool.ship.output_catalogue import OutputSpec, resolve_outputs
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.ship.ship_state import ShipState
from WeatherRoutingTool.utils.errors import WRTConfigError

logger = logging.getLogger('WRT.ship')

# Canonical variables (variable catalogue) that are sampled along the route by Boat.evaluate_weather.
# ToDo: replace by the variables the consumption model declares (required_environment, migration step 3)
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


# Boat: Main class for boats. Classes 'Tanker' and 'SailingBoat' derive from it
# Tanker: implements interface to mariPower package which is used for power estimation.

class Boat(ABC):
    """
    Base class representing a vessel used by the Weather Routing Tool.

    - Sub-classes (for example `MariPowerTanker`, `DirectPowerBoat` or `SailingBoat`) implement
        vessel-specific power and fuel estimation methods. This class provides shared
        functionality used by all boat types such as keeping basic ship parameters
        (draught, under-keel clearance), handling weather data access and helper
        methods for extracting weather fields from a NetCDF file.
    - Sub-classes should implement vessel-specific behaviour by overriding
        ``get_ship_parameters``. Individual methods are documented on the method
        itself.

    :param weather_path: Path to the NetCDF file that contains
        weather/oceanographic variables.
    :type weather_path: str
    :param under_keel_clearance: Minimum clearance below the hull as defined in
        the ship configuration.
    :type under_keel_clearance: astropy.units.Quantity
    :param draught_aft: Aft draught read from the ship configuration.
    :type draught_aft: astropy.units.Quantity
    :param draught_fore: Fore draught read from the ship configuration.
    :type draught_fore: astropy.units.Quantity
    :param time_min_max: Cached min/max time values available in the weather file.
    :type time_min_max: list
    :param lat_min_max: Cached min/max latitude values available in the weather file.
    :type lat_min_max: list
    :param lon_min_max: Cached min/max longitude values available in the weather file.
    :type lon_min_max: list
    """
    weather_path: str  # path to netCDF containing weather data

    def __init__(self, ship_config: ShipConfig):
        self.under_keel_clearance = ship_config.BOAT_UNDER_KEEL_CLEARANCE * u.meter
        self.draught_aft = ship_config.BOAT_DRAUGHT_AFT * u.meter
        self.draught_fore = ship_config.BOAT_DRAUGHT_FORE * u.meter
        self.fuel_type = ship_config.BOAT_FUEL_TYPE
        self.weather_data = None

        self.time_min_max = [None, None]
        self.lat_min_max = [None, None]
        self.lon_min_max = [None, None]

    def get_weather_data(self):
        """Return the weather data with the canonical variables of ``ENVIRONMENT_VARIABLES``.

        The NetCDF data file referenced by ``self.weather_path`` is read once with the mapping next to it (see
        ``open_environmental_file``) and reused across subsequent weather lookups. The data is loaded into memory on
        first access so repeated selections do not keep hitting disk.

        :return: canonical weather data
        :rtype: xarray.Dataset
        """
        if self.weather_data is None:
            self.weather_data = open_environmental_file(self.weather_path, ENVIRONMENT_VARIABLES, lazy=False)
        return self.weather_data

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

        The variables of ``ENVIRONMENT_VARIABLES`` are taken from the nearest grid point in time and space (see
        ``get_weather_data``). Values that are missing in the weather data are NaN.

        :param lats: latitudes for the lookups.
        :type lats: array-like
        :param lons: longitudes for the lookups.
        :type lons: array-like
        :param time: times for the lookups (array-like, datetime-like objects).
        :type time: array-like
        :return: environmental values with canonical names and catalogue units
        :rtype: EnvironmentAlongRoute
        """
        weather_data = self.get_weather_data()

        if self.time_min_max == [None, None]:
            self.time_min_max = [weather_data['time'].min(), weather_data['time'].max()]
            self.lat_min_max = [weather_data['latitude'].min(), weather_data['latitude'].max()]
            self.lon_min_max = [weather_data['longitude'].min(), weather_data['longitude'].max()]

        points = {
            'latitude': xr.DataArray(np.asarray(lats, dtype=float), dims='point'),
            'longitude': xr.DataArray(np.asarray(lons, dtype=float), dims='point'),
            'time': xr.DataArray(np.asarray(time, dtype='datetime64[ns]'), dims='point'),
        }
        sampled = weather_data[list(ENVIRONMENT_VARIABLES)].sel(points, method='nearest')

        env = {name: sampled[name].to_numpy().astype('float32') * get_variable(name).unit
               for name in ENVIRONMENT_VARIABLES}
        return EnvironmentAlongRoute(env).check_variables()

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

    def provided_outputs(self):
        return ['fuel_rate', 'speed']

    def get_ship_parameters(self, courses, lats, lons, time, speed, unique_coords=False):
        n_requests = len(courses)
        ship_state = self.make_ship_state({
            'fuel_rate': np.full(n_requests, self.fuel_rate.value) * self.fuel_rate.unit,
            'speed': speed,
        })
        return ship_state, EnvironmentAlongRoute()
