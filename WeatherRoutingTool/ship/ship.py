import logging
from abc import ABC, abstractmethod
from functools import cached_property
from typing import Iterable, Mapping, Union

import numpy as np
import xarray as xr
from astropy import units as u

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.ship.output_catalogue import OutputSpec, resolve_outputs
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.ship.ship_state import ShipState
from WeatherRoutingTool.utils.errors import WRTConfigError

logger = logging.getLogger('WRT.ship')

# Variables of the weather file that are sampled along the route by Boat.evaluate_weather:
#   canonical name (variable catalogue): (source name, height above ground, depth, unit in the weather file)
# ToDo: replace by the mappings per data source
WEATHER_SOURCE_VARIABLES = {
    'sea_surface_wave_from_direction': ('VMDR', None, None, 'degree'),
    'sea_surface_wave_period_at_variance_spectral_density_maximum': ('VTPK', None, None, 's'),
    'sea_surface_wave_significant_height': ('VHM0', None, None, 'm'),
    'northward_sea_water_velocity': ('vtotal', None, 0.5, 'm / s'),
    'eastward_sea_water_velocity': ('utotal', None, 0.5, 'm / s'),
    'air_pressure_at_mean_sea_level': ('Pressure_reduced_to_MSL_msl', None, None, 'Pa'),
    'sea_water_temperature': ('thetao', None, 0.5, 'deg_C'),
    'sea_water_salinity': ('so', None, 0.5, '0.001'),
    'surface_temperature': ('Temperature_surface', None, None, 'K'),
    'eastward_wind': ('u-component_of_wind_height_above_ground', 10, None, 'm / s'),
    'northward_wind': ('v-component_of_wind_height_above_ground', 10, None, 'm / s'),
}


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
        """Return the lazily opened weather dataset.

        The NetCDF data file referenced by ``self.weather_path`` is opened once
        and then reused across subsequent weather lookups to avoid repeatedly
        reopening the same dataset. The data is loaded into memory on first
        access so repeated selections do not keep hitting disk.

        :return: xarray dataset containing the weather fields used by the vessel.
        :rtype: xarray.Dataset
        """
        if self.weather_data == None:
            weather_data = xr.open_dataset(self.weather_path)
            self.weather_data = weather_data.load()
            weather_data.close()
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

        This method reads the NetCDF file referenced by ``self.weather_path`` and
        interpolates (nearest) the variables listed in ``WEATHER_SOURCE_VARIABLES``
        to the provided coordinates and times. Values that are missing in the weather data are NaN.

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
        n_coords = len(lats)

        if self.time_min_max == [None, None]:
            self.time_min_max = [weather_data['time'].min(), weather_data['time'].max()]
            self.lat_min_max = [weather_data['latitude'].min(), weather_data['latitude'].max()]
            self.lon_min_max = [weather_data['longitude'].min(), weather_data['longitude'].max()]

        env = {}
        for name, (source_name, height, depth, unit) in WEATHER_SOURCE_VARIABLES.items():
            values = [self.approx_weather(weather_data[source_name], lats[i_coord], lons[i_coord], time[i_coord],
                                          height, depth)
                      for i_coord in range(0, n_coords)]
            env[name] = np.array(values, dtype='float32') * u.Unit(unit)

        return EnvironmentAlongRoute(env).check_variables()

    def approx_weather(self, var, lats, lons, time, height=None, depth=None):

        # self.check_value_in_range(lats, lons, time)

        ship_var = var.sel(latitude=lats, longitude=lons, time=time, method='nearest', drop=False)
        if height:
            ship_var = ship_var.sel(height_above_ground=height, method='nearest', drop=False)
        if depth:
            ship_var = ship_var.sel(depth=depth, method='nearest', drop=False)
        ship_var = ship_var.to_numpy()

        return ship_var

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
