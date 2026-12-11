"""
Facade of the weather module for the other modules of the Weather Routing Tool.
"""
import logging
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import xarray as xr

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.environmental_data.files import open_environmental_file, write_environmental_file
from WeatherRoutingTool.utils.errors import WRTAPIError, WRTEnvironmentalDataError
from WeatherRoutingTool.utils.unit_conversion import round_time
from WeatherRoutingTool.environmental_data.combinator import WeatherCombinator
from WeatherRoutingTool.environmental_data.fake import FakeWeatherGenerator

logger = logging.getLogger('WRT.weather')


class WeatherCommunicator:
    """
    Single entry point of the weather module.

    On initialisation the weather data is provided according to ``data_mode`` and stored in ``ds``:

    - ``'from_file'``: the data is read from ``file_path`` with the mapping next to it (see
      ``WeatherRoutingTool.environmental_data.files.open_environmental_file``)
    - ``'automatic'``: the data is downloaded and combined by ``WeatherCombinator`` and written to ``file_path``
    - ``'odc'``: (deprecated) the data is loaded from an Open Data Cube instance and written to ``file_path``
    - ``'fake'``: synthetic data is generated and written to ``file_path``

    In the last three cases, the mapping of the data is written next to ``file_path``
    (``<stem>.mapping.yaml``). ``ds`` contains the canonical variables of the variable catalogue
    (``environmental_data/catalogue.yaml``) with their units and the dimensions ``(time, latitude, longitude)``.

    Other modules should only use the attributes ``ds``, ``time_start``, ``time_end``, ``time_res`` and
    ``map_size``.

    :param data_mode: how the weather data is provided, see above
    :type data_mode: str
    :param file_path: path of the netCDF file the data is read from or written to
    :type file_path: str or pathlib.Path
    :param departure_time: start time of the weather data; it is rounded to the time resolution
    :type departure_time: datetime.datetime
    :param time_forecast: length of the time range in hours, counted from ``departure_time``
    :type time_forecast: float
    :param time_res: time resolution of the weather data in hours; must be at least 3
    :type time_res: float
    :param map_size: area covered by the weather data
    :type map_size: WeatherRoutingTool.utils.maps.Map
    :param providers: providers and variables to request from ``WeatherCombinator`` (``'automatic'`` only); see
        ``WeatherCombinator.combine``. If None, all providers are requested.
    :type providers: dict or None
    :param fake_kwargs: ``coord_res``, ``var_dict`` and ``gauss_dict`` of ``FakeWeatherGenerator`` (``'fake'``
        only)
    :raises WRTAPIError: if ``data_mode`` is unknown or ``time_res`` is below 3 hours
    """
    time_steps: int
    time_res: timedelta
    time_start: datetime
    time_end: datetime
    ds: xr.Dataset

    def __init__(self, data_mode, file_path, departure_time, time_forecast, time_res, map_size, providers=None,
                 **fake_kwargs):
        form.print_line()
        logger.info('Initialising weather')

        # time coverage (widen the requested time range by half a resolution step on both sides and round to the
        # resolution)
        if time_res < 3:
            raise WRTAPIError('Resolution below 3h not possible')
        self.time_res = timedelta(hours=time_res)        #
        res_sec = int(self.time_res.total_seconds())
        self.time_start = round_time(departure_time - self.time_res / 2, res_sec)
        self.time_end = round_time(departure_time + timedelta(hours=time_forecast) + self.time_res / 2, res_sec)
        self.time_steps = int((self.time_end - self.time_start).total_seconds() / self.time_res.total_seconds())

        self.map_size = map_size
        self.file_path = Path(file_path)
        self.providers = providers
        self.data_mode = data_mode

        loaders = {
            'from_file': self._load_from_file,
            'automatic': self._load_via_combinator,
            'odc': self._load_from_odc,  # DEPRECATED: remove together with _load_from_odc
            'fake': self._load_fake,
        }
        if data_mode not in loaders:
            raise WRTAPIError(f"Unknown weather data mode '{data_mode}', must be one of {list(loaders)}")

        self.ds = loaders[data_mode](**fake_kwargs)
        self.print_init()

    def print_init(self):
        logger.info(form.get_log_step('forecast from ' + str(self.time_start) + ' to ' + str(self.time_end), 1))
        logger.info(form.get_log_step('nof time steps ' + str(self.time_steps), 1))
        logger.info(form.get_log_step('time resolution: ' + str(self.time_res) + ' hours', 1))
        form.print_line()

    # ------------------------------------------------------------------------------------------------------------
    # loaders
    # ------------------------------------------------------------------------------------------------------------
    def _load_from_file(self, **_):
        logger.info(form.get_log_step(f'Reading weather data from file: {self.file_path}', 0))
        return open_environmental_file(self.file_path)

    def _load_via_combinator(self, **_):
        logger.info(form.get_log_step('Automatic download of weather data.', 0))
        ds = WeatherCombinator().combine(self.time_start, self.time_end, self.map_size.get_widened_map(1),
                                         self.providers)
        return self._cache(ds, WeatherCombinator.mapping(self.providers))

    def _load_fake(self, coord_res=None, var_dict=None, gauss_dict=None, **_):
        logger.info(form.get_log_step('Faking weather data.', 0))
        generator = FakeWeatherGenerator(
            time_start=self.time_start,
            time_steps=self.time_steps,
            time_res=self.time_res,
            map_size=self.map_size,
            coord_res=coord_res if coord_res is not None else 1 / 12,
            var_dict=var_dict,
            gauss_dict=gauss_dict,
        )
        ds = generator.generate()
        FakeWeatherGenerator.write_reduced_data(ds, self.file_path)
        return self._cache(ds, FakeWeatherGenerator.mapping())

    def _cache(self, ds, mapping):
        """
        Write the data and its mapping to ``file_path`` and read it back lazily as canonical variables.

        :param ds: weather data with source names
        :type ds: xarray.Dataset
        :param mapping: mapping of the weather data
        :type mapping: WeatherRoutingTool.environmental_data.mapping.SourceMapping
        :return: canonical weather data read from ``file_path``
        :rtype: xarray.Dataset
        """
        logger.info(form.get_log_step(f'Writing weather data to file {self.file_path}', 1))
        write_environmental_file(ds, self.file_path, mapping)
        ds.close()
        return open_environmental_file(self.file_path, mapping=mapping)

    # ------------------------------------------------------------------------------------------------------------
    # DEPRECATED: Open Data Cube support. To remove it, delete this method and the 'odc' entry in ``__init__``.
    # ------------------------------------------------------------------------------------------------------------
    def _load_from_odc(self, **_):
        """
        Load the weather data from an Open Data Cube instance (deprecated).

        The CMEMS products are loaded with a resolution of 1/12°, the GFS product with 0.25°, and combined with
        ``WeatherCombinator.combine_datasets``.

        :return: combined weather data
        :rtype: xarray.Dataset
        :raises WRTEnvironmentalDataError: if a product or measurement is not available in the ODC instance
        """
        import datacube  # imported here so that datacube is only required for this mode

        warnings.warn("Weather data mode 'odc' is deprecated and will be removed in a future version.",
                      DeprecationWarning, stacklevel=2)
        logger.info(form.get_log_step('Loading data with OpenDataCube.', 0))

        # ODC doesn't allow hyphens ("-") in band names. Because we would like to keep the original band
        # names from GFS with hyphen we use band aliases instead.
        odc_products = {
            # provider name: (ODC product, resolution in degrees, measurements or None for all)
            'cmems_physics': ('physics', 1 / 12, None),
            'cmems_wave': ('waves', 1 / 12, None),
            'cmems_current': ('currents', 1 / 12, None),
            'gfs': ('weather', 0.25, ['Temperature_surface', 'Pressure_reduced_to_MSL_msl', 'Wind_speed_gust_surface',
                                      'u-component_of_wind_height_above_ground',
                                      'v-component_of_wind_height_above_ground']),
        }

        dc = datacube.Datacube()
        time_range = (self.time_start.strftime("%Y-%m-%dT%H:%M:%S"), self.time_end.strftime("%Y-%m-%dT%H:%M:%S"))

        def load(product_name, res, measurements):
            try:
                if product_name not in list(dc.list_products().index):
                    raise WRTAPIError(f"{product_name} is not known in the Open Data Cube instance")

                measurements_odc = dc.list_measurements().loc[product_name]
                if measurements is None:
                    measurements = list(measurements_odc.index)
                else:
                    # Check if requested measurements are available in ODC (measurements or aliases)
                    aliases_odc = [alias for aliases_per_var in list(measurements_odc['aliases'])
                                   for alias in aliases_per_var]
                    for measurement in measurements:
                        if (measurement not in measurements_odc.index) and (measurement not in aliases_odc):
                            raise WRTAPIError(f"{measurement} is not a valid measurement for odc product "
                                              f"{product_name}")
                # FIXME: is the order (res_x, res_y) correct in resolution and align?
                # FIXME: do we need a minus sign for res_x?
                query = {'resolution': (res, res), 'align': (res / 2, res / 2),
                         'latitude': (self.map_size.lat1, self.map_size.lat2),
                         'longitude': (self.map_size.lon1, self.map_size.lon2),
                         'output_crs': "EPSG:4326", 'time': time_range, 'measurements': measurements}
                # scale_factor and add_offset are applied by WeatherCombinator
                return dc.load(product=product_name, **query)
            except WRTAPIError as err:
                raise WRTEnvironmentalDataError(f"Odc product not loaded. {err}")

        datasets = {name: load(*args) for name, args in odc_products.items()}
        return self._cache(WeatherCombinator().combine_datasets(datasets), WeatherCombinator.mapping())
    # ------------------------------------------------------------------------------------------------------------
