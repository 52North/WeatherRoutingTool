"""
Built-in providers of environmental data and their registry.

- ``file``: reads a weather and/or a depth file (netCDF with the mapping next to it, see ``files.py``)
- ``download``: like ``file``, but a file that does not exist is downloaded first with the maridatadownloader
  (``downloads.py``: weather data from several sources combined on one grid, depth data from ETOPO) and written
  together with its mapping
- ``synthetic``: synthetic weather data (``FakeWeatherGenerator``) and optionally a constant water depth, written to
  files together with their mapping or kept in memory

Further providers can be installed as plugins: entry points of the group ``PROVIDER_ENTRY_POINT_GROUP``
(``WeatherRoutingTool.utils.plugins``) that refer to subclasses of ``EnvironmentalDataProvider``.

The provider of a routing run is configured with the config key ``ENVIRONMENTAL_DATA`` (``EnvironmentalDataConfig``)
and created by ``provider_from_config``.
"""
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import xarray as xr

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.environmental_data.catalogue import variable_catalogue
from WeatherRoutingTool.environmental_data.combinator import combine_datasets
from WeatherRoutingTool.environmental_data.downloads import (DEPTH_SOURCE, get_source, reference_source,
                                                             select_sources, sources_mapping)
from WeatherRoutingTool.environmental_data.fake import FakeWeatherGenerator
from WeatherRoutingTool.environmental_data.files import open_environmental_file, write_environmental_file
from WeatherRoutingTool.environmental_data.interface import Coverage, EnvironmentalDataConfig, EnvironmentalDataProvider
from WeatherRoutingTool.environmental_data.mapping import mapping_path_for_file, write_mapping
from WeatherRoutingTool.environmental_data.normaliser import normalise
from WeatherRoutingTool.utils.errors import WRTConfigError, WRTEnvironmentalDataError
from WeatherRoutingTool.utils.maps import Map
from WeatherRoutingTool.utils.plugins import PROVIDER_ENTRY_POINT_GROUP, load_plugin
from WeatherRoutingTool.utils.unit_conversion import round_time

logger = logging.getLogger('WRT.environmental_data')

#: global attribute of a downloaded weather file with the settings of the download (JSON: time resolution in hours,
#: sources and their variables), see ``DownloadProvider``
DOWNLOAD_SETTINGS_ATTR = 'wrt_download_settings'


def forecast_time_range(departure_time: datetime, time_forecast: float, time_res: float) -> tuple[datetime, datetime]:
    """
    Return the time range of the weather data for a departure time.

    The range from ``departure_time`` to ``departure_time + time_forecast`` is widened by half a resolution step on
    both sides and rounded to the resolution.

    :param departure_time: departure time
    :type departure_time: datetime.datetime
    :param time_forecast: length of the time range in hours
    :type time_forecast: float
    :param time_res: time resolution in hours
    :type time_res: float
    :return: first and last time
    :rtype: tuple[datetime.datetime, datetime.datetime]
    """
    res = timedelta(hours=time_res)
    res_sec = int(res.total_seconds())
    time_start = round_time(departure_time - res / 2, res_sec)
    time_end = round_time(departure_time + timedelta(hours=time_forecast) + res / 2, res_sec)
    return time_start, time_end


class FileProvider(EnvironmentalDataProvider):
    """
    Provider that reads environmental data from netCDF files.

    Every file is read with the mapping next to it (``<stem>.mapping.yaml``, see ``files.open_environmental_file``).
    The files are opened lazily when the provider is created; ``load`` reads the requested variables into memory.

    :param weather_path: path of the weather file, or None
    :type weather_path: str or pathlib.Path or None
    :param depth_path: path of the depth file, or None
    :type depth_path: str or pathlib.Path or None
    :raises WRTEnvironmentalDataError: if no file is given or a file does not exist
    """
    name = 'file'

    @classmethod
    def from_config(cls, settings, map_size, time_start, time_end, time_res):
        return cls(settings.weather, settings.depth, **settings.options)

    def __init__(self, weather_path=None, depth_path=None):
        paths = [Path(path) for path in (weather_path, depth_path) if path is not None]
        if not paths:
            raise WRTEnvironmentalDataError("The file provider needs at least one file")
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise WRTEnvironmentalDataError(f"Files {missing} do not exist")
        self.paths = paths
        self._datasets = [open_environmental_file(path) for path in paths]

    def available_variables(self) -> set[str]:
        return {name for ds in self._datasets for name in ds.data_vars}

    def coverage(self, variable: str) -> Coverage:
        return Coverage.from_dataset(self._dataset_of(variable))

    def load(self, variables: Iterable[str]) -> list[xr.Dataset]:
        variables = list(variables)
        self._check_available(variables)
        loaded = []
        for path, ds in zip(self.paths, self._datasets):
            names = [name for name in ds.data_vars if name in variables]
            if names:
                logger.info(form.get_log_step(f'Reading environmental data from file: {path}', 1))
                logger.debug(form.get_log_step(f'variables: {", ".join(names)}', 2))
                loaded.append(ds[names].load())
        return loaded

    def _dataset_of(self, variable):
        for ds in self._datasets:
            if variable in ds.data_vars:
                return ds
        raise WRTEnvironmentalDataError(f"Variable '{variable}' is not available from provider '{self.name}'")


class DownloadProvider(EnvironmentalDataProvider):
    """
    Provider that reads environmental data from files and downloads the files that do not exist.

    Weather data is downloaded from the selected weather sources (``downloads.WEATHER_SOURCES``) for the area widened
    by 1° and the time range from ``forecast_time_range``, and combined on the grid of the first selected source in
    ``downloads.REFERENCE_SOURCES`` (``cmems_wave`` if selected). The time step of every source is derived from
    ``time_res`` and the time step of the source (e.g. every third time of hourly data for 3 h). Depth data is
    downloaded from
    ``downloads.DEPTH_SOURCE`` for the same area. Downloaded files are written to the given paths together with their
    mapping and reused by later runs. Existing files are read like by ``FileProvider``. The weather file records the
    time resolution and the sources of its download (``DOWNLOAD_SETTINGS_ATTR``); an existing weather file with other
    or no recorded settings is rejected, it is not downloaded again automatically.

    :param weather_path: path of the weather file, or None if no weather data is needed
    :type weather_path: str or pathlib.Path or None
    :param depth_path: path of the depth file, or None if no depth data is needed
    :type depth_path: str or pathlib.Path or None
    :param map_size: area of the routing
    :type map_size: WeatherRoutingTool.utils.maps.Map
    :param time_start: first time of the weather data
    :type time_start: datetime.datetime
    :param time_end: last time of the weather data
    :type time_end: datetime.datetime
    :param weather_sources: weather sources and their variables (see ``downloads.select_sources``), e.g.
        ``['gfs', 'cmems_wave']`` or ``{'gfs': None, 'cmems_wave': ['VHM0']}``; None for all weather sources
    :type weather_sources: list, dict or None
    :param time_res: time resolution of the weather data in hours (``DELTA_TIME_FORECAST``)
    :type time_res: float
    :raises WRTEnvironmentalDataError: if no path is given, a source or variable is unknown, or an existing weather
        file was downloaded with other settings
    :raises WRTConfigError: if the time resolution is not a multiple of the time step of a selected source
    """
    name = 'download'

    @classmethod
    def from_config(cls, settings, map_size, time_start, time_end, time_res):
        return cls(settings.weather, settings.depth, map_size, time_start, time_end, time_res=time_res,
                   **settings.options)

    def __init__(self, weather_path=None, depth_path=None, map_size: Map = None, time_start: datetime = None,
                 time_end: datetime = None, weather_sources=None, time_res: float = 3):
        if weather_path is None and depth_path is None:
            raise WRTEnvironmentalDataError("The download provider needs at least one file path")
        self.weather_path = Path(weather_path) if weather_path is not None else None
        self.depth_path = Path(depth_path) if depth_path is not None else None
        self.map_size = map_size
        self.time_start = time_start
        self.time_end = time_end
        self.weather_sources = select_sources(weather_sources)
        self.time_res = timedelta(hours=time_res)
        for name in self.weather_sources:
            get_source(name).time_step(self.time_res)  # check early that the time resolution fits every source
        self._check_weather_file()

    def _download_settings(self) -> dict:
        """Return the settings of the weather download that are recorded in the file (``DOWNLOAD_SETTINGS_ATTR``)."""
        return {'time_res_hours': self.time_res / timedelta(hours=1),
                'sources': {name: sorted(variables) for name, variables in sorted(self.weather_sources.items())}}

    def _check_weather_file(self):
        """
        Check that an existing weather file was downloaded with the settings of this provider.

        The coverage check of the service compares only the area and the time range. A file downloaded with another
        time resolution (``DELTA_TIME_FORECAST``) or other sources has other time steps or variables, so it is not
        reused but rejected. The depth file needs no check: it is always downloaded from ``DEPTH_SOURCE`` and has
        no time.

        :raises WRTEnvironmentalDataError: if the file has no or other recorded settings
        """
        if self.weather_path is None or not self.weather_path.exists():
            return
        with xr.open_dataset(self.weather_path) as ds:
            recorded = ds.attrs.get(DOWNLOAD_SETTINGS_ATTR)
        expected = self._download_settings()
        if recorded is not None and json.loads(recorded) == expected:
            return
        found = 'no download settings' if recorded is None else f"the download settings {recorded}"
        raise WRTEnvironmentalDataError(
            f"The existing weather file {self.weather_path} has {found}, but this run needs {json.dumps(expected)}. "
            f"Delete the file to download it again, or use the provider 'file' to read it as it is.")

    def _parts(self):
        """Return (path, mapping of the downloaded data, is_weather) for the configured files."""
        parts = []
        if self.weather_path is not None:
            parts.append((self.weather_path, sources_mapping(self.weather_sources), True))
        if self.depth_path is not None:
            parts.append((self.depth_path, get_source(DEPTH_SOURCE).mapping(), False))
        return parts

    def available_variables(self) -> set[str]:
        catalogue = variable_catalogue()
        variables = set()
        for path, mapping, _ in self._parts():
            if path.exists():
                variables |= set(open_environmental_file(path).data_vars)
            else:
                variables |= {entry.to for entry in mapping.variables.values() if entry.to in catalogue}
        return variables

    def coverage(self, variable: str) -> Coverage:
        for path, mapping, is_weather in self._parts():
            if path.exists():
                ds = open_environmental_file(path)
                if variable in ds.data_vars:
                    return Coverage.from_dataset(ds)
            elif mapping.source_name(variable) is not None:
                area = self._download_area()
                return Coverage(area.lat1, area.lat2, area.lon1, area.lon2,
                                self.time_start if is_weather else None, self.time_end if is_weather else None)
        raise WRTEnvironmentalDataError(f"Variable '{variable}' is not available from provider '{self.name}'")

    def load(self, variables: Iterable[str]) -> list[xr.Dataset]:
        variables = list(variables)
        self._check_available(variables)
        for path, mapping, is_weather in self._parts():
            if path.exists() or not any(mapping.source_name(name) is not None for name in variables):
                continue
            if is_weather:
                self._download_weather(path, mapping)
            else:
                self._download_depth(path, mapping)
        paths = {('weather_path' if is_weather else 'depth_path'): path for path, _, is_weather in self._parts()
                 if path.exists()}
        return FileProvider(**paths).load(variables)

    def _download_area(self) -> Map:
        return self.map_size.get_widened_map(1)

    def _download_weather(self, path, mapping):
        logger.info(form.get_log_step('Automatic download of weather data.', 0))
        area = self._download_area()
        datasets = {name: get_source(name).fetch(area, self.time_start, self.time_end, variables, self.time_res)
                    for name, variables in self.weather_sources.items()}
        ds = combine_datasets(datasets, reference_source(datasets))
        ds.attrs[DOWNLOAD_SETTINGS_ATTR] = json.dumps(self._download_settings())
        logger.info(form.get_log_step(f'Writing weather data to file {path}', 1))
        write_environmental_file(ds, path, mapping)
        ds.close()

    def _download_depth(self, path, mapping):
        logger.info(form.get_log_step('Automatic download of depth data', 0))
        get_source(DEPTH_SOURCE).save_to_file(path, self._download_area())
        write_mapping(mapping, mapping_path_for_file(path))


class SyntheticProvider(EnvironmentalDataProvider):
    """
    Provider of synthetic weather data (``FakeWeatherGenerator``) and an optional constant water depth.

    The data is generated when it is needed first. If file paths are given, the generated data is written there
    together with its mapping (existing files are overwritten) and read back like by ``FileProvider``; such files
    can be reused by later runs with the ``file`` provider. Without file paths, the data is kept in memory.

    :param map_size: area of the data
    :type map_size: WeatherRoutingTool.utils.maps.Map
    :param time_start: first time
    :type time_start: datetime.datetime
    :param time_end: last time
    :type time_end: datetime.datetime
    :param time_res: time resolution in hours
    :type time_res: float
    :param coord_res: resolution of the latitude and longitude grid in degrees
    :type coord_res: float
    :param var_dict: constant values of the variables (source names and units, see ``FakeWeatherGenerator``)
    :type var_dict: dict or None
    :param gauss_dict: Gaussian disturbance of wind and waves (see ``FakeWeatherGenerator``)
    :type gauss_dict: dict or None
    :param sea_floor_depth: constant water depth in m (positive below sea level) on the same grid; None for no
        depth data
    :type sea_floor_depth: float or None
    :param weather_path: path of the file to which the weather data is written, or None to keep it in memory
    :type weather_path: str or pathlib.Path or None
    :param depth_path: path of the file to which the depth data is written, or None to keep it in memory; requires
        ``sea_floor_depth``
    :type depth_path: str or pathlib.Path or None
    :raises WRTEnvironmentalDataError: if ``depth_path`` is given without ``sea_floor_depth``
    """
    name = 'synthetic'

    @classmethod
    def from_config(cls, settings, map_size, time_start, time_end, time_res):
        return cls(map_size, time_start, time_end, time_res=time_res, weather_path=settings.weather,
                   depth_path=settings.depth, **settings.options)

    def __init__(self, map_size: Map, time_start: datetime, time_end: datetime, time_res: float = 3,
                 coord_res: float = 1 / 12, var_dict: Optional[dict] = None, gauss_dict: Optional[dict] = None,
                 sea_floor_depth: Optional[float] = None, weather_path=None, depth_path=None):
        if depth_path is not None and sea_floor_depth is None:
            raise WRTEnvironmentalDataError("The synthetic provider needs sea_floor_depth to write a depth file")
        self.map_size = map_size
        self.time_start = time_start
        self.time_end = time_end
        self.time_res = timedelta(hours=time_res)
        self.coord_res = coord_res
        self.var_dict = var_dict
        self.gauss_dict = gauss_dict
        self.sea_floor_depth = sea_floor_depth
        self.weather_path = Path(weather_path) if weather_path is not None else None
        self.depth_path = Path(depth_path) if depth_path is not None else None
        self._weather = None
        self._depth = None

    def _generate(self):
        if self._weather is not None:
            return
        logger.info(form.get_log_step('Generating synthetic weather data.', 0))
        time_steps = int((self.time_end - self.time_start) / self.time_res)
        raw = FakeWeatherGenerator(time_start=self.time_start, time_steps=time_steps, time_res=self.time_res,
                                   map_size=self.map_size, coord_res=self.coord_res, var_dict=self.var_dict,
                                   gauss_dict=self.gauss_dict).generate()
        self._weather = self._store(raw, FakeWeatherGenerator.mapping(), self.weather_path, 'weather')
        if self.sea_floor_depth is not None:
            shape = (self._weather.sizes['latitude'], self._weather.sizes['longitude'])
            raw_depth = xr.Dataset(
                {'z': (('latitude', 'longitude'), np.full(shape, -self.sea_floor_depth), {'units': 'm'})},
                coords={'latitude': self._weather['latitude'].values,
                        'longitude': self._weather['longitude'].values})
            self._depth = self._store(raw_depth, get_source(DEPTH_SOURCE).mapping(), self.depth_path, 'depth')

    @staticmethod
    def _store(raw, mapping, path, kind):
        """Return the canonical data: normalised in memory, or written to ``path`` and read back."""
        if path is None:
            return normalise(raw, mapping, variable_catalogue())
        logger.info(form.get_log_step(f'Writing synthetic {kind} data to file {path}', 1))
        write_environmental_file(raw, path, mapping)
        return open_environmental_file(path)

    def _datasets(self):
        self._generate()
        return [ds for ds in (self._weather, self._depth) if ds is not None]

    def available_variables(self) -> set[str]:
        catalogue = variable_catalogue()
        variables = {entry.to for entry in FakeWeatherGenerator.mapping().variables.values() if entry.to in catalogue}
        if self.sea_floor_depth is not None:
            variables.add('sea_floor_depth_below_geoid')
        return variables

    def coverage(self, variable: str) -> Coverage:
        self._check_available([variable])
        return Coverage.from_dataset(next(ds for ds in self._datasets() if variable in ds.data_vars))

    def load(self, variables: Iterable[str]) -> list[xr.Dataset]:
        variables = list(variables)
        self._check_available(variables)
        loaded = []
        for ds in self._datasets():
            names = [name for name in ds.data_vars if name in variables]
            if names:
                loaded.append(ds[names].load())
        return loaded


#: built-in providers by name
BUILTIN_PROVIDERS = {cls.name: cls for cls in (FileProvider, DownloadProvider, SyntheticProvider)}


def provider_class(name: str) -> type[EnvironmentalDataProvider]:
    """
    Return the class of a provider: a built-in provider or a plugin (entry point group ``PROVIDER_ENTRY_POINT_GROUP``).

    :param name: name of the provider, e.g. ``'download'``
    :type name: str
    :return: provider class
    :rtype: type[EnvironmentalDataProvider]
    :raises WRTConfigError: if there is no provider with this name
    """
    if name in BUILTIN_PROVIDERS:
        return BUILTIN_PROVIDERS[name]
    return load_plugin(name, PROVIDER_ENTRY_POINT_GROUP, 'environmental data provider',
                       base_class=EnvironmentalDataProvider)


def get_provider(name: str, **kwargs) -> EnvironmentalDataProvider:
    """
    Create a provider by name: a built-in provider or a plugin (see ``provider_class``).

    :param name: name of the provider, e.g. ``'download'``
    :type name: str
    :param kwargs: arguments of the provider class
    :return: provider
    :rtype: EnvironmentalDataProvider
    :raises WRTConfigError: if there is no provider with this name
    """
    return provider_class(name)(**kwargs)


# FIXME: check if this should be kept; this forces some CMEMS dataset to a 3 h resolution instead of the original 1 h
#: minimum time resolution of the weather data in hours
MIN_TIME_RESOLUTION = 3

#: algorithms that do not use environmental data
ALGORITHMS_WITHOUT_ENVIRONMENTAL_DATA = ('dijkstra', 'gcr_slider')


def provider_from_config(config) -> Optional[EnvironmentalDataProvider]:
    """
    Create the provider of a routing run from the configuration (``ENVIRONMENTAL_DATA``).

    The provider is created with ``EnvironmentalDataProvider.from_config`` for ``DEFAULT_MAP`` and the time range from
    ``forecast_time_range`` (``DEPARTURE_TIME``, ``TIME_FORECAST``, ``DELTA_TIME_FORECAST``).

    :param config: validated configuration
    :type config: WeatherRoutingTool.config.Config
    :return: provider, or None if no environmental data is configured or the algorithm does not use it (Dijkstra,
        GCR slider)
    :rtype: EnvironmentalDataProvider or None
    :raises WRTConfigError: if the provider is unknown, its options do not fit, or the time resolution is below
        ``MIN_TIME_RESOLUTION``
    """
    settings: Optional[EnvironmentalDataConfig] = config.ENVIRONMENTAL_DATA
    if settings is None or config.ALGORITHM_TYPE in ALGORITHMS_WITHOUT_ENVIRONMENTAL_DATA:
        return None
    if config.DELTA_TIME_FORECAST < MIN_TIME_RESOLUTION:
        raise WRTConfigError(f"Time resolution of the weather data below {MIN_TIME_RESOLUTION} h not possible")
    time_start, time_end = forecast_time_range(config.DEPARTURE_TIME, config.TIME_FORECAST,
                                               config.DELTA_TIME_FORECAST)
    cls = provider_class(settings.provider)
    try:
        return cls.from_config(settings, Map(*config.DEFAULT_MAP), time_start, time_end, config.DELTA_TIME_FORECAST)
    except TypeError as err:
        raise WRTConfigError(f"Invalid options for the environmental data provider '{settings.provider}': {err}")
