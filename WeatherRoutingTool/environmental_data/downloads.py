"""
Sources of environmental data that are downloaded with the maridatadownloader.

A ``DownloadSource`` describes how the WRT requests one dataset of a maridatadownloader downloader: the downloader and
its arguments, the credentials, the subset (level selection and time step) and the variables. The time step of the
source is taken from the metadata of maridatadownloader (``Downloader.describe``).
Every source has a built-in mapping with the same name (``environmental_data/mappings``), which converts its data to
the canonical variables. Downloading works the same way for every source, so a new source needs only a
``DownloadSource`` and a mapping, no new code.

The remaining facts about the sources (dataset ids, credentials) should move to maridatadownloader later.
"""
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import cached_property
from typing import Iterable, Mapping, Optional

import xarray as xr

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.environmental_data.mapping import SourceMapping, builtin_mapping, merge_mappings
from WeatherRoutingTool.utils.errors import WRTConfigError, WRTEnvironmentalDataError
from WeatherRoutingTool.utils.maps import Map

logger = logging.getLogger('WRT.environmental_data')

#: credentials of the CMEMS downloader: constructor argument → environment variable
CMEMS_CREDENTIALS = {'username': 'CMEMS_USERNAME', 'password': 'CMEMS_PASSWORD'}

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"


@dataclass(frozen=True)
class DownloadSource:
    """
    One dataset of a maridatadownloader downloader, as requested by the WRT.

    :param name: name of the source; also the name of its built-in mapping
    :param downloader: name of the downloader in the maridatadownloader registry, e.g. ``'cmems'``
    :param downloader_kwargs: further arguments of the downloader, e.g. the CMEMS ``dataset_id``
    :param credentials: arguments of the downloader that are read from environment variables (argument → variable)
    :param variables: source variables that are requested by default; None for all variables of the mapping
    :param extra: additional subset dimensions, e.g. the level ``{'height_above_ground': 10}``
    :param static: True if the data has no time dimension (e.g. depth data)
    """
    name: str
    downloader: str
    downloader_kwargs: Mapping = field(default_factory=dict)
    credentials: Mapping[str, str] = field(default_factory=dict)
    variables: Optional[tuple[str, ...]] = None
    extra: Mapping = field(default_factory=dict)
    static: bool = False

    @cached_property
    def native_step(self) -> Optional[timedelta]:
        """
        Time step of the source, from which the step of the requested time slice is derived for the time resolution
        of the run (see ``time_step``).

        It is taken from the metadata of maridatadownloader (``Downloader.describe``, no network access): the common
        time step of the variables of the mapping.

        :return: time step, or None if the source is static, its time step is not constant or it is not described
            (then every time is requested)
        :rtype: datetime.timedelta or None
        :raises WRTEnvironmentalDataError: if the variables of the source have different time steps
        """
        if self.static:
            return None
        from maridatadownloader import get_downloader

        try:
            described = get_downloader(self.downloader, **self.downloader_kwargs).describe()
        except ValueError as error:  # no metadata for the dataset
            logger.warning(f"No time step known for source '{self.name}', every time is requested: {error}")
            return None
        steps = {described[name].axes['time'].step for name in self.mapping().variables
                 if name in described and 'time' in described[name].axes}
        if len(steps) > 1:
            raise WRTEnvironmentalDataError(f"The variables of source '{self.name}' have different time steps "
                                            f"{sorted(str(step) for step in steps)}")
        return steps.pop() if steps else None

    def mapping(self) -> SourceMapping:
        """Return the built-in mapping of the source."""
        return builtin_mapping(self.name)

    def default_variables(self) -> tuple[str, ...]:
        """Return the source variables that are requested by default."""
        return self.variables if self.variables is not None else tuple(self.mapping().variables)

    def check_variables(self, variables: Iterable[str]) -> list[str]:
        """
        Check that the source offers the given source variables.

        :raises WRTEnvironmentalDataError: if a variable is not part of the mapping of the source
        """
        variables = list(variables)
        unknown = sorted(set(variables) - set(self.mapping().variables))
        if unknown:
            raise WRTEnvironmentalDataError(f"Variables {unknown} are not available from source '{self.name}'")
        return variables

    def time_step(self, time_res: Optional[timedelta]) -> Optional[int]:
        """
        Return the step of the requested time slice (every n-th time of the source) for a time resolution.

        :param time_res: time resolution of the run (``DELTA_TIME_FORECAST``); None for every time of the source
        :type time_res: datetime.timedelta or None
        :return: step, or None for every time (no time resolution, or the source has no constant time step)
        :rtype: int or None
        :raises WRTConfigError: if the time resolution is not a multiple of the time step of the source
        """
        if time_res is None or self.native_step is None or self.static:
            return None
        step, rest = divmod(time_res, self.native_step)
        if step < 1 or rest:
            raise WRTConfigError(f"The time resolution {time_res} (DELTA_TIME_FORECAST) is not a multiple of the "
                                 f"time step {self.native_step} of the source '{self.name}'")
        return step

    def subset(self, area: Map, time_start: Optional[datetime] = None, time_end: Optional[datetime] = None,
               time_res: Optional[timedelta] = None):
        """
        Build the maridatadownloader subset of a request.

        The subset includes the next grid point beyond each bound (``bracket=True``), so the requested area and time
        range are covered even if they lie between grid points, e.g. for hourly means at :30. With a time step, the
        stepped times start at the grid point before the start and extend beyond the end.

        :param area: requested area
        :type area: WeatherRoutingTool.utils.maps.Map
        :param time_start: start of the requested time range (ignored for static sources)
        :type time_start: datetime.datetime or None
        :param time_end: end of the requested time range (ignored for static sources)
        :type time_end: datetime.datetime or None
        :param time_res: time resolution of the run (see ``time_step``); None for every time of the source
        :type time_res: datetime.timedelta or None
        :rtype: maridatadownloader.BoxSubset
        """
        from maridatadownloader import BoxSubset

        kwargs = {'latitude': slice(area.lat1, area.lat2), 'longitude': slice(area.lon1, area.lon2)}
        if not self.static:
            if time_start is None or time_end is None:
                raise WRTEnvironmentalDataError(f"Source '{self.name}' needs a time range")
            kwargs['time'] = slice(time_start.strftime(TIME_FORMAT), time_end.strftime(TIME_FORMAT),
                                   self.time_step(time_res))
        if self.extra:
            kwargs['extra'] = dict(self.extra)
        return BoxSubset(**kwargs, bracket=True)

    def open_downloader(self):
        """Create the downloader with its arguments and the credentials from the environment."""
        from maridatadownloader import get_downloader

        kwargs = dict(self.downloader_kwargs)
        kwargs.update({arg: os.getenv(env) for arg, env in self.credentials.items()})
        return get_downloader(self.downloader, **kwargs)

    def fetch(self, area: Map, time_start: Optional[datetime] = None, time_end: Optional[datetime] = None,
              variables: Optional[Iterable[str]] = None, time_res: Optional[timedelta] = None) -> xr.Dataset:
        """
        Download the data of the source.

        :param area: requested area
        :param time_start: start of the requested time range (not needed for static sources)
        :param time_end: end of the requested time range (not needed for static sources)
        :param variables: source variables; None for the default variables
        :param time_res: time resolution of the run (see ``time_step``); None for every time of the source
        :return: data with the names and units of the source
        :rtype: xarray.Dataset
        """
        variables = self.check_variables(variables) if variables is not None else list(self.default_variables())
        logger.info(form.get_log_step(f"Downloading '{self.name}' ({self._label()})", 1))
        return self.open_downloader().get_xarray_dataset(parameters=variables,
                                                         subset=self.subset(area, time_start, time_end, time_res))

    def save_to_file(self, path, area: Map, time_start: Optional[datetime] = None,
                     time_end: Optional[datetime] = None, variables: Optional[Iterable[str]] = None,
                     time_res: Optional[timedelta] = None):
        """
        Download the data of the source directly to a netCDF file, without loading it into memory.

        The mapping is not written; see ``write_mapping``.

        :param path: path of the netCDF file
        :param area: requested area
        :param time_start: start of the requested time range (not needed for static sources)
        :param time_end: end of the requested time range (not needed for static sources)
        :param variables: source variables; None for all variables of the downloader
        :param time_res: time resolution of the run (see ``time_step``); None for every time of the source
        """
        if variables is not None:
            variables = self.check_variables(variables)
        logger.info(form.get_log_step(f"Downloading '{self.name}' ({self._label()}) to {path}", 1))
        self.open_downloader().save_to_file(path, parameters=variables,
                                            subset=self.subset(area, time_start, time_end, time_res))

    def _label(self) -> str:
        return self.downloader_kwargs.get('dataset_id', self.downloader)


#: built-in sources by name
SOURCES: dict[str, DownloadSource] = {source.name: source for source in (
    DownloadSource('gfs', 'gfs',
                   variables=('Temperature_surface', 'u-component_of_wind_height_above_ground',
                              'v-component_of_wind_height_above_ground', 'Pressure_reduced_to_MSL_msl'),
                   extra={'height_above_ground': 10}),
    DownloadSource('cmems_wave', 'cmems', {'dataset_id': 'cmems_mod_glo_wav_anfc_0.083deg_PT3H-i'},
                   credentials=CMEMS_CREDENTIALS, variables=('VMDR', 'VHM0', 'VTPK')),
    DownloadSource('cmems_physics', 'cmems', {'dataset_id': 'cmems_mod_glo_phy_anfc_0.083deg_PT1H-m'},
                   credentials=CMEMS_CREDENTIALS, variables=('thetao', 'so')),
    DownloadSource('cmems_current', 'cmems', {'dataset_id': 'cmems_mod_glo_phy_anfc_merged-uv_PT1H-i'},
                   credentials=CMEMS_CREDENTIALS, variables=('utotal', 'vtotal')),
    DownloadSource('etopo', 'etopo', {'chunks': {'latitude': '100MB', 'longitude': '100MB'}}, static=True),
)}

#: sources of the weather file of the download provider, in this order
WEATHER_SOURCES = ('gfs', 'cmems_wave', 'cmems_physics', 'cmems_current')
#: source of the depth file of the download provider
DEPTH_SOURCE = 'etopo'
#: priority of the weather sources whose grid is used for the combined weather data: the first selected one is used.
#: Fine grids come first: cmems_wave (1/12°, 3 h), cmems_current and cmems_physics (1/12°, hourly), gfs (0.25°).
REFERENCE_SOURCES = ('cmems_wave', 'cmems_current', 'cmems_physics', 'gfs')


def get_source(name: str) -> DownloadSource:
    """
    Return a built-in source.

    :raises WRTEnvironmentalDataError: if the source is unknown
    """
    try:
        return SOURCES[name]
    except KeyError:
        raise WRTEnvironmentalDataError(f"Unknown download source '{name}', must be one of {list(SOURCES)}")


def select_sources(selection=None, allowed: Iterable[str] = WEATHER_SOURCES) -> dict[str, list[str]]:
    """
    Resolve a selection of sources and their variables.

    :param selection: names of sources (list), or names mapped to lists of source variables or to None for the
        default variables (dict), e.g. ``{'gfs': None, 'cmems_wave': ['VHM0']}``; None for all ``allowed`` sources
    :type selection: list, dict or None
    :param allowed: names of the sources that may be selected
    :type allowed: iterable of str
    :return: source variables keyed by source name
    :rtype: dict[str, list[str]]
    :raises WRTEnvironmentalDataError: if a source is unknown or not allowed, a variable is not available, or the
        selection is empty
    """
    allowed = list(allowed)
    if selection is None:
        selection = dict.fromkeys(allowed)
    elif not isinstance(selection, Mapping):
        selection = dict.fromkeys(selection)
    if not selection:
        raise WRTEnvironmentalDataError("No download source selected")

    resolved = {}
    for name, variables in selection.items():
        source = get_source(name)
        if name not in allowed:
            raise WRTEnvironmentalDataError(f"Source '{name}' cannot be used here, must be one of {allowed}")
        resolved[name] = (source.check_variables(variables) if variables is not None
                          else list(source.default_variables()))
    return resolved


def reference_source(names: Iterable[str]) -> str:
    """
    Return the source whose grid is used to combine the data of several weather sources.

    The first source of ``REFERENCE_SOURCES`` that is part of ``names`` is used, so the result does not depend on the
    order of ``names``.

    :param names: names of the selected weather sources
    :type names: iterable of str
    :rtype: str
    :raises WRTEnvironmentalDataError: if none of the sources can be a reference
    """
    names = set(names)
    for name in REFERENCE_SOURCES:
        if name in names:
            return name
    raise WRTEnvironmentalDataError(f"None of the sources {sorted(names)} can be the reference grid, "
                                    f"must be one of {list(REFERENCE_SOURCES)}")


def sources_mapping(names: Optional[Iterable[str]] = None) -> SourceMapping:
    """
    Return the mapping of the combined data of several sources.

    :param names: names of sources; None for all weather sources (``WEATHER_SOURCES``)
    :type names: iterable of str or None
    :rtype: SourceMapping
    """
    names = list(WEATHER_SOURCES if names is None else names)
    return merge_mappings([get_source(name).mapping() for name in names],
                          description=f"combined data of the sources {', '.join(names)}")
