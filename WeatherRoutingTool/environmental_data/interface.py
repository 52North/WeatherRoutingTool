"""
Interface between the ``EnvironmentalDataService`` and the data providers.

A provider is a kind of access to environmental data (download, file, synthetic data), not a data source. It offers
canonical variables of the variable catalogue (``catalogue.yaml``) and loads them as canonical datasets. Capabilities
and coverage are reported per variable, so that several providers can be combined later without changing consumers
(see https://github.com/52North/WRT-Issues/issues/75, section 5).
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field

from WeatherRoutingTool.environmental_data.catalogue import get_variable
from WeatherRoutingTool.utils.errors import WRTEnvironmentalDataError


@dataclass(frozen=True)
class VariableRequest:
    """
    Request of one environmental variable.

    :param name: canonical name or alias of the variable; stored as canonical name
    :type name: str
    :param requested_by: module that needs the variable, for error messages
        (e.g. ``"ship model 'direct_power_method'"``)
    :type requested_by: str
    """
    name: str
    requested_by: str = 'unknown'

    def __post_init__(self):
        object.__setattr__(self, 'name', get_variable(self.name).name)


@dataclass(frozen=True)
class Coverage:
    """
    Area and time range covered by environmental data.

    :param lat_min: minimum latitude in degrees
    :param lat_max: maximum latitude in degrees
    :param lon_min: minimum longitude in degrees
    :param lon_max: maximum longitude in degrees
    :param time_start: first time (UTC); None for static data
    :param time_end: last time (UTC); None for static data
    """
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    time_start: Optional[datetime] = None
    time_end: Optional[datetime] = None

    @classmethod
    def from_dataset(cls, ds: xr.Dataset) -> 'Coverage':
        """Return the coverage of a canonical dataset (time range only if it has a time dimension)."""
        time_start = time_end = None
        if 'time' in ds.dims:
            time_start = pd.Timestamp(ds['time'].values.min()).to_pydatetime()
            time_end = pd.Timestamp(ds['time'].values.max()).to_pydatetime()
        return cls(float(ds['latitude'].min()), float(ds['latitude'].max()), float(ds['longitude'].min()),
                   float(ds['longitude'].max()), time_start, time_end)

    def intersection(self, other: 'Coverage') -> 'Coverage':
        """Return the area and time range that is covered by both; a static coverage does not limit the time."""
        time_start = _latest(self.time_start, other.time_start)
        time_end = _earliest(self.time_end, other.time_end)
        return Coverage(max(self.lat_min, other.lat_min), min(self.lat_max, other.lat_max),
                        max(self.lon_min, other.lon_min), min(self.lon_max, other.lon_max), time_start, time_end)

    def covers(self, other: 'Coverage') -> bool:
        """
        Return whether the area of ``other`` is inside this coverage, and its time range as well if both have one (a
        static coverage covers every time range).
        """
        inside = (self.lat_min <= other.lat_min and other.lat_max <= self.lat_max and
                  self.lon_min <= other.lon_min and other.lon_max <= self.lon_max)
        if self.time_start is not None and other.time_start is not None:
            inside = inside and self.time_start <= other.time_start and other.time_end <= self.time_end
        return inside

    def __str__(self):
        text = f"lat {self.lat_min:g}…{self.lat_max:g}, lon {self.lon_min:g}…{self.lon_max:g}"
        if self.time_start is not None:
            text += f", time {self.time_start:%Y-%m-%d %H:%M}…{self.time_end:%Y-%m-%d %H:%M}"
        return text

    def contains(self, lat, lon, time=None) -> np.ndarray:
        """Return for every point whether it is inside the area (and the time range, if ``time`` is given)."""
        lat, lon = np.asarray(lat), np.asarray(lon)
        inside = (lat >= self.lat_min) & (lat <= self.lat_max) & (lon >= self.lon_min) & (lon <= self.lon_max)
        if time is not None and self.time_start is not None:
            time = np.asarray(time, dtype='datetime64[ns]')
            inside &= (time >= np.datetime64(self.time_start, 'ns')) & (time <= np.datetime64(self.time_end, 'ns'))
        return inside


def _latest(a, b):
    return b if a is None else a if b is None else max(a, b)


def _earliest(a, b):
    return b if a is None else a if b is None else min(a, b)


class EnvironmentalDataConfig(BaseModel):
    """
    Configuration of the environmental data of a routing run (config key ``ENVIRONMENTAL_DATA``).

    :param provider: name of the provider: ``file``, ``download``, ``synthetic`` or the name of a provider plugin
    :type provider: str
    :param weather: path of the weather file (``file``: must exist; ``download``: target of the download, reused if
        it exists; ``synthetic``: optional, the generated data is written there)
    :type weather: pathlib.Path or None
    :param depth: path of the depth file, as ``weather``
    :type depth: pathlib.Path or None
    :param options: further arguments of the provider, e.g. ``var_dict`` of the synthetic provider or the settings
        of a provider plugin
    :type options: dict
    """
    model_config = ConfigDict(extra='forbid')

    provider: str
    weather: Optional[Path] = None
    depth: Optional[Path] = None
    options: dict[str, Any] = Field(default_factory=dict)


class EnvironmentalDataProvider(ABC):
    """
    Base class of the providers of environmental data.

    Exactly one provider is configured per run; it must provide all requested variables. A provider may read several
    datasets and grids internally (e.g. weather and depth data).
    """

    #: name under which the provider is registered
    name: str = ''

    @classmethod
    def from_config(cls, settings: EnvironmentalDataConfig, map_size, time_start: datetime, time_end: datetime,
                    time_res: float) -> 'EnvironmentalDataProvider':
        """
        Create the provider from the configuration of a routing run.

        The default passes ``settings.options`` as keyword arguments to the constructor; providers that use the file
        paths or the area and time range of the run override this.

        :param settings: configuration of the environmental data
        :type settings: EnvironmentalDataConfig
        :param map_size: area of the routing
        :type map_size: WeatherRoutingTool.utils.maps.Map
        :param time_start: first time the weather data has to cover
        :type time_start: datetime.datetime
        :param time_end: last time the weather data has to cover
        :type time_end: datetime.datetime
        :param time_res: time resolution of the weather data in hours
        :type time_res: float
        :return: provider
        :rtype: EnvironmentalDataProvider
        """
        return cls(**settings.options)

    @abstractmethod
    def available_variables(self) -> set[str]:
        """Return the canonical names of the variables the provider can deliver."""

    @abstractmethod
    def coverage(self, variable: str) -> Coverage:
        """Return the area and time range covered by a variable (before or after loading)."""

    @abstractmethod
    def load(self, variables: Iterable[str]) -> list[xr.Dataset]:
        """
        Load the requested variables.

        :param variables: canonical names, all of them part of ``available_variables()``
        :type variables: iterable of str
        :return: canonical datasets (see ``normaliser.validate``), one per grid; together they contain exactly the
            requested variables
        :rtype: list[xarray.Dataset]
        """

    def _check_available(self, variables: Iterable[str]):
        missing = sorted(set(variables) - self.available_variables())
        if missing:
            raise WRTEnvironmentalDataError(f"Variables {missing} are not available from provider '{self.name}'")
