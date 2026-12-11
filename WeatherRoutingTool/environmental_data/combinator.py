"""
Download weather data from several providers and combine it into a single dataset.
"""
import logging
import os
from datetime import timedelta

import xarray as xr
from maridatadownloader import BoxSubset, get_downloader

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.environmental_data.mapping import builtin_mapping, merge_mappings
from WeatherRoutingTool.utils.errors import WRTAPIError
from WeatherRoutingTool.utils.unit_conversion import check_dataset_spacetime_consistency

logger = logging.getLogger('WRT.weather')


class WeatherCombinator:
    """
    Download weather data with the maridatadownloader and combine it into one ``xarray.Dataset``.

    The data of every provider is harmonised (coordinate names, longitude range, scaling) and interpolated to the
    grid of a reference provider before all datasets are merged.

    :param reference: name of the provider in ``PROVIDERS`` whose time and space grid is used for the combined
        dataset
    :type reference: str
    """

    #: Known providers. Keys of a provider definition:
    #:
    #: - ``downloader``: name of the maridatadownloader downloader (``'gfs'`` or ``'cmems'``)
    #: - ``dataset_id``: CMEMS dataset id (CMEMS only)
    #: - ``variables``: variables that are requested by default
    #: - ``time_buffer``: optional (before, after) widening of the requested time range
    #: - ``time_step``: optional step of the requested time slice
    #: - ``extra``: optional additional subset dimensions
    PROVIDERS = {
        'gfs': {
            'downloader': 'gfs',
            'variables': ['Temperature_surface', 'u-component_of_wind_height_above_ground',
                          'v-component_of_wind_height_above_ground', 'Pressure_reduced_to_MSL_msl'],
            'extra': {'height_above_ground': 10},
        },
        'cmems_wave': {
            'downloader': 'cmems',
            'dataset_id': 'cmems_mod_glo_wav_anfc_0.083deg_PT3H-i',
            'variables': ['VMDR', 'VHM0', 'VTPK'],
        },
        'cmems_physics': {
            'downloader': 'cmems',
            'dataset_id': 'cmems_mod_glo_phy_anfc_0.083deg_PT1H-m',
            'variables': ['thetao', 'so'],
            'time_buffer': (timedelta(minutes=30), timedelta(minutes=180)),
            'time_step': 3,
        },
        'cmems_current': {
            'downloader': 'cmems',
            'dataset_id': 'cmems_mod_glo_phy_anfc_merged-uv_PT1H-i',
            'variables': ['utotal', 'vtotal'],
            'time_buffer': (timedelta(minutes=30), timedelta(minutes=180)),
            'time_step': 3,
        },
    }

    @classmethod
    def mapping(cls, providers=None):
        """
        Return the mapping of the combined data of several providers.

        Every provider has a built-in mapping with the same name (``environmental_data/mappings``).

        :param providers: names of providers from ``PROVIDERS`` (or a dict with these names as keys, see
            ``combine``); if None, all providers
        :type providers: iterable or None
        :rtype: WeatherRoutingTool.environmental_data.mapping.SourceMapping
        """
        names = list(cls.PROVIDERS) if providers is None else list(providers)
        return merge_mappings([builtin_mapping(name) for name in names],
                              description=f"combined data of the providers {', '.join(names)}")

    def __init__(self, reference='cmems_wave'):
        if reference not in self.PROVIDERS:
            raise WRTAPIError(f"Unknown reference provider '{reference}'")
        self.reference = reference

    def combine(self, time_start, time_end, bbox, providers=None):
        """
        Download the data of the requested providers and combine it.

        :param time_start: start of the requested time range
        :type time_start: datetime.datetime
        :param time_end: end of the requested time range
        :type time_end: datetime.datetime
        :param bbox: requested area
        :type bbox: WeatherRoutingTool.utils.maps.Map
        :param providers: names of providers from ``PROVIDERS``, each mapped to a list of variables or to None for
            the default variables, e.g. ``{'gfs': None, 'cmems_wave': ['VHM0']}``. If None, all providers are
            requested with their default variables.
        :type providers: dict or None
        :return: combined weather data on the grid of the reference provider
        :rtype: xarray.Dataset
        """
        specs = self._resolve_providers(providers)
        datasets = {}
        for name, spec in specs.items():
            logger.info(form.get_log_step(f"Downloading '{name}' ({spec.get('dataset_id', spec['downloader'])})",
                                          1))
            datasets[name] = self._fetch(spec, time_start, time_end, bbox)
        return self.combine_datasets(datasets)

    def combine_datasets(self, datasets):
        """
        Harmonise and combine datasets that are already loaded.

        All datasets are interpolated to the grid of the reference provider and merged. The source of the data does
        not matter.

        :param datasets: datasets keyed by provider name; must contain the reference provider
        :type datasets: dict[str, xarray.Dataset]
        :return: combined weather data on the grid of the reference provider
        :rtype: xarray.Dataset
        :raises WRTAPIError: if the reference provider is missing
        """
        if self.reference not in datasets:
            raise WRTAPIError(f"Reference provider '{self.reference}' is missing in the datasets to combine")

        datasets = {name: self._harmonise(ds) for name, ds in datasets.items()}
        self._check_consistency(datasets)

        ref = datasets[self.reference]
        parts = [ds if name == self.reference else ds.interp_like(ref) for name, ds in datasets.items()]
        ds_combined = xr.merge(parts)
        logger.info(form.get_log_step('Weather data combined', 1))
        return ds_combined

    def _resolve_providers(self, providers):
        """
        Build the provider definitions of a request.

        :param providers: see ``combine``
        :type providers: dict or None
        :return: provider definitions keyed by provider name
        :rtype: dict
        :raises WRTAPIError: if a provider or variable is unknown
        """
        if providers is None:
            providers = dict.fromkeys(self.PROVIDERS)

        specs = {}
        for name, variables in providers.items():
            if name not in self.PROVIDERS:
                raise WRTAPIError(f"Unknown weather provider '{name}', must be one of {list(self.PROVIDERS)}")
            spec = dict(self.PROVIDERS[name])
            if variables is not None:
                unknown = set(variables) - set(spec['variables'])
                if unknown:
                    raise WRTAPIError(f"Variables {sorted(unknown)} are not available from provider '{name}'")
                spec['variables'] = list(variables)
            specs[name] = spec

        if self.reference not in specs:
            raise WRTAPIError(f"Reference provider '{self.reference}' must be part of the request")
        return specs

    def _fetch(self, spec, time_start, time_end, bbox):
        """
        Download the data of one provider with the maridatadownloader.

        CMEMS credentials are read from the environment variables ``CMEMS_USERNAME`` and ``CMEMS_PASSWORD``.

        :param spec: provider definition
        :type spec: dict
        :return: downloaded data
        :rtype: xarray.Dataset
        """
        kwargs = {}
        if spec['downloader'] == 'cmems':
            kwargs = {
                'dataset_id': spec['dataset_id'],
                'username': os.getenv('CMEMS_USERNAME'),
                'password': os.getenv('CMEMS_PASSWORD'),
            }
        downloader = get_downloader(spec['downloader'], **kwargs)
        subset = self._build_subset(spec, time_start, time_end, bbox)
        return downloader.get_xarray_dataset(parameters=spec['variables'], subset=subset)

    @staticmethod
    def _build_subset(spec, time_start, time_end, bbox):
        """
        Build the maridatadownloader subset of one provider.

        :param spec: provider definition
        :type spec: dict
        :param time_start: start of the requested time range
        :type time_start: datetime.datetime
        :param time_end: end of the requested time range
        :type time_end: datetime.datetime
        :param bbox: requested area
        :type bbox: WeatherRoutingTool.utils.maps.Map
        :rtype: maridatadownloader.BoxSubset
        """
        fmt = "%Y-%m-%dT%H:%M:%S"
        before, after = spec.get('time_buffer', (timedelta(0), timedelta(0)))
        time_slice = slice((time_start - before).strftime(fmt), (time_end + after).strftime(fmt),
                           spec.get('time_step'))

        subset_kwargs = {
            'time': time_slice,
            'latitude': slice(bbox.lat1, bbox.lat2),
            'longitude': slice(bbox.lon1, bbox.lon2),
        }
        if 'extra' in spec:
            subset_kwargs['extra'] = spec['extra']
        return BoxSubset(**subset_kwargs)

    @staticmethod
    def _harmonise(ds):
        """
        Bring a dataset to the conventions of the routing tool.

        - coordinates are named ``latitude`` and ``longitude``
        - longitudes are in the range [-180, 180)
        - latitudes and longitudes are sorted in ascending order
        - ``scale_factor`` and ``add_offset`` are applied

        :param ds: dataset of one provider
        :type ds: xarray.Dataset
        :return: harmonised dataset
        :rtype: xarray.Dataset
        """
        rename = {old: new for old, new in (('lat', 'latitude'), ('lon', 'longitude')) if old in ds.coords}
        if rename:
            ds = ds.rename(rename)

        if (ds['longitude'] >= 180).any():
            ds = ds.assign_coords(longitude=((ds['longitude'] + 180) % 360) - 180)

        ds = ds.sortby(['latitude', 'longitude'])

        has_scaling = any('scale_factor' in ds[var].attrs or 'add_offset' in ds[var].attrs for var in ds.data_vars)
        if has_scaling:
            # FIXME: decode_cf also scales the nodata values, e.g. -32767 -> -327.67
            ds = xr.decode_cf(ds)
        return ds

    def _check_consistency(self, datasets):
        """
        Log the resolutions and shifts of time, latitude and longitude of all datasets with respect to the
        reference dataset.

        :param datasets: harmonised datasets keyed by provider name
        :type datasets: dict[str, xarray.Dataset]
        """
        ref = datasets[self.reference]
        for name, ds in datasets.items():
            if name == self.reference:
                continue
            for coord in ('time', 'latitude', 'longitude'):
                check_dataset_spacetime_consistency(ref, ds, coord, self.reference, name)
