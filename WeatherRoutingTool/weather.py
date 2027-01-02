"""
Prepare and provide weather and ocean data for the weather routing.

The classes in this module load environmental data into an ``xarray.Dataset`` that is stored in the attribute ``ds``.
"""
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from math import ceil

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import datacube
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from maridatadownloader import BoxSubset, get_downloader

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.utils.errors import WRTAPIError, WRTEnvironmentalDataError
from WeatherRoutingTool.utils.maps import Map
from WeatherRoutingTool.utils.unit_conversion import (check_dataset_spacetime_consistency, convert_nptd64_to_ints,
                                                      round_time)

logger = logging.getLogger('WRT.weather')

UNITS_DICT = {
    'Pressure_reduced_to_MSL_msl': ['Pa'],
    'so': ['1e-3'],
    'Temperature_surface': ['K'],
    'thetao': ['degrees_C', '°C'],
    'u-component_of_wind_height_above_ground': ['m s-1', 'm/s'],
    'v-component_of_wind_height_above_ground': ['m s-1', 'm/s'],
    'utotal': ['m s-1', 'm/s'],
    'vtotal': ['m s-1', 'm/s'],
    'VHM0': ['m'],
    'VMDR': ['degree'],
    'VTPK': ['s']
}


class WeatherCond:
    """
    Base class for weather conditions.

    Stores the time range and the time resolution of the weather data and provides helper functions for calculating wind
    components. Subclasses implement ``read_dataset`` to fill the dataset ``ds``.

    :param time: start time of the weather data; it is rounded down to the time resolution (see ``time_start``). If
        None, no attributes are set.
    :type time: datetime.datetime or None
    :param hours: length of the time range in hours, counted from ``time``
    :type hours: float
    :param time_res: time resolution of the weather data in hours; must be at least 3
    :type time_res: float
    :raises ValueError: if ``time_res`` is smaller than 3 hours
    """
    time_steps: int
    time_res: timedelta
    time_start: datetime
    time_end: timedelta
    map_size: Map
    ds: xr.Dataset

    def __init__(self, time, hours, time_res):
        if time is None:
            return
        self.time_res = time_res
        self.time_start = time
        self.time_end = time + timedelta(hours=hours)

        time_passed = self.time_end - self.time_start
        self.time_steps = int(time_passed.total_seconds() / self.time_res.total_seconds())

    def print_init(self):
        logger.info(form.get_log_step('forecast from ' + str(self.time_start) + ' to ' + str(self.time_end), 1))
        logger.info(form.get_log_step('nof time steps ' + str(self.time_steps), 1))
        form.print_line()

    @property
    def time_res(self):
        return self._time_res

    @time_res.setter
    def time_res(self, value):
        if (value < 3):
            raise WRTAPIError('Resolution below 3h not possible')
        self._time_res = timedelta(hours=value)
        logger.info(form.get_log_step('time resolution: ' + str(self._time_res) + ' hours', 1))

    @property
    def time_start(self):
        return self._time_start

    @time_start.setter
    def time_start(self, value):
        rounded_time = value - self.time_res / 2
        rounded_time = round_time(rounded_time, int(self.time_res.total_seconds()))
        self._time_start = rounded_time

    @property
    def time_end(self):
        return self._time_end

    @time_end.setter
    def time_end(self, value):
        rounded_time = value + self.time_res / 2
        rounded_time = round_time(rounded_time, int(self.time_res.total_seconds()))
        self._time_end = rounded_time

    def check_units(self):
        """
        Check the units of the data variables in ``ds`` against ``UNITS_DICT``.

        Logs a warning for variables without ``units`` attribute, for variables with a unit that is not listed in
        ``UNITS_DICT`` and for variables that are not expected at all. No exception is raised and the data is not
        modified.
        """
        for var_name, data_array in self.ds.data_vars.items():
            if var_name in UNITS_DICT:
                if 'units' not in data_array.attrs:
                    logger.warning(f"Weather data variable '{var_name}' has no 'units' attribute.")
                else:
                    unit = data_array.attrs['units']
                    if unit not in UNITS_DICT[var_name]:
                        logger.warning(f"Weather data variable '{var_name}' has the wrong unit '{unit}', "
                                       f"should be one of '{UNITS_DICT[var_name]}'.")
            else:
                logger.warning(f"Weather data variable '{var_name}' found, but not expected. Will be ignored.")

    def set_map_size(self, map):
        self.map_size = map

    def get_map_size(self):
        return self.map_size

    def read_dataset(self, filepath=None):
        pass

    @staticmethod
    def get_theta_from_uv(u, v):
        """
        Calculate the wind direction from the wind components.

        Uses the meteorological convention: the direction from which the wind is blowing, measured clockwise from
        north (e.g. 0° for wind from the north, 90° for wind from the east).

        :param u: eastward wind component
        :type u: float or numpy.ndarray
        :param v: northward wind component, in the same unit as ``u``
        :type v: float or numpy.ndarray
        :return: wind direction in degrees in the range [0, 360)
        :rtype: float or numpy.ndarray
        """
        theta = 180 + 180 / np.pi * np.arctan2(u, v)
        theta = theta % 360
        return theta

    @staticmethod
    def get_u(theta, windspeed):
        """
        Calculate the eastward wind component from wind direction and wind speed.

        Inverse of ``get_theta_from_uv`` together with ``get_v``.

        :param theta: wind direction in degrees, meteorological convention (direction from which the wind is blowing,
            clockwise from north)
        :type theta: float or numpy.ndarray
        :param windspeed: wind speed; only the absolute value is used
        :type windspeed: float or numpy.ndarray
        :return: eastward wind component in the unit of ``windspeed``
        :rtype: float or numpy.ndarray
        """
        theta = theta * np.pi / 180
        return -np.abs(windspeed) * np.sin(theta)

    @staticmethod
    def get_v(theta, windspeed):
        """
        Calculate the northward wind component from wind direction and wind speed.

        Inverse of ``get_theta_from_uv`` together with ``get_u``.

        :param theta: wind direction in degrees, meteorological convention (direction from which the wind is blowing,
            clockwise from north)
        :type theta: float or numpy.ndarray
        :param windspeed: wind speed; only the absolute value is used
        :type windspeed: float or numpy.ndarray
        :return: northward wind component in the unit of ``windspeed``
        :rtype: float or numpy.ndarray
        """
        theta = theta * np.pi / 180
        return -np.abs(windspeed) * np.cos(theta)

    def visualise_on_map(self, variables: list) -> None:
        '''
        Function to visualise a selection of variables from a netCDF file for the first timestamp on a map.

        The user provides a list of variables that is displayed on a 3x3 panel. Only data for the 1st timestamp is
        visualised. The figure is saved to ``weather_variables_first_timestamp.png`` in the current working directory.

        :param variables: names of the variables in ``ds`` to visualise; every variable needs a ``units`` attribute
        :type variables: list
        :raises ValueError: if more than 9 variables are given
        '''

        if len(variables) > 9:
            raise WRTAPIError("The maximum number of variables to visualise is 9.")

        # recognise variables with additional dimension 'depth'
        vars_with_depth = ['so', 'thetao']
        vars_with_height = ['u-component_of_wind_height_above_ground', 'v-component_of_wind_height_above_ground']

        proj = ccrs.PlateCarree()
        fig, axes = plt.subplots(3, 3, subplot_kw={"projection": proj}, figsize=(18, 18),
                                 sharex=True, sharey=True)
        axes = axes.flatten()
        lat = self.ds['latitude']
        lon = self.ds['longitude']

        for i, var in enumerate(variables):
            ax = axes[i]

            if var in vars_with_depth:
                data = self.ds[var].isel(time=0, depth=0)
            else:
                data = self.ds[var].isel(time=0)

            if var in vars_with_height:
                data = data.isel(height_above_ground=0)

            # plot data and map
            im = ax.pcolormesh(lon, lat, data, cmap='viridis', shading='auto')
            ax.coastlines(resolution="50m", linewidth=0.6)
            ax.add_feature(cfeature.BORDERS, linewidth=0.3)
            ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()])

            # Set titles and colorbars
            units = data.attrs['units']
            mean_val = data.mean().to_numpy()
            ax.set_title(f"{var} ({units})\n average: {mean_val:.2}", fontsize=10)
            fig.colorbar(im, ax=ax, orientation='vertical', shrink=0.8)
            ax.grid(True, linestyle='--', alpha=0.5)

        for j in range(len(variables), len(axes)):
            axes[j].axis('off')

        # Add common axis labels and main title
        fig.text(0.5, -0.02, 'Longitude (°E)', ha='center', fontsize=13)
        fig.text(-0.02, 0.5, 'Latitude (°N)', va='center', rotation='vertical', fontsize=13)

        # Adjust layout and save the visualization
        plt.tight_layout()
        plt.savefig('weather_variables_first_timestamp.png', bbox_inches='tight', dpi=150)


class WeatherCondEnvAutomatic(WeatherCond):
    """
    Weather conditions downloaded from GFS (atmosphere) and CMEMS (waves, physics, currents).

    The CMEMS credentials are read from the environment variables ``CMEMS_USERNAME`` and ``CMEMS_PASSWORD``. The map
    size needs to be set with ``set_map_size`` before calling ``read_dataset``. For the parameters see
    ``WeatherCond``.
    """

    def __init__(self, time, hours, time_res):
        super().__init__(time, hours, time_res)

    def check_data_consistency(self, ds_CMEMS_phys, ds_CMEMS_wave, ds_CMEMS_curr, ds_GFS):
        """
        Check the time and space consistency of the downloaded datasets.

        Logs the resolutions and shifts of the coordinates ``time``, ``latitude`` and ``longitude`` of the CMEMS
        datasets with respect to the GFS dataset. Additionally, the number of time steps of the datasets is checked
        with assertions.

        :param ds_CMEMS_phys: CMEMS physics data (sea water temperature and salinity)
        :type ds_CMEMS_phys: xarray.Dataset
        :param ds_CMEMS_wave: CMEMS wave data
        :type ds_CMEMS_wave: xarray.Dataset
        :param ds_CMEMS_curr: CMEMS current data
        :type ds_CMEMS_curr: xarray.Dataset
        :param ds_GFS: GFS atmospheric data
        :type ds_GFS: xarray.Dataset
        :raises WRTEnvironmentalDataError: if the datasets have unexpected time step counts or misaligned time axes
        """
        ############################################
        # check time consistency

        # check time resolution and shifts
        check_dataset_spacetime_consistency(ds_GFS, ds_CMEMS_phys, 'time', 'GFS', 'CMEMS physics')
        check_dataset_spacetime_consistency(ds_GFS, ds_CMEMS_wave, 'time', 'GFS', 'CMEMS waves')
        check_dataset_spacetime_consistency(ds_GFS, ds_CMEMS_curr, 'time', 'GFS', 'CMEMS currents')

        # Validate time axes against the expected product grids from read_dataset():
        # - GFS and CMEMS wave (PT3H-i) are instantaneous on whole hours (:00) with N steps.
        # - CMEMS physics (PT1H-m, buffered) contains hourly means centered on :30 with N + 1 steps.
        # - CMEMS currents (PT1H-i, buffered) are instantaneous on whole hours (:00) with N + 1 steps.
        time_wave = ds_CMEMS_wave['time'].to_numpy()
        time_wind = ds_CMEMS_phys['time'].to_numpy()
        time_curr = ds_CMEMS_curr['time'].to_numpy()
        time_GFS = ds_GFS['time'].to_numpy()

        if time_wave.shape[0] + 1 != time_wind.shape[0]:
            raise WRTEnvironmentalDataError(
                f'CMEMS physics must contain 1 more time step than CMEMS wave '
                f'({time_wind.shape[0]} vs {time_wave.shape[0]}).'
            )
        if time_wave.shape[0] + 1 != time_curr.shape[0]:
            raise WRTEnvironmentalDataError(
                f'CMEMS currents must contain 1 more time step than CMEMS wave '
                f'({time_curr.shape[0]} vs {time_wave.shape[0]}).'
            )
        if time_wave.shape[0] != time_GFS.shape[0]:
            raise WRTEnvironmentalDataError(
                f'GFS and CMEMS wave must contain the same number of time steps '
                f'({time_GFS.shape[0]} vs {time_wave.shape[0]}).'
            )

        time_wave_sec = np.array([convert_nptd64_to_ints(t) for t in time_wave], dtype=np.float64)
        time_wind_sec = np.array([convert_nptd64_to_ints(t) for t in time_wind], dtype=np.float64)
        time_curr_sec = np.array([convert_nptd64_to_ints(t) for t in time_curr], dtype=np.float64)
        time_GFS_sec = np.array([convert_nptd64_to_ints(t) for t in time_GFS], dtype=np.float64)

        expected_phys_sec = np.append(time_wave_sec - 30 * 60, time_wave_sec[-1] - 30 * 60 + 3 * 60 * 60)
        expected_curr_sec = np.append(time_wave_sec, time_wave_sec[-1] + 3 * 60 * 60)

        if not np.array_equal(time_GFS_sec, time_wave_sec):
            raise WRTEnvironmentalDataError(
                f'GFS timestamps do not match CMEMS wave timestamps: {time_GFS} vs {time_wave}.'
            )
        if not np.array_equal(time_wind_sec, expected_phys_sec):
            raise WRTEnvironmentalDataError(
                f'CMEMS physics timestamps do not match expected -30 min shifted CMEMS wave grid: '
                f'{time_wind} vs {expected_phys_sec}.'
            )
        if not np.array_equal(time_curr_sec, expected_curr_sec):
            raise WRTEnvironmentalDataError(
                f'CMEMS currents timestamps do not match expected CMEMS wave grid: '
                f'{time_curr} vs {expected_curr_sec}.'
            )

        ############################################
        # check space consistency

        check_dataset_spacetime_consistency(ds_GFS, ds_CMEMS_phys, 'latitude', 'GFS', 'CMEMS physics')
        check_dataset_spacetime_consistency(ds_GFS, ds_CMEMS_wave, 'latitude', 'GFS', 'CMEMS waves')
        check_dataset_spacetime_consistency(ds_GFS, ds_CMEMS_curr, 'latitude', 'GFS', 'CMEMS currents')

        check_dataset_spacetime_consistency(ds_GFS, ds_CMEMS_phys, 'longitude', 'GFS', 'CMEMS physics')
        check_dataset_spacetime_consistency(ds_GFS, ds_CMEMS_wave, 'longitude', 'GFS', 'CMEMS waves')
        check_dataset_spacetime_consistency(ds_GFS, ds_CMEMS_curr, 'longitude', 'GFS', 'CMEMS currents')

    def read_dataset(self, filepath=None):
        """
        Download the weather data from GFS and CMEMS and merge them into ``ds``.

        The data is requested for the time range of the object and for the map size widened by 1° in every
        direction. GFS wind is requested at 10 m above ground. The CMEMS physics and current data are interpolated
        to the time steps of the CMEMS wave data, and the GFS data is interpolated to the grid of the merged CMEMS
        data.

        :param filepath: not used
        :type filepath: str or None
        """
        CMEMS_product_wave = 'cmems_mod_glo_wav_anfc_0.083deg_PT3H-i'
        CMEMS_product_wind = 'cmems_mod_glo_phy_anfc_0.083deg_PT1H-m'
        logger.info(form.get_log_step(
            'Loading datasets from GFS and CMEMS (' + CMEMS_product_wind + ' and ' + CMEMS_product_wave, 1))

        time_min = self.time_start.strftime("%Y-%m-%dT%H:%M:%S")
        time_max = self.time_end.strftime("%Y-%m-%dT%H:%M:%S")

        time_min_buffered = (self.time_start - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S")
        time_max_buffered = (self.time_end + timedelta(minutes=180)).strftime("%Y-%m-%dT%H:%M:%S")

        boundary_map = self.map_size.get_widened_map(1)
        lon_min = boundary_map.lon1
        lon_max = boundary_map.lon2
        lat_min = boundary_map.lat1
        lat_max = boundary_map.lat2
        height = 10

        cmems_username = os.getenv('CMEMS_USERNAME')
        cmems_password = os.getenv('CMEMS_PASSWORD')

        subset = BoxSubset(
            time=slice(time_min, time_max),
            latitude=slice(lat_min, lat_max),
            longitude=slice(lon_min, lon_max),
            extra={"height_above_ground": height},
        )

        subset_buffered = BoxSubset(
            time=slice(time_min_buffered, time_max_buffered, 3),
            latitude=slice(lat_min, lat_max),
            longitude=slice(lon_min, lon_max),
        )

        # download GFS data
        par_GFS = ["Temperature_surface", "u-component_of_wind_height_above_ground",
                   "v-component_of_wind_height_above_ground", "Pressure_reduced_to_MSL_msl"]
        downloader_gfs = get_downloader("gfs")
        ds_GFS = downloader_gfs.get_xarray_dataset(parameters=par_GFS, subset=subset)

        # download CMEMS wave data
        par_CMEMS_wave = ["VMDR", "VHM0", "VTPK"]
        downloader_cmems_wave = get_downloader(
            "cmems",
            dataset_id='cmems_mod_glo_wav_anfc_0.083deg_PT3H-i',
            username=cmems_username,
            password=cmems_password,
        )
        ds_CMEMS_wave = downloader_cmems_wave.get_xarray_dataset(parameters=par_CMEMS_wave, subset=subset)

        # download CMEMS physics data
        par_CMEMS_phys = ["thetao", "so"]
        downloader_cmems_phys = get_downloader(
            "cmems",
            dataset_id='cmems_mod_glo_phy_anfc_0.083deg_PT1H-m',
            username=cmems_username,
            password=cmems_password,
        )
        ds_CMEMS_phys = downloader_cmems_phys.get_xarray_dataset(parameters=par_CMEMS_phys, subset=subset_buffered)

        # download CMEMS current data
        par_CMEMS_curr = ["vtotal", "utotal"]
        downloader_cmems_curr = get_downloader(
            "cmems",
            dataset_id='cmems_mod_glo_phy_anfc_merged-uv_PT1H-i',
            username=cmems_username,
            password=cmems_password,
        )
        ds_CMEMS_curr = downloader_cmems_curr.get_xarray_dataset(parameters=par_CMEMS_curr, subset=subset_buffered)

        form.print_current_time('weather request:', time.time())
        self.check_data_consistency(ds_CMEMS_phys, ds_CMEMS_wave, ds_CMEMS_curr, ds_GFS)

        # interpolate CMEMS wave data to timestamps of CMEMS physics and merge
        phys_interpolated = ds_CMEMS_phys.interp_like(ds_CMEMS_wave)
        curr_interpolated = ds_CMEMS_curr.interp_like(ds_CMEMS_wave)
        full_CMEMS_data = xr.merge([curr_interpolated, phys_interpolated, ds_CMEMS_wave])
        form.print_current_time('CMEMS merge', time.time())

        # interpolate GFS data to lat/lon resolution of CMEMS full data and merge
        check_dataset_spacetime_consistency(ds_GFS, full_CMEMS_data, 'latitude', 'GFS', 'Full CMEMS')
        check_dataset_spacetime_consistency(ds_GFS, full_CMEMS_data, 'longitude', 'GFS', 'Full CMEMS')
        check_dataset_spacetime_consistency(ds_GFS, full_CMEMS_data, 'time', 'GFS', 'Full CMEMS')

        GFS_interpolated = ds_GFS.interp_like(full_CMEMS_data)
        form.print_current_time('interpolation', time.time())
        self.ds = xr.merge([full_CMEMS_data, GFS_interpolated])
        form.print_current_time('end time', time.time())

    def write_data(self, filepath):
        # time_str_start = self.time_start.strftime("%Y-%m-%d-%H")
        # time_str_end = self.time_end.strftime("%Y-%m-%d-%H")

        # filename = str(time_str_start) + '_' + str(time_str_end) + '_' + str(self.map_size.lat1) + '_' + str(
        #    self.map_size.lon1) + '_' + str(self.map_size.lat2) + '_' + str(self.map_size.lon2) + '.nc'
        # full_path = filepath + '/' + filename
        logger.info('Writing weather data to file ' + str(filepath))
        self.ds.to_netcdf(filepath)
        self.ds.close()
        return filepath


class WeatherCondFromFile(WeatherCond):
    """
    Weather conditions read from a netCDF file.
    """
    wind_functions: None
    wind_vectors: None

    def __init__(self, time=None, hours=None, time_res=None):
        super().__init__(time, hours, time_res)

    def adjust_depth_format(self, depth_path):
        """
        Read depth data from a netCDF file and convert the longitudes from [0, 360] to [-180, 180].

        The data is sorted by latitude. The intermediate datasets are printed to stdout.

        :param depth_path: path to a netCDF file with depth data and the coordinates ``latitude`` and ``longitude``
        :type depth_path: str
        :return: depth data with longitudes in the range [-180, 180]
        :rtype: xarray.Dataset
        """
        debug = True
        ds_depth = xr.open_dataset(depth_path)
        ds_depth = ds_depth.sortby("latitude")
        ds_depth.load()
        ds_depth_pos = ds_depth.where(ds_depth.longitude <= 180, drop=True)
        ds_depth_neg = ds_depth.where(ds_depth.longitude > 180, drop=True)
        ds_depth_neg['longitude'] = ds_depth_neg['longitude'] - 360
        ds_depth = ds_depth_pos.merge(ds_depth_neg)

        # ToDo: use logger.debug and args.debug
        if (debug):
            print('ds_depth_pos', ds_depth_pos)
            print('ds_depth_neg', ds_depth_neg)
            print('ds_depth new', ds_depth)

        return ds_depth

    def add_depth_to_EnvData(self, depth_path, bWriteEnvData=False):
        """
        Add the water depth as variable ``z`` to the dataset ``ds``.

        The depth data is cut to the map size (only points with negative ``z``, i.e. below sea level) and the
        weather data is linearly interpolated to the grid of the depth data. Missing depth values are set to 0.
        ``ds`` is replaced by the interpolated dataset.

        :param depth_path: path to a netCDF file with the variable ``z`` and the coordinates ``lat`` and ``lon``
        :type depth_path: str
        :param bWriteEnvData: if True, the resulting dataset is written to a hard-coded netCDF path
        :type bWriteEnvData: bool
        :raises Exception: if the map size is not initialised or if the depth contains NaN values after the
            interpolation
        """
        try:
            lat_start = self.map_size.lat1
            lat_end = self.map_size.lat2
            lon_start = self.map_size.lon1
            lon_end = self.map_size.lon2
        except ValueError:
            raise WRTAPIError('Need to initialise weather data bounding box before adding depth data!')

        ds_depth = xr.open_dataset(depth_path)
        ds_depth = ds_depth.where((ds_depth.lat > lat_start) & (ds_depth.lat < lat_end) & (ds_depth.lon > lon_start) & (
                ds_depth.lon < lon_end) & (ds_depth.z < 0), drop=True)

        ds_depth = ds_depth.rename(lat="latitude", lon="longitude")
        weather_int = self.ds.interp_like(ds_depth, method="linear")

        depth = ds_depth['z'].to_numpy()
        depth = np.nan_to_num(depth)

        weather_int['z'] = (['latitude', 'longitude'], depth)
        depth_test = weather_int['z'].to_numpy()
        if np.isnan(depth_test).any():
            logger.error('depth_test:', depth_test)
            raise WRTEnvironmentalDataError('Element of depth data is nan!')
        self.ds = weather_int

        if bWriteEnvData:
            self.ds.to_netcdf(
                '/home/kdemmich/MariData/Code/MariGeoRoute/Isochrone/Data/Depth_u_EnvData/EnvData_Depth.nc')

    def get_time_step_index(self, time):
        """
        Determine the index of the time step that is closest to the given time.

        :param time: time for which the index is determined
        :type time: datetime.datetime
        :return: dictionary with the time rounded to the time resolution (key ``rounded_time``) and the number of
            time steps between ``time_start`` and the rounded time (key ``idx``)
        :rtype: dict
        """
        rounded_time = round_time(time, int(self.time_res.total_seconds()))
        time_passed = rounded_time - self.time_start
        idx = (time_passed.total_seconds() / self.time_res.total_seconds())
        return {'rounded_time': rounded_time, 'idx': idx}

    def read_dataset(self, filepath):
        logger.debug(form.get_log_step('Reading dataset from' + str(filepath), 1))
        self.ds = xr.open_dataset(filepath)  # self.ds = self.manipulate_dataset()


class WeatherCondODC(WeatherCond):
    """
    Weather conditions loaded from an Open Data Cube (ODC) instance.

    Connects to the ODC instance on initialisation. The map size needs to be set with ``set_map_size`` before
    calling ``read_dataset``. For the parameters see ``WeatherCond``.
    """

    def __init__(self, time, hours, time_res):
        super().__init__(time, hours, time_res)
        self.dc = datacube.Datacube()

    def load_odc_product(self, product_name, res_x, res_y, output_crs="EPSG:4326", measurements=None):
        """
        Load a product from the Open Data Cube for the time range and map size of the object.

        Scale factors and offsets of the data variables are applied if present.

        :param product_name: name of the ODC product, e.g. ``'waves'``
        :type product_name: str
        :param res_x: resolution of the output grid in x direction, in units of ``output_crs`` (degrees for
            EPSG:4326)
        :type res_x: float
        :param res_y: resolution of the output grid in y direction, in units of ``output_crs``
        :type res_y: float
        :param output_crs: coordinate reference system of the output grid
        :type output_crs: str
        :param measurements: names or aliases of the measurements to load; if None, all measurements of the product
            are loaded
        :type measurements: list or None
        :return: loaded data
        :rtype: xarray.Dataset
        :raises ValueError: if the product is not known in the ODC instance
        :raises KeyError: if a requested measurement is not available for the product
        """
        try:
            if product_name not in list(self.dc.list_products().index):
                raise WRTAPIError(f"{product_name} is not known in the Open Data Cube instance")

            time_min = self.time_start.strftime("%Y-%m-%dT%H:%M:%S")
            time_max = self.time_end.strftime("%Y-%m-%dT%H:%M:%S")

            lon_min = self.map_size.lon1
            lon_max = self.map_size.lon2
            lat_min = self.map_size.lat1
            lat_max = self.map_size.lat2

            if measurements is None:
                measurements = list(self.dc.list_measurements().loc[product_name].index)
            else:
                # Check if requested measurements are available in ODC (measurements or aliases)
                measurements_odc = list(self.dc.list_measurements().loc[product_name].index)
                aliases_odc = [alias for aliases_per_var in
                               list(self.dc.list_measurements().loc[product_name]['aliases']) for alias in
                               aliases_per_var]
                for measurement in measurements:
                    if (measurement not in measurements_odc) and (measurement not in aliases_odc):
                        raise WRTAPIError(f"{measurement} is not a valid measurement for odc product {product_name}")
            # FIXME: is the order (res_x, res_y) correct in resolution and align?
            # FIXME: do we need a minus sign for res_x?
            query = {'resolution': (res_x, res_y), 'align': (res_x / 2, res_y / 2), 'latitude': (lat_min, lat_max),
                     'longitude': (lon_min, lon_max), 'output_crs': output_crs, 'time': (time_min, time_max),
                     'measurements': measurements}
            ds_datacube = self.dc.load(product=product_name, **query)
            # Apply scale_factor and offset if necessary (needs to be done explicitly as ODC is only setting
            # the attributes)
            if self._has_scaling(ds_datacube):
                ds_datacube = self._scale(ds_datacube)
            return ds_datacube
        except WRTAPIError as err:
            raise WRTEnvironmentalDataError(f"Odc product not loaded. {err}")

    def read_dataset(self, filepath=None):
        """
        Load the weather data from the ODC products ``physics``, ``waves``, ``currents`` and ``weather`` into ``ds``.

        The CMEMS products are loaded with a resolution of 1/12°, the GFS product with 0.25°. The CMEMS physics and
        current data are interpolated to the time steps of the wave data, and the GFS data is interpolated to the
        grid of the merged CMEMS data.

        :param filepath: not used
        :type filepath: str or None
        """
        # ODC doesn't allow hyphens ("-") in band names. Because we would like to keep the original band
        # names from GFS with hyphen we use band aliases instead.
        measurements_gfs = ['Temperature_surface', 'Pressure_reduced_to_MSL_msl', 'Wind_speed_gust_surface',
                            'u-component_of_wind_height_above_ground', 'v-component_of_wind_height_above_ground']

        ds_CMEMS_phys = self.load_odc_product('physics', res_x=1 / 12, res_y=1 / 12)
        ds_CMEMS_wave = self.load_odc_product('waves', res_x=1 / 12, res_y=1 / 12)
        ds_CMEMS_curr = self.load_odc_product('currents', res_x=1 / 12, res_y=1 / 12)
        ds_GFS = self.load_odc_product('weather', res_x=0.25, res_y=0.25, measurements=measurements_gfs)

        # form.print_current_time('time after weather request:', time.time())
        # self.check_data_consistency(ds_CMEMS_phys, ds_CMEMS_wave, ds_GFS)
        form.print_current_time('weather checks:', time.time())
        # interpolate CMEMS wave data to timestamps of CMEMS physics and merge
        phys_interpolated = ds_CMEMS_phys.interp_like(ds_CMEMS_wave)
        curr_interpolated = ds_CMEMS_curr.interp_like(ds_CMEMS_wave)
        full_CMEMS_data = xr.merge([curr_interpolated, phys_interpolated, ds_CMEMS_wave])
        form.print_current_time('CMEMS merge', time.time())
        # interpolate GFS data to lat/lon resolution of CMEMS full data and merge
        check_dataset_spacetime_consistency(ds_GFS, full_CMEMS_data, 'latitude', 'GFS', 'Full CMEMS')
        check_dataset_spacetime_consistency(ds_GFS, full_CMEMS_data, 'longitude', 'GFS', 'Full CMEMS')
        check_dataset_spacetime_consistency(ds_GFS, full_CMEMS_data, 'time', 'GFS', 'Full CMEMS')

        GFS_interpolated = ds_GFS.interp_like(full_CMEMS_data)
        form.print_current_time('interpolation', time.time())
        self.ds = xr.merge([full_CMEMS_data, GFS_interpolated])
        form.print_current_time('end time', time.time())

    def write_data(self, filepath):
        logger.info('Writing weather data to file ' + str(filepath))
        self.ds.to_netcdf(filepath)
        self.ds.close()
        return filepath

    def _has_scaling(self, dataset):
        """Check if any of the included data variables has a scale_factor or add_offset"""
        for var in dataset.data_vars:
            if 'scale_factor' in dataset[var].attrs or 'add_offset' in dataset[var].attrs:
                return True
        return False

    def _scale(self, dataset):
        # FIXME: decode_cf also scales the nodata values, e.g. -32767 -> -327.67
        return xr.decode_cf(dataset)


class FakeWeather(WeatherCond):
    """
    Synthetic weather conditions for testing.

    All variables of ``UNITS_DICT`` are set to constant values on a regular grid that covers the map size. Optionally,
    a Gaussian disturbance in space and time is added to the wind and wave height. The map size needs to be set with
    ``set_map_size`` before calling ``read_dataset``.

    For the parameters ``time``, ``hours`` and ``time_res`` see ``WeatherCond``.

    :param coord_res: resolution of the latitude and longitude grid in degrees
    :type coord_res: float
    :param var_dict: constant values for the variables, keys are the variable names of ``UNITS_DICT`` and values are
        in the units of ``UNITS_DICT``; variables that are not given are set to 0
    :type var_dict: dict or None
    :param gauss_dict: settings of the Gaussian disturbance with the keys ``lat`` and ``lon`` (centre in degrees),
        ``target_height_wind`` (peak wind speed in m/s) and ``target_height_wave`` (peak significant wave height in
        m); if None, no disturbance is added
    :type gauss_dict: dict or None
    """

    def __init__(self, time, hours, time_res, coord_res=1 / 12, var_dict=None, gauss_dict=None):
        super().__init__(time, hours, time_res)
        self.var_dict = {}
        var_list_zero = {
            'vtotal': 0, 'utotal': 0,
            'thetao': 0,
            'so': 0,
            'VMDR': 0, 'VHM0': 0, 'VTPK': 0,
            'Temperature_surface': 0,
            'u-component_of_wind_height_above_ground': 0, 'v-component_of_wind_height_above_ground': 0,
            'Pressure_reduced_to_MSL_msl': 0
        }
        self.coord_res = coord_res
        self.gauss_dict = gauss_dict

        self.combine_var_dicts(var_dict_manual=var_dict, var_dict_zero=var_list_zero)

    def combine_var_dicts(self, var_dict_manual, var_dict_zero):
        if var_dict_manual:
            self.var_dict = var_dict_zero | var_dict_manual
        else:
            self.var_dict = var_dict_zero

    def read_dataset(self, filepath=None):
        """
        Generate the synthetic dataset and store it in ``ds``.

        The grid covers the map size with the resolution ``coord_res`` (map limits included) and the time range with
        the resolution ``time_res``. There is one depth level (0.494 m) and three heights above ground (10, 20 and
        30 m). If ``gauss_dict`` is set, the Gaussian disturbance is added to the wind and to ``VHM0``. The final
        dimension order is ``(time, latitude, longitude[, depth][, height_above_ground])``.

        :param filepath: not used
        :type filepath: str or None
        """
        # initialise coordinates
        # round differences to 10^-5 (~1 m for latitude) to prevent shifts due to floating numbers
        # interpret the configured map size limits inclusive
        n_lat_values = ceil(round(self.map_size.lat2 - self.map_size.lat1, 5) / self.coord_res) + 1
        lat_start = self.map_size.lat1
        lat_end = self.map_size.lat1 + self.coord_res * (n_lat_values - 1)
        lat = np.linspace(lat_start, lat_end, n_lat_values)
        print('lats: ', lat)

        n_lon_values = ceil(round(self.map_size.lon2 - self.map_size.lon1, 5) / self.coord_res) + 1
        lon_start = self.map_size.lon1
        lon_end = self.map_size.lon1 + self.coord_res * (n_lon_values - 1)
        lon = np.linspace(lon_start, lon_end, n_lon_values)

        n_time_values = self.time_steps + 1
        start_time_sec = self.time_start.timestamp()
        end_time_sec = start_time_sec + self.time_steps * self.time_res.total_seconds()
        time_space = np.linspace(start_time_sec, end_time_sec, n_time_values)
        time = np.full(time_space.shape[0], datetime.today())
        for i in range(0, n_time_values):
            time[i] = datetime.fromtimestamp(time_space[i])

        n_depth_values = 1
        depth = np.array([0.494])

        n_height_above_ground = 3
        height_above_ground = np.linspace(10, 30, 3)

        # initialise variables
        vtotal = np.full((n_lat_values, n_lon_values, n_time_values, n_depth_values), self.var_dict['vtotal'])
        utotal = np.full((n_lat_values, n_lon_values, n_time_values, n_depth_values), self.var_dict['utotal'])
        thetao = np.full((n_lat_values, n_lon_values, n_time_values, n_depth_values), self.var_dict['thetao'])
        so = np.full((n_lat_values, n_lon_values, n_time_values, n_depth_values), self.var_dict['so'])

        VMDR = np.full((n_lat_values, n_lon_values, n_time_values), self.var_dict['VMDR'])
        VHM0 = np.full((n_lat_values, n_lon_values, n_time_values), self.var_dict['VHM0'])
        VTPK = np.full((n_lat_values, n_lon_values, n_time_values), self.var_dict['VTPK'])
        Temperature_surface = np.full((n_lat_values, n_lon_values, n_time_values),
                                      self.var_dict['Temperature_surface'])

        uwind = np.full((n_lat_values, n_lon_values, n_time_values, n_height_above_ground),
                        self.var_dict['u-component_of_wind_height_above_ground'])
        vwind = np.full((n_lat_values, n_lon_values, n_time_values, n_height_above_ground),
                        self.var_dict['v-component_of_wind_height_above_ground'])

        if self.gauss_dict:
            uwind, vwind = self.add_gauss_to_wind(
                uwind,
                vwind,
                lon_start,
                lat_start,
                n_lon_values,
                n_lat_values,
                n_time_values,
                n_height_above_ground
            )
            VHM0 = self.add_gauss_to_wave(
                VHM0,
                lon_start,
                lat_start,
                n_lon_values,
                n_lat_values,
                n_time_values,
                n_height_above_ground
            )

        Pressure_reduced_to_MSL_msl = np.full((n_lat_values, n_lon_values, n_time_values),
                                              self.var_dict['Pressure_reduced_to_MSL_msl'])

        # create dataset
        data_vars = dict(
            vtotal=(["latitude", "longitude", "time", "depth"], vtotal),
            utotal=(["latitude", "longitude", "time", "depth"], utotal),
            thetao=(["latitude", "longitude", "time", "depth"], thetao),
            so=(["latitude", "longitude", "time", "depth"], so),

            VMDR=(["latitude", "longitude", "time"], VMDR),
            VHM0=(["latitude", "longitude", "time"], VHM0),
            VTPK=(["latitude", "longitude", "time"], VTPK),
            Temperature_surface=(["latitude", "longitude", "time"], Temperature_surface),

            uwind=(["latitude", "longitude", "time", "height_above_ground"], uwind),
            vwind=(["latitude", "longitude", "time", "height_above_ground"], vwind),

            Pressure_reduced_to_MSL_msl=(["latitude", "longitude", "time"], Pressure_reduced_to_MSL_msl),
        )
        coords = dict(
            latitude=(["latitude"], lat),
            longitude=(["longitude"], lon),
            time=(["time"], time),
            depth=(["depth"], depth),
            height_above_ground=(["height_above_ground"], height_above_ground)
        )

        attrs = dict(description="Necessary descriptions added here.")

        ds = xr.Dataset(data_vars, coords, attrs)

        ds['vtotal'] = ds['vtotal'].assign_attrs(units='m s-1')
        ds['utotal'] = ds['utotal'].assign_attrs(units='m s-1')
        ds['thetao'] = ds['thetao'].assign_attrs(units='degrees_C')
        ds['so'] = ds['so'].assign_attrs(units='1e-3')
        ds['VMDR'] = ds['VMDR'].assign_attrs(units='degree')
        ds['VHM0'] = ds['VHM0'].assign_attrs(units='m')
        ds['VTPK'] = ds['VTPK'].assign_attrs(units='s')
        ds['Temperature_surface'] = ds['Temperature_surface'].assign_attrs(units='K')
        ds['uwind'] = ds['uwind'].assign_attrs(units='m/s')
        ds['vwind'] = ds['vwind'].assign_attrs(units='m/s')
        ds['Pressure_reduced_to_MSL_msl'] = ds['Pressure_reduced_to_MSL_msl'].assign_attrs(units='Pa')

        ds = ds.rename({'uwind': 'u-component_of_wind_height_above_ground',
                        'vwind': 'v-component_of_wind_height_above_ground'})

        self.ds = ds
        self.follow_conventions()

    def follow_conventions(self):
        """
        Set CF-conform attributes for the coordinates and the wind variables and reorder the dimensions of ``ds``.

        The attributes of ``latitude``, ``longitude`` and the wind components are replaced. The dimensions are
        transposed to ``(time, latitude, longitude, depth, height_above_ground)``.
        """
        self.ds.latitude.attrs = {
            "standard_name": "latitude",
            "units": "degrees_north",
            "axis": "Y",
        }

        self.ds.longitude.attrs = {
            "standard_name": "longitude",
            "units": "degrees_east",
            "axis": "X",
        }

        self.ds["u-component_of_wind_height_above_ground"].attrs = {
            "long_name": "u-velocity component",
            "standard_name": "eastward_wind",
            "units": "m s-1",
        }

        self.ds["v-component_of_wind_height_above_ground"].attrs = {
            "long_name": "v-velocity component",
            "standard_name": "northward_wind",
            "units": "m s-1",
        }
        self.ds = self.ds.transpose("time", "latitude", "longitude", "depth", "height_above_ground")

    def gaussian_1D(self, x, mean, sigma, norm):
        """Calculate a 1D normalised Gaussian curve over input domain values.

            :param x: value(s) at which to evaluate the Gaussian function.
            :type x: float or numpy.ndarray
            :param mean: Mean / center location of the Gaussian peak.
            :type mean: float
            :param sigma: Standard deviation controlling the width of the Gaussian peak.
            :type sigma: float
            :param norm: normalisation factor determining the peak amplitude.
            :type norm: float
            :return: 1D Gaussian distribution evaluated at `x`.
            :rtype: float or numpy.ndarray
        """
        gauss_temp = np.exp(-((x - mean) ** 2) / (2 * sigma)) * norm
        return gauss_temp

    def gaussian_2d(self, x, y, ind_gauss_x, ind_gauss_y, sigma):
        """Calculate a 2D unnormalized Gaussian distribution on a 2D spatial grid.

            Note: In this implementation, `x` is evaluated relative to `ind_gauss_y` and
            `y` relative to `ind_gauss_x`.

            :param x: 2D meshgrid array of x-coordinates (longitude direction).
            :type x: numpy.ndarray
            :param y: 2D meshgrid array of y-coordinates (latitude direction).
            :type y: numpy.ndarray
            :param ind_gauss_x: Center index position along the grid's latitude axis.
            :type ind_gauss_x: float or int
            :param ind_gauss_y: Center index position along the grid's longitude axis.
            :type ind_gauss_y: float or int
            :param sigma: Variance factor controlling the spatial spread of the 2D Gaussian peak.
            :type sigma: float
            :return: 2D Gaussian array corresponding to the meshgrid dimensions.
            :rtype: numpy.ndarray
        """
        gauss_temp = np.exp(
            -((x - ind_gauss_y) ** 2 + (y - ind_gauss_x) ** 2) / (2 * sigma))
        return gauss_temp

    def get_gauss_over_time(self, n_time_values, norm):
        """Generate a 1D Gaussian temporal perturbation profile across given time steps.

            Evaluates a 1D Gaussian centered at relative time index 0.6 over the interval [0, 1].
            Values below 1e-5 are truncated to zero.

            :param n_time_values: Number of discrete time steps.
            :type n_time_values: int
            :param norm: Scaling factor applied to the temporal Gaussian peak.
            :type norm: float
            :return: 1D array of length `n_time_values` containing Gaussian weights over time.
            :rtype: numpy.ndarray
        """
        sigma = 0.08
        x = np.linspace(0, 1, n_time_values)

        gauss = []
        for itime in range(0, n_time_values):
            gauss_temp = self.gaussian_1D(
                x=x[itime],
                mean=0.6,
                sigma=sigma,
                norm=norm
            )
            gauss.append(gauss_temp)
        gauss = np.array(gauss)
        gauss[gauss < 0.00001] = 0
        return gauss

    def get_gauss_over_space(self,
                             n_lon_values: int,
                             n_lat_values: int,
                             lon_start: float,
                             lat_start: float,
                             target_width: float):
        """Generate a 2D spatial Gaussian matrix centered on target geographical coordinates.

            Maps target lat/lon coordinates to grid indices, computes 2D Gaussian spatial values
            across the bounding box, and truncates values below 1e-5 to zero.

            :param n_lon_values: Total number of longitude grid points.
            :type n_lon_values: int
            :param n_lat_values: Total number of latitude grid points.
            :type n_lat_values: int
            :param lon_start: Starting longitude coordinate of the domain.
            :type lon_start: float
            :param lat_start: Starting latitude coordinate of the domain.
            :type lat_start: float
            :param target_width: width of the Gaussian peak in degrees; it is converted to grid points by dividing
                by ``coord_res`` and passed as ``sigma`` to ``gaussian_2d``
            :type target_width: float
            :return: 2D array of shape `(n_lat_values, n_lon_values)` with spatial Gaussian weights.
            :rtype: numpy.ndarray
        """
        # coordinate transformation
        ind_gauss_x, ind_gauss_y = self.get_index(self.gauss_dict["lat"], self.gauss_dict["lon"], lon_start, lat_start)
        del_target_width = np.rint(target_width / self.coord_res)

        x, y = np.meshgrid(np.linspace(0, n_lon_values - 1, n_lon_values),
                           np.linspace(0, n_lat_values - 1, n_lat_values))
        gauss_space_temp = self.gaussian_2d(
            x=x,
            y=y,
            ind_gauss_x=ind_gauss_x,
            ind_gauss_y=ind_gauss_y,
            sigma=del_target_width
        )
        gauss_space_temp[gauss_space_temp < 0.00001] = 0
        gauss_space = gauss_space_temp
        return gauss_space

    def add_gauss_to_wind(self,
                          uwind,
                          vwind,
                          lon_start,
                          lat_start,
                          n_lon_values,
                          n_lat_values,
                          n_time_values,
                          n_height_above_ground
                          ):
        """Superimpose a 3D spatio-temporal Gaussian disturbance field onto existing wind fields.

            Combines 2D spatial and 1D temporal Gaussian profiles, scales the disturbance to reach
            the target peak wind speed, replicates it across vertical height levels, and adds the
            resulting u and v vector components to the baseline wind field.

            The direction of the disturbance is the wind direction at the first grid point.

            :param uwind: 4D array of baseline eastward wind speed components ($u$) in m/s with the dimensions
                `(latitude, longitude, time, height_above_ground)`.
            :type uwind: numpy.ndarray
            :param vwind: 4D array of baseline northward wind speed components ($v$) in m/s, same shape as `uwind`.
            :type vwind: numpy.ndarray
            :param lon_start: Starting longitude coordinate.
            :type lon_start: float
            :param lat_start: Starting latitude coordinate.
            :type lat_start: float
            :param n_lon_values: Number of longitude grid points.
            :type n_lon_values: int
            :param n_lat_values: Number of latitude grid points.
            :type n_lat_values: int
            :param n_time_values: Number of time steps.
            :type n_time_values: int
            :param n_height_above_ground: Number of vertical height levels above ground.
            :type n_height_above_ground: int
            :raises ValueError: If configured `target_height_wind` is smaller than mean baseline wind speed.
            :return: Updated 4D arrays `(u_updated, v_updated)` containing modified wind field vectors.
            :rtype: tuple[numpy.ndarray, numpy.ndarray]
        """
        debug = False
        wind_speed_orig = np.sqrt(uwind ** 2 + vwind ** 2)
        wind_speed_orig_mean = wind_speed_orig.mean()
        wind_speed_max_target_orig = self.gauss_dict["target_height_wind"] - wind_speed_orig_mean
        if wind_speed_max_target_orig < 0:
            raise WRTAPIError('Target wind speed is smaller than mean of wind data.')

        # obtain 2D gauss over space
        gauss_space = self.get_gauss_over_space(
            n_lon_values=n_lon_values,
            n_lat_values=n_lat_values,
            lon_start=lon_start,
            lat_start=lat_start,
            target_width=self.gauss_dict["target_height_wind"],
        )

        # obtain 1D gauss over time
        gauss_time = self.get_gauss_over_time(
            n_time_values=n_time_values,
            norm=1
        )

        # combine time and space gauss and adapt dimensionality
        gauss_3D = gauss_space[:, :, None] * gauss_time[None, None, :] * wind_speed_max_target_orig

        # correct dimensionality
        gauss_da = np.tile(gauss_3D, (n_height_above_ground, 1, 1, 1))
        if debug:
            np.set_printoptions(threshold=sys.maxsize)
            print('gauss_3D shape: ', gauss_3D.shape)
            print('shape of original uwind:', uwind.shape)
        gauss_da = np.moveaxis(gauss_da, 0, 3)
        if debug:
            print('shape after moving axis', gauss_da.shape)

        # calculate theta and u- and v-components
        theta_orig = self.get_theta_from_uv(uwind[0, 0, 0, 0], vwind[0, 0, 0, 0])
        v_updated = vwind + self.get_v(theta_orig, gauss_da)
        u_updated = uwind + self.get_u(theta_orig, gauss_da)

        return u_updated, v_updated

    def add_gauss_to_wave(self,
                          vhm0_orig,
                          lon_start,
                          lat_start,
                          n_lon_values,
                          n_lat_values,
                          n_time_values,
                          n_height_above_ground
                          ):
        """Superimpose a 3D spatio-temporal Gaussian disturbance field onto existing wave fields.

            Combines 2D spatial and 1D temporal Gaussian profiles, scales the disturbance to reach
            the target peak wave height, and adds the baseline wave field.

            :param vhm0_orig: 3D array of significant wave height in m with the dimensions
                `(latitude, longitude, time)`.
            :type vhm0_orig: numpy.ndarray
            :param lon_start: Starting longitude coordinate.
            :type lon_start: float
            :param lat_start: Starting latitude coordinate.
            :type lat_start: float
            :param n_lon_values: Number of longitude grid points.
            :type n_lon_values: int
            :param n_lat_values: Number of latitude grid points.
            :type n_lat_values: int
            :param n_time_values: Number of time steps.
            :type n_time_values: int
            :param n_height_above_ground: Number of vertical height levels above ground (not used).
            :type n_height_above_ground: int
            :raises ValueError: If configured `target_height_wave` is smaller than mean baseline wave height.
            :return: Updated 3D array `vhm0_distorted` containing the modified wave height, same shape as
                `vhm0_orig`.
            :rtype: numpy.ndarray
        """
        vhm0_orig_mean = vhm0_orig.mean()
        vhm0_max_target = self.gauss_dict["target_height_wave"] - vhm0_orig_mean
        if vhm0_max_target < 0:
            raise WRTAPIError('Target wave height is smaller than mean of wind data.')

        # obtain 2D gauss over space
        gauss_space = self.get_gauss_over_space(
            n_lon_values=n_lon_values,
            n_lat_values=n_lat_values,
            lon_start=lon_start,
            lat_start=lat_start,
            target_width=self.gauss_dict["target_height_wave"]
        )

        # obtain 1D gauss over time
        gauss_time = self.get_gauss_over_time(
            n_time_values=n_time_values,
            norm=1
        )

        # combine time and space gauss and adapt dimensionality
        gauss_3D = gauss_space[:, :, None] * gauss_time[None, None, :] * vhm0_max_target

        # calculate distorted vhm0 component
        vhm0_distorted = vhm0_orig + gauss_3D

        return vhm0_distorted

    def get_index(self, lat, lon, start_lon, start_lat):
        del_coord = self.coord_res
        i_lon = int(np.rint((lon - start_lon) / del_coord))
        i_lat = int(np.rint((lat - start_lat) / del_coord))

        return i_lat, i_lon

    def write_data(self, filepath):
        logger.info('Writing weather data to file ' + str(filepath))
        self.ds.to_netcdf(filepath)
        self.ds.close()
        return filepath

    def write_reduced_data(self, filepath):
        """
        Write reduced fake weather to file for easy analysis with QGIS.

        Only the first depth level and the first height above ground (10 m) are kept, the dimensions ``depth`` and
        ``height_above_ground`` are removed and the wind components are renamed to ``uwind`` and ``vwind``. The data
        is written to ``filepath`` with the suffix ``_reduced.nc`` instead of ``.nc``.

        :param filepath: path of the netCDF file written with ``write_data``
        :type filepath: str or pathlib.Path
        """
        reduced_path = str(filepath).rstrip('.nc') + '_reduced.nc'
        ds_red_depth = self.ds.isel(depth=0)
        ds_red = ds_red_depth.isel(height_above_ground=0)
        ds_red = ds_red.rename(
            {
                "u-component_of_wind_height_above_ground": "uwind",
                "v-component_of_wind_height_above_ground": "vwind",
            }
        )

        ds_red = ds_red.drop_vars('depth')
        ds_red = ds_red.drop_vars('height_above_ground')

        logger.info('Writing reduced weather data fo file')
        ds_red.to_netcdf(reduced_path)
