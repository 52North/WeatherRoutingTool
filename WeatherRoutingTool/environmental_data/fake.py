"""
Generate synthetic weather data for testing.
"""
import logging
import sys
from datetime import datetime
from math import ceil

import numpy as np
import xarray as xr

from WeatherRoutingTool.utils.errors import WRTAPIError
from WeatherRoutingTool.environmental_data.downloads import sources_mapping
from WeatherRoutingTool.environmental_data.utils import get_theta_from_uv, get_u, get_v

logger = logging.getLogger('WRT.weather')


class FakeWeatherGenerator:
    """
    Generator of synthetic weather data for testing.

    All variables of the weather sources of the download provider (``downloads.WEATHER_SOURCES``) are set to constant
    values on a regular grid that covers the map size. Optionally, a Gaussian disturbance in space and time is added
    to the wind and wave height.

    :param time_start: first time step of the data
    :type time_start: datetime.datetime
    :param time_steps: number of time steps after ``time_start``
    :type time_steps: int
    :param time_res: time resolution
    :type time_res: datetime.timedelta
    :param map_size: area covered by the data
    :type map_size: WeatherRoutingTool.utils.maps.Map
    :param coord_res: resolution of the latitude and longitude grid in degrees
    :type coord_res: float
    :param var_dict: constant values for the variables, keys are the source names (see ``mapping``) and values are
        in the source units; variables that are not given are set to 0
    :type var_dict: dict or None
    :param gauss_dict: settings of the Gaussian disturbance with the keys ``lat`` and ``lon`` (centre in degrees),
        ``target_height_wind`` (peak wind speed in m/s) and ``target_height_wave`` (peak significant wave height in
        m); if None, no disturbance is added
    :type gauss_dict: dict or None
    """

    def __init__(self, time_start, time_steps, time_res, map_size, coord_res=1 / 12, var_dict=None,
                 gauss_dict=None):
        self.time_start = time_start
        self.time_steps = time_steps
        self.time_res = time_res
        self.map_size = map_size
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

    def generate(self):
        """
        Generate the synthetic dataset.

        The grid covers the map size with the resolution ``coord_res`` (map limits included) and the time range with
        the resolution ``time_res``. There is one depth level (0.494 m) and three heights above ground (10, 20 and
        30 m). If ``gauss_dict`` is set, the Gaussian disturbance is added to the wind and to ``VHM0``. The final
        dimension order is ``(time, latitude, longitude[, depth][, height_above_ground])``.

        :return: synthetic weather data
        :rtype: xarray.Dataset
        """
        # initialise coordinates
        # round differences to 10^-5 (~1 m for latitude) to prevent shifts due to floating numbers
        # interpret the configured map size limits inclusive
        n_lat_values = ceil(round(self.map_size.lat2 - self.map_size.lat1, 5) / self.coord_res) + 1
        lat_start = self.map_size.lat1
        lat_end = self.map_size.lat1 + self.coord_res * (n_lat_values - 1)
        lat = np.linspace(lat_start, lat_end, n_lat_values)
        logger.debug(f'Latitudes of fake weather: {lat}')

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

        return self.follow_conventions(ds)

    @staticmethod
    def follow_conventions(ds):
        """
        Set CF-conform attributes for the coordinates and the wind variables and reorder the dimensions.

        The attributes of ``latitude``, ``longitude`` and the wind components are replaced. The dimensions are
        transposed to ``(time, latitude, longitude, depth, height_above_ground)``.

        :param ds: synthetic weather data
        :type ds: xarray.Dataset
        :return: dataset following the conventions
        :rtype: xarray.Dataset
        """
        ds.latitude.attrs = {
            "standard_name": "latitude",
            "units": "degrees_north",
            "axis": "Y",
        }

        ds.longitude.attrs = {
            "standard_name": "longitude",
            "units": "degrees_east",
            "axis": "X",
        }

        ds["u-component_of_wind_height_above_ground"].attrs = {
            "long_name": "u-velocity component",
            "standard_name": "eastward_wind",
            "units": "m s-1",
        }

        ds["v-component_of_wind_height_above_ground"].attrs = {
            "long_name": "v-velocity component",
            "standard_name": "northward_wind",
            "units": "m s-1",
        }
        return ds.transpose("time", "latitude", "longitude", "depth", "height_above_ground")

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
        theta_orig = get_theta_from_uv(uwind[0, 0, 0, 0], vwind[0, 0, 0, 0])
        v_updated = vwind + get_v(theta_orig, gauss_da)
        u_updated = uwind + get_u(theta_orig, gauss_da)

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

    @staticmethod
    def mapping():
        """
        Return the mapping of the synthetic data to the canonical variables.

        The synthetic data uses the source names of the combined data of all weather sources
        (``downloads.WEATHER_SOURCES``).

        :rtype: WeatherRoutingTool.environmental_data.mapping.SourceMapping
        """
        return sources_mapping()

    @staticmethod
    def write_reduced_data(ds, filepath):
        """
        Write reduced fake weather to file for easy analysis with QGIS.

        Only the first depth level and the first height above ground (10 m) are kept, the dimensions ``depth`` and
        ``height_above_ground`` are removed and the wind components are renamed to ``uwind`` and ``vwind``. The data
        is written to ``filepath`` with the suffix ``_reduced.nc`` instead of ``.nc``.

        :param ds: synthetic weather data as returned by ``generate``
        :type ds: xarray.Dataset
        :param filepath: path of the netCDF file of the full data
        :type filepath: str or pathlib.Path
        """
        reduced_path = str(filepath).removesuffix('.nc') + '_reduced.nc'
        ds_red_depth = ds.isel(depth=0)
        ds_red = ds_red_depth.isel(height_above_ground=0)
        ds_red = ds_red.rename(
            {
                "u-component_of_wind_height_above_ground": "uwind",
                "v-component_of_wind_height_above_ground": "vwind",
            }
        )

        ds_red = ds_red.drop_vars('depth')
        ds_red = ds_red.drop_vars('height_above_ground')

        logger.info(f'Writing reduced weather data to file {reduced_path}')
        ds_red.to_netcdf(reduced_path)
