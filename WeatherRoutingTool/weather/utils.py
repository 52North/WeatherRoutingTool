"""
Helper functions of the weather module: unit checks, wind component conversions and visualisation.
"""
import logging

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np

from WeatherRoutingTool.utils.errors import WRTAPIError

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


def check_units(ds):
    """
    Check the units of the data variables of a dataset against ``UNITS_DICT``.

    Logs a warning for variables without ``units`` attribute, for variables with a unit that is not listed in
    ``UNITS_DICT`` and for variables that are not expected at all. No exception is raised and the data is not
    modified.

    :param ds: weather data
    :type ds: xarray.Dataset
    """
    for var_name, data_array in ds.data_vars.items():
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


def visualise_on_map(ds, variables: list) -> None:
    '''
    Visualise a selection of variables of a dataset for the first timestamp on a map.

    The user provides a list of variables that is displayed on a 3x3 panel. Only data for the 1st timestamp is
    visualised. The figure is saved to ``weather_variables_first_timestamp.png`` in the current working directory.

    :param ds: weather data
    :type ds: xarray.Dataset
    :param variables: names of the variables in ``ds`` to visualise; every variable needs a ``units`` attribute
    :type variables: list
    :raises WRTAPIError: if more than 9 variables are given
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
    lat = ds['latitude']
    lon = ds['longitude']

    for i, var in enumerate(variables):
        ax = axes[i]

        if var in vars_with_depth:
            data = ds[var].isel(time=0, depth=0)
        else:
            data = ds[var].isel(time=0)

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
