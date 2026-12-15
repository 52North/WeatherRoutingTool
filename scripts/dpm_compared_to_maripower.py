##
# Functionality to compare the fuel consumption models 'maripower' and 'direct_power_method' in an idealised
# environment. No specific routes are analysed, but different angles between ship and wind/waves are scanned.
# Two artifical weather scenarios are available: 'calm weather' and 'rough weather'.
##

import argparse
import os
from datetime import datetime, timedelta

import matplotlib.image as image
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from matplotlib.offsetbox import (OffsetImage, AnnotationBbox)

import WeatherRoutingTool.utils.graphics as graphics
from WeatherRoutingTool.config import Config
from WeatherRoutingTool.utils.graphics import get_figure_path
from WeatherRoutingTool.utils.maps import Map
from WeatherRoutingTool.ship.maripower_tanker import MariPowerTanker
from WeatherRoutingTool.ship.direct_power_boat import DirectPowerBoat
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.environmental_data.providers import SyntheticProvider, forecast_time_range
from WeatherRoutingTool.environmental_data.service import EnvironmentalDataService
from WeatherRoutingTool.ship.ship import ENVIRONMENT_VARIABLES


def run_maripower_test_scenario(config_obj, calmfactor, windfactor, wavefactor, waypoint_dict, maripower_scenario,
                                weather_scenario, env):
    ship_config = ShipConfig.assign_config(path=config_obj.CONFIG_PATH)
    boat = MariPowerTanker(ship_config)
    boat.set_ship_property('WindForcesFactor', windfactor)
    boat.set_ship_property('WaveForcesFactor', wavefactor)
    boat.set_ship_property('CalmWaterFactor', calmfactor)
    env.request(boat.required_environment(), 'script')
    boat.load_data()

    print('Running scenario for ' + weather_scenario + ' with maripower setting ' + maripower_scenario)
    boat.print_init()
    environment = env.sample(boat.required_environment(), waypoint_dict['start_lats'], waypoint_dict['start_lons'],
                             waypoint_dict['time'])
    ship_params = boat.get_ship_parameters(waypoint_dict['courses'], waypoint_dict['start_lats'],
                                           waypoint_dict['start_lons'], waypoint_dict['time'], None, environment, True)

    return ship_params


def run_dpm_test_scenario(config_obj, waypoint_dict, weather_scenario, env):
    ship_config = ShipConfig.assign_config(path=config_obj.CONFIG_PATH)
    boat = DirectPowerBoat(ship_config)
    env.request(boat.required_environment(), 'script')
    boat.load_data()

    print('Running scenario for ' + weather_scenario + ' with direct power method')

    environment = env.sample(boat.required_environment(), waypoint_dict['start_lats'], waypoint_dict['start_lons'],
                             waypoint_dict['time'])
    ship_params = boat.get_ship_parameters(waypoint_dict['courses'], waypoint_dict['start_lats'],
                                           waypoint_dict['start_lons'], waypoint_dict['time'], None, environment, True)
    boat.print_init()

    return ship_params


def plot_power_vs_courses(nominator_list, label_list, denominator_obj, courses,
                          figuredir, name, fuel_type):
    fig, ax = plt.subplots(figsize=(12, 8), dpi=96)
    ax.set_ylim(0.8, 1.2)
    colour = 0
    ratio = []

    for irp in range(0, len(nominator_list)):
        nominator = None
        denominator = None
        if fuel_type == 'power':
            nominator = nominator_list[irp]['power']
            denominator = denominator_obj['power']
            ylabel = 'power consumption'
        else:
            nominator = nominator_list[irp].get_fuel()
            denominator = denominator_obj.get_fuel()
            ylabel = 'fuel consumption'

        mean_dev = (nominator / denominator).mean()
        plt.axhline(y=mean_dev, color=graphics.get_colour(colour), linestyle='dashed')
        ratio_tmp, = ax.plot(courses, nominator / denominator, color=graphics.get_colour(colour),
                             marker=graphics.get_marker(irp), linewidth=0, label=label_list[irp])
        colour = colour + 1
        ratio.append(ratio_tmp)

    ship_tail_wind = image.imread('/home/kdemmich/1_Projekte/MariData/IMDC_paper/ship_tail_wind.png')
    imagebox_tail_wind = OffsetImage(ship_tail_wind, zoom=0.25)
    ship_head_wind = image.imread('/home/kdemmich/1_Projekte/MariData/IMDC_paper/ship_head_wind.png')
    imagebox_head_wind = OffsetImage(ship_head_wind, zoom=0.25)
    ab_left = AnnotationBbox(imagebox_tail_wind, (0, 1), (-300, -250), boxcoords="offset points", frameon=False)
    ab_mid = AnnotationBbox(imagebox_head_wind, (0, 1), (0, -250), boxcoords="offset points", frameon=False)
    ab_right = AnnotationBbox(imagebox_tail_wind, (0, 1), (+300, -250), boxcoords="offset points", frameon=False)

    ax.add_artist(ab_left)
    ax.add_artist(ab_mid)
    ax.add_artist(ab_right)

    ax.text(0.11, 0.74, 'dashed lines: averages', verticalalignment='top', horizontalalignment='left',
            transform=ax.transAxes)
    plt.xlabel('angular difference (degrees)')
    plt.ylabel(ylabel + '/original maripower')
    plt.xticks()

    ax.legend()
    ax.tick_params(top=True, right=True)
    fig.subplots_adjust(bottom=0.2)  # or whatever

    plt.savefig(os.path.join(figuredir, name + '.png'))

    plt.cla()
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Weather Routing Tool')
    parser.add_argument('-f', '--file', help="Config file name (absolute path)", required=True, type=str)

    args = parser.parse_args()

    config = Config.assign_config(path=args.file)

    windfile = config.ENVIRONMENTAL_DATA.weather
    figurepath = get_figure_path()
    time_resolution = config.DELTA_TIME_FORECAST
    time_forecast = config.TIME_FORECAST
    departure_time = datetime.strptime(config.DEPARTURE_TIME, '%Y-%m-%dT%H:%MZ')
    lat1, lon1, lat2, lon2 = config.DEFAULT_MAP
    default_map = Map(lat1, lon1, lat2, lon2)
    lat_start, lon_start, lat_end, lon_end = config.DEFAULT_ROUTE  # lat_end and lon_end are not used
    coord_res = 0.1

    weather_type = 'calm_weather'  # rough_weather, calm_weather
    wind_speed = -99
    VHMO = -99
    VTPK = -99

    if weather_type == 'rough_weather':
        wind_speed = 12
        VHMO = 3.5
        VTPK = 9.0
    if weather_type == 'calm_weather':
        wind_speed = 2
        VHMO = 0.09
        VTPK = 1.5

    if wind_speed == -99 or VHMO == -99:
        raise ValueError('wind_speed or VHM0 not set!')

    u_comp = 0
    v_comp = - wind_speed

    var_dict = {
        'thetao': 20,
        'so': 33.5,
        'Temperature_surface': 293,
        'Pressure_reduced_to_MSL_msl': 101325,
        'u-component_of_wind_height_above_ground': u_comp,
        'v-component_of_wind_height_above_ground': v_comp,
        'VHM0': VHMO,
        'VMDR': 0,
        'VTPK': VTPK
    }

    maripower_test_scenarios_calm = {'original_maripower': 1., 'no_wave_maripower': 1.}
    maripower_test_scenarios_wind = {'original_maripower': 1., 'no_wave_maripower': 1.}
    maripower_test_scenarios_wave = {'original_maripower': 1., 'no_wave_maripower': 0.}

    env = EnvironmentalDataService(SyntheticProvider(
        default_map, *forecast_time_range(departure_time, time_forecast, time_resolution), time_res=time_resolution,
        coord_res=coord_res, var_dict=var_dict, weather_path=windfile))
    env.request(ENVIRONMENT_VARIABLES, 'script')
    env.setup()

    courses = np.linspace(0, 360, 37) * u.degree  # scan courses from 0 to 360° in steps of 10°
    start_lats = np.repeat(lat_start, courses.shape)
    start_lons = np.repeat(lon_start, courses.shape)
    time = np.repeat(datetime.now(), courses.shape)
    travel_times = np.linspace(0, 36, 37)
    for i in range(0, time.shape[0]):
        time[i] = time[i] + timedelta(minutes=travel_times[i])

    waypoint_dict = {
        'courses': courses,
        'start_lats': start_lats,
        'start_lons': start_lons,
        'time': time
    }

    shipparams_vec = {}
    for key in maripower_test_scenarios_wind:
        shipparams_vec[key] = run_maripower_test_scenario(
            config,
            maripower_test_scenarios_calm[key],
            maripower_test_scenarios_wind[key],
            maripower_test_scenarios_wave[key],
            waypoint_dict,
            key, weather_type, env)

    shipparams_vec['dpm'] = run_dpm_test_scenario(
        config,
        waypoint_dict,
        weather_type,
        env
    )
    plt.rcParams['font.size'] = graphics.get_standard('font_size')

    nominator_list = [
        shipparams_vec['original_maripower'],
        shipparams_vec['no_wave_maripower'],
        shipparams_vec['dpm']
    ]
    label_list = [
        'original maripower',
        'maripower w/out waves',
        'direct power method'
    ]
    plot_power_vs_courses(nominator_list, label_list, shipparams_vec['original_maripower'], courses, figurepath,
                          weather_type, 'power')
