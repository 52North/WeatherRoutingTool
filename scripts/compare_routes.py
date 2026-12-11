##
# Functionality to read json-files for different routes and visualise or compare them with varying focus.
##

import argparse
import copy
import datetime as dt

from WeatherRoutingTool.config import set_up_logging
from WeatherRoutingTool.constraints.constraints import *
from WeatherRoutingTool.routeparams import RouteParams
from WeatherRoutingTool.utils.maps import Map
from WeatherRoutingTool.environmental_data.providers import FileProvider
from WeatherRoutingTool.environmental_data.service import EnvironmentalDataService


def plot_power_vs_dist(
        rp_list,
        rp_str_list,
        scenario_str,
        power_type='fuel',
        norm=1.
):
    '''
    The variable 'norm' is only considered to scale the power. If power_type='relative_power' is selected, the power
    is calculated as P[%] = power/norm * 100
    '''

    fig, ax = plt.subplots(figsize=(12, 8), dpi=96)
    if 'relative' in power_type:
        ax.set_ylim(0, 100)
    else:
        ax.set_ylim(0, 6000)

    for irp in range(0, len(rp_list)):
        rp_list[irp].plot_power_vs_dist(
            icolor=irp,
            label=rp_str_list[irp],
            power_type=power_type,
            ax=ax,
            norm=norm
        )

    ax.legend(loc='upper left', frameon=False)
    ax.tick_params(top=True, right=True)
    # ax.tick_params(labelleft=False, left=False, top=True)   # hide y labels
    ax.text(0.95, 0.96, scenario_str, verticalalignment='top', horizontalalignment='right',
            transform=ax.transAxes)
    plt.savefig(figurefile + '/' + power_type + '_vs_dist.png')


def plot_power_vs_dist_resistances(rp_list, rp_str_list, scenario_str, power_type='fuel'):
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(
        nrows=4, ncols=1, sharex=True, figsize=(8, 10), gridspec_kw={"hspace": 0}, layout="constrained"
    )
    for irp in range(0, len(rp_list)):
        rp_list[irp].plot_power_vs_dist_resistances(graphics.get_colour(irp), rp_str_list[irp], power_type, ax1, ax2,
                                                    ax3, ax4)

    ax3.legend(loc='upper right', frameon=False)

    plt.savefig(figurefile + '/' + power_type + '_vs_dist_res.png')


def plot_speed_vs_dist(rp_list, rp_str_list, scenario_str, speed_ylim=None):
    fig, ax = plt.subplots(figsize=(12, 8), dpi=96)
    if speed_ylim is not None:
        ax.set_ylim(speed_ylim[0], speed_ylim[1])
    for irp in range(0, len(rp_list)):
        rp_list[irp].plot_speed_vs_dist(
            icolor=irp,
            label=rp_str_list[irp],
            ax=ax
        )

    ax.legend(loc='upper left', frameon=False)
    ax.tick_params(top=True, right=True)
    # ax.tick_params(labelleft=False, left=False, top=True)   # hide y labels
    ax.text(0.95, 0.96, scenario_str, verticalalignment='top', horizontalalignment='right',
            transform=ax.transAxes)
    plt.savefig(figurefile + '/speed_vs_dist.png')


def plot_acc_power_vs_dist(rp_list, rp_str_list, power_type='fuel'):
    fig, ax = plt.subplots(figsize=(12, 8), dpi=96)
    for irp in range(0, len(rp_list)):
        rp_list[irp].plot_acc_power_vs_dist(graphics.get_colour(irp), rp_str_list[irp], power_type)

    ax.legend(loc='upper center')
    # ax.set_ylim(0, 0.016)
    plt.savefig(figurefile + '/' + power_type + 'acc_vs_dist.png')


def plot_power_vs_coord(rp_list, rp_str_list, coordstring, power_type='fuel'):
    fig, ax = plt.subplots(figsize=(12, 8), dpi=96)
    for irp in range(0, len(rp_list)):
        rp_list[irp].plot_power_vs_coord(ax, graphics.get_colour(irp), rp_str_list[irp], coordstring, power_type)
    ax.legend(loc='lower left')
    # ax.set_ylim(0, 0.016)
    plt.savefig(figurefile + '/' + power_type + '_vs_' + coordstring + '.png')


def plot_power_vs_dist_ratios(rp_list, rp_str_list, scenario_str, power_type='fuel'):
    fig, ax = plt.subplots(figsize=(12, 8), dpi=96)
    ax.set_ylim(0.8, 1.2)
    colour = 0

    rp_bruch = copy.deepcopy(rp_list[0])

    for irp in range(0, len(rp_list)):
        if rp_str_list[irp] == '':
            rp_list[irp].plot_power_vs_dist_ratios(rp_bruch, graphics.get_colour(colour),
                                                   rp_str_list[irp], power_type)
            colour = colour + 1
        else:
            rp_list[irp].plot_power_vs_dist_ratios(rp_bruch, graphics.get_colour(colour),
                                                   rp_str_list[irp], power_type)
            colour = colour + 1

    ax.legend(loc='upper left', bbox_to_anchor=(0, 1), handlelength=0.1, frameon=False)
    ax.tick_params(top=True, right=True)
    ax.text(0.8, 0.8, scenario_str, verticalalignment='top', horizontalalignment='right',
            transform=ax.transAxes)

    ax.text(0.2, 1.2, 'dashed lines: averages', verticalalignment='top', horizontalalignment='left',
            transform=ax.transAxes)
    # plt.axhline(y=1, color='gainsboro', linestyle='-')
    plt.savefig(figurefile + '/' + power_type + '_vs_dist_ratios' + '.png')


if __name__ == "__main__":
    # Compare variations of resistances for specific routes

    hist_dict = {
        'weather': False,
        'route': False,
        'power_vs_dist': False,
        'fuel_vs_dist': False,
        'acc_fuel_vs_dist': False,
        'power_vs_lon': False,
        'fuel_vs_lon': False,
        'power_vs_lat': False,
        'fuel_vs_lat': False,
        'power_vs_dist_ratios': False,
        'fuel_vs_dist_ratios': False,
        'speed_vs_dist': False,
        'power_vs_dist_res': False,
    }

    parser = argparse.ArgumentParser(description='Weather Routing Tool')
    required_args = parser.add_argument_group('required arguments')
    optional_args = parser.add_argument_group('optional arguments')
    required_args.add_argument('--base-dir', help="Base directory of route geojson files (absolute path).",
                               required=True, type=str)
    required_args.add_argument('--figure-dir', help="Figure directory (absolute path).",
                               required=True, type=str)
    required_args.add_argument('--file-list', help="List of input route files (absolute paths).", nargs="*",
                               required=True, type=str)
    required_args.add_argument('--name-list',
                               help="List of legend entries for individual routes. "
                                    "Same ordering as for flag --file-list.",
                               nargs="*", required=True, type=str)
    required_args.add_argument('--hist-list',
                               help="List of histograms that shall be plotted. "
                                    "The following types are supported: "
                                    + str(hist_dict.keys()), nargs="*", required=True, type=str)
    optional_args.add_argument('--scenario-str',
                               help="String that can be added to the final plot for further description.",
                               required=False, default=' ', type=str)
    optional_args.add_argument('--norm',
                               help="Optional ormalisation of power consumption. Will be considered as P = power/norm.",
                               required=False, default=1., type=float)
    optional_args.add_argument('--plot-relative',
                               help="Plot the relative (True) power consumption scaled by the SMCR power.",
                               required=False, default=False, action='store_true')
    optional_args.add_argument('--add-weather',
                               help="Plot weather data on route-related graphs.",
                               required=False, default=False, action='store_true')
    optional_args.add_argument('--weather-timestamp',
                               help="Time stamp for which weather is to be plotted.",
                               required=False, default=None, type=str)
    optional_args.add_argument('--wind-file', help="Absolute path to weather data.", required=False, default=' ',
                               type=str)
    optional_args.add_argument('--depth-file', help="Absolute path to weather data.", required=False, default=' ',
                               type=str)
    optional_args.add_argument('--map-size',
                               help="Map size for route plots: lat1 lon1 lat2 lon2.",
                               nargs=4, required=False, default=None, type=float,
                               metavar=('LAT1', 'LON1', 'LAT2', 'LON2'))
    optional_args.add_argument('--speed-ylim',
                               help="y-axis range for speed vs. distance plots: miny maxy.",
                               nargs=2, required=False, default=None, type=float,
                               metavar=('MINY', 'MAXY'))
    optional_args.add_argument('--map-zlim',
                               help="z-axis range (colour scale) for route-on-map plots: zmin zmax.",
                               nargs=2, required=False, default=None, type=float,
                               metavar=('ZMIN', 'ZMAX'))

    # read arguments
    args = parser.parse_args()
    figurefile = args.figure_dir
    filelist = args.file_list
    rp_str_list = args.name_list
    hist_list = args.hist_list
    depth_path = args.depth_file
    norm = args.norm
    plot_relative = args.plot_relative
    add_weather = args.add_weather
    weather_timestamp = args.weather_timestamp
    map_size = args.map_size
    speed_ylim = args.speed_ylim
    map_zlim = args.map_zlim

    rp_list = []
    for path in filelist:
        rp_list.append(RouteParams.from_file(path))

    scenario_str = args.scenario_str
    windfile = args.wind_file
    depth_data = ""
    set_up_logging()

    # catch faulty configuration
    found_hist = False
    for option in hist_list:
        for hist in hist_dict:
            if option == hist:
                hist_dict[option] = True
                found_hist = True
        if not found_hist:
            parser.print_help()
            raise ValueError('The option "' + option + '" is not available for plotting!')
        found_hist = False

    print('rp_str_lst: ', rp_str_list)

    if len(rp_list) != len(rp_str_list):
        parser.print_help()
        raise ValueError('Every histogram needs a name for the legend.')

    if (len(rp_list) < 2) and (hist_dict['power_vs_dist_ratios'] or hist_dict['fuel_vs_dist_ratios']):
        parser.print_help()
        raise ValueError('You need to pass at least two histograms for ratio plots.')

    ##
    # init weather
    departure_time = "2023-08-19T10:32Z"
    time_for_plotting = "2023-08-19T12:00Z"
    time_forecast = 60
    if map_size is not None:
        lat1, lon1, lat2, lon2 = map_size
    else:
        lat1, lon1, lat2, lon2 = (30.7, 12.7170, 42.2, 39.4044)  # route67

    #############################################################################
    plt.rcParams['font.size'] = graphics.get_standard('font_size')

    departure_time_dt = dt.datetime.strptime(departure_time, '%Y-%m-%dT%H:%MZ')
    plot_time = dt.datetime.strptime(time_for_plotting, '%Y-%m-%dT%H:%MZ')
    default_map = Map(lat1, lon1, lat2, lon2)

    env = None
    if add_weather:
        env = EnvironmentalDataService(FileProvider(windfile))
        env.request(['eastward_wind', 'northward_wind'], 'compare_routes')
        env.setup()

    ##
    # init Constraints
    # water_depth = WaterDepth('from_file', 20, default_map, depth_data)

    ##
    # plotting routes in depth profile
    if hist_dict['route']:
        fig, ax = plt.subplots(figsize=graphics.get_standard('fig_size'))
        # depth = xr.open_dataset(depth_path)
        ax.axis('off')
        ax.xaxis.set_tick_params(labelsize='large')
        fig, ax = graphics.generate_basemap(
            map_coords=default_map.get_var_tuple(),
            depth=None,
            start=rp_list[0].start,
            finish=rp_list[0].finish,
            title='',
            show_depth=False,
            show_gcr=False,
            env=env,
            wt_timestamp=weather_timestamp,
            zlim=map_zlim
        )

        # ax = water_depth.plot_route_in_constraint(rp_read1, 0, fig, ax)
        for irp in range(0, len(rp_list)):
            ax = rp_list[irp].plot_route(ax, graphics.get_str_color(irp), rp_str_list[irp], graphics.get_linestyle(irp))
        ax.legend()
        plt.savefig(figurefile + '/route_waterdepth.png')

    ##
    # plotting  vs. distance
    if hist_dict['power_vs_dist']:
        power_type_str = 'power'
        if plot_relative:
            power_type_str = 'relative_power'
        plot_power_vs_dist(rp_list, rp_str_list, scenario_str, power_type_str, norm=norm)

    if hist_dict['speed_vs_dist']:
        plot_speed_vs_dist(rp_list, rp_str_list, scenario_str, speed_ylim=speed_ylim)

    if hist_dict['fuel_vs_dist']:
        plot_power_vs_dist(rp_list, rp_str_list, scenario_str, 'fuel', norm=norm)

    if hist_dict['power_vs_dist_res']:
        plot_power_vs_dist_resistances(rp_list, rp_str_list, scenario_str, 'power')

    ##
    # plotting  accumulated vs. distance

    if hist_dict['acc_fuel_vs_dist']:
        plot_acc_power_vs_dist(rp_list, rp_str_list, 'fuel')

    ##
    # plotting power vs. coordinate
    if hist_dict['power_vs_lat']:
        plot_power_vs_coord(rp_list, rp_str_list, 'lat', 'power')

    if hist_dict['fuel_vs_lat']:
        plot_power_vs_coord(rp_list, rp_str_list, 'lat', 'fuel')

    if hist_dict['power_vs_lon']:
        plot_power_vs_coord(rp_list, rp_str_list, 'lon', 'power')

    if hist_dict['fuel_vs_lon']:
        plot_power_vs_coord(rp_list, rp_str_list, 'lon', 'fuel')

    ##
    # plotting power vs dist ratios
    if hist_dict["power_vs_dist_ratios"]:
        plot_power_vs_dist_ratios(rp_list, rp_str_list, scenario_str, 'power')

    if hist_dict["fuel_vs_dist_ratios"]:
        plot_power_vs_dist_ratios(rp_list, rp_str_list, scenario_str, 'fuel')

    ##
    # write fuel consumption, trafvel distance and time
    print('Full fuel consumption:')
    for irp in range(0, len(rp_list)):
        print(rp_str_list[irp] + ': ' + str(rp_list[irp].get_full_fuel()))

    print('Full travel dist:')
    for irp in range(0, len(rp_list)):
        print(rp_str_list[irp] + ': ' + str(rp_list[irp].get_full_dist()))

    print('Full travel time:')
    for irp in range(0, len(rp_list)):
        print(rp_str_list[irp] + ': ' + str(rp_list[irp].get_full_travel_time()))
