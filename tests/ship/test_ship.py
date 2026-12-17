from datetime import datetime, timedelta
from importlib.metadata import entry_points
import itertools
import json
import os

import numpy as np
import xarray as xr
from astropy import units as u

import pytest
from WeatherRoutingTool.config import BUILTIN_SHIPS
from WeatherRoutingTool.ship.ship import ConstantFuelBoat
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.ship.ship_factory import ShipFactory
from WeatherRoutingTool.utils.errors import WRTConfigError, WRTErrorCodes
from WeatherRoutingTool.weather import WeatherCond

from WeatherRoutingTool.ship.shipparams import ShipParams


SHIP_ENTRY_POINT_GROUP = "WeatherRoutingTool.ship.ship.Boat"

# Position and time at which the ship models are evaluated
EVAL_LAT = 54.1
EVAL_LON = 13.1
EVAL_TIME = datetime(2023, 7, 20, 13, 0)

# Generic ship parameters used for every boat type unless a ship config is provided via ``--ship_config``.
DEFAULT_SHIP_CONFIG = {
    "BOAT_SMCR_POWER": 6502,
    "BOAT_SMCR_SPEED": 6,
    "BOAT_FUEL_RATE": 167,
    "BOAT_DRAUGHT_AFT": 10,
    "BOAT_DRAUGHT_FORE": 10,
    "BOAT_LENGTH": 180,
    "BOAT_BREADTH": 32,
    "BOAT_HBR": 30,
}


@pytest.fixture
def ship_config_dict(boat_type, request):
    """
    Ship config for ``boat_type`` as dictionary.

    Starts from ``DEFAULT_SHIP_CONFIG``. Values from a json file passed via ``--ship_config BOAT_TYPE=PATH`` override
    the defaults. Paths to weather data and courses file are set by the fixture ``boat_factory``. ```request`` is a
    pytest fixture that enables the test to read a command-line option.

    :return: ship config dictionary
    :rtype: dict
    """

    config = dict(DEFAULT_SHIP_CONFIG)
    for option in request.config.getoption("ship_config"):
        name, sep, path = option.partition("=")
        if not sep:
            raise pytest.UsageError(f"--ship_config expects BOAT_TYPE=PATH, got '{option}'")
        if name == boat_type:
            with open(path) as f:
                config.update(json.load(f))
    return config


@pytest.fixture
def valid_ship_config(data_dir):
    """
    A minimal valid ship config to use as a base.

    :param data_dir: path to the directory with the test data (``tests/data``)
    :type data_dir: str
    :return: ship config dictionary
    :rtype: dict
    """
    return {
        **DEFAULT_SHIP_CONFIG,
        "WEATHER_DATA": os.path.join(data_dir, "reduced_testdata_weather.nc"),
    }


@pytest.fixture
def synthetic_weather(tmp_path):
    """
    Fixture that writes a new netCDF file with constant synthetic weather to ``tmp_path`` and returns its path.
    Every call writes a separate file so that boats caching weather data never see stale values.
    """
    counter = itertools.count()

    def _make(**weather):
        return write_synthetic_weather(tmp_path / f"weather_{next(counter)}.nc", **weather)

    return _make


@pytest.fixture
def boat_factory(boat_type, ship_config_dict, synthetic_weather, tmp_path):
    """
    Fixture that writes synthetic weather (see ``write_synthetic_weather``) and
    returns a boat of type ``boat_type`` built via ``ShipFactory.get_ship``, i.e. the same way the Weather
    Routing Tool loads built-in ship models and plugins.
    """
    if boat_type == "CBT":
        pytest.importorskip("mariPower")

    def _make(**weather):
        config_dict = dict(ship_config_dict)
        config_dict["WEATHER_DATA"] = str(synthetic_weather(**weather))
        config_dict.setdefault("COURSES_FILE", str(tmp_path / "courses.nc"))
        ship_config = ShipConfig.assign_config(init_mode="from_dict", config_dict=config_dict)
        return ShipFactory.get_ship(boat_type, ship_config)

    return _make


def get_available_boat_types():
    """
    Collect all boat types known to the Weather Routing Tool: the built-in ones and those installed as plugins
    via the entry point group ``WeatherRoutingTool.ship.ship.Boat``.

    :return: names of all available boat types
    :rtype: list[str]
    """
    plugin_ships = [ep.name for ep in entry_points(group=SHIP_ENTRY_POINT_GROUP)]
    return list(dict.fromkeys(BUILTIN_SHIPS + plugin_ships))


def pytest_generate_tests(metafunc):
    """
    Run every test of this module that requests the fixture ``boat_type`` once per available boat type.
    Pytest hook that is called when collecting a test function. Used to define the parameter ``boat_type``of the command
    line option ``--ship-config``.
    """
    if "boat_type" in metafunc.fixturenames:
        boat_types = get_available_boat_types()
        metafunc.parametrize("boat_type", boat_types, ids=boat_types)


def write_synthetic_weather(path, wind_speed=0., wind_dir=0., wave_height=0., wave_dir=0., wave_period=8.,
                            u_current=0., v_current=0.):
    """
    Write a netCDF file with weather that is constant in space and time. Variable names, dimensions and units
    follow the weather data the Weather Routing Tool reads (see ``Boat.evaluate_weather``).

    :param path: path of the netCDF file to write
    :type path: str or pathlib.Path
    :param wind_speed: wind speed at 10 m above ground [m/s]
    :type wind_speed: float
    :param wind_dir: wind direction [deg], meteorological convention (direction the wind is coming from,
        clockwise from north)
    :type wind_dir: float
    :param wave_height: significant wave height (VHM0) [m]
    :type wave_height: float
    :param wave_dir: mean wave direction (VMDR) [deg], direction the waves are coming from, clockwise from north
    :type wave_dir: float
    :param wave_period: wave peak period (VTPK) [s]
    :type wave_period: float
    :param u_current: eastward surface current [m/s]
    :type u_current: float
    :param v_current: northward surface current [m/s]
    :type v_current: float
    :return: path of the written file
    :rtype: str or pathlib.Path
    """
    times = np.array([EVAL_TIME + timedelta(hours=3 * i) for i in range(-1, 2)], dtype="datetime64[ns]")
    lats = np.round(np.linspace(EVAL_LAT - 0.2, EVAL_LAT + 0.2, 5), 6)
    lons = np.round(np.linspace(EVAL_LON - 0.2, EVAL_LON + 0.2, 5), 6)
    heights = np.array([10., 20.])
    depths = np.array([0.494])

    dims_2d = ("time", "latitude", "longitude")
    dims_depth = ("depth", "time", "latitude", "longitude")
    dims_height = ("time", "height_above_ground", "latitude", "longitude")
    shape_2d = (len(times), len(lats), len(lons))
    shape_depth = (len(depths),) + shape_2d
    shape_height = (len(times), len(heights), len(lats), len(lons))

    u_wind = float(WeatherCond.get_u(theta=wind_dir, windspeed=wind_speed))
    v_wind = float(WeatherCond.get_v(theta=wind_dir, windspeed=wind_speed))

    def const(dims, shape, value, units):
        return xr.DataArray(np.full(shape, value, dtype="float64"), dims=dims, attrs={"units": units})

    ds = xr.Dataset(
        data_vars={
            "thetao": const(dims_depth, shape_depth, 15., "degrees_C"),
            "so": const(dims_depth, shape_depth, 35., "1e-3"),
            "utotal": const(dims_depth, shape_depth, u_current, "m s-1"),
            "vtotal": const(dims_depth, shape_depth, v_current, "m s-1"),
            "VHM0": const(dims_2d, shape_2d, wave_height, "m"),
            "VMDR": const(dims_2d, shape_2d, wave_dir, "degree"),
            "VTPK": const(dims_2d, shape_2d, wave_period, "s"),
            "Temperature_surface": const(dims_2d, shape_2d, 288.15, "K"),
            "Pressure_reduced_to_MSL_msl": const(dims_2d, shape_2d, 101325., "Pa"),
            "u-component_of_wind_height_above_ground": const(dims_height, shape_height, u_wind, "m/s"),
            "v-component_of_wind_height_above_ground": const(dims_height, shape_height, v_wind, "m/s"),
        },
        coords={
            "time": times,
            "latitude": lats,
            "longitude": lons,
            "height_above_ground": heights,
            "depth": depths,
        },
    )
    ds.to_netcdf(path)
    ds.close()
    return path


def power_sweep(boat, courses, speeds):
    """
    Evaluate a boat at a fixed position and time for several courses and speeds in a single call of
    ``get_ship_parameters``. ``courses`` and ``speeds`` are broadcast against each other, so either can be a
    scalar while the other one is swept.

    :param boat: boat to evaluate
    :type boat: WeatherRoutingTool.ship.ship.Boat
    :param courses: ship courses [deg], clockwise from north
    :type courses: float or array-like
    :param speeds: ship speeds over ground [m/s]
    :type speeds: float or array-like
    :return: ship parameters, one entry per evaluated (course, speed) pair
    :rtype: ShipParams
    """
    courses, speeds = np.broadcast_arrays(np.atleast_1d(np.asarray(courses, dtype=float)),
                                          np.atleast_1d(np.asarray(speeds, dtype=float)))
    n = len(courses)
    return boat.get_ship_parameters(
        courses=courses * u.degree,
        lats=np.full(n, EVAL_LAT),
        lons=np.full(n, EVAL_LON),
        time=np.full(n, EVAL_TIME),
        speed=speeds * u.meter / u.second,
    )


class TestShipModelInfrastructure:
    '''
        Tests for the infrastructure of the generic ship-model tests: every available boat type can be built
        from synthetic weather and evaluated wrt. basic dependencies.
    '''

    def test_synthetic_weather_matches_requested_values(self, synthetic_weather):
        """
        Test validity of synthetic weather data.
        """
        path = synthetic_weather(wind_speed=10., wind_dir=90., wave_height=2., wave_dir=180., wave_period=7.)
        with xr.open_dataset(path) as ds:
            point = ds.sel(latitude=EVAL_LAT, longitude=EVAL_LON, time=EVAL_TIME, method="nearest")
            u_wind = float(point["u-component_of_wind_height_above_ground"].sel(height_above_ground=10))
            v_wind = float(point["v-component_of_wind_height_above_ground"].sel(height_above_ground=10))
            assert float(WeatherCond.get_theta_from_uv(u_wind, v_wind)) == pytest.approx(90.)
            assert np.hypot(u_wind, v_wind) == pytest.approx(10.)
            assert float(point["VHM0"]) == 2.
            assert float(point["VMDR"]) == 180.
            assert float(point["VTPK"]) == 7.

    def test_power_sweep_returns_one_value_per_request(self, boat_factory):
        """
        Test shape length of power and fuel rate written to ShipParams.
        :param boat_factory:
        :return:
        """
        boat = boat_factory(wind_speed=10., wind_dir=0., wave_height=2., wave_dir=0.)
        courses = np.arange(0., 360., 45.)
        ship_params = power_sweep(boat, courses=courses, speeds=6.)

        assert isinstance(ship_params, ShipParams)
        assert len(ship_params.get_power()) == len(courses)
        assert len(ship_params.get_fuel_rate()) == len(courses)


class TestShipModelPerformance:
    """
    Generic tests of the physical behaviour of every available ship model: dependence of power and fuel rate on the
    boat speed and on the directions of wind and waves. Figures are saved if pytest is run with ``--plots`` and are
    collected in a pdf report if additionally ``--ship_report PATH`` is given.

    Ship models whose class variable ``is_sensible`` is ``True`` must not show absolute values of power and fuel rate.
    For them, the figures show power and fuel rate relative to their values in calm weather at ``BOAT_SMCR_SPEED`` and
    course 0 deg, so only the speed and angular dependence is visible. Assertions do not print the values either.
    """

    # section headings of the pdf report, one per tested dependence
    SECTION_SPEED = "Dependence on boat speed (calm weather)"
    SECTION_WIND = "Dependence on wind direction"
    SECTION_WAVES = "Dependence on wave direction"

    # courses at which the angular dependence is evaluated [deg]; wind and waves come from north (0 deg), i.e. a course
    # of 0 deg corresponds to head wind/waves and a course of 180 deg to following wind/waves
    COURSES = np.arange(0., 361., 15.)

    @staticmethod
    def skip_constant_fuel_boat(boat, plt):
        """
        Skip the test for ship models that return a constant fuel rate and no power. Setting ``plt.saveas`` to ``None``
        prevents pytest-plt from saving a figure for the skipped test.
        """
        if isinstance(boat, ConstantFuelBoat):
            plt.saveas = None
            pytest.skip("constant fuel model: no dependence of power and fuel rate on speed or weather expected")

    @staticmethod
    def add_to_report(ship_report, section, boat_type, fig):
        """
        Add ``fig`` to the pdf report in section ``section``, subsection ``boat_type``, if ``--ship_report`` is given.
        """
        if ship_report is not None:
            ship_report.add(section, boat_type, fig)

    # note added to the figure title if values are normalized
    NORMALIZED_NOTE = "values relative to calm weather at SMCR speed"

    @staticmethod
    def to_plot_units(ship_params):
        """
        Convert power and fuel rate to the units used in the figures.

        :return: power [kW], fuel rate [kg/h]
        :rtype: tuple[numpy.ndarray, numpy.ndarray]
        """
        power = ship_params.get_power().to(u.kiloWatt).value
        fuel_rate = ship_params.get_fuel_rate().to(u.kg / u.hour).value
        return power, fuel_rate

    @staticmethod
    def is_sensible(boat):
        """
        Check whether a ship model must not show absolute values of power and fuel rate. The flag is read from the
        boat object, so it is found no matter whether it is set as class variable or in ``__init__``. Ship models
        without ``is_sensible`` show absolute values.

        :rtype: bool
        """
        return bool(getattr(boat, "is_sensible", False))

    def reference_values(self, boat_factory, speed):
        """
        Power and fuel rate in calm weather at ``speed`` and course 0 deg, used to normalize the values of sensible
        ship models.

        :param speed: boat speed [m/s]
        :type speed: float
        :return: power [kW], fuel rate [kg/h]
        :rtype: tuple[float, float]
        """
        power, fuel_rate = self.to_plot_units(power_sweep(boat_factory(), courses=0., speeds=speed))
        return power[0], fuel_rate[0]

    def to_report_values(self, boat, power, fuel_rate, power_ref, fuel_rate_ref):
        """
        Values and axis labels for the figures: absolute values for ordinary ship models; values relative to
        ``power_ref`` and ``fuel_rate_ref`` for sensible ship models (see ``is_sensible``). Power and fuel rate are
        normalized separately so that also their ratio (specific fuel consumption) is not visible.

        :param power: power [kW]
        :type power: numpy.ndarray
        :param fuel_rate: fuel rate [kg/h]
        :type fuel_rate: numpy.ndarray
        :param power_ref: reference power [kW]
        :type power_ref: float
        :param fuel_rate_ref: reference fuel rate [kg/h]
        :type fuel_rate_ref: float
        :return: power, fuel rate, label of power, label of fuel rate
        :rtype: tuple[numpy.ndarray, numpy.ndarray, str, str]
        """
        if self.is_sensible(boat):
            return power / power_ref, fuel_rate / fuel_rate_ref, "power / reference power", \
                "fuel rate / reference fuel rate"
        return power, fuel_rate, "power [kW]", "fuel rate [kg/h]"

    def title(self, boat, boat_type, text):
        """
        Figure title; mentions the normalization for sensible ship models.

        :rtype: str
        """
        if self.is_sensible(boat):
            text = f"{text} ({self.NORMALIZED_NOTE})"
        return f"{boat_type}: {text}"

    def plot_angular_dependence(self, plt, ship_report, section, boat_factory, ship_config_dict, boat_type, weather_key,
                                weather_values, label, weather_unit, weather_fixed):
        """
        Monitoring plot of power and fuel rate over the ship course for several strengths of wind or waves coming
        from north. Both quantities are drawn as polar plots with north at the top and courses counted clockwise.

        :param section: section of the pdf report the figure is added to
        :type section: str
        :param weather_key: keyword of ``write_synthetic_weather`` that is varied, e.g. ``wind_speed``
        :type weather_key: str
        :param weather_values: values of ``weather_key`` for which a curve is drawn
        :type weather_values: list[float]
        :param label: name of the varied quantity used in the legend
        :type label: str
        :param weather_unit: unit of the varied quantity used in the legend
        :type weather_unit: str
        :param weather_fixed: further keywords of ``write_synthetic_weather`` that are the same for all curves
        :type weather_fixed: dict
        """
        speed = ship_config_dict["BOAT_SMCR_SPEED"]
        boats = [boat_factory(**{weather_key: value}, **weather_fixed) for value in weather_values]
        self.skip_constant_fuel_boat(boats[0], plt)
        power_ref, fuel_rate_ref = self.reference_values(boat_factory, speed)

        fig = plt.figure(figsize=(11, 5))
        ax_power = fig.add_subplot(1, 2, 1, projection="polar")
        ax_fuel = fig.add_subplot(1, 2, 2, projection="polar")

        for value, boat in zip(weather_values, boats):
            power, fuel_rate = self.to_plot_units(power_sweep(boat, courses=self.COURSES, speeds=speed))
            power, fuel_rate, power_label, fuel_rate_label = self.to_report_values(boat, power, fuel_rate, power_ref,
                                                                                   fuel_rate_ref)
            ax_power.plot(np.radians(self.COURSES), power, marker=".", label=f"{label} = {value} {weather_unit}")
            ax_fuel.plot(np.radians(self.COURSES), fuel_rate, marker=".", label=f"{label} = {value} {weather_unit}")

        for ax, title in ((ax_power, power_label), (ax_fuel, fuel_rate_label)):
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.set_title(title)
        ax_fuel.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0))
        fig.suptitle(self.title(boats[0], boat_type,
                                f"{label} from north, boat speed {speed} m/s, course clockwise from north"))
        fig.tight_layout()
        self.add_to_report(ship_report, section, boat_type, fig)

    def test_power_and_fuel_rate_increase_with_speed(self, boat_factory, plt, ship_report, ship_config_dict,
                                                     boat_type):
        """
        Test that power and fuel rate increase strictly monotonically with the boat speed in calm weather.
        Additionally, a figure of power and fuel rate over the boat speed is generated.
        """
        boat = boat_factory()
        self.skip_constant_fuel_boat(boat, plt)

        speeds = ship_config_dict["BOAT_SMCR_SPEED"] * np.linspace(0.5, 1.5, 11)
        power, fuel_rate = self.to_plot_units(power_sweep(boat, courses=0., speeds=speeds))
        power_ref, fuel_rate_ref = self.reference_values(boat_factory, ship_config_dict["BOAT_SMCR_SPEED"])
        power_plot, fuel_rate_plot, power_label, fuel_rate_label = self.to_report_values(boat, power, fuel_rate,
                                                                                         power_ref, fuel_rate_ref)

        fig = plt.figure(figsize=(11, 4.5))
        ax_power = fig.add_subplot(1, 2, 1)
        ax_fuel = fig.add_subplot(1, 2, 2)
        ax_power.plot(speeds, power_plot, marker="o")
        ax_power.set_xlabel("boat speed [m/s]")
        ax_power.set_ylabel(power_label)
        ax_fuel.plot(speeds, fuel_rate_plot, marker="o")
        ax_fuel.set_xlabel("boat speed [m/s]")
        ax_fuel.set_ylabel(fuel_rate_label)
        fig.suptitle(self.title(boat, boat_type, "speed dependence in calm weather"))
        fig.tight_layout()
        self.add_to_report(ship_report, self.SECTION_SPEED, boat_type, fig)
        plt.saveas = f"test_power_and_fuel_rate_increase_with_speed_{boat_type}.png"

        # custom messages: pytest then does not print the (possibly sensible) values if an assertion fails
        assert np.all(np.diff(power) > 0), "power does not increase strictly monotonically with the boat speed"
        assert np.all(np.diff(fuel_rate) > 0), "fuel rate does not increase strictly monotonically with the boat speed"

    def test_to_report_values_normalizes_only_sensible_boats(self):
        """
        Test that power and fuel rate are normalized to the reference values for ship models with
        ``is_sensible = True`` and passed unchanged otherwise. The flag can be set as class variable or in
        ``__init__``.
        """
        class OrdinaryBoat:
            pass

        class NotSensibleBoat:
            is_sensible = False

        class SensibleClassVariableBoat:
            is_sensible = True

        class SensibleInitBoat:
            def __init__(self):
                self.is_sensible = True

        power = np.array([100., 200., 400.])
        fuel_rate = np.array([20., 40., 80.])

        for boat in (OrdinaryBoat(), NotSensibleBoat()):
            p, f, p_label, f_label = self.to_report_values(boat, power, fuel_rate, 200., 40.)
            assert np.array_equal(p, power)
            assert np.array_equal(f, fuel_rate)
            assert p_label == "power [kW]"
            assert f_label == "fuel rate [kg/h]"

        for boat in (SensibleClassVariableBoat(), SensibleInitBoat()):
            p, f, p_label, f_label = self.to_report_values(boat, power, fuel_rate, 200., 40.)
            assert np.allclose(p, [0.5, 1., 2.])
            assert np.allclose(f, [0.5, 1., 2.])
            assert p_label == "power / reference power"
            assert f_label == "fuel rate / reference fuel rate"

    def test_angular_dependence_on_wind_direction(self, boat_factory, plt, ship_report, ship_config_dict, boat_type):
        """
        Test whether the dependence of power and fuel rate on the wind direction is sensible via monitoring plot.
        """
        self.plot_angular_dependence(plt, ship_report, self.SECTION_WIND, boat_factory, ship_config_dict, boat_type,
                                     weather_key="wind_speed", weather_values=[5., 10., 20.], label="wind speed",
                                     weather_unit="m/s", weather_fixed={"wind_dir": 0.})
        plt.saveas = f"test_angular_dependence_on_wind_direction_{boat_type}.png"

    def test_angular_dependence_on_wave_direction(self, boat_factory, plt, ship_report, ship_config_dict, boat_type):
        """
        Test whether the dependence of power and fuel rate on the wave direction is sensible via monitoring plot.
        """
        self.plot_angular_dependence(plt, ship_report, self.SECTION_WAVES, boat_factory, ship_config_dict, boat_type,
                                     weather_key="wave_height", weather_values=[1., 2., 4.], label="wave height",
                                     weather_unit="m", weather_fixed={"wave_dir": 0., "wave_period": 8.})
        plt.saveas = f"test_angular_dependence_on_wave_direction_{boat_type}.png"


class TestShip:
    """
    Tests for ShipParams and ShipConfig.
    """

    def test_shipparams_get_element(self):
        fuel = np.array([1, 2, 3, 4])
        speed = np.array([0.1, 0.2, 0.3, 0.4])
        power = np.array([11, 21, 31, 41])
        rpm = np.array([21, 22, 23, 24])
        rwind = np.array([1.1, 1.2, 1.3, 1.4])
        rcalm = np.array([2.1, 2.2, 2.3, 2.4])
        rwaves = np.array([3.1, 3.2, 3.3, 3.4])
        rshallow = np.array([4.1, 4.2, 4.3, 4.4])
        rroughness = np.array([5.1, 5.2, 5.3, 5.4])
        wave_height = np.array([4.1, 4.2, 4.11, 4.12])
        wave_direction = np.array([4.4, 4.5, 4.41, 4.42])
        wave_period = np.array([4.7, 4.8, 4.71, 4.72])
        u_currents = np.array([.1, 5.2, 5.11, 5.12])
        v_currents = np.array([5.4, 5.5, 5.41, 5.42])
        u_wind_speed = np.array([7.1, 7.2, 7.11, 7.12])
        v_wind_speed = np.array([7.4, 7.5, 7.41, 7.42])
        pressure = np.array([5.7, 5.8, 5.71, 5.72])
        air_temperature = np.array([6.1, 6.2, 6.11, 6.12])
        salinity = np.array([6.4, 6.5, 6.41, 6.42])
        water_temperature = np.array([6.7, 6.8, 6.71, 6.72])
        status = np.array([1, 2, 2, 3])
        message = np.array(['OK', 'OK', 'Error' 'OK'])

        sp = ShipParams(fuel_rate=fuel, power=power, rpm=rpm, speed=speed, r_wind=rwind, r_calm=rcalm, r_waves=rwaves,
                        r_shallow=rshallow, r_roughness=rroughness, wave_height=wave_height,
                        wave_direction=wave_direction, wave_period=wave_period, u_currents=u_currents,
                        v_currents=v_currents, u_wind_speed=u_wind_speed, v_wind_speed=v_wind_speed, pressure=pressure,
                        air_temperature=air_temperature, salinity=salinity, water_temperature=water_temperature,
                        status=status, message=message)
        idx = 2

        (fuel_test, power_test, rpm_test, speed_test, rwind_test, rcalm_test, rwaves_test,
         rshallow_test, rroughness_test, wave_height_test, wave_direction_test, wave_period_test,
         u_currents_test, v_currents_test, u_wind_speed_test, v_wind_speed_test, pressure_test,
         air_temperature_test, salinity_test, water_temperature_test, status_test, message_test) \
            = sp.get_element(idx)

        assert fuel[idx] == fuel_test
        assert speed[idx] == speed_test
        assert power[idx] == power_test
        assert rpm[idx] == rpm_test
        assert rwind[idx] == rwind_test
        assert rcalm[idx] == rcalm_test
        assert rwaves[idx] == rwaves_test
        assert rshallow[idx] == rshallow_test
        assert rroughness[idx] == rroughness_test
        assert wave_height[idx] == wave_height_test
        assert wave_direction[idx] == wave_direction_test
        assert wave_period[idx] == wave_period_test
        assert u_currents[idx] == u_currents_test
        assert v_currents[idx] == v_currents_test
        assert u_wind_speed[idx] == u_wind_speed_test
        assert v_wind_speed[idx] == v_wind_speed_test
        assert pressure[idx] == pressure_test
        assert air_temperature[idx] == air_temperature_test
        assert salinity[idx] == salinity_test
        assert water_temperature[idx] == water_temperature_test
        assert status[idx] == status_test
        assert message[idx] == message_test

    '''
        test whether ShipParams object for single waypoint is correctly returned by ShipParams.get_single_object(idx)
    '''

    def test_shipparams_get_single(self):
        fuel = np.array([1, 2, 3, 4])
        speed = np.array([0.1, 0.2, 0.3, 0.4])
        power = np.array([11, 21, 31, 41])
        rpm = np.array([21, 22, 23, 24])
        rwind = np.array([1.1, 1.2, 1.3, 1.4])
        rcalm = np.array([2.1, 2.2, 2.3, 2.4])
        rwaves = np.array([3.1, 3.2, 3.3, 3.4])
        rshallow = np.array([4.1, 4.2, 4.3, 4.4])
        rroughness = np.array([5.1, 5.2, 5.3, 5.4])
        rroughness = np.array([5.1, 5.2, 5.3, 5.4])
        wave_height = np.array([4.1, 4.2, 4.11, 4.12])
        wave_direction = np.array([4.4, 4.5, 4.41, 4.42])
        wave_period = np.array([4.7, 4.8, 4.71, 4.72])
        u_currents = np.array([.1, 5.2, 5.11, 5.12])
        v_currents = np.array([5.4, 5.5, 5.41, 5.42])
        u_wind_speed = np.array([7.1, 7.2, 7.11, 7.12])
        v_wind_speed = np.array([7.4, 7.5, 7.41, 7.42])
        pressure = np.array([5.7, 5.8, 5.71, 5.72])
        air_temperature = np.array([6.1, 6.2, 6.11, 6.12])
        salinity = np.array([6.4, 6.5, 6.41, 6.42])
        water_temperature = np.array([6.7, 6.8, 6.71, 6.72])
        status = np.array([1, 2, 2, 3])
        message = np.array(['OK', 'OK', 'Error' 'OK'])

        sp = ShipParams(fuel_rate=fuel, power=power, rpm=rpm, speed=speed,
                        r_wind=rwind, r_calm=rcalm, r_waves=rwaves,
                        r_shallow=rshallow, r_roughness=rroughness,
                        wave_height=wave_height,
                        wave_direction=wave_direction, wave_period=wave_period,
                        u_currents=u_currents,
                        v_currents=v_currents, u_wind_speed=u_wind_speed,
                        v_wind_speed=v_wind_speed, pressure=pressure,
                        air_temperature=air_temperature, salinity=salinity,
                        water_temperature=water_temperature,
                        status=status, message=message)

        idx = 2

        sp_test = sp.get_single_object(idx)

        assert sp_test.fuel_rate == fuel[idx]
        assert sp_test.power == power[idx]
        assert sp_test.rpm == rpm[idx]
        assert sp_test.speed == speed[idx]
        assert sp_test.r_calm == rcalm[idx]
        assert sp_test.r_wind == rwind[idx]
        assert sp_test.r_waves == rwaves[idx]
        assert sp_test.r_shallow == rshallow[idx]
        assert sp_test.r_roughness == rroughness[idx]
        assert sp_test.wave_height == wave_height[idx]
        assert sp_test.wave_direction == wave_direction[idx]
        assert sp_test.wave_period == wave_period[idx]
        assert sp_test.u_currents == u_currents[idx]
        assert sp_test.v_currents == v_currents[idx]
        assert sp_test.u_wind_speed == u_wind_speed[idx]
        assert sp_test.v_wind_speed == v_wind_speed[idx]
        assert sp_test.pressure == pressure[idx]
        assert sp_test.air_temperature == air_temperature[idx]
        assert sp_test.salinity == salinity[idx]
        assert sp_test.water_temperature == water_temperature[idx]
        assert sp_test.status == status[idx]
        assert sp_test.message == message[idx]

    def test_valid_ship_config_initialization(self, valid_ship_config):
        """Tests that a valid ship config does not raise an exception."""
        try:
            ShipConfig.assign_config(init_mode='from_dict', config_dict=valid_ship_config)
        except ValueError as e:
            pytest.fail(f"Valid ship config raised an unexpected ValueError: {e}")

    def test_invalid_propulsion_efficiency_raises_error(self, valid_ship_config):
        """Tests that an out-of-range BOAT_PROPULSION_EFFICIENCY raises ValueError."""
        invalid_config = valid_ship_config.copy()
        # This optional variable has a default, so we add it for the test
        invalid_config["BOAT_PROPULSION_EFFICIENCY"] = 1.1  # > 1
        with pytest.raises(WRTConfigError, match="'BOAT_PROPULSION_EFFICIENCY' must be between 0 and 1") as excinfo:
            ShipConfig.assign_config(init_mode='from_dict', config_dict=invalid_config)

        assert excinfo.value.code == WRTErrorCodes.CONFIG_INVALID
