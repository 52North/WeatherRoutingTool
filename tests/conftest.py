import os
from pathlib import Path

from WeatherRoutingTool.algorithms.isobased import IsoBased
from WeatherRoutingTool.algorithms.isofuel import IsoFuel
from WeatherRoutingTool.config import Config
from WeatherRoutingTool.constraints.constraints import ConstraintPars, ConstraintsList
from WeatherRoutingTool.environmental_data.catalogue import variable_catalogue
from WeatherRoutingTool.environmental_data.providers import FileProvider
from WeatherRoutingTool.environmental_data.service import EnvironmentalDataService
from WeatherRoutingTool.ship.direct_power_boat import DirectPowerBoat
from WeatherRoutingTool.ship.ship_config import ShipConfig

import pytest

# all weather variables of the catalogue (time-dependent), as contained in the test weather files
WEATHER_VARIABLES = [name for name, spec in variable_catalogue().items() if 'time' in spec.dims]


@pytest.fixture(scope="session")
def data_dir():
    """
    Path to the directory with the test data (``tests/data``).

    :return: absolute path to ``tests/data``
    :rtype: pathlib.Path
    """
    dirname = os.path.dirname(__file__)
    DATA_DIR = os.path.join(dirname, "data")
    return DATA_DIR


@pytest.fixture(scope="session")
def config_dir():
    """
    Path to the directory with the config files (``tests/configs``).

    :return: absolute path to ``tests/configs``
    :rtype: pathlib.Path
    """
    dirname = os.path.dirname(__file__)
    CONFIG_DIR = os.path.join(dirname, "configs")
    return CONFIG_DIR


@pytest.fixture(scope="session")
def weather_service(data_dir):
    """
    Environmental data service with the test weather data (``tests_weather_data.nc``), set up with all weather variables
    of the catalogue (``WEATHER_VARIABLES``).

    :return: environmental data service
    :rtype: EnvironmentalDataService
    """
    env = EnvironmentalDataService(FileProvider(os.path.join(data_dir, 'tests_weather_data.nc')))
    env.request(WEATHER_VARIABLES, 'tests')
    env.setup()
    return env


def pytest_addoption(parser):
    parser.addoption("--config_dir", action="store")
    parser.addoption("--model_name", action="store")
    parser.addoption("--model_path", action="store")
    parser.addoption("--model_type", action="store")
    parser.addoption("--results_dir", action="store")
    parser.addoption("--update-golden", action="store_true", default=False,
                     help="(re)write the golden files of the regression tests from the current run")


@pytest.fixture()
def constraint_list():
    """
    Generate typical constraint list object.

    :return: constraint list
    :rtype: ConstraintsList
    """
    pars = ConstraintPars()
    pars.resolution = 1. / 10

    constraint_list = ConstraintsList(pars)
    return constraint_list


@pytest.fixture()
def isofuel_single_route_config(config_dir):
    """
    Generate the configuration from ``config.isofuel_single_route.json``.

    A new object is created for every test, so tests can modify it freely.

    :return: configuration
    :rtype: Config
    """
    configpath = os.path.join(config_dir, 'config.isofuel_single_route.json')
    return Config.assign_config(Path(configpath))


@pytest.fixture()
def direct_power_boat(config_dir, data_dir, weather_service):
    """
    Generate typical direct power ship object.

    :return: direct power ship
    :rtype: DirectPowerShip
    """
    configpath = os.path.join(config_dir, 'config.tests_simpleship.json')

    shipconfig = ShipConfig.assign_config(path=configpath)
    pol = DirectPowerBoat(shipconfig)
    pol.set_environment(weather_service)
    pol.courses_path = os.path.join(data_dir, 'CoursesRoute.nc')
    pol.depth_path = os.path.join(data_dir, 'tests_depth_data.nc')
    pol.load_data()
    return pol


@pytest.fixture()
def direct_power_boat_manual(config_dir, data_dir, weather_service):
    """
    Fixture for generating a DirectPowerBoat with test weather, courses and depth data using manual configuration.

    :param config_dir: path to config files (``tests/configs``)
    :type config_dir: str
    :param data_dir: path to test data (``tests/data``)
    :type data_dir: str
    :return: dummy DirectPowerBoat
    :rtype: DirectPowerBoat
    """

    configpath = os.path.join(config_dir, 'config.tests_manualship.json')

    shipconfig = ShipConfig.assign_config(path=configpath)
    pol = DirectPowerBoat(shipconfig)
    pol.set_environment(weather_service)
    pol.courses_path = os.path.join(data_dir, 'CoursesRoute.nc')
    pol.depth_path = os.path.join(data_dir, 'tests_depth_data.nc')
    pol.load_data()
    return pol


@pytest.fixture()
def isobased_algorithm(config_dir):
    configpath = os.path.join(config_dir, 'config.tests.json')
    config = Config.assign_config(configpath)

    ra = IsoBased(config)
    return ra


@pytest.fixture()
def isofuel_algorithm(config_dir):
    configpath = os.path.join(config_dir, 'config.tests.json')
    config = Config.assign_config(configpath)

    ra = IsoFuel(config)
    return ra
