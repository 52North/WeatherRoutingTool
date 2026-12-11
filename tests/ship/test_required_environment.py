import os
from datetime import datetime, timedelta

import numpy as np
import pytest
from astropy import units as u

from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.environmental_data.providers import FileProvider
from WeatherRoutingTool.environmental_data.service import EnvironmentalDataService
from WeatherRoutingTool.routeparams import RouteParams
from WeatherRoutingTool.ship.direct_power_boat import DirectPowerBoat
from WeatherRoutingTool.ship.ship import Boat, ConstantFuelBoat
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.ship.ship_state import ShipState
from WeatherRoutingTool.utils.errors import WRTInternalError

DIRECT_POWER_VARIABLES = {
    'eastward_wind',
    'northward_wind',
    'sea_surface_wave_significant_height',
    'sea_surface_wave_from_direction',
    'sea_surface_wave_period_at_variance_spectral_density_maximum',
}

LATS = np.array([54.3, 54.5])
LONS = np.array([13.3, 13.5])
TIMES = np.array([datetime(2023, 7, 20, 12), datetime(2023, 7, 20, 15)])


@pytest.fixture()
def service(data_dir):
    """Environmental data service with the test weather and depth data that is not set up yet."""
    return EnvironmentalDataService(FileProvider(os.path.join(data_dir, 'tests_weather_data.nc'),
                                                 os.path.join(data_dir, 'tests_depth_data.nc')))


@pytest.fixture()
def direct_power_ship_config(config_dir):
    return ShipConfig.assign_config(path=os.path.join(config_dir, 'config.tests_simpleship.json'))


@pytest.fixture()
def constant_fuel_ship_config():
    return ShipConfig.assign_config(init_mode='from_dict', config_dict={
        "BOAT_BREADTH": 20, "BOAT_FUEL_RATE": 0.5, "BOAT_HBR": 5, "BOAT_LENGTH": 100, "BOAT_SMCR_POWER": 5000,
        "BOAT_SPEED": 6, "BOAT_SMCR_SPEED": 6, "BOAT_FUEL_TYPE": "MGO"})


def test_required_environment_is_abstract():
    """A consumption model has to declare the environmental variables it needs."""

    class _WithoutDeclaration(Boat):
        def provided_outputs(self):
            return ['speed']

        def get_ship_parameters(self, courses, lats, lons, time, speed, unique_coords=False):
            raise NotImplementedError()

    with pytest.raises(TypeError, match='required_environment'):
        _WithoutDeclaration(None)


def test_direct_power_boat_requests_only_its_variables(service, direct_power_ship_config):
    """Only the variables declared by the consumption model are requested from the service."""
    boat = DirectPowerBoat(direct_power_ship_config)
    boat.set_environment(service)
    assert set(service.requested_variables) == DIRECT_POWER_VARIABLES


def test_constant_fuel_boat_requests_nothing(service, constant_fuel_ship_config):
    ConstantFuelBoat(constant_fuel_ship_config).set_environment(service)
    assert service.requested_variables == []


def test_evaluate_weather_returns_only_the_variables_of_the_model(service, direct_power_ship_config):
    """
    The consumption model only samples its own variables, not those requested by other modules (here a constraint),
    to keep the evaluation of the fuel consumption fast.
    """
    boat = DirectPowerBoat(direct_power_ship_config)
    boat.set_environment(service)
    service.request(['sea_floor_depth'], 'constraint WaterDepth')
    service.setup()

    env = boat.evaluate_weather(LATS, LONS, TIMES)
    assert set(env.names()) == DIRECT_POWER_VARIABLES


def _route(environment=None):
    lats = np.append(LATS, 54.7)
    lons = np.append(LONS, 13.7)
    times = np.append(TIMES, datetime(2023, 7, 20, 18))
    ship_state = ShipState({'speed': np.full(2, 6.) * u.m / u.s})
    return RouteParams(count=1, start=(lats[0], lons[0]), finish=(lats[-1], lons[-1]), gcr=None, route_type='test',
                       time=timedelta(hours=6), lats_per_step=lats, lons_per_step=lons,
                       course_per_step=np.zeros(2) * u.degree, dists_per_step=np.ones(2) * u.m,
                       starttime_per_step=times, ship_state_per_step=ship_state, environment_per_step=environment)


def test_route_complete_environment(service, direct_power_ship_config):
    """
    For the route output, the variables of the routing run that the consumption model did not sample are added; the
    values of the consumption model are kept.
    """
    boat = DirectPowerBoat(direct_power_ship_config)
    boat.set_environment(service)
    service.request(['sea_floor_depth'], 'constraint WaterDepth')
    service.setup()

    environment = boat.evaluate_weather(LATS, LONS, TIMES)
    route = _route(environment=environment)
    route.complete_environment(service)
    assert set(route.environment_per_step.names()) == DIRECT_POWER_VARIABLES | {'sea_floor_depth'}
    for name in DIRECT_POWER_VARIABLES:
        assert route.environment_per_step[name] is environment[name]
    expected_depth = service.sample(['sea_floor_depth'], LATS, LONS)['sea_floor_depth']
    np.testing.assert_array_equal(route.environment_per_step['sea_floor_depth'], expected_depth)
    assert set(environment.names()) == DIRECT_POWER_VARIABLES  # the table of the consumption model is unchanged


def test_route_complete_empty_environment(service):
    """A route without environmental values (model without own variables) gets all variables of the run."""
    service.request(['eastward_wind', 'sea_floor_depth'], 'test')
    service.setup()
    route = _route()
    route.complete_environment(service)
    assert set(route.environment_per_step.names()) == {'eastward_wind', 'sea_floor_depth'}
    assert route.environment_per_step.shape == (2,)


def test_route_complete_environment_checks_length(service):
    """Environmental values that do not have one value per step do not belong to the route."""
    service.request(['eastward_wind', 'sea_floor_depth'], 'test')
    service.setup()
    route = _route(environment=EnvironmentAlongRoute({'eastward_wind': np.ones(3) * u.m / u.s}))
    with pytest.raises(WRTInternalError, match=r"shape \(3,\), expected one value per step \(2,\)"):
        route.complete_environment(service)


def test_route_complete_environment_without_missing_variables():
    """Without missing variables, the environmental values of the route are kept."""
    service = EnvironmentalDataService(None)
    service.setup()
    environment = EnvironmentAlongRoute({'eastward_wind': np.ones(2) * u.m / u.s})
    route = _route(environment=environment)
    route.complete_environment(service)
    assert route.environment_per_step is environment


def test_constant_fuel_boat_returns_no_environment(service, constant_fuel_ship_config):
    """A model without own variables returns no environmental values, even if other modules requested some."""
    boat = ConstantFuelBoat(constant_fuel_ship_config)
    boat.set_environment(service)
    service.request(['sea_floor_depth'], 'constraint WaterDepth')
    service.setup()

    ship_state, env = boat.get_ship_parameters(np.zeros(2) * u.deg, LATS, LONS, TIMES, np.full(2, 6.) * u.m / u.s)
    assert list(env.names()) == []
    assert ship_state['fuel_rate'].shape == (2,)


def test_constant_fuel_boat_without_environment(constant_fuel_ship_config):
    """Without environmental data service, a model without own variables returns no environmental values."""
    boat = ConstantFuelBoat(constant_fuel_ship_config)
    _, env = boat.get_ship_parameters(np.zeros(2) * u.deg, LATS, LONS, TIMES, np.full(2, 6.) * u.m / u.s)
    assert list(env.names()) == []
