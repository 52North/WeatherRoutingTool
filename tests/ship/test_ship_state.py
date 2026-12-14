import copy
import pickle

import numpy as np
import pytest
from astropy import units as u

from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.ship.output_catalogue import OutputSpec, output_catalogue, output_name_to_spec, resolve_outputs
from WeatherRoutingTool.ship.ship import ConstantFuelBoat
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.ship.ship_state import ShipState
from WeatherRoutingTool.utils.errors import WRTConfigError, WRTFuelConsumptionError


def test_output_catalogue():
    catalogue = output_catalogue()
    assert catalogue['power'].unit == u.W
    assert catalogue['power'].output_name == 'engine_power'
    assert catalogue['power'].output_unit == u.kW
    assert output_name_to_spec()['fuel_consumption'].name == 'fuel_rate'
    # every output with a unit can be converted to its output unit
    for spec in catalogue.values():
        if spec.unit is not None:
            assert spec.unit.is_equivalent(spec.output_unit)


def test_resolve_outputs():
    r_ice = OutputSpec(name='r_ice', unit=u.N, output_name='ice_resistance')
    specs = resolve_outputs(['fuel_rate', 'speed', r_ice])
    assert specs['r_ice'] is r_ice
    assert specs['fuel_rate'] is output_catalogue()['fuel_rate']
    with pytest.raises(WRTConfigError):
        resolve_outputs(['fuel_rate', 'unknown'])
    with pytest.raises(WRTConfigError):
        resolve_outputs([OutputSpec(name='power', unit=u.W)])  # catalogue outputs are declared by name


@pytest.mark.parametrize('spec', [
    OutputSpec(name='r_ice', unit=u.N, output_name='engine_power'),  # output name of a catalogue entry
    OutputSpec(name='engine_power', unit=u.W),  # name equals the output name of a catalogue entry
    OutputSpec(name='r_ice', unit=u.m, output_name='sea_surface_wave_significant_height'),  # environment variable
    OutputSpec(name='time', kind='str'),  # property of every point
])
def test_model_specific_output_name_clash(spec):
    with pytest.raises(WRTConfigError, match='already used in route files'):
        resolve_outputs(['fuel_rate', spec])


def test_model_specific_outputs_clash_with_each_other():
    with pytest.raises(WRTConfigError, match='already used in route files'):
        resolve_outputs([OutputSpec(name='r_ice', unit=u.N, output_name='ice'),
                         OutputSpec(name='r_ice_2', unit=u.N, output_name='ice')])


def _constant_fuel_config():
    return ShipConfig.assign_config(init_mode='from_dict', config_dict={
        "BOAT_BREADTH": 20, "BOAT_FUEL_RATE": 0.5, "BOAT_HBR": 5, "BOAT_LENGTH": 100, "BOAT_SMCR_POWER": 5000,
        "BOAT_SPEED": 6, "BOAT_SMCR_SPEED": 6, "BOAT_FUEL_TYPE": "MGO"})


class _SpeedOnlyBoat(ConstantFuelBoat):
    """Consumption model without fuel rate."""

    def provided_outputs(self):
        return ['speed']


def test_require_outputs():
    ConstantFuelBoat(_constant_fuel_config()).require_outputs(['fuel_rate'], 'the isofuel algorithm')
    with pytest.raises(WRTConfigError, match="The isofuel algorithm needs the outputs fuel_rate.*_SpeedOnlyBoat"):
        _SpeedOnlyBoat(_constant_fuel_config()).require_outputs(['fuel_rate'], 'the isofuel algorithm')


def test_check_outputs():
    specs = resolve_outputs(['fuel_rate', 'speed', 'power'])
    result = ShipState({
        'fuel_rate': np.array([3.6]) * u.tonne / u.hour,
        'speed': np.array([6.]) * u.m / u.s,
        'power': np.array([2.]) * u.kW,
    })
    result.check_outputs(specs, 'model')
    assert result['fuel_rate'].unit == u.kg / u.s
    np.testing.assert_allclose(result['fuel_rate'].value, [1.])
    assert result['power'].unit == u.W
    assert result.get('status') is None and result.get('message') is None

    with pytest.raises(WRTFuelConsumptionError, match='power'):
        ShipState({'fuel_rate': result['fuel_rate'], 'speed': result['speed']}).check_outputs(specs, 'model')
    with pytest.raises(WRTFuelConsumptionError, match='rpm'):
        ShipState({'fuel_rate': result['fuel_rate'], 'speed': result['speed'], 'power': result['power'],
                   'rpm': np.array([1.]) / u.min}).check_outputs(specs, 'model')
    with pytest.raises(WRTFuelConsumptionError, match='unit'):
        ShipState({'fuel_rate': result['fuel_rate'], 'speed': result['speed'],
                   'power': np.array([1.]) * u.N}).check_outputs(specs, 'model')


def test_constant_fuel_boat():
    boat = ConstantFuelBoat(_constant_fuel_config())
    speed = np.full(3, 6.) * u.m / u.s
    result = boat.get_ship_parameters(np.zeros(3) * u.degree, np.zeros(3), np.zeros(3), np.zeros(3), speed,
                                      EnvironmentAlongRoute())
    assert set(result.names()) == {'fuel_rate', 'speed'}
    np.testing.assert_allclose(result['fuel_rate'].value, 0.5)
    np.testing.assert_allclose(result['speed'].value, 6.)
    assert result.fuel_type == 'MGO'


def test_output_references():
    catalogue = output_catalogue()
    assert catalogue['r_waves'].references == {'ittc_symbol': 'R_AW'}
    assert catalogue['rpm'].references['signalk_path'] == 'propulsion.*.revolutions'
    assert catalogue['fuel_rate'].references == {}
    # specs are copied with the boat, e.g. by the genetic algorithm
    assert copy.deepcopy(catalogue['rpm']) == catalogue['rpm']
    assert pickle.loads(pickle.dumps(catalogue['rpm'])).references == catalogue['rpm'].references
    # references are informative and do not affect equality
    assert OutputSpec('x', u.N, references={'ittc_symbol': 'R'}) == OutputSpec('x', u.N)


@pytest.mark.parametrize('given, expected', [('MGO', 'MGO'), ('lng', 'LNG'), ('lpg propane', 'LPG_PROPANE')])
def test_fuel_type(given, expected):
    config = ShipConfig.assign_config(init_mode='from_dict', config_dict={
        "BOAT_BREADTH": 20, "BOAT_FUEL_RATE": 0.5, "BOAT_HBR": 5, "BOAT_LENGTH": 100, "BOAT_SMCR_POWER": 5000,
        "BOAT_SMCR_SPEED": 6, "BOAT_FUEL_TYPE": given})
    assert config.BOAT_FUEL_TYPE == expected


def test_unknown_fuel_type():
    with pytest.raises(WRTConfigError, match='BOAT_FUEL_TYPE'):
        ShipConfig.assign_config(init_mode='from_dict', config_dict={
            "BOAT_BREADTH": 20, "BOAT_FUEL_RATE": 0.5, "BOAT_HBR": 5, "BOAT_LENGTH": 100, "BOAT_SMCR_POWER": 5000,
            "BOAT_SMCR_SPEED": 6, "BOAT_FUEL_TYPE": "diesel"})
