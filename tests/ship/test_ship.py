from datetime import datetime
import os

import numpy as np
import xarray as xr
from astropy import units as u

import pytest
import WeatherRoutingTool.ship.ship as ship_module
from WeatherRoutingTool.ship.ship import ConstantFuelBoat
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.utils.errors import WRTConfigError, WRTErrorCodes

from WeatherRoutingTool.ship.shipparams import ShipParams


class TestShip:
    '''
        test whether single elements of fuel, power, rpm and speed are correctly returned by ShipParams.get_element(idx)
    '''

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
        "BOAT_BREADTH": 20,
        "BOAT_FUEL_RATE": 10,
        "BOAT_HBR": 5,
        "BOAT_LENGTH": 100,
        "BOAT_SMCR_POWER": 5000,
        "BOAT_SPEED": 10,
        "BOAT_SMCR_SPEED": 6,
        "WEATHER_DATA": os.path.join(data_dir, "reduced_testdata_weather.nc")
    }


def test_valid_ship_config_initialization(valid_ship_config):
    """Tests that a valid ship config does not raise an exception."""
    try:
        ShipConfig.assign_config(init_mode='from_dict', config_dict=valid_ship_config)
    except ValueError as e:
        pytest.fail(f"Valid ship config raised an unexpected ValueError: {e}")


def test_invalid_propulsion_efficiency_raises_error(valid_ship_config):
    """Tests that an out-of-range BOAT_PROPULSION_EFFICIENCY raises ValueError."""
    invalid_config = valid_ship_config.copy()
    # This optional variable has a default, so we add it for the test
    invalid_config["BOAT_PROPULSION_EFFICIENCY"] = 1.1  # > 1
    with pytest.raises(WRTConfigError, match="'BOAT_PROPULSION_EFFICIENCY' must be between 0 and 1") as excinfo:
        ShipConfig.assign_config(init_mode='from_dict', config_dict=invalid_config)

    assert excinfo.value.code == WRTErrorCodes.CONFIG_INVALID


def test_get_weather_data_is_reused(valid_ship_config, monkeypatch):
    """Tests that Boat.get_weather_data() opens the weather file once and reuses the loaded dataset."""
    ship_config = ShipConfig.assign_config(init_mode='from_dict', config_dict=valid_ship_config)
    boat = ConstantFuelBoat(ship_config)
    boat.weather_path = valid_ship_config["WEATHER_DATA"]

    open_calls = []
    real_open_dataset = xr.open_dataset

    def counting_open_dataset(*args, **kwargs):
        open_calls.append(args)
        return real_open_dataset(*args, **kwargs)

    monkeypatch.setattr(ship_module.xr, "open_dataset", counting_open_dataset)

    first = boat.get_weather_data()
    second = boat.get_weather_data()
    third = boat.get_weather_data()

    assert isinstance(first, xr.Dataset)
    assert second is first
    assert third is first
    assert len(open_calls) == 1
