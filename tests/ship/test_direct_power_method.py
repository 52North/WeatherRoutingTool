import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from astropy import units as u

import WeatherRoutingTool.utils.graphics as graphics

from WeatherRoutingTool.environmental_data.environment_along_route import EnvironmentAlongRoute
from WeatherRoutingTool.ship.direct_power_boat import DirectPowerBoat
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.utils.errors import WRTConfigError, WRTErrorCodes, WRTInternalError

have_maripower = False

try:
    import mariPower
    from tests.test_maripower_tanker import TestMariPowerTanker

    have_maripower = True
except ModuleNotFoundError:
    pass  # maripower installation is optional


class TestDPM:
    '''
        DIRECT POWER METHOD: check whether class variables (speed, eta_prop, power_at_sp, overload_factor) are set as
        expected and correct power and corresponding unit are returned
    '''

    @pytest.mark.parametrize("DeltaR,speed,design_power", [(5000, 6, 6502000 * 0.75)])
    def test_get_power_for_direct_power_method(self, DeltaR, speed, design_power, direct_power_boat):
        P = DeltaR * speed / 0.63 + design_power

        Ptest = direct_power_boat.get_power(5000 * u.N)
        assert P == Ptest.value
        assert 'W' == Ptest.unit

    '''
        DIRECT POWER METHOD: check whether relative angle between wind direction and course of the ship is correctly
        calculated from u_wind and v_wind
    '''

    def test_get_wind_dir(self, direct_power_boat):
        wind_dir = np.array([30, 120, 210, 300]) * u.degree
        absv = 20
        courses = np.array([10, 10, 20, 20]) * u.degree
        rel_wind_dir = np.array([20, 110, 170, 70]) * u.degree

        v_wind = -absv * np.cos(np.radians(wind_dir)) * u.meter / u.second
        u_wind = -absv * np.sin(np.radians(wind_dir)) * u.meter / u.second

        true_wind_dir = direct_power_boat.get_wind_dir(u_wind, v_wind)
        true_wind_dir = direct_power_boat.get_relative_wind_dir(courses, true_wind_dir)

        assert np.all((rel_wind_dir - true_wind_dir) < 0.0001 * u.degree)

    '''
        DIRECT POWER METHOD: check whether apparent wind speed and direction are correctly calculated for single
        values of wind speed and wind dir
    '''

    def test_get_apparent_wind(self, direct_power_boat):
        wind_dir = np.array([0, 45, 90, 135, 180]) * u.degree
        wind_speed = np.array([10, 10, 10, 10, 10]) * u.meter / u.second
        wind_speed_test = np.array([16, 14.86112, 11.66190, 7.15173, 4]) * u.meter / u.second
        wind_dir_test = np.array([0, 28.41, 59.04, 98.606, 180]) * u.degree

        wind_result = direct_power_boat.get_apparent_wind(wind_speed, wind_dir)

        for i in range(0, 4):
            assert abs(wind_result['app_wind_speed'][i] - wind_speed_test[i]) < 0.01 * u.meter / u.second
            assert abs(wind_result['app_wind_angle'][i] - wind_dir_test[i]) < 0.01 * u.degree

    '''
        DIRECT POWER METHOD: check whether apparent wind speed and direction look fine on polar plot
    '''

    @pytest.mark.manual
    def test_get_apparent_wind_polar_plot(self, direct_power_boat):
        wind_dir = np.linspace(0, 180, 19) * u.degree
        wind_speed = np.full(19, 10) * u.meter / u.second

        wind_result = direct_power_boat.get_apparent_wind(wind_speed, wind_dir)

        fig, axes = plt.subplots(subplot_kw={'projection': 'polar'})
        axes.plot(np.radians(wind_dir), wind_speed, label="true wind")
        axes.plot(np.radians(wind_result['app_wind_angle']), wind_result['app_wind_speed'], label="apparent wind")
        axes.plot(np.radians(wind_result['app_wind_angle']), wind_speed, label="apparent wind dir, fixed speed")
        axes.legend(loc="upper right")
        axes.set_title("Wind direction", va='bottom')
        plt.show()

    '''
        DIRECT POWER METHOD: check whether ship geometry is approximated correctly if only mandatory parameters
        are supplied
    '''

    def test_calculate_geometry_simple_method(self, direct_power_boat):
        direct_power_boat.load_data()

        hbr = 30 * u.meter
        breadth = 32 * u.meter
        length = 180 * u.meter
        ls1 = 0.2 * length
        ls2 = 0.3 * length
        hs1 = 0.2 * hbr
        hs2 = 0.1 * hbr
        bs1 = 0.9 * breadth
        cmc = -0.035 * length
        hc = 10 * u.meter
        Axv = 940.8 * u.meter * u.meter
        Ayv = 4248 * u.meter * u.meter
        Aod = 378 * u.meter * u.meter

        assert direct_power_boat.hbr == hbr
        assert direct_power_boat.breadth == breadth
        assert direct_power_boat.length == length
        assert direct_power_boat.ls1 == ls1
        assert direct_power_boat.ls2 == ls2
        assert direct_power_boat.bs1 == bs1
        assert direct_power_boat.hs1 == hs1
        assert direct_power_boat.hs2 == hs2
        assert direct_power_boat.cmc == cmc
        assert direct_power_boat.hc == hc
        assert direct_power_boat.Axv == Axv
        assert direct_power_boat.Ayv == Ayv
        assert direct_power_boat.Aod == Aod

    '''
        DIRECT POWER METHOD: check whether ship geometry parameters are set correctly if manual values are supplied
    '''

    def test_calculate_geometry_manual_method(self, direct_power_boat_manual):
        direct_power_boat_manual.load_data()

        hbr = 30 * u.meter
        breadth = 32 * u.meter
        length = 180 * u.meter
        ls1 = 0.2 * length
        ls2 = 0.3 * length
        hs1 = 0.2 * hbr
        hs2 = 0.1 * hbr
        bs1 = 0.9 * breadth
        cmc = 8.1 * u.meter
        hc = 7.06 * u.meter
        Axv = 716 * u.meter * u.meter
        Ayv = 1910 * u.meter * u.meter
        Aod = 529 * u.meter * u.meter

        assert direct_power_boat_manual.hbr == hbr
        assert direct_power_boat_manual.breadth == breadth
        assert direct_power_boat_manual.length == length
        assert direct_power_boat_manual.ls1 == ls1
        assert direct_power_boat_manual.ls2 == ls2
        assert direct_power_boat_manual.bs1 == bs1
        assert direct_power_boat_manual.hs1 == hs1
        assert direct_power_boat_manual.hs2 == hs2
        assert direct_power_boat_manual.cmc == cmc
        assert direct_power_boat_manual.hc == hc
        assert direct_power_boat_manual.Axv == Axv
        assert direct_power_boat_manual.Ayv == Ayv
        assert direct_power_boat_manual.Aod == Aod

    '''
        DIRECT POWER METHOD: check for reasonable behaviour of wind coefficient C_AA
    '''

    @pytest.mark.manual
    def test_wind_coeff(self, direct_power_boat_manual):
        u_wind_speed = np.full(19, 0) * u.meter / u.second
        v_wind_speed = np.full(19, -10) * u.meter / u.second

        courses = np.linspace(0, 180, 19) * u.degree

        r_wind = direct_power_boat_manual.get_wind_resistance(u_wind_speed, v_wind_speed, courses)

        with plt.rc_context({'text.usetex': True}):
            fig, ax = plt.subplots(figsize=(12, 8), dpi=96)
            ax.plot(courses, r_wind["wind_coeff"], color=graphics.get_colour(0), label='CAA')
            ax.set_xlabel('angle of attack (degrees)')
            ax.set_ylabel(r'$C_{AA}$')
            plt.show()

    '''
        DIRECT POWER METHOD: check for reasonable behaviour of wind resistance on polar plot
    '''

    @pytest.mark.manual
    def test_wind_resistance(self, direct_power_boat_manual):
        u_wind_speed = np.full(19, 0) * u.meter / u.second
        v_wind_speed = np.full(19, -10) * u.meter / u.second

        courses = np.linspace(0, 180, 19)
        courses_rad = np.radians(courses)
        courses = courses * u.degree

        r_wind = direct_power_boat_manual.get_wind_resistance(u_wind_speed, v_wind_speed, courses)

        fig, axes = plt.subplots(1, 2, subplot_kw={'projection': 'polar'})

        axes[0].plot(courses_rad, r_wind['r_wind'])
        axes[0].legend()
        for ax in axes.flatten():
            ax.set_rlabel_position(-22.5)  # Move radial labels away from plotted line
            ax.set_theta_zero_location("S")
            ax.grid(True)
        axes[1].plot(courses_rad, r_wind['r_wind'])
        axes[0].set_title("Power", va='bottom')
        axes[1].set_title("Wind resistence", va='top')

        plt.show()

    def test_dpm_via_dict_config(self):
        config = {
            'BOAT_BREADTH': 32,
            'BOAT_FUEL_RATE': 167,
            'BOAT_HBR': 30,
            'BOAT_LENGTH': 180,
            'BOAT_SMCR_POWER': 6500,
            'BOAT_SMCR_SPEED': 6,
            'BOAT_SPEED': 6,
            'WEATHER_DATA': "abc"
        }

        ship_config = ShipConfig.assign_config(init_mode="from_dict", config_dict=config)
        pol = DirectPowerBoat(ship_config)
        pol.load_data()

        hbr = 30 * u.meter
        breadth = 32 * u.meter
        length = 180 * u.meter
        ls1 = 0.2 * length
        ls2 = 0.3 * length
        hs1 = 0.2 * hbr
        hs2 = 0.1 * hbr
        bs1 = 0.9 * breadth
        cmc = -0.035 * length
        hc = 10 * u.meter
        Axv = 940.8 * u.meter * u.meter
        Ayv = 4248 * u.meter * u.meter
        Aod = 378 * u.meter * u.meter

        assert pol.hbr == hbr
        assert pol.breadth == breadth
        assert pol.length == length
        assert pol.ls1 == ls1
        assert pol.ls2 == ls2
        assert pol.bs1 == bs1
        assert pol.hs1 == hs1
        assert pol.hs2 == hs2
        assert pol.cmc == cmc
        assert pol.hc == hc
        assert pol.Axv == Axv
        assert pol.Ayv == Ayv
        assert pol.Aod == Aod

    def test_validate_parameters(self, direct_power_boat):
        """
        Test that the validate_parameters method directly identifies and raises an error for dummy values (-99).
        """
        # Create a boat object with dummy values
        pol = direct_power_boat
        pol.Axv = -99 * u.meter * u.meter
        pol.hs1 = -99 * u.meter

        with pytest.raises(WRTInternalError) as excinfo:
            pol.validate_parameters()

        assert excinfo.value.code == WRTErrorCodes.INTERNAL
        assert "dummy values (-99)" in str(excinfo.value)
        assert "Axv" in str(excinfo.value)

    def test_valid_parameters(self):
        """
        Test that valid parameters pass validation.
        """
        config = {
            "BOAT_TYPE": "direct_power_method",
            "BOAT_BREADTH": 32,
            "BOAT_FUEL_RATE": 167,
            "BOAT_HBR": 30,
            "BOAT_LENGTH": 180,
            "BOAT_SMCR_POWER": 6502,
            "BOAT_SMCR_SPEED": 6,
            "BOAT_SPEED": 6,
            "WEATHER_DATA": "/path/to/data",
            "BOAT_HS1": 6.0,
            "BOAT_LS1": 36.0,
            "BOAT_HS2": 3.0,
            "BOAT_LS2": 54.0,
            "BOAT_CMC": -6.3,
            "BOAT_BS1": 28.8,
            "BOAT_HC": 10.0
        }

        try:
            ship_config = ShipConfig.assign_config(init_mode="from_dict", config_dict=config)
            pol = DirectPowerBoat(ship_config)
            pol.load_data()
            # If we get here, the test passes
            assert True
        except ValueError:
            # If we get here, there was an unexpected ValueError
            assert False, "Valid parameters should not raise ValueError"

    '''
        check whether values of weather data are correctly read from file
    '''

    def test_get_ship_parameters_with_sampled_weather(self, data_dir, direct_power_boat):
        # dummy weather file
        print('DATA_DIR: ', data_dir)
        weather_data = xr.open_dataset(os.path.join(data_dir, 'tests_weather_data.nc'))
        # git print(f'time: {weather_data["time"].min()} - {weather_data["time"].max()}')
        # print(f'lat: {weather_data["latitude"].min().to_numpy()} - {weather_data["latitude"].max().to_numpy()}')
        # print(f'lon: {weather_data["longitude"].min().to_numpy()} - {weather_data["longitude"].max().to_numpy()}')

        time_single = datetime.strptime('2025-04-01T09:00:00', '%Y-%m-%dT%H:%M:%S')

        # courses test file
        courses_test = np.array([0, 180, 0, 180, 180, 0]) * u.degree
        lat_test = np.array([38.3, 38.3, 38.6, 39.6, 39.9, 39.9])
        lon_test = np.array([13.3, 13.3, 13.6, 14., 14.9, 13.9])
        time_test = np.array([time_single, time_single, time_single, time_single, time_single, time_single])
        speed = np.full(6, 6) * u.meter / u.second

        ship_env = direct_power_boat.env.sample(direct_power_boat.required_environment(), lat_test, lon_test,
                                                time_test)
        ship_state = direct_power_boat.get_ship_parameters(courses_test, lat_test, lon_test, time_test, speed,
                                                           ship_env)
        assert set(ship_state.names()) == {'fuel_rate', 'speed', 'power', 'r_wind'}
        assert np.all(np.isfinite(ship_state['fuel_rate']))

        def expected(source_name, i, **sel):
            # missing values stay NaN (no fill value)
            values = weather_data[source_name].sel(latitude=lat_test[i], longitude=lon_test[i], time=time_test[i],
                                                   method='nearest', drop=False)
            if sel:
                values = values.sel(**sel, method='nearest', drop=False)
            return float(values.to_numpy())

        # (canonical name, source name, selection, conversion to the catalogue unit, tolerance)
        checks = [
            ('sea_surface_wave_from_direction', 'VMDR', {}, 1., 0.0001),
            ('sea_surface_wave_significant_height', 'VHM0', {}, 1., 0.0001),
            ('sea_surface_wave_period_at_variance_spectral_density_maximum', 'VTPK', {}, 1., 0.0001),
            ('northward_wind', 'v-component_of_wind_height_above_ground', {'height_above_ground': 10}, 1., 0.00001),
            ('eastward_wind', 'u-component_of_wind_height_above_ground', {'height_above_ground': 10}, 1., 0.00001),
            ('eastward_sea_water_velocity', 'utotal', {'depth': 0.5}, 1., 0.00001),
            ('northward_sea_water_velocity', 'vtotal', {'depth': 0.5}, 1., 0.00001),
            ('air_pressure_at_mean_sea_level', 'Pressure_reduced_to_MSL_msl', {}, 1., 0.01),
            ('sea_water_temperature', 'thetao', {'depth': 0.5}, 1., 0.00001),
            ('sea_water_salinity', 'so', {'depth': 0.5}, 0.001, 0.00001),
        ]
        # the values of all variables of the weather file are read correctly
        env = direct_power_boat.env.sample([check[0] for check in checks] + ['surface_temperature'],
                                           lat_test, lon_test, time_test)
        for name in ship_env.names():
            np.testing.assert_array_equal(ship_env[name], env[name])
        for name, source_name, sel, factor, tolerance in checks:
            expected_values = np.array([expected(source_name, i, **sel) for i in range(6)]) * factor
            np.testing.assert_allclose(env[name].value, expected_values, rtol=0, atol=tolerance, err_msg=name)

        expected_air_temp = np.array([expected('Temperature_surface', i) for i in range(6)]) - 273.15
        np.testing.assert_allclose(env['surface_temperature'].value, expected_air_temp, rtol=0, atol=0.0001)

    def test_missing_wind_is_treated_as_calm(self, direct_power_boat):
        """Missing wind values (NaN) give no added wind resistance instead of a NaN fuel rate."""
        courses = np.array([0, 90]) * u.degree
        env = EnvironmentAlongRoute({
            'eastward_wind': np.array([np.nan, 0.]) * u.meter / u.second,
            'northward_wind': np.array([np.nan, 0.]) * u.meter / u.second,
            'sea_surface_wave_significant_height': np.zeros(2) * u.meter,
            'sea_surface_wave_from_direction': np.zeros(2) * u.degree,
            'sea_surface_wave_period_at_variance_spectral_density_maximum': np.zeros(2) * u.second,
        })
        resistances = direct_power_boat.evaluate_resistance(env, courses)
        assert np.all(np.isfinite(resistances['r_wind']))
        assert resistances['r_wind'][0] == resistances['r_wind'][1]
