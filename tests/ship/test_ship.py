from datetime import datetime
import os

import numpy as np
import xarray as xr
from astropy import units as u

import pytest
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.utils.errors import WRTConfigError, WRTErrorCodes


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
