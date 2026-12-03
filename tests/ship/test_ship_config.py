import json
import os
import pytest
from pathlib import Path
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.utils.errors import WRTConfigError, WRTErrorCodes

mandatory_fields = [
    'BOAT_BREADTH',
    'BOAT_FUEL_RATE',
    'BOAT_HBR',
    'BOAT_LENGTH',
    'BOAT_SMCR_POWER',
    'WEATHER_DATA'
]


def test_mandatory_fields_present():
    model_fields = ShipConfig.model_fields.keys()

    for field in mandatory_fields:
        assert field in model_fields, f"Field '{field}' not found in ConfigModel"


def test_assign_config_from_json(config_dir):
    config_path = os.path.join(config_dir, 'config.tests.json')
    config = ShipConfig.assign_config(path=config_path, init_mode="from_file")

    assert isinstance(config, ShipConfig)


def test_invalid_propulsion_efficiency_raises_error(config_dir):
    config_path = Path(os.path.join(config_dir, "config.tests.json"))
    config_data = None
    with config_path.open("r") as f:
        config_data = json.load(f)
    config_data["BOAT_PROPULSION_EFFICIENCY"] = 1.1  # > 1
    with pytest.raises(WRTConfigError) as excinfo:
        ShipConfig.assign_config(init_mode="from_dict", config_dict=config_data)

    assert excinfo.value.code == WRTErrorCodes.CONFIG_INVALID
    assert "'BOAT_PROPULSION_EFFICIENCY' must be between 0 and 1" in str(excinfo.value)
