import json
from pathlib import Path

import pytest

from WeatherRoutingTool.config import Config
from WeatherRoutingTool.constraints.constraints import WaterDepth
from WeatherRoutingTool.routing_setup import setup_routing
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.utils.errors import WRTAPIError


def _setup(config_dir, environmental_data, constraints):
    config_path = Path(config_dir) / "config.tests.json"
    config_data = json.loads(config_path.read_text())
    config_data["ENVIRONMENTAL_DATA"] = environmental_data
    config_data["CONSTRAINTS_LIST"] = constraints
    config = Config.assign_config(init_mode="from_dict", config_dict=config_data)
    return setup_routing(config, ShipConfig.assign_config(path=config_path))


def test_setup_with_weather_and_depth(config_dir):
    """With depth data, the water depth constraint is created and requests the depth from the service."""
    env, _, water_depth, constraints = _setup(config_dir, {
        "provider": "file", "weather": "tests/data/tests_weather_data.nc", "depth": "tests/data/tests_depth_data.nc"},
        ["land_crossing_global_land_mask", "water_depth", "in_time"])
    assert isinstance(water_depth, WaterDepth)
    assert WaterDepth.DEPTH_VARIABLE in env.requested_variables
    assert any(type(c).__name__ == 'StayInTime' for c in constraints.negative_constraints_continuous)


def test_setup_without_depth_data(config_dir):
    """Without depth data, no water depth constraint is created; requesting it in the constraints list fails."""
    weather_only = {"provider": "file", "weather": "tests/data/tests_weather_data.nc"}
    env, _, water_depth, _ = _setup(config_dir, weather_only, ["land_crossing_global_land_mask"])
    assert water_depth is None
    assert WaterDepth.DEPTH_VARIABLE not in env.requested_variables

    with pytest.raises(WRTAPIError, match='depth data'):
        _setup(config_dir, weather_only, ["land_crossing_global_land_mask", "water_depth"])


def test_setup_without_weather_data(config_dir, caplog):
    """Without weather data, the constraint 'in_time' is ignored with a warning."""
    depth_only = {"provider": "file", "depth": "tests/data/tests_depth_data.nc"}
    with caplog.at_level('WARNING', logger='WRT'):
        _, _, _, constraints = _setup(config_dir, depth_only, ["land_crossing_global_land_mask", "in_time"])
    assert "Ignoring constraint 'in_time'" in caplog.text
    assert not any(type(c).__name__ == 'StayInTime' for c in constraints.negative_constraints_continuous)


@pytest.mark.parametrize("constraints,warnings", [
    (["land_crossing_global_land_mask"], ["without the constraint 'on_map'", "without the constraint 'in_time'"]),
    (["land_crossing_global_land_mask", "on_map"], ["without the constraint 'in_time'"]),
    (["land_crossing_global_land_mask", "on_map", "in_time"], []),
])
def test_setup_warns_about_missing_bounds(config_dir, caplog, constraints, warnings):
    """With environmental data, missing 'on_map' and (for weather data) 'in_time' constraints are warned about."""
    data = {"provider": "file", "weather": "tests/data/tests_weather_data.nc"}
    with caplog.at_level('WARNING', logger='WRT'):
        _setup(config_dir, data, constraints)
    for text in ("without the constraint 'on_map'", "without the constraint 'in_time'"):
        assert (text in caplog.text) == (text in warnings)


def test_setup_warns_about_on_map_only_for_depth_data(config_dir, caplog):
    """With depth data only, the warning about 'in_time' is not given (there is no time range)."""
    with caplog.at_level('WARNING', logger='WRT'):
        _setup(config_dir, {"provider": "file", "depth": "tests/data/tests_depth_data.nc"},
               ["land_crossing_global_land_mask"])
    assert "without the constraint 'on_map'" in caplog.text
    assert "without the constraint 'in_time'" not in caplog.text
