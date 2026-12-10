# ToDo: regenerate the golden files (regression_min_fuel_route.json, regression_log.txt) in the new GeoJSON format.
#  Then read both routes with RouteParams.from_file and let _assert_routes_match compare two RouteParams objects
#  (expected.count, expected.start, expected.lats_per_step, ... instead of the dict keys) and all entries of
#  ship_state_per_step and environment_per_step with tolerances; remove _read_golden_route and GOLDEN_SHIP_STATE.
import json
import logging
import re
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u

from WeatherRoutingTool.config import Config, set_up_logging
from WeatherRoutingTool.execute_routing import execute_routing
from WeatherRoutingTool.routeparams import RouteParams
from WeatherRoutingTool.ship.ship_config import ShipConfig

TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}", re.MULTILINE)
DURATION_RE = re.compile(r"Time after minimisation: [0-9.]+")


def _normalize_log(text, route_path):
    """
    Strip everything from the log that is expected to differ between two
    otherwise-identical runs (timestamps, the tmp_path used for this run, and
    the wall-clock optimisation duration) so only behaviourally relevant log
    content is compared. A raw byte-for-byte diff of a timestamped log with an
    absolute tmp path baked in would make this test permanently flaky.
    """
    text = TIMESTAMP_RE.sub("", text)
    text = text.replace(str(route_path), "<ROUTE_PATH>")
    text = DURATION_RE.sub("Time after minimisation: <duration>", text)
    return text


# Golden route files use the GeoJSON format from before the ShipState refactoring. The mapping of the old property
# names (and units) to the ship state exists only here.
GOLDEN_SHIP_STATE = {
    # old property name: (internal name, unit in golden file)
    'fuel_consumption': ('fuel_rate', u.tonne / u.hour),
    'engine_power': ('power', u.kW),
    'speed': ('speed', u.meter / u.second),
}


def _read_golden_route(path):
    """Read coordinates and ship states (without the destination) from a golden route file in the old format."""
    features = json.loads(Path(path).read_text())['features']
    route = {
        'count': len(features) - 1,  # same convention as RouteParams.from_file
        'lats': np.array([f['geometry']['coordinates'][1] for f in features]),
        'lons': np.array([f['geometry']['coordinates'][0] for f in features]),
    }
    for old_name, (name, unit) in GOLDEN_SHIP_STATE.items():
        route[name] = np.array([f['properties'][old_name]['value'] for f in features[:-1]]) * unit
    return route


def _assert_routes_match(actual: RouteParams, expected: dict):
    assert actual.count == expected['count']
    assert actual.start == (expected['lats'][0], expected['lons'][0])
    assert actual.finish == (expected['lats'][-1], expected['lons'][-1])

    np.testing.assert_allclose(actual.lats_per_step, expected['lats'], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(actual.lons_per_step, expected['lons'], rtol=1e-6, atol=1e-6)

    actual_sr = actual.ship_state_per_step
    for name, atol in (('fuel_rate', 1e-6), ('power', 1e-3), ('speed', 1e-3)):
        unit = expected[name].unit
        np.testing.assert_allclose(actual_sr[name].to_value(unit), expected[name].value, rtol=1e-4, atol=atol,
                                   err_msg=name)


@pytest.mark.regression
def test_genetic_algorithm_regression(tmp_path, config_dir, data_dir):
    """
    End-to-end regression test for the genetic routing algorithm.

    Runs a small, deterministic (fixed GENETIC_RANDOM_SEED) genetic-algorithm
    optimisation against the existing Mediterranean test fixtures
    (tests/data/tests_weather_data.nc, tests_depth_data.nc) and compares the
    resulting route and log output against checked-in golden files. This
    exercises the full pipeline (population, crossover, mutation, repair,
    fuel/power model, constraints) end-to-end, rather than each part in
    isolation, so it catches regressions that unit tests would miss.

    Output is written to pytest's tmp_path so the run leaves nothing behind
    in the repository.
    """
    config_path = Path(config_dir) / "config.regression.json"
    golden_route_path = Path(data_dir) / "regression_min_fuel_route.json"
    golden_log_path = Path(data_dir) / "regression_log.txt"

    config = Config.assign_config(config_path)
    config.ROUTE_PATH = tmp_path
    ship_config = ShipConfig.assign_config(config_path)

    log_path = tmp_path / "info.log"
    set_up_logging(info_log_file=str(log_path))
    # set_up_logging() relies on logging.basicConfig() to raise the effective
    # level of the root logger (and via inheritance, 'WRT') to INFO. Under
    # pytest the root logger already has a handler (pytest's own log
    # capture), so basicConfig() is a no-op and INFO records are silently
    # dropped. Set the root level explicitly instead of the 'WRT' logger's
    # own level, so that WeatherRoutingTool.algorithms.genetic.patcher's
    # "quiet mode" (which temporarily raises the *root* logger's level to
    # ERROR while running nested Isofuel sub-routes for population sampling
    # and repair) still works the same way it does outside of pytest.
    logging.getLogger().setLevel(logging.INFO)

    execute_routing(config, ship_config)

    # Read the log now, before RouteParams.from_file() below adds its own
    # "Reading N coordinate pairs from file" INFO records to the same file.

    print('tmp_path: ', tmp_path)
    actual_log = _normalize_log(log_path.read_text(), tmp_path)
    (tmp_path / "actual_log.txt").write_text(actual_log)

    actual_route_path = tmp_path / "min_fuel_route.json"
    assert actual_route_path.exists(), "genetic algorithm did not produce a route file"

    actual_route = RouteParams.from_file(actual_route_path)
    expected_route = _read_golden_route(golden_route_path)
    _assert_routes_match(actual_route, expected_route)

    expected_log = golden_log_path.read_text()
    assert actual_log == expected_log
