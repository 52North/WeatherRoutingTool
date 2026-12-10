import json
import logging
import shutil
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


@pytest.fixture(scope="module")
def genetic_regression_run(tmp_path_factory, config_dir):
    """
    Run a small, deterministic (fixed GENETIC_RANDOM_SEED) genetic-algorithm optimisation once per module.

    The run uses the Mediterranean test fixtures (tests/data/tests_weather_data.nc, tests_depth_data.nc) and is
    shared by all regression tests of this module, so the (slow) routing is executed only once. Output is written to
    a temporary directory so the run leaves nothing behind in the repository.

    :return: directory of the run, path of the route file and the normalised log
    :rtype: dict
    """
    tmp_path = tmp_path_factory.mktemp("genetic_regression")
    config_path = Path(config_dir) / "config.regression.json"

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

    # Read the log now, before RouteParams.from_file() in the tests adds its own
    # "Reading N coordinate pairs from file" INFO records to the same file.
    print('tmp_path: ', tmp_path)
    actual_log = _normalize_log(log_path.read_text(), tmp_path)
    (tmp_path / "actual_log.txt").write_text(actual_log)

    route_path = tmp_path / "min_fuel_route.json"
    assert route_path.exists(), "genetic algorithm did not produce a route file"
    return {'dir': tmp_path, 'route_path': route_path, 'log': actual_log}


@pytest.mark.regression
def test_genetic_algorithm_regression(genetic_regression_run, data_dir):
    """
    End-to-end regression test for the genetic routing algorithm against the legacy golden files.

    Compares the route and log output of ``genetic_regression_run`` against the golden files in the GeoJSON format
    from before the ShipState refactoring (regression_min_fuel_route.json, regression_log.txt). This exercises the
    full pipeline (population, crossover, mutation, repair, fuel/power model, constraints) end-to-end, rather than
    each part in isolation, so it catches regressions that unit tests would miss.
    """
    golden_route_path = Path(data_dir) / "regression_min_fuel_route.json"
    golden_log_path = Path(data_dir) / "regression_log.txt"

    actual_route = RouteParams.from_file(genetic_regression_run['route_path'])
    expected_route = _read_golden_route(golden_route_path)
    _assert_routes_match(actual_route, expected_route)

    expected_log = golden_log_path.read_text()
    assert genetic_regression_run['log'] == expected_log


# Golden files in the current GeoJSON format (ShipState / EnvironmentAlongRoute). Regenerate them with
#   pytest tests/test_regression.py -m regression --update-golden
GOLDEN_GENETIC_ROUTE = "regression_genetic_route.json"
GOLDEN_GENETIC_LOG = "regression_genetic_log.txt"


def _assert_quantity_tables_match(actual, expected, label, rtol=1e-4, atol=1e-6):
    """Compare all entries of two QuantityTables; numbers with tolerances, everything else exactly."""
    assert set(actual.names()) == set(expected.names()), label
    assert actual.meta == expected.meta, label
    for name, expected_values in expected.items():
        actual_values = actual[name]
        err_msg = f'{label}: {name}'
        if isinstance(expected_values, u.Quantity):
            assert isinstance(actual_values, u.Quantity), err_msg
            np.testing.assert_allclose(actual_values.to_value(expected_values.unit), expected_values.value,
                                       rtol=rtol, atol=atol, equal_nan=True, err_msg=err_msg)
        elif np.asarray(expected_values).dtype.kind in 'fc':
            np.testing.assert_allclose(actual_values, expected_values, rtol=rtol, atol=atol, equal_nan=True,
                                       err_msg=err_msg)
        else:
            np.testing.assert_array_equal(actual_values, expected_values, err_msg=err_msg)


def _assert_route_params_match(actual: RouteParams, expected: RouteParams):
    """Compare two routes read with RouteParams.from_file: coordinates, times, ship state and environment."""
    assert actual.count == expected.count
    np.testing.assert_allclose(actual.start, expected.start, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(actual.finish, expected.finish, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(actual.lats_per_step, expected.lats_per_step, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(actual.lons_per_step, expected.lons_per_step, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(actual.starttime_per_step, expected.starttime_per_step)
    assert actual.time == expected.time
    np.testing.assert_allclose(actual.dists_per_step.to_value(u.m), expected.dists_per_step.to_value(u.m),
                               rtol=1e-6, atol=1e-3)
    _assert_quantity_tables_match(actual.ship_state_per_step, expected.ship_state_per_step, 'ship state')
    _assert_quantity_tables_match(actual.environment_per_step, expected.environment_per_step, 'environment')


@pytest.mark.regression
def test_genetic_algorithm_regression_current_format(genetic_regression_run, data_dir, request):
    """
    End-to-end regression test for the genetic routing algorithm against golden files in the current GeoJSON format.

    Both routes are read with ``RouteParams.from_file``, so all entries of the ship state and of the environmental
    values along the route are compared (with tolerances), in addition to the coordinates, times and the log output.
    With ``--update-golden`` the golden files are (re)written from the current run and the test is skipped.
    """
    golden_route_path = Path(data_dir) / GOLDEN_GENETIC_ROUTE
    golden_log_path = Path(data_dir) / GOLDEN_GENETIC_LOG

    if request.config.getoption("--update-golden"):
        shutil.copyfile(genetic_regression_run['route_path'], golden_route_path)
        golden_log_path.write_text(genetic_regression_run['log'])
        pytest.skip(f"golden files written: {golden_route_path}, {golden_log_path}")

    actual_route = RouteParams.from_file(genetic_regression_run['route_path'])
    expected_route = RouteParams.from_file(golden_route_path)
    _assert_route_params_match(actual_route, expected_route)

    assert genetic_regression_run['log'] == golden_log_path.read_text()
