import copy
import os
from datetime import datetime
from pathlib import Path

import cartopy.crs as ccrs
import numpy as np
import matplotlib.pyplot as pyplot
import pytest
from astropy import units as u

import WeatherRoutingTool.algorithms.genetic.utils as utils
import WeatherRoutingTool.utils.graphics as graphics
from WeatherRoutingTool.algorithms.genetic import Genetic
from WeatherRoutingTool.utils.errors import GeneticOptimisationError, WRTErrorCodes
from WeatherRoutingTool.algorithms.genetic.crossover import SinglePointCrossover, SpeedCrossover, TwoPointCrossoverSpeed
from WeatherRoutingTool.algorithms.genetic.patcher import PatcherBase, GreatCircleRoutePatcher, IsofuelPatcher, \
    GreatCircleRoutePatcherSingleton, IsofuelPatcherSingleton, PatchFactory
from WeatherRoutingTool.algorithms.genetic.population import IsoFuelPopulation, FromGeojsonPopulation
from WeatherRoutingTool.algorithms.genetic.mutation import RandomPlateauMutation, RouteBlendMutation
from WeatherRoutingTool.algorithms.genetic.repair import ConstraintViolationRepair
from WeatherRoutingTool.constraints.constraints import LandCrossing
from WeatherRoutingTool.ship.ship_config import ShipConfig
from WeatherRoutingTool.utils.maps import Map


def test_isofuelpatcher_singleton(isofuel_single_route_config):
    src = [38.851, 4.066, 7]
    dst = [37.901, 8.348, 7]

    departure_time = datetime(2025, 4, 1, 12, 11)
    pt_one = IsofuelPatcherSingleton(isofuel_single_route_config)
    pt_two = IsofuelPatcherSingleton(isofuel_single_route_config)

    pt_one.patch(src, dst, departure_time)

    assert id(pt_two) == id(pt_one)


def test_isofuelpatcher_no_singleton(isofuel_single_route_config):
    src = [38.851, 4.066, 7]
    dst = [37.901, 8.348, 7]

    departure_time = datetime(2025, 4, 1, 12, 11)
    pt_one = IsofuelPatcher(isofuel_single_route_config)
    pt_two = IsofuelPatcher(isofuel_single_route_config)

    pt_one.patch(src, dst, departure_time)

    assert id(pt_two) != id(pt_one)


def get_dummy_route_input(length='long'):
    route1 = np.array([
        [35.199, 15.490, 10],
        [34.804, 16.759, 10],
        [34.447, 18.381, 10],
        [34.142, 18.763, 10],
        [33.942, 21.080, 10],
        [33.542, 23.024, 10],
        [33.408, 24.389, 10],
        [33.166, 26.300, 10],
        [32.937, 27.859, 10],
        [32.737, 28.859, 10],
    ])
    route2 = np.array([
        [35.199, 16.490, 20],
        [34.804, 17.759, 20],
        [34.447, 19.381, 20],
        [34.142, 19.763, 20],
        [33.942, 22.080, 20],
        [33.542, 23.024, 20],
        [33.408, 24.389, 20],
        [33.166, 25.300, 20],
        [32.937, 26.859, 20],
        [32.737, 27.859, 20],
    ])
    if length == "short":
        route1 = np.delete(route1, -1, 0)
        route2 = np.delete(route2, -1, 0)
        route1 = np.delete(route1, -1, 0)
        route2 = np.delete(route2, -1, 0)

    X = np.array([[route1], [route2]])

    return X


'''
   sanity test for output for genetic.mutation.RandomPlateauMutation.mutate():
   - does the shape of the output route matrix resemble the shape of the input route matrix
   - do the starting and end points of all routes match with the input routes
'''


@pytest.mark.manual
def test_random_plateau_mutation(plt, isofuel_single_route_config, constraint_list):
    isofuel_single_route_config.GENETIC_RANDOM_SEED = 1
    default_map = Map(32., 15, 36, 29)

    mt = RandomPlateauMutation(config=isofuel_single_route_config, constraints_list=constraint_list)
    mt.dist = 1e5
    X = get_dummy_route_input()
    old_route = copy.deepcopy(X)
    new_route = mt._do(None, X, )

    # plot figure with original and mutated routes
    fig, ax = graphics.generate_basemap(
        map_coords=default_map.get_var_tuple(),
        depth=None,
        start=(35.199, 15.490),
        finish=(32.937, 27.859),
        title='',
        show_depth=False,
        show_gcr=False
    )

    old_route_one_lc = graphics.get_route_lc(old_route[0, 0])
    old_route_two_lc = graphics.get_route_lc(old_route[1, 0])
    new_route_one_lc = graphics.get_route_lc(new_route[0, 0])
    new_route_two_lc = graphics.get_route_lc(new_route[1, 0])
    ax.add_collection(old_route_one_lc)
    ax.add_collection(old_route_two_lc)
    ax.add_collection(new_route_one_lc)
    ax.add_collection(new_route_two_lc)

    cbar = fig.colorbar(old_route_one_lc, ax=ax, orientation='vertical', pad=0.15, shrink=0.7)
    cbar.set_label('Geschwindigkeit ($m/s$)')

    pyplot.tight_layout()
    plt.saveas = "test_random_plateau_mutation.png"

    assert old_route.shape == new_route.shape
    for i_route in range(old_route.shape[0]):
        assert np.array_equal(old_route[i_route, 0][-1, :], new_route[i_route, 0][-1, :])
        assert np.array_equal(old_route[i_route, 0][0, :], new_route[i_route, 0][0, :])


'''
    test whether routes are returned as they are by genetic.mutation.RandomPlateauMutation.mutate() if they are too
    short for random plateau mutation
'''


def test_random_plateau_mutation_refusal(isofuel_single_route_config, constraint_list):
    isofuel_single_route_config.GENETIC_RANDOM_SEED = 1

    mt = RandomPlateauMutation(config=isofuel_single_route_config, constraints_list=constraint_list)
    X = get_dummy_route_input(length="short")
    old_route = copy.deepcopy(X)
    new_route = mt._do(None, X, )

    assert np.array_equal(old_route, new_route)


'''
   sanity test for output for genetic.mutation.RouteBlendMutation.mutate():
   - does the shape of the output route matrix resemble the shape of the input route matrix
   - do the starting and end points of all routes match with the input routes
'''


@pytest.mark.manual
def test_bezier_curve_mutation(plt, isofuel_single_route_config, constraint_list):
    isofuel_single_route_config.GENETIC_RANDOM_SEED = 2
    default_map = Map(32., 15, 36, 29)

    mt = RouteBlendMutation(config=isofuel_single_route_config, constraints_list=constraint_list)
    X = get_dummy_route_input()
    old_route = copy.deepcopy(X)
    new_route = mt._do(None, X, )

    # plot figure with original and mutated routes
    fig, ax = graphics.generate_basemap(
        map_coords=default_map.get_var_tuple(),
        depth=None,
        start=(35.199, 15.490),
        finish=(32.737, 28.859),
        title='',
        show_depth=False,
        show_gcr=False
    )

    old_route_one_lc = graphics.get_route_lc(old_route[0, 0])
    old_route_two_lc = graphics.get_route_lc(old_route[1, 0])
    new_route_one_lc = graphics.get_route_lc(new_route[0, 0])
    new_route_two_lc = graphics.get_route_lc(new_route[1, 0])
    ax.add_collection(old_route_one_lc)
    ax.add_collection(old_route_two_lc)
    ax.add_collection(new_route_one_lc)
    ax.add_collection(new_route_two_lc)

    cbar = fig.colorbar(old_route_one_lc, ax=ax, orientation='vertical', pad=0.15, shrink=0.7)
    cbar.set_label('Geschwindigkeit ($m/s$)')

    pyplot.tight_layout()
    plt.saveas = "test_bezier_curve_mutation.png"

    assert old_route.shape == new_route.shape
    for i_route in range(old_route.shape[0]):
        assert np.array_equal(old_route[i_route, 0][-1, :], new_route[i_route, 0][-1, :])
        assert np.array_equal(old_route[i_route, 0][0, :], new_route[i_route, 0][0, :])


'''
    test whether routes are returned as they are by genetic.mutation.RouteBlendMutation.mutate() if they are too
    short for route-blend mutation
'''


def test_bezier_mutation_refusal(isofuel_single_route_config, constraint_list):
    isofuel_single_route_config.GENETIC_RANDOM_SEED = 1

    mt = RouteBlendMutation(config=isofuel_single_route_config, constraints_list=constraint_list)
    mt.min_length = 9
    X = get_dummy_route_input(length="short")
    old_route = copy.deepcopy(X)
    new_route = mt._do(None, X, )

    assert np.array_equal(old_route, new_route)


'''
    test whether configuration parameters relevant for the constraint module are not overwritten by config files for
    IsofuelPatcher
'''


def test_configuration_isofuel_patcher(config_dir, isofuel_single_route_config):
    configpath = os.path.join(config_dir, 'config.isofuel_single_route.json')
    config_ship = ShipConfig.assign_config(Path(configpath))

    pt = IsofuelPatcher(base_config=isofuel_single_route_config)

    # check correct configuration of ship parameters
    assert config_ship.BOAT_DRAUGHT_AFT * u.meter == pt.boat.draught_aft
    assert config_ship.BOAT_DRAUGHT_FORE * u.meter == pt.boat.draught_fore
    assert config_ship.BOAT_UNDER_KEEL_CLEARANCE * u.meter == pt.boat.under_keel_clearance


@pytest.mark.manual
def test_constraint_violation_repair(plt, isofuel_single_route_config, constraint_list):
    isofuel_single_route_config.GENETIC_RANDOM_SEED = 2
    default_map = Map(32., 15, 36, 29)
    patchfn = PatchFactory.get_patcher(
        patch_type="isofuel_singleton",
        config=isofuel_single_route_config,
        application="ConstraintViolationRepair"
    )
    repairfn = ConstraintViolationRepair(isofuel_single_route_config, constraint_list)
    X = get_dummy_route_input()
    old_route = copy.deepcopy(X)
    is_constrained = [False, True, True, True, False, True, True, False, False]
    new_route = repairfn.repair_single_route(X[0, 0], patchfn, is_constrained)

    # plot figure with original and mutated routes
    fig, ax = graphics.generate_basemap(
        map_coords=default_map.get_var_tuple(),
        depth=None,
        start=(35.199, 15.490),
        finish=(32.737, 28.859),
        title='',
        show_depth=False,
        show_gcr=False
    )
    old_route_lc = graphics.get_route_lc(old_route[0, 0])
    new_route_lc = graphics.get_route_lc(new_route)
    ax.add_collection(old_route_lc)
    ax.add_collection(new_route_lc)

    cbar = fig.colorbar(old_route_lc, ax=ax, orientation='vertical', pad=0.15, shrink=0.7)
    cbar.set_label('Geschwindigkeit ($m/s$)')

    pyplot.tight_layout()
    plt.saveas = "test_constraint_violation_repair.png"

    assert np.array_equal(new_route[0], old_route[0, 0][0])
    assert np.array_equal(new_route[-2], old_route[0, 0][-2])
    assert np.array_equal(new_route[-1], old_route[0, 0][-1])


def test_recalculate_speed_for_route(isofuel_single_route_config, constraint_list):
    isofuel_single_route_config.ARRIVAL_TIME = datetime(2025, 4, 2, 11, 11)
    isofuel_single_route_config.DEPARTURE_TIME = datetime(2025, 4, 1, 11, 11)

    pop = IsoFuelPopulation(
        config=isofuel_single_route_config,
        default_route=[35.199, 15.490, 32.737, 28.859],
        constraints_list=constraint_list,
        pop_size=1
    )
    rt = get_dummy_route_input()
    rt = rt[0, 0]
    new_route = copy.deepcopy(rt)
    new_route = pop.recalculate_speed_for_route(new_route)

    dist_to_dest = 1262000 * u.meter
    time_difference = isofuel_single_route_config.ARRIVAL_TIME - isofuel_single_route_config.DEPARTURE_TIME
    bs_approx = dist_to_dest / (time_difference.total_seconds() * u.second)

    assert np.all((new_route[:, 2] - bs_approx.value) < 0.3)


@pytest.mark.skip(reason="Test needs modified route array.")
def test_single_point_crossover(plt, isofuel_single_route_config, constraint_list):
    isofuel_single_route_config.GENETIC_RANDOM_SEED = 2
    default_map = Map(32., 15, 36, 29)
    input_crs = ccrs.PlateCarree()
    departure_time = datetime(2025, 4, 1, 11, 11)

    X = get_dummy_route_input()
    old_route = copy.deepcopy(X)

    sp = SinglePointCrossover(
        config=isofuel_single_route_config,
        constraints_list=constraint_list,
        departure_time=departure_time
    )
    # r1, r2 = sp.crossover(X[0,0], X[1,0])
    X = sp._do(problem=None, X=X)

    # plot figure with original and mutated routes
    fig, ax = graphics.generate_basemap(
        map_coords=default_map.get_var_tuple(),
        depth=None,
        start=(35.199, 15.490),
        finish=(32.737, 28.859),
        title='',
        show_depth=False,
        show_gcr=False
    )

    ax.plot(X[0, 0][:, 1], old_route[0, 0][:, 0], color="green", transform=input_crs, marker='o')
    ax.plot(old_route[0, 0][:, 1], old_route[0, 0][:, 0], color="green", transform=input_crs, marker='o')
    ax.plot(old_route[1, 0][:, 1], old_route[0, 0][:, 0], color="orange", transform=input_crs, marker='o')

    plt.saveas = "test_single_point_crossoverr.png"


def test_speed_crossover(plt, isofuel_single_route_config, constraint_list):
    default_map = Map(32., 15, 36, 29)
    departure_time = datetime(2025, 4, 1, 11, 11)

    X = get_dummy_route_input()

    sp = SpeedCrossover(config=isofuel_single_route_config, departure_time=departure_time,
                        constraints_list=constraint_list)
    o1, o2 = sp.crossover(X[0, 0], X[1, 0])

    # plot figure with original and mutated routes
    fig, ax = graphics.generate_basemap(
        map_coords=default_map.get_var_tuple(),
        depth=None,
        start=(35.199, 15.490),
        finish=(32.737, 28.859),
        title='',
        show_depth=False,
        show_gcr=False
    )
    old_X1_lc = graphics.get_route_lc(X[0, 0])
    old_X2_lc = graphics.get_route_lc(X[1, 0])

    new_X1_lc = graphics.get_route_lc(o1)
    new_X2_lc = graphics.get_route_lc(o2)

    ax.add_collection(old_X1_lc)
    ax.add_collection(old_X2_lc)
    ax.add_collection(new_X1_lc)
    ax.add_collection(new_X2_lc)

    cbar = fig.colorbar(old_X2_lc, ax=ax, orientation='vertical', pad=0.15, shrink=0.7)
    cbar.set_label('Geschwindigkeit ($m/s$)')

    pyplot.tight_layout()
    plt.saveas = "test_speed_crossover.png"


def test_spread_velocity(plt, isofuel_single_route_config, data_dir, constraint_list):
    routepath = Path(data_dir)
    default_map = [32., 15, 36, 29]

    min_boat_speed = 3
    max_boat_speed = 15
    boat_speed = 7
    population_size = 20

    pop = FromGeojsonPopulation(
        config=isofuel_single_route_config,
        default_route=default_map,
        constraints_list=constraint_list,
        pop_size=population_size,
        routes_dir=routepath
    )
    quantiles = pop.spread_velocity(min_boat_speed, max_boat_speed, boat_speed, population_size)

    assert quantiles.shape[0] == population_size
    assert np.min(quantiles) >= min_boat_speed
    assert np.max(quantiles) <= max_boat_speed

    x_dummy = np.full(quantiles.shape, 1)
    fig, ax = pyplot.subplots(figsize=graphics.get_standard('fig_size'))
    marker_quant = dict(
        marker="o",
        markersize=5,
        markerfacecolor="gold",
        markeredgecolor="black", )

    marker_bounds = dict(
        marker="x",
        markersize=7,
        markerfacecolor="blue",
        markeredgecolor="blue", )
    ax.plot(quantiles, x_dummy, **marker_quant, color="none")
    ax.plot([min_boat_speed, max_boat_speed, boat_speed], [1, 1, 1], **marker_bounds, color="none")

    plt.saveas = "test_spread_velocidy.png"


@pytest.mark.parametrize("speed_arr,viol_list", [
    (np.array([1, 2, 3, 4, 5, 6, 7, -99]), []),
    (np.array([1, 4, 3, 4, 8, 7, 6, -99]), [0, 1, 3, 4]),
])
def test_check_speed_dif(speed_arr, viol_list):
    """
    Test whether correct lists is returned from utils.check_speed_dif
    """
    viol_list_test = utils.check_speed_dif(speed_arr, 2)
    assert viol_list_test == viol_list


@pytest.mark.parametrize("speed_arr", [
    (np.array([1., 2., 100000., 4., 5., 6., 1000., -99])),
])
def test_smoothen_speed_rec_error(speed_arr):
    """
    Test whether exception is raised if utils.smoothen_speed_rec function is called too often.
    """
    with pytest.raises(GeneticOptimisationError) as excinfo:
        utils.smoothen_speed(speed_arr, 2)

    assert excinfo.value.code == WRTErrorCodes.GENETIC_OPTIMISATION_FAILED
    assert "Too many calls to utils.smoothen_speed_rec" in str(excinfo.value)


@pytest.mark.parametrize("speed_arr,smooth_res", [
    (np.array([1., 2., 5., 4., 5., 6., 10., -99.]), np.array([1., 2.5, 4., 4., 5., 6.75, 8.6666666, -99.])),
    (np.array([10., 2., 5., 4., 5., 6., 10., -99.]),
     np.array([6.472222, 5.2083333, 4., 4., 5., 6.75, 8.6666666, -99.])),

])
def test_smoothen_speed_success(speed_arr, smooth_res):
    """
    Test whether correct smoothened list is returned from utils.smoothen_speed.
    """
    smooth_arr = utils.smoothen_speed(speed_arr, 2)

    assert np.isclose(smooth_arr, smooth_res).all()


def test_twopoint_crossover_speed(plt, isofuel_single_route_config, constraint_list):
    """
    Test whether TwoPointCrossoverSpeed provides sensible results via monitoring plot.
    """
    default_map = Map(32., 15, 36, 29)
    departure_time = datetime(2025, 4, 1, 11, 11)

    X = get_dummy_route_input()

    sp = TwoPointCrossoverSpeed(config=isofuel_single_route_config, departure_time=departure_time,
                                constraints_list=constraint_list)
    o1, o2 = sp.crossover(X[0, 0], X[1, 0])

    # plot figure with original and mutated routes
    fig, ax = graphics.generate_basemap(
        map_coords=default_map.get_var_tuple(),
        depth=None,
        start=(35.199, 15.490),
        finish=(32.737, 28.859),
        title='',
        show_depth=False,
        show_gcr=False
    )
    old_X1_lc = graphics.get_route_lc(X[0, 0])
    old_X2_lc = graphics.get_route_lc(X[1, 0])

    new_X1_lc = graphics.get_route_lc(o1)
    new_X2_lc = graphics.get_route_lc(o2)

    ax.add_collection(old_X1_lc)
    ax.add_collection(old_X2_lc)
    ax.add_collection(new_X1_lc)
    ax.add_collection(new_X2_lc)

    cbar = fig.colorbar(old_X2_lc, ax=ax, orientation='vertical', pad=0.15, shrink=0.7)
    cbar.set_label('Geschwindigkeit ($m/s$)')

    pyplot.tight_layout()
    plt.saveas = "test_twopoint_crossover_speed.png"


class _RecordingPatcher(PatcherBase):
    """Deterministic patcher stub that records calls and inserts one midpoint per call."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def patch(self, src, dst, departure_time=None):
        self.calls.append((src.copy(), dst.copy(), departure_time))
        mid = np.array([(src[0] + dst[0]) / 2.0, (src[1] + dst[1]) / 2.0, src[2]])
        return np.array([src, mid, dst])


@pytest.mark.parametrize(
    "is_constrained, expected_patch_spans, expected_preserved_indices",
    [
        # Unconstrained: no patcher calls, exact route returned
        ([False, False, False, False], [], [0, 1, 2, 3, 4]),
        # Single interior violation
        ([False, True, False, False], [(1, 2)], [0, 1, 2, 3, 4]),
        # Multi-segment interior violation
        ([False, True, True, False], [(1, 3)], [0, 1, 3, 4]),
        # Leading violation
        ([True, False, False, False], [(0, 1)], [0, 1, 2, 3, 4]),
        # Single trailing violation
        ([False, False, False, True], [(3, 4)], [0, 1, 2, 3, 4]),
        # Multi-segment trailing violation
        ([False, False, True, True], [(2, 4)], [0, 1, 2, 4]),
        # Combined interior and trailing violations
        ([False, True, False, True], [(1, 2), (3, 4)], [0, 1, 2, 3, 4]),
        # All segments constrained
        ([True, True, True, True], [(0, 4)], [0, 4]),
    ],
)
def test_constraint_violation_repair_single_route(
    isofuel_single_route_config,
    constraint_list,
    is_constrained,
    expected_patch_spans,
    expected_preserved_indices,
):
    """Verify trailing, all-constrained, leading, and interior violations are patched without duplicate waypoints."""
    route = np.array([
        [35.0, 15.0, 8.0],
        [35.0, 16.0, 9.0],
        [35.0, 17.0, 10.0],
        [35.0, 18.0, 11.0],
        [35.0, 19.0, -99.0],
    ])
    patcher = _RecordingPatcher()
    repair = ConstraintViolationRepair(isofuel_single_route_config, constraint_list)

    repaired = repair.repair_single_route(route, patcher, is_constrained)

    assert repaired.ndim == 2 and repaired.shape[1] == 3
    assert len(patcher.calls) == len(expected_patch_spans)
    for (src_called, dst_called, dep_time), (src_idx, dst_idx) in zip(patcher.calls, expected_patch_spans):
        assert np.array_equal(src_called, route[src_idx])
        assert np.array_equal(dst_called, route[dst_idx])
        assert dep_time == isofuel_single_route_config.DEPARTURE_TIME

    # Endpoints (including distinct destination speed -99.0) must be preserved exactly
    assert np.array_equal(repaired[0], route[0])
    assert np.array_equal(repaired[-1], route[-1])

    # No consecutive duplicate waypoints anywhere in the repaired route
    for idx in range(repaired.shape[0] - 1):
        assert not np.array_equal(repaired[idx], repaired[idx + 1]), (
            f"Duplicate consecutive waypoint at index {idx}: {repaired[idx]}"
        )

    # Expected length: preserved waypoints + 1 inserted midpoint per patch call
    assert repaired.shape[0] == len(expected_preserved_indices) + len(expected_patch_spans)


def test_constraint_violation_repair_single_segment_all_constrained(isofuel_single_route_config, constraint_list):
    """Verify a 2-waypoint route whose only segment is constrained invokes the patcher cleanly."""
    route = np.array([
        [35.0, 15.0, 10.0],
        [35.0, 18.0, -99.0],
    ])
    patcher = GreatCircleRoutePatcher(dist=50_000.0)
    repair = ConstraintViolationRepair(isofuel_single_route_config, constraint_list)

    repaired = repair.repair_single_route(route, patcher, [True])

    assert repaired.shape[0] > 2
    assert np.array_equal(repaired[0], route[0])
    assert np.array_equal(repaired[-1], route[-1])
    for idx in range(repaired.shape[0] - 1):
        assert not np.array_equal(repaired[idx], repaired[idx + 1])


def test_constraint_violation_repair_trailing_land_crossing(isofuel_single_route_config, constraint_list):
    """Verify a trailing land-crossing violation around Crete is patched to an obstacle-free route."""
    constraint_list.add_neg_constraint(LandCrossing())

    # All waypoints are in open water, while segments 1->2 and 2->3 cross Crete.
    route = np.array([
        [35.5, 22.0, 10.0],
        [35.5, 23.0, 10.0],
        [35.4, 24.5, 10.0],
        [34.8, 25.0, 10.0],
    ])
    constrained = utils.get_constraints_array(route, constraint_list)
    assert list(constrained) == [False, True, True]

    class _CreteDetourPatcher(PatcherBase):
        def __init__(self):
            super().__init__()
            self.calls = []

        def patch(self, src, dst, departure_time=None):
            self.calls.append((src.copy(), dst.copy(), departure_time))
            return np.array([
                src,
                [35.0, 23.0, src[2]],
                [34.6, 23.5, src[2]],
                dst,
            ])

    patcher = _CreteDetourPatcher()
    repair = ConstraintViolationRepair(isofuel_single_route_config, constraint_list)
    repaired = repair.repair_single_route(route, patcher, constrained)

    assert len(patcher.calls) == 1
    assert np.array_equal(patcher.calls[0][0], route[1])
    assert np.array_equal(patcher.calls[0][1], route[-1])
    assert not any(utils.get_constraints_array(repaired, constraint_list))
    for idx in range(repaired.shape[0] - 1):
        assert not np.array_equal(repaired[idx], repaired[idx + 1])
