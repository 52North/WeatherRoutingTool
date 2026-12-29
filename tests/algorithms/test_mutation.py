import copy

import numpy as np
import pytest

from WeatherRoutingTool.algorithms.genetic.mutation import (
    RandomPercentageChangeSpeedMutation,
    RandomPlateauMutation,
    RandomWalkMutation,
)
from WeatherRoutingTool.constraints.constraints import ConstraintPars, ConstraintsList, LandCrossing


@pytest.mark.parametrize("route_length", [40, 41])  # one even and one uneven route length
def test_variable_plateau_size(route_length, isofuel_single_route_config, constraint_list):
    """
    Test genetic.mutation.RandomPlateauMutation.variable_plateau_size():

    - plateau_size and 2 * plateau_slope add up to a value smaller than route_length / 2
    - plateau_size is always uneven

    The function draws the plateau dimensions randomly, so it is called repeatedly (with a fixed seed) to make sure
    the properties hold for many random draws.
    """
    isofuel_single_route_config.GENETIC_RANDOM_SEED = 1

    mt = RandomPlateauMutation(config=isofuel_single_route_config, constraints_list=constraint_list)

    for _ in range(100):
        mt.variable_plateau_size(route_length)

        assert mt.plateau_size + 2 * mt.plateau_slope - 2 < np.floor(0.9 * route_length)
        assert mt.plateau_size % 2 == 1
        assert isinstance(mt.plateau_size, int)
        assert isinstance(mt.plateau_slope, int)


def test_random_walk_mutation_preserves_input(isofuel_single_route_config, constraint_list):
    """Verify RandomWalkMutation.mutate() does not modify its input route in place."""
    isofuel_single_route_config.GENETIC_RANDOM_SEED = 1
    mt = RandomWalkMutation(config=isofuel_single_route_config, constraints_list=constraint_list, n_updates=1)

    rt = np.array([
        [35.0, 15.0, 10.0],
        [35.5, 15.5, 10.0],
        [36.0, 16.0, -99.0],
    ], dtype=float)
    rt_orig = copy.deepcopy(rt)

    mutated = mt.mutate(None, rt)

    assert np.array_equal(rt, rt_orig)
    assert mutated is not rt
    assert not np.array_equal(mutated, rt_orig)
    mutated[0, 0] = 0.0
    assert np.array_equal(rt, rt_orig)


def test_random_percentage_change_speed_mutation_preserves_input(isofuel_single_route_config, constraint_list):
    """Verify RandomPercentageChangeSpeedMutation.mutate() does not modify its input route in place."""
    isofuel_single_route_config.GENETIC_RANDOM_SEED = 1
    mt = RandomPercentageChangeSpeedMutation(
        config=isofuel_single_route_config,
        constraints_list=constraint_list,
        n_updates=2,
    )

    rt = np.array([
        [35.0, 15.0, 5.0],
        [35.5, 15.5, 5.0],
        [36.0, 16.0, -99.0],
    ], dtype=float)
    rt_orig = copy.deepcopy(rt)

    mutated = mt.mutate(None, rt)

    assert np.array_equal(rt, rt_orig)
    assert mutated is not rt
    assert not np.array_equal(mutated, rt_orig)
    mutated[0, 2] = 99.0
    assert np.array_equal(rt, rt_orig)


def test_rejected_mutation_preserves_parent(isofuel_single_route_config):
    """Verify MutationConstraintRejection._do() leaves parent unchanged when a candidate is rejected."""
    isofuel_single_route_config.GENETIC_RANDOM_SEED = 1
    isofuel_single_route_config.GENETIC_REPAIR_TYPE = ["no_repair"]

    cl = ConstraintsList(ConstraintPars())
    cl.add_neg_constraint(LandCrossing())

    mt = RandomWalkMutation(
        config=isofuel_single_route_config,
        constraints_list=cl,
        gcr_dist=1e6,
        n_updates=1,
    )

    # Middle point is on land in Europe, so the mutated candidate violates LandCrossing and is rejected
    rt = np.array([
        [35.0, 15.0, 10.0],
        [50.0, 10.0, 10.0],
        [36.0, 16.0, -99.0],
    ], dtype=float)
    rt_orig = copy.deepcopy(rt)
    X = np.empty((1, 1), dtype=object)
    X[0, 0] = rt

    result = mt._do(None, X)

    assert mt.nof_mutation_tries == 1
    assert mt.nof_mutation_success == 0
    assert np.array_equal(result[0, 0], rt_orig)
    assert np.array_equal(rt, rt_orig)


def test_accepted_mutation_replaces_population_member(isofuel_single_route_config):
    """Verify MutationConstraintRejection._do() replaces the population member when accepted."""
    isofuel_single_route_config.GENETIC_RANDOM_SEED = 1
    isofuel_single_route_config.GENETIC_REPAIR_TYPE = ["no_repair"]

    cl = ConstraintsList(ConstraintPars())
    cl.add_neg_constraint(LandCrossing())

    mt = RandomWalkMutation(
        config=isofuel_single_route_config,
        constraints_list=cl,
        gcr_dist=1e4,
        n_updates=1,
    )

    # Open-water route in the Mediterranean so the small random walk remains feasible
    rt = np.array([
        [35.0, 17.0, 10.0],
        [35.0, 18.0, 10.0],
        [35.0, 19.0, 10.0],
        [35.0, 20.0, -99.0],
    ], dtype=float)
    rt_orig = copy.deepcopy(rt)
    X = np.empty((1, 1), dtype=object)
    X[0, 0] = rt

    result = mt._do(None, X)

    assert mt.nof_mutation_tries == 1
    assert mt.nof_mutation_success == 1
    assert not np.array_equal(result[0, 0], rt_orig)
    assert np.array_equal(rt, rt_orig)
