import os
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from pymoo.core.result import Result

from WeatherRoutingTool.algorithms.genetic import Genetic
from WeatherRoutingTool.algorithms.genetic.mcdm import PymoosASF, RMethod
from WeatherRoutingTool.config import Config
from WeatherRoutingTool.ship.shipparams import ShipParams


@pytest.mark.parametrize("obj_fuel,obj_time", [(1, 1), (1, 2), (2, 1)])
def test_weight_determination_for_solution_selection(plt, obj_fuel, obj_time):
    fuel_weight = np.random.rand(1, 10000) * 0.1
    time_weight = np.random.rand(1, 10000) * 0.1

    objective_dict = {
        "fuel_consumption": obj_fuel,
        "arrival_time": obj_time,
    }
    mcdm = RMethod(objective_dict)
    composite_weight = mcdm.get_composite_weight(
        sol_weight_list=[time_weight, fuel_weight],
        obj_weight_list=[obj_time, obj_fuel]
    )

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Plot the scatter points
    ax.set_xlim(fuel_weight.max(), fuel_weight.min())
    ax.scatter(fuel_weight, time_weight, composite_weight, c=composite_weight, cmap='viridis', marker='o', s=40,
               alpha=0.6, edgecolors='w')

    # Set labels and title
    ax.set_title('3D Scatter Plot of Point Selections')
    ax.set_xlabel('fuel weight')
    ax.set_ylabel('time weight')
    ax.set_zlabel('composite weight')

    plt.saveas = f"test_composite_weight_fuel{obj_fuel}_time{obj_time}.png"


@pytest.mark.parametrize("rank,out", [
    (1, 1.),
    (2, 0.666666),
    (3, 0.545454),
    (4, 0.48),
])
def test_get_rank_sum(rank, out):
    objective_dict = {
        "fuel_consumption": 1,
        "arrival_time": 1,
    }
    mcdm = RMethod(objective_dict)
    res = mcdm.get_rank_sum(rank)
    assert np.isclose(res, out)


@pytest.mark.parametrize("rank,n_parts,out", [
    (4, 4, 0.48 / 2.69212),
    (50, 50, 0.2222614 / 15.287014),
    (1.5, 4, 0.309545),
])
def test_get_weigth_from_rank(rank, out, n_parts):
    objective_dict = {
        "fuel_consumption": 1,
        "arrival_time": 1,
    }
    rank_arr = np.array([rank])
    mcdm = RMethod(objective_dict)
    res = mcdm.get_weigths_from_rankarr(rank_arr, n_parts)
    assert np.isclose(res, out)


def get_asf_test_solutions():
    """
    Provide non-dominated solutions for testing PymoosASF and the index of their best compromise.

    The columns are the objective values for arrival time and fuel consumption. For equal objective weights, the
    solution at index 1 is the best compromise; the other solutions are the best for one objective and the worst for
    the other one.
    """
    solutions = np.array([
        [0.001, 52000.],
        [0.2, 47000.],
        [0.9, 45000.],
    ])
    best_index = 1
    return solutions, best_index


def test_asf_best_compromise_without_filtering():
    """
    Test whether PymoosASF returns the best compromise if no solution is filtered.
    """
    objective_dict = {"arrival_time": 1.5, "fuel_consumption": 1.5}
    solutions, best_index = get_asf_test_solutions()

    mcdm = PymoosASF(objective_dict)
    best_index_test = mcdm.get_best_compromise(solutions)

    assert best_index_test == best_index
    assert mcdm.get_filtered_best_index() == best_index
    assert mcdm.get_filtered_solutions().shape == solutions.shape


@pytest.mark.parametrize("penalised_indices", [[0], [1], [2], [3], [0, 0], [0, 1], [1, 3], [0, 1, 2, 3]])
def test_asf_best_compromise_with_filtering(penalised_indices):
    """
    Test whether the index returned by PymoosASF refers to the provided solutions if solutions are filtered.

    Solutions with the penalty value of 1000 for the arrival-time objective are inserted in front of the solutions
    at ``penalised_indices``. They have the lowest fuel consumption, as it is the case for non-dominated solutions.
    The index for the filtered solutions has to refer to the same solution; this index is used for plotting.
    """
    objective_dict = {"arrival_time": 1.5, "fuel_consumption": 1.5}
    solutions_valid, best_index_valid = get_asf_test_solutions()
    best_solution = solutions_valid[best_index_valid]
    penalised_solution = np.array([1000., 40000.])
    solutions = np.insert(solutions_valid, penalised_indices, penalised_solution, axis=0)

    ideal = solutions_valid.min(axis=0)
    nadir = solutions_valid.max(axis=0)
    best_solution_normalised = (best_solution - ideal) / (nadir - ideal)

    mcdm = PymoosASF(objective_dict)
    best_index_test = mcdm.get_best_compromise(solutions)
    filtered_solutions = mcdm.get_filtered_solutions()
    filtered_best_index = mcdm.get_filtered_best_index()

    assert np.array_equal(solutions[best_index_test], best_solution)
    assert filtered_best_index == best_index_valid
    assert filtered_solutions.shape == solutions_valid.shape
    assert np.allclose(filtered_solutions[filtered_best_index], best_solution_normalised)


def test_asf_best_compromise_single_objective():
    """
    Test whether PymoosASF returns the minimum and does not filter solutions for a single objective.
    """
    solutions = np.array([52000., 45000., 47000.])

    mcdm = PymoosASF({"fuel_consumption": 1})
    best_index_test = mcdm.get_best_compromise(solutions)

    assert best_index_test == 1
    assert mcdm.get_filtered_best_index() is None
    assert mcdm.get_filtered_solutions() is None


class DummyRoutingProblem:
    """
    Stand-in for RoutingProblem that returns predefined objective values.

    The routes are identified via the speed of their first waypoint, see get_dummy_route.
    """

    def __init__(self, objective_values):
        self.objective_values = objective_values

    def get_power(self, route):
        i_route = int(route[0, 2])
        n_segments = route.shape[0] - 1
        shipparams = ShipParams.set_default_array_1D(n_segments)
        shipparams.speed = np.full(n_segments, 6.) * u.meter / u.second

        return {
            "fuel_sum": self.objective_values[i_route, 1] * u.kg,
            "shipparams": shipparams,
            "time_obj": self.objective_values[i_route, 0],
        }


def get_dummy_route(i_route):
    """Provide a route with the columns lat, lon and speed; the speed is set to the index of the route."""
    lats = np.array([38.2, 38.6, 39.0, 39.5]) + 0.01 * i_route
    lons = np.array([2.4, 5.0, 8.0, 10.6])
    speed = np.full(lats.shape, float(i_route))
    return np.column_stack((lats, lons, speed))


def test_terminate_returns_route_selected_by_mcdm():
    """
    Test whether Genetic.terminate returns the best-compromise route if a filtered solution is located in front of it.
    """
    dirname = os.path.dirname(__file__)
    configpath = os.path.join(dirname, 'config.isofuel_single_route.json')
    config = Config.assign_config(Path(configpath))
    alg = Genetic(config)
    alg.figure_path = None

    # objective values for arrival time and fuel consumption; the first solution is filtered by PymoosASF
    objective_values = np.array([
        [1000., 40000.],
        [0.2, 47000.],
        [0.001, 52000.],
        [0.9, 45000.],
    ])
    best_index = 1

    n_routes = objective_values.shape[0]
    routes = np.empty((n_routes, 1), dtype=object)
    for i_route in range(n_routes):
        routes[i_route, 0] = get_dummy_route(i_route)

    res = Result()
    res.F = objective_values
    res.X = routes

    route = alg.terminate(res=res, problem=DummyRoutingProblem(objective_values))

    assert np.array_equal(route.lats_per_step, routes[best_index, 0][:, 0])
    assert np.array_equal(route.lons_per_step, routes[best_index, 0][:, 1])


def test_terminate_single_objective():
    """
    Test whether Genetic.terminate returns the route provided by pymoo if only the fuel consumption is optimised.

    For a single objective, pymoo provides only the best solution and the solutions are not filtered.
    """
    dirname = os.path.dirname(__file__)
    configpath = os.path.join(dirname, 'config.isofuel_single_route.json')
    config = Config.assign_config(Path(configpath))
    config.GENETIC_OBJECTIVES = {"fuel_consumption": 1.}
    alg = Genetic(config)
    alg.figure_path = None

    # objective values for arrival time and fuel consumption; only the fuel consumption is passed on to pymoo
    objective_values = np.array([
        [0.2, 47000.],
    ])
    best_route = get_dummy_route(0)

    res = Result()
    res.F = objective_values[:, 1]
    res.X = np.empty(1, dtype=object)
    res.X[0] = best_route

    route = alg.terminate(res=res, problem=DummyRoutingProblem(objective_values))

    assert np.array_equal(route.lats_per_step, best_route[:, 0])
    assert np.array_equal(route.lons_per_step, best_route[:, 1])
