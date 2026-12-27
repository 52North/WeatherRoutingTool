import numpy as np
import pytest

from WeatherRoutingTool.algorithms.genetic.mcdm import RMethod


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


@pytest.mark.parametrize("values,ascending,descending", [
    ([10, 10, 20], [1.5, 1.5, 3], [2.5, 2.5, 1]),
    ([30, 10, 30, 10, 20], [4.5, 1.5, 4.5, 1.5, 3], [1.5, 4.5, 1.5, 4.5, 3]),
    ([10, 10, 10], [2, 2, 2], [2, 2, 2]),
    ([30, 10, 20], [3, 1, 2], [1, 3, 2]),
    ([10, np.nan, 10], [1.5, 3, 1.5], [1.5, 3, 1.5]),
])
def test_rank_solutions(values, ascending, descending):
    method = RMethod({"arrival_time": 1.5, "fuel_consumption": 1.5})
    values = np.array(values)

    np.testing.assert_array_equal(method.rank_solutions(values), ascending)
    np.testing.assert_array_equal(method.rank_solutions(values, dec=True), descending)


def test_tied_solutions_share_weights():
    method = RMethod({"arrival_time": 1.5, "fuel_consumption": 1.5})
    ranks = method.rank_solutions(np.array([10., 20., 10.]))
    weights = method.get_weigths_from_rankarr(ranks, len(ranks))

    np.testing.assert_allclose(weights, [0.376712, 0.246575, 0.376712], atol=1e-6)


@pytest.mark.parametrize("order", [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
])
def test_best_compromise_follows_highest_composite_weight(order):
    method = RMethod({"arrival_time": 1.5, "fuel_consumption": 1.5})
    solutions = np.array([[10., 30.], [20., 20.], [30., 10.]])
    best = method.get_best_compromise(solutions[order])

    assert order[best] == 1


def test_best_compromise_returns_first_of_tied_winners():
    method = RMethod({"arrival_time": 1.5, "fuel_consumption": 1.5})
    solutions = np.array([
        [10., 30.],
        [20., 20.],
        [20., 20.],
        [30., 10.]
    ])

    assert method.get_best_compromise(solutions) == 1
