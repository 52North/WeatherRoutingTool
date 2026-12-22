import datetime

import numpy as np
import pytest
from astropy import units as u

from WeatherRoutingTool.algorithms.genetic.problem import RoutingProblem
from WeatherRoutingTool.routeparams import RouteParams


class DummyShipParams:
    def __init__(self, fuel_rates):
        self.fuel_rates = fuel_rates

    def get_fuel_rate(self):
        return self.fuel_rates


class DummyBoat:
    def __init__(self, fuel_rates):
        self.ship_params = DummyShipParams(fuel_rates)

    def get_ship_parameters(self, **kwargs):
        return self.ship_params


@pytest.fixture
def route_data(monkeypatch):
    departure = datetime.datetime(2025, 4, 1, 11, 11)

    data = {
        "start_lats": np.array([35.0, 36.0]),
        "start_lons": np.array([15.0, 16.0]),
        "courses": np.array([45.0, 45.0]) * u.degree,
        "start_times": np.array([
            departure,
            departure + datetime.timedelta(seconds=10)
        ]),
        "travel_times": np.array([10.0, 20.0]) * u.second
    }

    monkeypatch.setattr(
        RouteParams,
        "get_per_waypoint_coords",
        staticmethod(lambda *args, **kwargs: data)
    )

    return departure


def test_get_power_calculates_total_fuel(route_data):
    departure = route_data
    boat = DummyBoat(np.array([2.0, 3.0]) * u.kg / u.second)

    problem = RoutingProblem(
        departure_time=departure,
        arrival_time=departure + datetime.timedelta(minutes=2),
        boat=boat,
        boat_speed=6,
        constraint_list=None,
        objectives={"fuel_consumption": 1.5},
        symmetric_time_objective=False
    )

    route = np.array([
        [35.0, 15.0, 6.0],
        [36.0, 16.0, 6.0],
        [37.0, 17.0, 6.0]
    ])

    result = problem.get_power(route)

    assert result["fuel_sum"].to(u.kg).value == pytest.approx(80.0)
    assert result["time_obj"] is None
    assert result["shipparams"] is boat.ship_params


def test_get_power_calculates_arrival_objective(route_data):
    departure = route_data
    boat = DummyBoat(np.array([2.0, 3.0]) * u.kg / u.second)

    problem = RoutingProblem(
        departure_time=departure,
        arrival_time=departure + datetime.timedelta(minutes=2),
        boat=boat,
        boat_speed=6,
        constraint_list=None,
        objectives={"arrival_time": 1.5},
        symmetric_time_objective=False
    )

    route = np.array([
        [35.0, 15.0, 6.0],
        [36.0, 16.0, 6.0],
        [37.0, 17.0, 6.0]
    ])

    result = problem.get_power(route)

    expected = 100.0 / (120 ** 4) * (1.5 ** 2)

    assert result["time_obj"] == pytest.approx(expected)
    assert result["fuel_sum"] is None
    assert result["start_times"][-1] == departure + datetime.timedelta(seconds=10)


@pytest.mark.parametrize(
    "symmetric, arrival_minutes, expected",
    [
        (True, 2, (1.5 ** 4) / (120 ** 4)),
        (False, 2, 100.0 * (1.5 ** 2) / (120 ** 4)),
        (False, 180, 1000),
    ]
)
def test_get_power_arrival_time_penalty(
    route_data, symmetric, arrival_minutes, expected
):
    departure = route_data
    boat = DummyBoat(
        np.array([2.0, 3.0]) * u.kg / u.second
    )

    problem = RoutingProblem(
        departure_time=departure,
        arrival_time=departure + datetime.timedelta(
            minutes=arrival_minutes
        ),
        boat=boat,
        boat_speed=6,
        constraint_list=None,
        objectives={"arrival_time": 1.5},
        symmetric_time_objective=symmetric
    )

    route = np.array([
        [35.0, 15.0, 6.0],
        [36.0, 16.0, 6.0],
        [37.0, 17.0, 6.0]
    ])

    result = problem.get_power(route)

    assert result["time_obj"] == pytest.approx(expected)
