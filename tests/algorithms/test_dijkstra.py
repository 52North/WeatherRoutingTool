import networkx as nx
import numpy as np
import pytest
from astropy import units as u
from geographiclib.geodesic import Geodesic

from WeatherRoutingTool.algorithms.dijkstra import DijkstraGlobalLandMask

GEOD = Geodesic.WGS84


def build_geodesic_graph(points):
    graph = nx.Graph()
    for start, end in zip(points[:-1], points[1:]):
        lat1, lon1 = start
        lat2, lon2 = end
        distance = GEOD.Inverse(lat1, lon1, lat2, lon2)['s12']
        graph.add_edge((lon1, lat1), (lon2, lat2), distance=distance)
    return graph


def make_dijkstra_algorithm(monkeypatch, points, step=1):
    graph = build_geodesic_graph(points)
    algorithm = object.__new__(DijkstraGlobalLandMask)
    algorithm.start = points[0]
    algorithm.finish = points[-1]
    algorithm.latitude = np.array([lat for lat, _ in points])
    algorithm.longitude = np.array([lon for _, lon in points])
    algorithm.step = step
    monkeypatch.setattr(DijkstraGlobalLandMask, "get_graph", lambda self: graph)
    return algorithm, graph


@pytest.mark.parametrize("step", [1, 2])
def test_execute_routing_reports_route_distances(monkeypatch, step):
    points = [(54.0, 10.0), (54.0, 10.2), (54.2, 10.2), (54.2, 10.4), (54.4, 10.4)]
    algorithm, graph = make_dijkstra_algorithm(monkeypatch, points, step=step)

    route = algorithm.execute_routing(boat=None, wt=None, constraints_list=None)

    expected_total = nx.shortest_path_length(
        graph, (points[0][1], points[0][0]), (points[-1][1], points[-1][0]), weight='distance'
    )

    assert route.count == len(route.lats_per_step) - 2
    assert len(route.dists_per_step) == route.count + 1
    assert np.all(route.dists_per_step.to_value(u.meter) > 0)
    assert np.isclose(route.get_full_dist().to_value(u.meter), expected_total)


def test_execute_routing_reports_geodesic_distance_per_step(monkeypatch):
    points = [(54.0, 10.0), (54.0, 10.2), (54.2, 10.2), (54.2, 10.4)]
    algorithm, _ = make_dijkstra_algorithm(monkeypatch, points)

    route = algorithm.execute_routing(boat=None, wt=None, constraints_list=None)

    expected_steps = np.array([
        GEOD.Inverse(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1])['s12']
        for i in range(len(points) - 1)
    ])
    assert np.allclose(route.dists_per_step.to_value(u.meter), expected_steps)
