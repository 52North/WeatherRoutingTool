import os
from pathlib import Path

import numpy as np
import pytest
import networkx as nx

from WeatherRoutingTool.algorithms.dijkstra import DijkstraGlobalLandMask
from WeatherRoutingTool.config import Config


def _is_test_land(lat: float, lon: float) -> bool:
    """Mirror the synthetic land mask: western column (lon <= 4.15) is land."""
    return bool(lon <= 4.15)


def _create_test_mask(tmp_path: Path) -> Path:
    """
    Create a 5x5 synthetic land/water mask in the North Sea.
    Water = True, Land = False.
    Latitude is stored in descending order (matching global_land_mask).
    """
    lats = np.array([54.5, 54.4, 54.3, 54.2, 54.1], dtype=float)
    lons = np.array([4.0, 4.1, 4.2, 4.3, 4.4], dtype=float)
    mask = np.ones((len(lats), len(lons)), dtype=bool)
    # Western coastal strip (lon = 4.0, 4.1) is land; eastern cells (lon >= 4.2) are water
    mask[:, :2] = False

    mask_file = tmp_path / "test_dijkstra_mask.npz"
    np.savez(mask_file, mask=mask, lat=lats, lon=lons)
    return mask_file


def _build_dijkstra(config_dir: str, mask_file: Path, route: list[float]) -> DijkstraGlobalLandMask:
    config_path = os.path.join(config_dir, "config.tests.json")
    config = Config.assign_config(Path(config_path))
    config.DEFAULT_ROUTE = route
    config.DEFAULT_MAP = [54.1, 4.0, 54.5, 4.4]
    config.DIJKSTRA_MASK_FILE = str(mask_file)
    config.DIJKSTRA_NOF_NEIGHBORS = 1
    config.DIJKSTRA_STEP = 1
    return DijkstraGlobalLandMask(config)


def test_execute_routing_snaps_land_endpoints_to_nearest_water_node(config_dir, tmp_path, monkeypatch):
    monkeypatch.setattr("WeatherRoutingTool.algorithms.dijkstra.is_land", _is_test_land)
    mask_file = _create_test_mask(tmp_path)

    # Start (54.41, 4.12) is closest to land cell (54.4, 4.1); nearest water node is (4.2, 54.4).
    # Finish (54.21, 4.13) is closest to land cell (54.2, 4.1); nearest water node is (4.2, 54.2).
    alg = _build_dijkstra(config_dir, mask_file, route=[54.41, 4.12, 54.21, 4.13])
    route = alg.execute_routing(boat=None, wt=None, constraints_list=None)

    assert route.route_type == "min_distance_route_dijkstra"
    assert len(route.lons_per_step) >= 2
    assert (route.lons_per_step[0], route.lats_per_step[0]) == pytest.approx((4.2, 54.4))
    assert (route.lons_per_step[-1], route.lats_per_step[-1]) == pytest.approx((4.2, 54.2))


def test_execute_routing_direct_water_endpoints(config_dir, tmp_path, monkeypatch):
    monkeypatch.setattr("WeatherRoutingTool.algorithms.dijkstra.is_land", _is_test_land)
    mask_file = _create_test_mask(tmp_path)

    alg = _build_dijkstra(config_dir, mask_file, route=[54.4, 4.2, 54.2, 4.3])
    route = alg.execute_routing(boat=None, wt=None, constraints_list=None)

    assert (route.lons_per_step[0], route.lats_per_step[0]) == pytest.approx((4.2, 54.4))
    assert (route.lons_per_step[-1], route.lats_per_step[-1]) == pytest.approx((4.3, 54.2))


def test_execute_routing_raises_when_graph_has_no_water_nodes(config_dir, tmp_path):
    lats = np.array([54.3, 54.2], dtype=float)
    lons = np.array([4.1, 4.2], dtype=float)
    mask = np.zeros((2, 2), dtype=bool)
    mask_file = tmp_path / "all_land_mask.npz"
    np.savez(mask_file, mask=mask, lat=lats, lon=lons)

    alg = _build_dijkstra(config_dir, mask_file, route=[54.3, 4.1, 54.2, 4.2])
    with pytest.raises(ValueError, match="no navigable water nodes"):
        alg.execute_routing(boat=None, wt=None, constraints_list=None)


def test_find_nearest_graph_node_wraps_across_antimeridian():
    graph_east = nx.Graph()
    # 179.5 is 0.4 deg away from 179.9; -179.9 is 0.2 deg away across +180 deg
    graph_east.add_nodes_from([(179.5, 10.0), (-179.9, 10.0)])
    assert DijkstraGlobalLandMask._find_nearest_graph_node(graph_east, (10.0, 179.9)) == (-179.9, 10.0)

    graph_west = nx.Graph()
    # -179.5 is 0.4 deg away from -179.9; 179.9 is 0.2 deg away across -180 deg
    graph_west.add_nodes_from([(-179.5, 10.0), (179.9, 10.0)])
    assert DijkstraGlobalLandMask._find_nearest_graph_node(graph_west, (10.0, -179.9)) == (179.9, 10.0)
