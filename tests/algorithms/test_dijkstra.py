from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from WeatherRoutingTool.algorithms.dijkstra import DijkstraGlobalLandMask
from WeatherRoutingTool.utils.maps import Map

# Small grid in the open North Atlantic so that no edge of the graph touches land.
# Longitudes increase and latitudes decrease, like in the global land mask file.
LONGITUDES = np.arange(-40.0, -38.75, 0.25)  # -40.0, -39.75, ..., -39.0
LATITUDES = np.arange(31.0, 29.75, -0.25)  # 31.0, 30.75, ..., 30.0


@pytest.fixture
def mask_file(tmp_path):
    mask = np.ones((len(LATITUDES), len(LONGITUDES)), dtype=bool)
    # mark a single grid cell as land so that the cropped mask values can be checked
    mask[2, 3] = False
    path = tmp_path / "test_mask.npz"
    np.savez(path, mask=mask, lon=LONGITUDES, lat=LATITUDES)
    return path


def get_dijkstra(mask_file, default_map):
    config = SimpleNamespace(
        DEFAULT_ROUTE=[30.75, -39.75, 30.25, -39.25],
        DEFAULT_MAP=default_map,
        DEPARTURE_TIME=datetime(2025, 4, 1, 12, 0),
        ARRIVAL_TIME=None,
        BOAT_SPEED=None,
        DIJKSTRA_NOF_NEIGHBORS=1,
        DIJKSTRA_STEP=1,
        DIJKSTRA_MASK_FILE=mask_file,
    )
    return DijkstraGlobalLandMask(config)


def test_subset_bbox_includes_both_boundary_cells(mask_file):
    dijkstra = get_dijkstra(mask_file, [30.25, -39.75, 30.75, -39.25])

    dijkstra.subset_bbox()

    np.testing.assert_array_equal(dijkstra.longitude, [-39.75, -39.5, -39.25])
    np.testing.assert_array_equal(dijkstra.latitude, [30.75, 30.5, 30.25])
    assert dijkstra.mask.shape == (3, 3)
    expected_mask = np.ones((3, 3), dtype=bool)
    expected_mask[1, 2] = False
    np.testing.assert_array_equal(dijkstra.mask, expected_mask)


def test_subset_bbox_uses_nearest_cells_for_unaligned_bounds(mask_file):
    # bounds between grid points snap to the closest grid cell on each side
    dijkstra = get_dijkstra(mask_file, [30.2, -39.8, 30.8, -39.2])

    dijkstra.subset_bbox()

    np.testing.assert_array_equal(dijkstra.longitude, [-39.75, -39.5, -39.25])
    np.testing.assert_array_equal(dijkstra.latitude, [30.75, 30.5, 30.25])


def test_subset_bbox_full_extent(mask_file):
    dijkstra = get_dijkstra(mask_file, [30.0, -40.0, 31.0, -39.0])

    dijkstra.subset_bbox()

    np.testing.assert_array_equal(dijkstra.longitude, LONGITUDES)
    np.testing.assert_array_equal(dijkstra.latitude, LATITUDES)
    np.testing.assert_array_equal(dijkstra.mask, dijkstra.full_mask)


def test_subset_bbox_repeated_crop_returns_same_grid(mask_file):
    dijkstra = get_dijkstra(mask_file, [30.25, -39.75, 30.75, -39.25])

    dijkstra.subset_bbox()
    first = (dijkstra.longitude.copy(), dijkstra.latitude.copy(), dijkstra.mask.copy())
    dijkstra.subset_bbox()

    np.testing.assert_array_equal(dijkstra.longitude, first[0])
    np.testing.assert_array_equal(dijkstra.latitude, first[1])
    np.testing.assert_array_equal(dijkstra.mask, first[2])


def test_subset_bbox_new_map_after_crop(mask_file):
    # a second crop for a different map must not depend on the first crop
    dijkstra = get_dijkstra(mask_file, [30.5, -39.5, 30.75, -39.25])
    dijkstra.subset_bbox()

    dijkstra.map_ext = Map(30.0, -40.0, 31.0, -39.0)
    dijkstra.subset_bbox()

    np.testing.assert_array_equal(dijkstra.longitude, LONGITUDES)
    np.testing.assert_array_equal(dijkstra.latitude, LATITUDES)


def test_get_graph_contains_boundary_nodes_and_is_stable(mask_file):
    dijkstra = get_dijkstra(mask_file, [30.25, -39.75, 30.75, -39.25])

    graph = dijkstra.get_graph()
    graph_again = dijkstra.get_graph()

    # all corner cells of the bounding box are part of the graph
    for node in [(-39.75, 30.75), (-39.25, 30.75), (-39.75, 30.25), (-39.25, 30.25)]:
        assert node in graph.nodes
    assert len(graph.nodes) == 9
    assert set(graph.nodes) == set(graph_again.nodes)
    assert set(graph.edges) == set(graph_again.edges)
