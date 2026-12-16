import numpy as np

from WeatherRoutingTool.algorithms.dijkstra import DijkstraGlobalLandMask
from WeatherRoutingTool.utils.maps import Map


def test_subset_bbox_includes_both_boundaries_and_is_idempotent():
    algo = DijkstraGlobalLandMask.__new__(DijkstraGlobalLandMask)
    algo.longitude = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    algo.latitude = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    algo.mask = np.arange(25).reshape(5, 5)
    algo.map_ext = Map(lat1=11.0, lon1=1.0, lat2=13.0, lon2=3.0)

    algo.subset_bbox()
    np.testing.assert_array_equal(algo.longitude, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(algo.latitude, [11.0, 12.0, 13.0])
    assert algo.mask.shape == (3, 3)

    algo.subset_bbox()
    np.testing.assert_array_equal(algo.longitude, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(algo.latitude, [11.0, 12.0, 13.0])
    assert algo.mask.shape == (3, 3)
