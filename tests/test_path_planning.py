import pytest

from dmf_control.calibration import build_proximity
from dmf_control.engine import bfs_path

# 3 x 3 grid:  1 2 3 / 4 5 6 / 7 8 9
GRID = {
    1: [2, 4], 2: [1, 3, 5], 3: [2, 6],
    4: [1, 5, 7], 5: [2, 4, 6, 8], 6: [3, 5, 9],
    7: [4, 8], 8: [5, 7, 9], 9: [6, 8],
}


def test_path_has_minimum_length():
    path = bfs_path(GRID, 1, 9)
    assert path[0] == 1 and path[-1] == 9
    assert len(path) == 5


def test_start_equal_to_target():
    assert bfs_path(GRID, 5, 5) == [5]


def test_path_detours_around_blocked_electrodes():
    assert bfs_path(GRID, 1, 3, blocked={2}) == [1, 4, 5, 6, 3]


def test_unreachable_target_raises():
    with pytest.raises(ValueError, match="No path from E1 to E9"):
        bfs_path(GRID, 1, 9, blocked={2, 4})


def test_chip_path_uses_only_adjacent_electrodes(adjacency, electrodes):
    path = bfs_path(adjacency, 10, 43, electrodes)
    assert path[0] == 10 and path[-1] == 43
    assert all(b in adjacency[a] for a, b in zip(path, path[1:]))


def test_chip_path_avoids_zone_of_another_droplet(profile, adjacency, electrodes):
    proximity = build_proximity(electrodes, profile["pitch_mm"], profile["large_electrode_ids"])
    blocked = {37} | proximity[37]
    path = bfs_path(adjacency, 10, 52, electrodes, blocked)
    assert path[-1] == 52
    assert blocked.isdisjoint(path)
    assert len(path) > len(bfs_path(adjacency, 10, 52, electrodes))


def test_proximity_is_eight_connected_and_symmetric(profile, electrodes):
    proximity = build_proximity(electrodes, profile["pitch_mm"], profile["large_electrode_ids"])
    assert proximity[37] == {7, 16, 18, 34, 35, 38, 40, 41}
    assert all(a in proximity[b] for a, near in proximity.items() for b in near)
