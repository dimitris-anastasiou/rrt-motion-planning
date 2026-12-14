"""Exercise joint-space search without a ROS graph."""

import numpy as np
import pytest

from rrt_planner.core import Planner


# ----------------------------------------------------------------------------------------------
# Bounds and endpoints
# ----------------------------------------------------------------------------------------------

def test_bounds() -> None:
    """
    Reject malformed limits, nonfinite input and invalid search budgets.
    """
    # Cover construction and runtime validation independently.
    for lower, upper in [([], []), ([0], [1, 2]), ([0], [0]), ([0], [np.inf])]:
        with pytest.raises(ValueError):
            Planner(lower, upper)

    # Reject parameters that could stall interpolation or exploration.
    for settings in [{'step': 0}, {'resolution': -1}, {'iterations': 0}, {'goal_bias': 2}]:
        with pytest.raises(ValueError):
            Planner([0], [1], **settings)

    # Verify boundaries and exact endpoints in one dimension.
    planner = Planner([0], [1], resolution=0.5)
    assert not planner.plan([0], [np.nan], lambda point: True)
    assert not planner.plan([0], [1], lambda point: point[0] != 1)
    np.testing.assert_allclose(planner.plan([0], [0], lambda point: True), [[0]])
    np.testing.assert_allclose(planner.plan([0], [1], lambda point: True), [[0], [0.5], [1]])


# ----------------------------------------------------------------------------------------------
# Obstacle and failure regressions
# ----------------------------------------------------------------------------------------------

def test_detour() -> None:
    """
    Force a detour around a blocked midpoint despite two valid endpoints.
    """
    # Place a disk between the start and goal in configuration space.
    planner = Planner([-1, -1], [1, 1], resolution=0.03)
    path = planner.plan([-0.8, 0], [0.8, 0], lambda point: np.linalg.norm(point) > 0.35, seed=42)

    # Check the exact endpoints and every sample after shortcutting.
    np.testing.assert_allclose([path[0], path[-1]], [[-0.8, 0], [0.8, 0]])
    assert np.min(np.linalg.norm(path, axis=1)) > 0.35
    assert np.max(np.linalg.norm(np.diff(path, axis=0), axis=1)) <= 0.030001


def test_no_connection() -> None:
    """
    Never append an unverified goal after the budget expires.
    """
    # Separate the endpoints with an impassable interval.
    planner = Planner([0], [1], iterations=20, goal_bias=1)
    assert not planner.plan([0], [1], lambda point: abs(point[0] - 0.5) > 0.1)
    assert not planner._shortcut([np.zeros(1), np.ones(1)], lambda point: False)
