"""Check joint limits, endpoints and search budgets."""


import numpy as np
import pytest

from rrt_planner.core import Planner


pytestmark = pytest.mark.unit


def test_bounds() -> None:
    """
    Reject malformed limits, nonfinite input and invalid search budgets.
    """
    # Cover construction and runtime validation independently.

    # Check empty, mismatched, zero-width and infinite bounds.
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
