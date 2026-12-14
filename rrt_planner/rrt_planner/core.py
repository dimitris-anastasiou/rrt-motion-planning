"""Bounded joint-space RRT with sampled edge validation and deterministic shortcutting."""

import math
from collections.abc import Sequence

import numpy as np

from .path import shortcut
from .tree import Tree
from .validation import Configuration, Validity, edge


# ----------------------------------------------------------------------------------------------
# Joint-space search
# ----------------------------------------------------------------------------------------------

class Planner:
    """Plan within a box of joint limits using an application-provided validity predicate."""


    def __init__(
        self,
        lower: Sequence[float],
        upper: Sequence[float],
        step: float = 0.25,
        resolution: float = 0.04,
        goal_bias: float = 0.15,
        iterations: int = 1000,
    ) -> None:
        """
        Validate the joint bounds and search budget.

        Args:
            lower: Minimum positions in joint order, in radians.
            upper: Maximum positions in the same order.
            step: Maximum length of a tree extension.
            resolution: Maximum distance between collision samples.
            goal_bias: Probability of sampling the exact goal.
            iterations: Maximum attempted tree extensions.
        """
        # Require a finite nonempty interval for every joint.
        self.lower = np.array(lower, dtype=float)
        self.upper = np.array(upper, dtype=float)
        if self.lower.ndim != 1 or not self.lower.size or self.lower.shape != self.upper.shape:
            raise ValueError('Expected equal nonempty joint vectors')
        if not np.isfinite([self.lower, self.upper]).all() or np.any(self.lower >= self.upper):
            raise ValueError('Invalid joint limits')

        # Bound each extension and each interpolation interval.
        if not all(map(math.isfinite, (step, resolution))) or min(step, resolution) <= 0:
            raise ValueError('Expected positive finite step and resolution')
        if not 0 <= goal_bias <= 1 or not isinstance(iterations, int) or iterations < 1:
            raise ValueError('Invalid bias or iteration budget')
        self.step = step
        self.resolution = resolution
        self.goal_bias = goal_bias
        self.iterations = iterations


    def contains(self, point: Configuration) -> bool:
        """
        Check a joint vector against the configured limits.

        Args:
            point: Joint positions in planner order.

        Returns:
            True for an in-bounds vector of the expected length.
        """
        # Comparisons also reject nonfinite coordinates.
        return point.shape == self.lower.shape and bool(np.all((point >= self.lower) & (point <= self.upper)))


    # ----------------------------------------------------------------------------------------------
    # Tree growth and path reconstruction
    # ----------------------------------------------------------------------------------------------

    def plan(
        self, start: Sequence[float], goal: Sequence[float], valid: Validity, seed: int | None = None
    ) -> list[Configuration]:
        """
        Find and resample a path using a fresh tree for each request.

        Args:
            start: Initial joint positions.
            goal: Desired joint positions.
            valid: Predicate checking a single joint configuration.
            seed: Optional random seed for reproducible exploration.

        Returns:
            Ordered configurations including both endpoints, or an empty list on failure.
        """
        # Reject invalid endpoints before attempting any connections.
        root = np.array(start, dtype=float)
        target = np.array(goal, dtype=float)
        if not self.contains(root) or not self.contains(target) or not valid(root) or not valid(target):
            return []
        if np.array_equal(root, target):
            return [root]

        # Prefer the direct segment when all of its samples are valid.
        direct = edge(self.resolution, root, target, valid)
        if direct:
            return [root, *direct]

        # Create independent random state and seed the search tree.
        random = np.random.default_rng(seed)
        tree = Tree(root)

        # Limit search work even when every candidate is rejected.
        for _ in range(self.iterations):
            sample = target if random.random() < self.goal_bias else random.uniform(self.lower, self.upper)

            # Find the closest existing configuration in Euclidean joint space.
            nearest, distance = tree.nearest(sample)
            if distance == 0:
                continue

            # Limit the displacement before testing the entire incoming edge.
            origin = tree.vertices[nearest]
            candidate = origin + (sample - origin) * min(1.0, self.step / distance)
            if not edge(self.resolution, origin, candidate, valid):
                continue

            # Record the accepted vertex and its parent at matching indices.
            tree.append(candidate, nearest)

            # Only reconstruct a path after verifying the final connection.
            if np.linalg.norm(target - candidate) > self.step:
                continue
            if edge(self.resolution, candidate, target, valid):
                return shortcut(self.resolution, tree.trace(target), valid)
        return []
