"""Bounded joint-space RRT with sampled edge validation and deterministic shortcutting."""

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray


Configuration = NDArray[np.float64]
Validity = Callable[[Configuration], bool]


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
    # Segment validation
    # ----------------------------------------------------------------------------------------------

    def _edge(self, start: Configuration, end: Configuration, valid: Validity) -> list[Configuration]:
        """
        Sample a linear edge from a previously validated start.

        Args:
            start: Accepted tree vertex.
            end: Candidate endpoint.
            valid: State validity predicate.

        Returns:
            Samples including the endpoint, or an empty list on any invalid sample.
        """
        # Round up so the final interval never exceeds the requested resolution.
        distance = np.linalg.norm(end - start)
        count = max(1, math.ceil(distance / self.resolution))
        samples = []

        # Include the exact destination and stop on the first invalid state.
        for index in range(1, count + 1):
            point = end if index == count else start + (end - start) * (index / count)
            if not valid(point):
                return []
            samples.append(point)
        return samples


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
        direct = self._edge(root, target, valid)
        if direct:
            return [root, *direct]

        # Create independent random state and seed the search tree.
        random = np.random.default_rng(seed)
        vertices = [root]
        parents = [-1]

        # Limit search work even when every candidate is rejected.
        for _ in range(self.iterations):
            sample = target if random.random() < self.goal_bias else random.uniform(self.lower, self.upper)

            # Find the closest existing configuration in Euclidean joint space.
            distances = np.linalg.norm(vertices - sample, axis=1)
            nearest = int(np.argmin(distances))
            distance = distances[nearest]
            if distance == 0:
                continue

            # Limit the displacement before testing the entire incoming edge.
            origin = vertices[nearest]
            candidate = origin + (sample - origin) * min(1.0, self.step / distance)
            if not self._edge(origin, candidate, valid):
                continue

            # Record the accepted vertex and its parent at matching indices.
            vertices.append(candidate)
            parents.append(nearest)

            # Only reconstruct a path after verifying the final connection.
            if np.linalg.norm(target - candidate) > self.step:
                continue
            if self._edge(candidate, target, valid):
                chain = [target]
                index = len(vertices) - 1

                # Trace parent indices without duplicating an exact goal sample.
                while index >= 0:
                    if not np.array_equal(chain[-1], vertices[index]):
                        chain.append(vertices[index])
                    index = parents[index]
                return self._shortcut(chain[::-1], valid)
        return []


    def _shortcut(self, chain: list[Configuration], valid: Validity) -> list[Configuration]:
        """
        Recheck shortcut segments against the current validity source.

        Args:
            chain: Reconstructed parent chain in traversal order.
            valid: State validity predicate.

        Returns:
            Densely sampled path, or an empty list if a connection became invalid.
        """
        # Connect to the furthest reachable successor at each retained vertex.
        path = [chain[0]]
        cursor = 0

        # Retain only shortcuts whose samples still pass the validity check.
        while cursor < len(chain) - 1:
            # Try the longest shortcut first and fall back to adjacent vertices.
            for successor in range(len(chain) - 1, cursor, -1):
                samples = self._edge(chain[cursor], chain[successor], valid)
                if samples:
                    path.extend(samples)
                    cursor = successor
                    break
            else:
                return []
        return path
