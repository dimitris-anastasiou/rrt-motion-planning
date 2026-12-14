"""Store joint-space vertices and trace a path through their parent indices."""

import numpy as np

from .validation import Configuration


class Tree:
    """Maintain a search tree rooted at a validated start configuration."""


    def __init__(self, root: Configuration) -> None:
        """
        Initialize a single root with no parent.

        Args:
            root: Initial joint positions.
        """
        # Reserve a negative parent index for the root.
        self.vertices = [root]
        self.parents = [-1]


    def nearest(self, sample: Configuration) -> tuple[int, float]:
        """
        Locate the nearest vertex in Euclidean joint space.

        Args:
            sample: Desired configuration.

        Returns:
            Vertex index and distance.
        """
        # Break ties in insertion order.
        distances = np.linalg.norm(self.vertices - sample, axis=1)
        index = int(np.argmin(distances))
        return index, float(distances[index])


    def append(self, candidate: Configuration, parent: int) -> None:
        """
        Attach one validated vertex.

        Args:
            candidate: Accepted configuration.
            parent: Existing vertex at the start of the new edge.
        """
        # Maintain corresponding indices across both arrays.
        self.vertices.append(candidate)
        self.parents.append(parent)


    def trace(self, target: Configuration) -> list[Configuration]:
        """
        Recover the path from the root through the newest vertex.

        Args:
            target: Verified endpoint of the final connection.

        Returns:
            Ordered path without a duplicated goal.
        """
        # Begin at the endpoint and walk back through the latest extension.
        chain = [target]
        index = len(self.vertices) - 1

        # Avoid duplicating an exact goal sample.
        while index >= 0:
            if not np.array_equal(chain[-1], self.vertices[index]):
                chain.append(self.vertices[index])
            index = self.parents[index]
        return chain[::-1]
