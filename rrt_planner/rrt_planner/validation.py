"""Bound the sample spacing on a directed joint-space segment."""

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray


Configuration = NDArray[np.float64]
Validity = Callable[[Configuration], bool]


def edge(resolution: float, start: Configuration, end: Configuration, valid: Validity) -> list[Configuration]:
    """
    Sample a linear edge from a previously validated start.

    Args:
        resolution: Maximum distance between checks.
        start: Accepted tree vertex.
        end: Candidate endpoint.
        valid: State validity predicate.

    Returns:
        Samples including the endpoint, or an empty list on any invalid sample.
    """
    # Round up so the final interval never exceeds the requested resolution.
    distance = np.linalg.norm(end - start)
    count = max(1, math.ceil(distance / resolution))
    samples = []

    # Include the exact destination and stop on the first invalid state.
    for index in range(1, count + 1):
        point = end if index == count else start + (end - start) * (index / count)
        if not valid(point):
            return []
        samples.append(point)
    return samples
