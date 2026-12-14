"""Recheck and resample retained path segments after tree search."""

from .validation import Configuration, Validity, edge


def shortcut(resolution: float, chain: list[Configuration], valid: Validity) -> list[Configuration]:
    """
    Recheck shortcut segments against the current validity source.

    Args:
        resolution: Maximum distance between samples.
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
            samples = edge(resolution, chain[cursor], chain[successor], valid)
            if samples:
                path.extend(samples)
                cursor = successor
                break
        else:
            return []
    return path
