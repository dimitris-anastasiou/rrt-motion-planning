"""Convert a checked joint path into timed ROS trajectory messages."""

import math

import numpy as np
from rclpy.duration import Duration
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .validation import Configuration


def timed_path(names: list[str], path: list[Configuration], speed: float) -> JointTrajectory:
    """
    Assign strictly increasing times using maximum joint displacement.

    Args:
        names: Joint names in planner order.
        path: Nonempty resampled path starting at current feedback.
        speed: Positive per-joint speed bound in radians per second.

    Returns:
        Position waypoints with cumulative ROS durations.
    """
    # Start the trajectory at the validated root.
    trajectory = JointTrajectory(joint_names=names)
    elapsed = 0
    previous = path[0]

    # Accumulate integer nanoseconds to preserve strictly increasing waypoint times.
    for point in path:
        elapsed += max(1, math.ceil(np.max(np.abs(point - previous)) * 1e9 / speed))
        waypoint = JointTrajectoryPoint(positions=point.tolist())
        waypoint.time_from_start = Duration(nanoseconds=elapsed).to_msg()
        trajectory.points.append(waypoint)
        previous = point
    return trajectory
