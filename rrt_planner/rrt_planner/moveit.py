"""Coordinate MoveIt requests under a shared per-goal deadline."""

import time
from threading import Event

from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.srv import GetPositionIK, GetStateValidity
from rclpy.client import Client
from rclpy.duration import Duration
from sensor_msgs.msg import JointState

from .validation import Configuration


class Scene:
    """Bind one planning request to its service clients and robot group."""


    def __init__(
        self, ik: Client, validity: Client, group: str, names: list[str], tip: str, timeout: float,
    ) -> None:
        """
        Start the planning clock for one goal.

        Args:
            ik: Inverse kinematics service.
            validity: State validity service.
            group: MoveIt planning group.
            names: Active joint order.
            tip: Controlled link.
            timeout: Total request budget in seconds.
        """
        # Share the same deadline across IK and every sampled validity check.
        self.deadline = time.monotonic() + timeout
        self.timeout = timeout
        self.ik = ik
        self.validity = validity
        self.group = group
        self.names = names
        self.tip = tip


    def _call(self, client: Client, request: object) -> object:
        """
        Limit each service wait to the remaining planning budget.

        Args:
            client: MoveIt service client.
            request: Request matching that service.

        Returns:
            Completed response, or raises TimeoutError when the deadline expires.
        """
        # Wait on a separate executor worker without nested spinning.
        remaining = self.deadline - time.monotonic()
        if remaining <= 0 or not client.service_is_ready():
            raise TimeoutError('Planning deadline expired or MoveIt service unavailable')

        # Wake the waiting worker when the service future completes.
        ready = Event()
        future = client.call_async(request)
        future.add_done_callback(lambda response: ready.set())

        # Cancel the local future if the service misses the deadline.
        if not ready.wait(remaining):
            future.cancel()
            raise TimeoutError('MoveIt request timed out')
        return future.result()


    def valid(self, point: Configuration) -> bool:
        """
        Query the active planning scene for one sample.

        Args:
            point: Joint positions in configured order.

        Returns:
            MoveIt validity flag for the configured planning group.
        """
        # Preserve the other joints in the planning scene.
        request = GetStateValidity.Request()
        request.group_name = self.group
        request.robot_state.is_diff = True
        request.robot_state.joint_state = JointState(name=self.names, position=point.tolist())
        return self._call(self.validity, request).valid


    def solve(self, start: Configuration, goal: PoseStamped) -> JointState:
        """
        Request a collision-aware inverse solution.

        Args:
            start: Current joint positions.
            goal: Desired pose in the configured base frame.

        Returns:
            Joint state in the order returned by MoveIt.
        """
        # Seed the selected solver from the current feedback.
        request = GetPositionIK.Request()
        query = request.ik_request
        query.group_name = self.group
        query.ik_link_name = self.tip
        query.robot_state.is_diff = True
        query.robot_state.joint_state = JointState(name=self.names, position=start.tolist())
        query.pose_stamped = goal
        query.timeout = Duration(seconds=self.timeout).to_msg()
        query.avoid_collisions = True

        # Reject failed IK before exposing any candidate joint state.
        response = self._call(self.ik, request)
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            raise ValueError('IK failed')
        return response.solution.joint_state
