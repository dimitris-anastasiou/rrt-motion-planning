"""Connect a bounded joint-space planner to MoveIt IK and state validity services."""

import math
import time
from threading import Event

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.srv import GetPositionIK, GetStateValidity
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.client import Client
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .core import Configuration, Planner


# ----------------------------------------------------------------------------------------------
# MoveIt planning adapter
# ----------------------------------------------------------------------------------------------

class PlanningNode(Node):
    """Serialize goals while servicing joint updates and service responses on separate workers."""


    def __init__(self) -> None:
        """
        Configure the planning group, search bounds and relative ROS interfaces.
        """
        # Load the planning order independently of the incoming joint order.
        super().__init__('rrt_planner')
        parameter = self.declare_parameter
        self.group = parameter('group', 'arm').value
        self.base = parameter('base_link', 'base_link').value
        self.tip = parameter('tip_link', 'tool0').value
        self.names = parameter('joints', ['joint_1', 'joint_2']).value

        # Build the joint-space search from the configured limits and sampling parameters.
        self.planner = Planner(
            parameter('lower', [-1.0, -1.0]).value,
            parameter('upper', [1.0, 1.0]).value,
            parameter('step', 0.25).value,
            parameter('resolution', 0.04).value,
            parameter('goal_bias', 0.15).value,
            parameter('iterations', 1000).value,
        )
        if len(set(self.names)) != len(self.names) or len(self.names) != len(self.planner.lower):
            raise ValueError('Expected one unique joint name per interval')

        # Bound service waits, feedback age and nominal waypoint speed.
        self.speed = parameter('speed', 0.25).value
        self.timeout = parameter('timeout', 10.0).value
        self.state_timeout = parameter('state_timeout', 1.0).value
        self.seed = parameter('seed', 42).value
        if self.seed < 0 or not all(math.isfinite(v) and v > 0 for v in (self.speed, self.timeout, self.state_timeout)):
            raise ValueError('Check seed, speed and timeouts')

        # Keep service callbacks independent of the blocking planning callback.
        self.current = None
        self.ik = self.create_client(GetPositionIK, 'compute_ik')
        self.validity = self.create_client(GetStateValidity, 'check_state_validity')

        # Register feedback and trajectory endpoints in the node namespace.
        self.output = self.create_publisher(JointTrajectory, 'joint_trajectory', 1)
        self.create_subscription(JointState, 'joint_states', self.on_state, qos_profile_sensor_data)

        # Serialize goals without blocking service responses or feedback.
        self.goals = MutuallyExclusiveCallbackGroup()
        self.create_subscription(PoseStamped, 'motion_planning_goal', self.on_goal, 1, callback_group=self.goals)


    # ----------------------------------------------------------------------------------------------
    # Feedback and joint ordering
    # ----------------------------------------------------------------------------------------------

    def _ordered(self, state: JointState) -> Configuration:
        """
        Extract planning joints from feedback or a MoveIt solution.

        Args:
            state: Named joint positions, possibly including other groups.

        Returns:
            Finite positions in configured order, or raises ValueError for unusable data.
        """
        # Reject ambiguous arrays instead of silently truncating or overwriting joints.
        if len(state.name) != len(state.position) or len(set(state.name)) != len(state.name):
            raise ValueError('Malformed joint state')

        # Select the active group by name and validate each coordinate.
        values = np.array([state.position[state.name.index(name)] for name in self.names])
        if not self.planner.contains(values):
            raise ValueError('Joint state outside planning limits')
        return values


    def on_state(self, state: JointState) -> None:
        """
        Cache a complete feedback snapshot and its receipt time.

        Args:
            state: Incoming joint feedback in radians.
        """
        # Invalidate the old snapshot when the new feedback is unusable.
        try:
            self.current = (time.monotonic(), self._ordered(state))
        except ValueError:
            self.current = None


    # ----------------------------------------------------------------------------------------------
    # MoveIt service requests
    # ----------------------------------------------------------------------------------------------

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


    def _valid(self, point: Configuration) -> bool:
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


    # ----------------------------------------------------------------------------------------------
    # Planning and trajectory publication
    # ----------------------------------------------------------------------------------------------

    def on_goal(self, goal: PoseStamped) -> None:
        """
        Resolve a base-frame target and publish only a complete, sampled plan.

        Args:
            goal: Tool pose with a unit quaternion in the configured base frame.
        """
        # Require current feedback and a finite target in the expected frame.
        snapshot = self.current
        if snapshot is None or time.monotonic() - snapshot[0] > self.state_timeout:
            self.get_logger().warning('Missing or stale joint feedback')
            return

        # Verify the frame, translation and quaternion before requesting IK.
        position = goal.pose.position
        rotation = goal.pose.orientation
        norm = math.hypot(rotation.x, rotation.y, rotation.z, rotation.w)
        if (
            goal.header.frame_id != self.base
            or not math.isclose(norm, 1.0, abs_tol=1e-4)
            or not all(map(math.isfinite, (position.x, position.y, position.z)))
        ):
            self.get_logger().warning('Invalid goal pose or frame')
            return

        # Seed collision-aware IK from the start configuration.
        self.deadline = time.monotonic() + self.timeout
        start = snapshot[1]
        request = GetPositionIK.Request()
        query = request.ik_request
        query.group_name = self.group
        query.ik_link_name = self.tip
        query.robot_state.is_diff = True
        query.robot_state.joint_state = JointState(name=self.names, position=start.tolist())
        query.pose_stamped = goal
        query.timeout = Duration(seconds=self.timeout).to_msg()
        query.avoid_collisions = True

        # Reject service failures, incomplete solutions and disconnected trees.
        try:
            response = self._call(self.ik, request)
            if response.error_code.val != MoveItErrorCodes.SUCCESS:
                raise ValueError('IK failed')

            # Reorder the solution before sampling edges against the planning scene.
            target = self._ordered(response.solution.joint_state)
            path = self.planner.plan(start, target, self._valid, self.seed)
            if not path:
                raise ValueError('No valid connection')
        except (ValueError, RuntimeError, TimeoutError) as error:
            self.get_logger().warning(str(error))
            return

        # Discard a plan if the start has moved while the search was running.
        latest = self.current
        if (
            latest is None
            or time.monotonic() - latest[0] > self.state_timeout
            or np.linalg.norm(latest[1] - start) > 1e-3
            or time.monotonic() > self.deadline
        ):
            self.get_logger().warning('Start changed, feedback expired or planning timed out')
            return

        # Assign strictly increasing times using the largest joint displacement per segment.
        trajectory = JointTrajectory(joint_names=self.names)
        elapsed = 0
        previous = start

        # Accumulate integer nanoseconds to preserve strictly increasing waypoint times.
        for point in path:
            elapsed += max(1, math.ceil(np.max(np.abs(point - previous)) * 1e9 / self.speed))
            waypoint = JointTrajectoryPoint(positions=point.tolist())
            waypoint.time_from_start = Duration(nanoseconds=elapsed).to_msg()
            trajectory.points.append(waypoint)
            previous = point

        # Publish only after the complete trajectory has been assembled.
        self.output.publish(trajectory)


# ----------------------------------------------------------------------------------------------
# Node lifecycle
# ----------------------------------------------------------------------------------------------

def main() -> None:
    """
    Run planning and service callbacks on separate workers.
    """
    # Reserve a worker for responses while a goal callback waits.
    rclpy.init()
    node = PlanningNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
