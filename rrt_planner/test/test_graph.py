"""Verify the installed planner with ROS service doubles and topic traffic."""

import signal
import subprocess
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.srv import GetPositionIK, GetStateValidity
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory


# ----------------------------------------------------------------------------------------------
# MoveIt service fixtures
# ----------------------------------------------------------------------------------------------

def solve(request: GetPositionIK.Request, response: GetPositionIK.Response) -> GetPositionIK.Response:
    """
    Return a deliberately reordered solution.

    Args:
        request: Planning group, seed and tool pose.
        response: Empty service response.

    Returns:
        Successful named solution.
    """
    # Verify the reordered seed and collision request.
    assert request.ik_request.avoid_collisions
    assert list(request.ik_request.robot_state.joint_state.position) == [0.1, 0.0]
    response.error_code.val = MoveItErrorCodes.SUCCESS
    response.solution.joint_state = JointState(name=['joint_2', 'joint_1'], position=[0.0, 0.3])
    return response


def validate(request: GetStateValidity.Request, response: GetStateValidity.Response) -> GetStateValidity.Response:
    """
    Accept samples in the fixture group.

    Args:
        request: Candidate state from the planner.
        response: Empty validity response.

    Returns:
        Group-dependent validity flag.
    """
    # Reject requests for an unexpected planning group.
    response.valid = request.group_name == 'arm'
    return response


# ----------------------------------------------------------------------------------------------
# Installed node
# ----------------------------------------------------------------------------------------------

def test_graph() -> None:
    """
    Exercise launch, namespace resolution, service calls and waypoint timing.
    """
    # Create the client graph under a shared namespace.
    rclpy.init()
    probe = Node('probe', namespace='/demo')
    probe.create_service(GetPositionIK, 'compute_ik', solve)
    probe.create_service(GetStateValidity, 'check_state_validity', validate)
    feedback = probe.create_publisher(JointState, 'feedback', 10)
    goals = probe.create_publisher(PoseStamped, 'motion_planning_goal', 10)
    plans = []
    probe.create_subscription(JointTrajectory, 'joint_trajectory', plans.append, 10)

    # Launch the installed executable with a remapped state topic.
    process = subprocess.Popen([
        'ros2', 'launch', 'rrt_planner', 'rrt_planner.launch.py', 'namespace:=demo', 'joint_states:=feedback'
    ], start_new_session=True)
    try:
        # Repeat volatile inputs during discovery and service negotiation.
        goal = PoseStamped()
        goal.header.frame_id = 'base_link'
        goal.pose.orientation.w = 1.0
        state = JointState(name=['joint_2', 'joint_1'], position=[0.0, 0.1])

        # Decouple the input rates from service traffic to avoid flooding the executor.
        probe.create_timer(0.05, lambda: feedback.publish(state))
        probe.create_timer(0.5, lambda: goals.publish(goal))
        deadline = time.monotonic() + 25

        # Keep servicing MoveIt requests until a complete trajectory arrives.
        while not plans:
            assert process.poll() is None and time.monotonic() < deadline
            rclpy.spin_once(probe, timeout_sec=0.1)

        # Check endpoint order and monotonic durations.
        assert plans[0].joint_names == ['joint_1', 'joint_2']
        assert list(plans[0].points[-1].positions) == [0.3, 0.0]
        stamps = [point.time_from_start for point in plans[0].points]
        times = [stamp.sec * 10**9 + stamp.nanosec for stamp in stamps]
        assert len(times) >= 6 and times == sorted(set(times))
    finally:
        # Release the ROS context and stop the launched process group.
        probe.destroy_node()
        rclpy.shutdown()
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=15)
