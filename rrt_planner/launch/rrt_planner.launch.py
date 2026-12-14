"""Launch one configurable rrt_planner per robot namespace."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    """
    Expose topic remappings, namespace and the rrt_planner parameter file.

    Returns:
        Launch arguments and a single rrt_planner action using the installed configuration by default.
    """
    # Resolve default topics and the installed parameter file.
    topics = ['joint_states', 'motion_planning_goal', 'joint_trajectory', 'compute_ik', 'check_state_validity']
    config = PathJoinSubstitution([FindPackageShare('rrt_planner'), 'config', 'rrt_planner.yaml'])

    # Expose each relative topic as an independent launch argument.
    return LaunchDescription(
        [
            DeclareLaunchArgument('namespace', default_value=''),
            DeclareLaunchArgument('params_file', default_value=config),
            *[DeclareLaunchArgument(topic, default_value=topic) for topic in topics],
            Node(
                package='rrt_planner',
                executable='rrt_planner',
                namespace=LaunchConfiguration('namespace'),
                parameters=[LaunchConfiguration('params_file')],
                remappings=[(topic, LaunchConfiguration(topic)) for topic in topics],
                output='screen',
            ),
        ]
    )
