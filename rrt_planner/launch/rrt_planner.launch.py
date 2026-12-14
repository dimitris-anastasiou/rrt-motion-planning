"""Launch one configurable RRT planner per robot namespace."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


# ----------------------------------------------------------------------------------------------
# Launch arguments and node configuration
# ----------------------------------------------------------------------------------------------

def generate_launch_description() -> LaunchDescription:
    """
    Expose topic remappings, namespace and the RRT planner parameter file.

    Returns:
        Launch arguments and a single RRT planner action using the installed configuration by default.
    """
    # Resolve default topics and the installed parameter file.
    interfaces = ['joint_states', 'motion_planning_goal', 'joint_trajectory', 'compute_ik', 'check_state_validity']
    config = PathJoinSubstitution([FindPackageShare('rrt_planner'), 'config', 'rrt_planner.yaml'])

    # Expose each relative interface as an independent launch argument.
    return LaunchDescription(
        [
            DeclareLaunchArgument('namespace', default_value=''),
            DeclareLaunchArgument('params_file', default_value=config),
            *[DeclareLaunchArgument(interface, default_value=interface) for interface in interfaces],
            Node(
                package='rrt_planner',
                executable='rrt_planner',
                namespace=LaunchConfiguration('namespace'),
                parameters=[LaunchConfiguration('params_file')],
                remappings=[(interface, LaunchConfiguration(interface)) for interface in interfaces],
                output='screen',
            ),
        ]
    )
