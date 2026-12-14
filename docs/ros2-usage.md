# ROS 2 Usage

Connect the installed node to an existing stack. See [Architecture](architecture.md), [Standalone Usage](standalone/standalone_usage.md) and [ROS 2 Testing](testing.md).


---



## Table of Contents

- [Bringup](#bringup)
- [Interfaces](#interfaces)
- [Parameters](#parameters)
- [Migration](#migration)
- [Important Notes](#important-notes)


---



## Bringup

After [building](../README.md#building-the-package) and [configuring arm.yaml](../README.md#launch), run from the workspace root in Bash.

```bash
cd ~/rrt_planner_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch rrt_planner rrt_planner.launch.py namespace:=robot_1 \
    params_file:="$PWD/arm.yaml" joint_states:=feedback
```

From a second shell, inspect resolved names.

```bash
cd ~/rrt_planner_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 node info /robot_1/rrt_planner
```

Expect `/robot_1/feedback` and namespaced interfaces. This verifies graph registration only. Each topic or service below is a launch argument. Remap shared services to their actual names. Namespaces do not rewrite frame IDs.


---



## Interfaces

| Relative name | Direction and type | Contract |
|---|---|---|
| `joint_states` | Input `sensor_msgs/msg/JointState` | Complete named positions with unique names, using sensor data QoS |
| `motion_planning_goal` | Input `geometry_msgs/msg/PoseStamped` | Tool target |
| `compute_ik` | Client `moveit_msgs/srv/GetPositionIK` | Collision-aware IK from current positions |
| `check_state_validity` | Client `moveit_msgs/srv/GetStateValidity` | Sample checks in the active scene |
| `joint_trajectory` | Output `trajectory_msgs/msg/JointTrajectory` | Ordered positions and relative times |

Start MoveIt with the matching group and planning scene. Maintain feedback throughout planning. If the latest feedback changes by more than 0.001 rad in Euclidean norm or expires, the result is discarded. Missing services, failed IK, timeouts and disconnected trees produce no trajectory. One goal runs at a time with queue depth one.

Use metres, radians and seconds. Targets must have a unit quaternion in ROS x, y, z, w order and `header.frame_id` equal to `base_link` as configured. No TF lookup or target timestamp synchronization is performed. Keep the source current. Supply all required joints in one message. The node reorders positions by name and ignores unrelated joints.


---



## Parameters

Edit [the YAML](../rrt_planner/config/rrt_planner.yaml) before startup. Restart after changes.

| Parameter | Default | Meaning |
|---|---|---|
| `base_link`, `tip_link` | base_link, tool0 | Robot-specific reference and controlled links |
| `state_timeout` | 1.0 | Maximum feedback age in seconds since receipt |
| `group` | arm | MoveIt planning group |
| `joints` | [joint_1, joint_2] | Replace with the active joint order |
| `lower`, `upper` | [-1.0, -1.0], [1.0, 1.0] | Replace with finite bounds in radians in matching order |
| `step`, `resolution` | 0.25, 0.04 | Maximum extension and sample interval in joint-space radians |
| `goal_bias`, `seed` | 0.15, 42 | Goal probability and nonnegative search seed |
| `iterations`, `timeout` | 1000, 10.0 | Extension budget and overall service/search deadline in seconds |
| `speed` | 0.25 | Nominal maximum per-joint segment speed in rad/s |


---



## Migration

Replace `Transform` goals with `PoseStamped` in the base frame. Supply the ordered joint list and limits instead of `rd_file`. The old obstacle string did not populate MoveIt. Update the planning scene through MoveIt directly. Continuous joints require finite planning intervals and do not wrap across interval boundaries.


---



> ## IMPORTANT NOTES
>
> State checks are discrete. Validate and retime plans for the actual robot and current scene before execution.
