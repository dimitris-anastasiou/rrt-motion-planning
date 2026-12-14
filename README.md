# RRT Motion Planning for Robotic Arms

`rrt_planner` finds a joint-space path to a desired tool pose using MoveIt for inverse kinematics and state validity. The Python planner accepts an independent validity function for use outside ROS.

- **Exploration** grows a rapidly exploring random tree toward bounded random samples and the goal.
- **Validation** checks sampled points along every extension, final connection and shortcut.
- **Output** provides a named `JointTrajectory` with nominal waypoint times.

Your stack supplies the robot model, current planning scene and joint feedback. The package does not manage obstacles, execute trajectories or guarantee continuous collision clearance.

For use without a ROS 2 install prefix, see [Standalone Usage](docs/standalone/standalone_usage.md).

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Algorithm, assumptions and failure behavior |
| [ROS 2 Usage](docs/ros2-usage.md) | Topics, parameters, remapping and migration |
| [ROS 2 Testing](docs/testing.md) | Package tests, launch checks and coverage |
| [Standalone Usage](docs/standalone/standalone_usage.md) | Python installation and example |
| [Standalone Testing](docs/standalone/standalone_testing.md) | Numerical tests and coverage |


---



## Table of Contents

- [Original ROS 2 Demonstrations](#original-ros-2-demonstrations)
- [Installation & Setup](#installation--setup)
  - [Dependencies](#dependencies)
  - [Building the Package](#building-the-package)
- [Usage](#usage)
  - [Launch](#launch)
- [Important Notes](#important-notes)


---



## Original ROS 2 Demonstrations

| Video 1 | Video 2 |
|---|---|
| [![YouTube Video 1](https://img.youtube.com/vi/MTEMFD5bnlk/0.jpg)](https://www.youtube.com/watch?v=MTEMFD5bnlk) | [![YouTube Video 2](https://img.youtube.com/vi/iff-jk5FrEs/0.jpg)](https://www.youtube.com/watch?v=iff-jk5FrEs) |

These videos show the [original implementation](https://github.com/dimitris-anastasiou/rrt-motion-planning/tree/7ed2f53) in an external simulation environment. The simulator is outside this package.


---



## Installation & Setup


### Dependencies

Use Ubuntu 24.04 with ROS 2 Jazzy, Git, `colcon` and `rosdep`. In Bash outside any virtual environment, create a workspace and clone the default branch.

```bash
source /opt/ros/jazzy/setup.bash
mkdir -p ~/rrt_planner_ws/src
cd ~/rrt_planner_ws
git clone https://github.com/dimitris-anastasiou/rrt-motion-planning.git src/rrt-motion-planning
# To review an open dev branch, uncomment the next line before building.
# git -C src/rrt-motion-planning switch --track origin/dev
```

From the workspace root, run `sudo rosdep init` once if needed. Install package dependencies.

```bash
rosdep update &&
rosdep install --from-paths src --ignore-src -r -y
```


### Building the Package

From the same workspace root, build and source the overlay.

```bash
colcon build --packages-up-to rrt_planner &&
source install/setup.bash
```


---



## Usage


### Launch

From the sourced workspace root, prepare a robot-specific configuration.

```bash
cp src/rrt-motion-planning/rrt_planner/config/rrt_planner.yaml arm.yaml
# Replace the example joints, limits, frames and group with your MoveIt configuration.
```

After editing `arm.yaml`, launch from the same directory.

```bash
ros2 launch rrt_planner rrt_planner.launch.py params_file:="$PWD/arm.yaml"
```

The node waits for joint feedback and a target. See [ROS 2 Usage](docs/ros2-usage.md), [Standalone Usage](docs/standalone/standalone_usage.md) and [Architecture](docs/architecture.md). [MIT license](LICENSE).


---



> ## IMPORTANT NOTES
>
> State checks are discrete. Validate and retime plans for the actual robot and current scene before execution.
