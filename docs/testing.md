# `rrt_planner` ROS 2 Testing

Check the [ROS interface](ros2-usage.md) alongside the [numerical tests](standalone/standalone_testing.md). See [architecture](architecture.md) for state conventions.


---



## Table of Contents

- [Setup](#setup)
- [Software Tests](#software-tests)
- [Coverage](#coverage)
- [Important Notes](#important-notes)


---



## Setup

After the [Jazzy build](../README.md#building-the-package), use a shell with no active virtual environment and an unused ROS domain. No robot or simulator is required.

```bash
cd ~/rrt_planner_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export ROS_DOMAIN_ID=47
sudo apt-get install -y python3-pytest python3-pytest-cov python3-coverage
```


---



## Software Tests

In the sourced workspace root, run all package tests and inspect the results.

```bash
colcon test --packages-select rrt_planner --event-handlers console_direct+
colcon test-result --verbose
```

Select the graph test alone from the same shell.

```bash
colcon test --packages-select rrt_planner --event-handlers console_direct+ --pytest-args ' -k' test_graph
colcon test-result --verbose
```

List the collected tests without running them.

```bash
python3 -m pytest src/rrt-motion-planning/rrt_planner/test --collect-only
```

| Test file | Checks |
| --- | --- |
| `test_core.py` | Joint intervals, exact endpoints, blocked connections, detours and sample spacing |
| `test_graph.py` | Namespaced launch, remapped feedback, MoveIt service doubles, joint ordering and waypoint times |


---



## Coverage

From the sourced workspace root, use the Ubuntu 24.04 `pytest-cov` package to collect fresh counters across the test process and the launched Python node. The installed `rrt_planner` module contains `core.py`, `node.py` and `__init__.py`. Tests, launch descriptions, generated bindings and system dependencies are outside the source filter.

```bash
python3 -m pytest -v src/rrt-motion-planning/rrt_planner/test \
    --cov=rrt_planner --cov-branch --cov-report=term-missing --cov-report=html
python3 -m webbrowser "file://$PWD/htmlcov/index.html"
```


---



> ## IMPORTANT NOTES
>
> Confirm both `node.py` and `core.py` report executed lines. A standalone core report cannot establish ROS message delivery.
> The graph test uses MoveIt service doubles. It does not verify a live planning scene.
