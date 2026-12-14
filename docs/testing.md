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
sudo apt-get install -y python3-pytest python3-coverage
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

In the same Bash shell, start from the workspace root. The temporary Python startup hook enables coverage in pytest and its launched ROS processes. The source filter selects the installed `core.py` and `node.py` modules. It excludes test code, generated bindings, launch files and dependencies.

```bash
coverage_dir="$(mktemp -d)"
export COVERAGE_FILE="$coverage_dir/.coverage"
cat > "$coverage_dir/ros.ini" <<'CONFIG'
[run]
parallel = true
branch = true
include =
    */rrt_planner/core.py
    */rrt_planner/node.py
CONFIG
echo 'import coverage; coverage.process_startup()' > "$coverage_dir/sitecustomize.py"
COVERAGE_PROCESS_START="$coverage_dir/ros.ini" PYTHONPATH="$coverage_dir:$PYTHONPATH" \
    python3 -m pytest -v src/rrt-motion-planning/rrt_planner/test
python3 -m coverage combine "$coverage_dir"
python3 -m coverage report -m
python3 -m coverage html
python3 -m webbrowser "file://$PWD/htmlcov/index.html"
```


---



> ## IMPORTANT NOTES
>
> Confirm both `node.py` and `core.py` report executed lines. A standalone core report cannot establish ROS message delivery.
> The graph test uses MoveIt service doubles. It does not verify a live planning scene.
