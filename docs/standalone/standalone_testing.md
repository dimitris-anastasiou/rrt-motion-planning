# `rrt_planner` Standalone Testing

Check the [Python API](standalone_usage.md) and [equations](../architecture.md) without ROS. See [ROS testing](../testing.md) for message transport.


---



## Table of Contents

- [Setup](#setup)
- [Software Tests](#software-tests)
- [Coverage](#coverage)
- [Important Notes](#important-notes)


---



## Setup

From the repository root in the [standalone environment](standalone_usage.md#installation), reinstall after source changes.

```bash
python -m pip install ./rrt_planner pytest coverage
```


---



## Software Tests

In the same environment, run the suite, select the detour test or list the cases.

```bash
python -m pytest rrt_planner/test/unit
python -m pytest rrt_planner/test/unit -k detour
python -m pytest rrt_planner/test/unit --collect-only
```

Inspect `--setup-show` for fixture setup and `-ra` for skips. An empty selection fails collection. The standalone suite runs only unit tests. Add `-ra --setup-show` to the run to inspect fixtures.

| Test file | Checks |
| --- | --- |
| `unit/test_bounds.py` | Joint limits, endpoints and search budgets |
| `unit/test_search.py` | Obstacle detours, blocked paths and repeated samples |


---



## Coverage

From the same shell, measure statements and branches in the installed numerical modules listed in the filter. The filter excludes the ROS adapter, tests and generated files.

```bash
coverage run --branch --include="*/rrt_planner/core.py,*/rrt_planner/path.py,*/rrt_planner/tree.py,*/rrt_planner/validation.py" -m pytest rrt_planner/test/unit
coverage report -m
coverage html
python -m webbrowser "file://$PWD/htmlcov/index.html"
```


---



> ## IMPORTANT NOTES
>
> These checks exercise only the numerical API. ROS transport and physical robot behavior require separate validation.
