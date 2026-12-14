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
python -m pytest rrt_planner/test/test_core.py
python -m pytest rrt_planner/test/test_core.py -k detour
python -m pytest rrt_planner/test/test_core.py --collect-only
```

| Test file | Checks |
| --- | --- |
| `test_core.py` | Joint intervals, exact endpoints, blocked connections, detours and sample spacing |


---



## Coverage

From the same shell, measure statements and branches in the installed `core.py` module. The filter excludes the ROS adapter, tests and generated files.

```bash
coverage run --branch --include="*/rrt_planner/core.py" -m pytest rrt_planner/test/test_core.py
coverage report -m
coverage html
python -m webbrowser "file://$PWD/htmlcov/index.html"
```


---



> ## IMPORTANT NOTES
>
> These checks exercise only the numerical API. ROS transport and physical robot behavior require separate validation.
