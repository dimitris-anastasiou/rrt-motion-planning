# Standalone Usage

Use the numerical core without ROS. See [Architecture](../architecture.md), [ROS 2 Usage](../ros2-usage.md) and [Standalone Testing](standalone_testing.md).


---



## Table of Contents

- [Installation](#installation)
- [Python API](#python-api)
- [Important Notes](#important-notes)


---



## Installation

From the repository root in an unsourced Python 3.10+ shell, create an isolated environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./rrt_planner
```


---



## Python API

From the same environment, run this small numerical example.

```bash
python - <<'PY'
import numpy as np
from rrt_planner.core import Planner

planner = Planner([-1, -1], [1, 1], resolution=0.03)
path = planner.plan([-0.8, 0], [0.8, 0], lambda q: np.linalg.norm(q) > 0.35, seed=42)
assert path and all(np.linalg.norm(q) > 0.35 for q in path)
print(path[0], path[-1], len(path))
PY
```

Expect a path from `[-0.8, 0]` to `[0.8, 0]` around a disk in joint space. `Planner(lower, upper, step, resolution, goal_bias, iterations)` takes radians in a consistent order. `plan(start, goal, valid, seed)` calls `valid` on each sampled configuration. Return True for a valid state. Failure produces an empty list. The Python caller owns the validity source and its latency.


---



> ## IMPORTANT NOTES
>
> State checks are discrete. Validate and retime plans for the actual robot and current scene before execution.
