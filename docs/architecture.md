# Architecture

`rrt_planner.core` coordinates search. `tree.py` stores parents and finds nearest vertices, `validation.py` samples edges and `path.py` checks shortcuts. `moveit.py` shares one deadline across service requests. `trajectory.py` assigns waypoint times. `rrt_planner.node` translates ROS messages, validates feedback and publishes results. See [ROS 2 Usage](ros2-usage.md), [Standalone Usage](standalone/standalone_usage.md), [ROS 2 Testing](testing.md) and [Standalone Testing](standalone/standalone_testing.md).


---



## Table of Contents

- [Search](#search)
- [Edge validation](#edge-validation)
- [Path output](#path-output)
- [Important Notes](#important-notes)


---



## Search

`core.Planner` works on a box of bounded revolute joint positions. It validates the start and goal and tries a direct edge first. Otherwise each iteration samples either the exact goal or a uniform configuration inside the box. For nearest vertex $q$ and sample $s$, the new vertex is $q + (s-q) min(1, step/‖s-q‖)$. Coincident samples are skipped.


---



## Edge validation

An edge of length $d$ is divided into at least $⌈d/resolution⌉$ intervals. The validity callback checks the interpolated states, including the destination. Only accepted extensions acquire a parent. The final edge to the exact IK result must pass the same test. Budget exhaustion returns an empty path.


---



## Path output

The planner follows parent indices to the root. From each retained configuration it tries the furthest reachable successor and keeps the sampled shortcut. The ROS adapter requests IK seeded from feedback and uses MoveIt state validity for each sample. It maps returned joints by name, then computes nominal segment times from maximum joint displacement divided by the speed setting. No controller action is sent.


---



> ## IMPORTANT NOTES
>
> State checks are discrete. Validate and retime plans for the actual robot and current scene before execution.
