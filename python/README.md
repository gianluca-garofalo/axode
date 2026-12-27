# Axode

Kinematics, dynamics and control of robots, for Python and [NumPy](https://numpy.org).

This controller pulls the hand of a robot to a pose, which may move:

```python
import numpy as np

import axode

model = axode.load_urdf("arm.urdf")
nv = model.nv  # number of joint velocities
kinematics = axode.Kinematics(model, order=1)  # with one time derivative
dynamics = axode.DynamicMatrices(model)
hand = axode.FrameMotion(model, "hand", order=1)
task = axode.TrackingTask(6, nv, order=1)
# Its updates fail if the arm is almost stretched out
task_dynamics = axode.TaskDynamics(6, nv, min_distance_to_singularity=0.02)
control = axode.PdPlus(6, nv)
stiffness = np.diag([500.0, 500.0, 500.0, 20.0, 20.0, 20.0])  # in N/m and N m
damping = np.diag([50.0, 50.0, 50.0, 2.0, 2.0, 2.0])
joint_damping = 1.0  # in N m s


def compute_torques(q, v, desired_pose):
    """In every cycle, with the measured positions q and velocities v of the joints."""
    kinematics.update(q, v)
    dynamics.update(kinematics)
    hand.update(kinematics)
    equation = dynamics.equation_of_motion
    task.clear()
    axode.track_pose(hand, desired_pose, task)
    task_dynamics.update(equation, task)
    # For motions that do not move the hand, such as those of the elbow of an arm with seven joints
    others = equation.gravity_torques - joint_damping * v
    control.update(task_dynamics, task, v, stiffness, damping, others)
    return control.torques
```

A pose is a 4 x 4 matrix. The controller has to know how the desired one moves, so it is an array of
the package [Overdot](https://github.com/gianluca-garofalo/overdot) with two time derivatives:

```python
import overdot


def desired_pose(t):
    """The hand moves up and down, and does not turn."""
    height = 0.6 + 0.1 * np.sin(overdot.time(t, order=2))
    return axode.make_pose(overdot.array([0.4, 0.0, height]))


torques = compute_torques(np.full(nv, 0.5), np.zeros(nv), desired_pose(0.0))
```

For a pose that does not move, `overdot.constant(pose)` is enough.
[robot_arm.py](https://github.com/gianluca-garofalo/axode/blob/main/examples/python/robot_arm.py) is a complete
program of this kind.

## Overview

| | |
|---|---|
| models | `load_urdf`, `RobotBuilder`, `RobotModel` with its `Body`, `Joint`, `Inertia` and `Frame`; `lock_joints`, `reroot`, `attach`, `merge_fixed_joints` |
| kinematics | `Kinematics`, `FrameMotion`, `CentroidalDynamics`, `ConfigurationError`, `JacobianPartials` |
| dynamics | `DynamicMatrices`, `InverseDynamics`, `ForwardDynamics`, `external_torques`, `Linearization`, `StateSpace`, `Regressor` |
| mechanics | `EquationOfMotion`, `TaskDynamics`, `VelocityChange`, `DecoupledEquationOfMotion`, `ConstrainedMotion` |
| tasks | `TrackingTask` with `track_pose`, `track_point`, `track_direction`, `track_joints` and others |
| control laws | `PdPlus`, `FeedbackLinearization`, `DampingDesign`, `TaskRegulation`, `EnergyControl`, `ElasticTransmission`, `AdaptiveFeedback` |
| constraints for a solver of quadratic programs | `LinearConstraints` with `limit_motion`, `avoid_collision`, `limit_contact_force`, `roll_wheel` and others; `QuadraticCost` |
| poses | `make_pose`, `exp`, `log`, `interpolate`, `pose_error`, `map_twist`, `map_wrench` and others |

All of them have documentation, for example `help(axode.PdPlus)`, and type hints.

## Conventions

- A twist is `[v, w]`, a wrench `[f, n]`: the linear part comes first.
- The velocity of a frame and its Jacobian are given along the axes of the frame of reference.
- The pose `H_ab` maps the coordinates of points in `b` to those in `a`.
- Quaternions begin with the scalar part, `[w, x, y, z]`.
- A result knows as many time derivatives as its argument `order` says. Without any, it is an ordinary
  array of NumPy, and otherwise one of Overdot.
- Results are copies. They stay as they are when an object is updated.

## Installation

Axode needs the package [Overdot](https://github.com/gianluca-garofalo/overdot). These commands compile both, which
takes several minutes and needs git, a compiler for C++20 and the header files of Python. On Ubuntu,
`sudo apt install git g++ python3-dev` installs them.

```bash
pip install git+https://github.com/gianluca-garofalo/overdot.git@v0.5.0
pip install git+https://github.com/gianluca-garofalo/axode.git@v0.5.0
```

The releases of [Overdot](https://github.com/gianluca-garofalo/overdot/releases) and
[Axode](https://github.com/gianluca-garofalo/axode/releases) contain compiled packages, with which pip needs none
of these: `pip install <file of Overdot>.whl <file of Axode>.whl`.

Prefer them in an environment of conda. Its own standard library of C++ can be older than the compiler
of the system, and importing a package that was compiled with it ends with the message
`GLIBCXX_3.4.31' not found` then. `conda install -c conda-forge libstdcxx-ng` brings a newer one.

## License

BSD 2-Clause. The package also contains compiled code of
[Eigen 3.4.0](https://gitlab.com/libeigen/eigen/-/tree/3.4.0) (MPL 2.0), of
[TinyXML-2](https://github.com/leethomason/tinyxml2) (zlib) and of
[nanobind](https://github.com/wjakob/nanobind) (BSD 3-Clause). Their licenses are a part of it.
