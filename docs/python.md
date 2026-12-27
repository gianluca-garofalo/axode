# Python

The package `axode` for Python contains the same classes and functions as the C++ library, and works
with the arrays of [NumPy](https://numpy.org). Its [README](../python/README.md) tells how to install
and use it. This page tells what is different from C++, and how the package is made.

## From C++ to Python

The names and the order of the arguments are the same, in the style that is usual in Python.

| C++ | Python |
|---|---|
| `Kinematics<1> kinematics(model);` | `kinematics = Kinematics(model, order=1)` |
| `PdPlus control(6, nv);` | `control = PdPlus(6, nv)`: without derivatives |
| `kinematics.Update(q, v);` | `kinematics.update(q, v)` |
| `task.error()`, `equation.mass_matrix` | `task.error`, `equation.mass_matrix`: what begins with a small letter in C++ is an attribute |
| `model.TotalMass()` | `model.total_mass()`: what begins with a capital letter is a function |
| `Joint::Type::kFree` | `Joint.Type.FREE` |
| `Eigen::Isometry3d` | a 4 x 4 array; `make_pose(position, rotation)`, `inverse(pose)` |
| `Eigen::Quaterniond` | an array `[w, x, y, z]`; `rotation_from_quaternion`. A `Rotation` of SciPy ends with `w`: use its `as_matrix()` instead |
| `model.Integrate(q, v, duration, result);` | `result = model.integrate(q, v, duration)` |
| `model.SetJointPosition("elbow", 0.5, q);` | `model.set_joint_position("elbow", 0.5, q)`, which also changes the array `q` |
| `AddExternalWrench(kinematics, frame, wrench, torques);` | `torques = torques + external_torques(kinematics, frame, wrench)` |
| `LimitContactForce({.friction = 0.6}, 0, constraints);` | `limit_contact_force(0, constraints, friction=0.6)` |
| points as the columns of a matrix | points as its rows |
| `std::optional` without a value | `None` |

Where C++ takes numbers with derivatives, Python takes an `overdot.Array`. The
[README of Overdot](https://github.com/gianluca-garofalo/overdot/tree/main/python) explains this type:

```python
import numpy as np

import axode
import overdot

angle = 0.3 * np.sin(2 * overdot.time(0.5, order=2))
rotation = axode.exp(overdot.array([0, 0, angle]))  # knows its first two time derivatives
offset = overdot.constant([0.0, 0.0, 0.2])  # a plain array could also change over time
tip = rotation @ (overdot.array([0.4, 0, angle]) + offset)
velocity = overdot.derivative(tip, 1)  # an ordinary array
```

There are also differences in the behavior:

- **Orders.** In C++, the number of derivatives is a part of the type, such as `Pose<Number<2>>`. In
  Python, every object has an attribute `order`. If it is too small, the message says how many
  derivatives are needed.
- **Errors.** Wrong arguments raise `ValueError` or `TypeError`. Where C++ returns a `Status`, Python
  raises `axode.SingularityError`, for example if an arm is almost stretched out and its hand cannot
  move in all directions. The results are those of the last successful update then, and a control law
  does not accept them. Mistakes in the description of a robot raise `axode.ModelError`.
- **Results are copies.** `equation = dynamics.equation_of_motion` stays the same if `dynamics` is
  updated. The arrays that belong to an object are read-only, because a change would have no effect on
  it. A few packages refuse such arrays with the message `buffer source array is read-only`, for example
  the solvers `daqp` and `quadprog`. Give them copies like `np.array(cost.hessian)`.
- **Type hints.** Whether a result is an ordinary array or one with derivatives depends on the arguments,
  so its type is `NDArray | overdot.Array`. For a type checker, use `overdot.value(x)` where you need an
  ordinary one.
- **Threads and processes.** Threads calculate one after the other, because each call holds the lock of
  Python, and every thread needs its own `Kinematics`. Processes calculate at the same time. Arrays of
  Overdot can be sent to them, but robots and the objects made from them cannot
  (`cannot pickle 'axode._axode.RobotModel' object`). Load the robot in every process, for example with
  the arguments `initializer` and `initargs` of `multiprocessing.Pool`.
- **Your own modules in C++.** They can take and return arrays of Overdot, as its README shows. Do not
  pass robots or other objects of Axode to them: if the module was compiled with other options, such as
  `-march=native`, their matrices lie at other places in the memory, and the program crashes. Load the
  robot in the module instead.

## Inverse kinematics

This function finds joint positions for a pose of the hand. It does the same as
[the one in C++](questions.md#how-do-i-find-the-joint-positions-for-a-pose-of-the-hand), where you also find
what to do if it returns nothing:

```python
def find_configuration(model, frame, goal, q, tolerance=1e-9):
    """Returns None if the goal is out of reach, or if the search gets stuck on the way."""
    lower, upper = model.limits.lower, model.limits.upper
    kinematics = axode.Kinematics(model, order=0)
    motion = axode.FrameMotion(model, frame, order=0)
    task = axode.TrackingTask(6, model.nv, order=0)
    for _ in range(100):
        kinematics.update(q)
        motion.update(kinematics)
        task.clear()
        axode.track_pose(motion, overdot.constant(goal), task)
        error = task.error
        if np.linalg.norm(error) < tolerance:
            return q
        # A joint at its limit rests while the error pushes it outward
        j = task.jacobian
        j = j * (np.clip(q - j.T @ error, lower, upper) != q)
        # Damped least squares. The damping vanishes close to the goal.
        damping = 1e-9 + 1e-2 * error @ error
        step = -j.T @ np.linalg.solve(j @ j.T + damping * np.eye(6), error)
        step /= max(1, 2 * np.abs(step).max())  # at most half a radian
        q = np.clip(q + step, lower, upper)
    return None
```

## Speed

One cycle of the controller in [compliant_arm.py](../examples/python/compliant_arm.py), for an arm with
seven joints, takes about 24 µs on a PC. The same calculations take 8 µs in C++. Each call costs less
than 1 µs more in Python, mainly for the conversion of the arrays, so larger robots lose less.

This is fast enough for 1000 cycles per second. But Python cannot guarantee that every cycle ends in
time, because it can pause at any moment, for example to delete objects. On a real robot, a loop that
must never be late belongs in a program in C++: see [real-time control](real_time.md).

## How the package is made

In a copy of this repository, `pip install .` compiles and installs the package. It takes Overdot from
another folder with the option `-C cmake.define.FETCHCONTENT_SOURCE_DIR_OVERDOT=<folder>`, and downloads
it otherwise.

For work on the package itself, the option `AXODE_PYTHON` makes it a part of the normal build. It needs
[nanobind](https://nanobind.readthedocs.io), which connects C++ and Python. The folder
`build/release/python` then contains the packages `axode` and `overdot`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install nanobind nanobind-backend numpy pytest
cmake --preset release -DAXODE_PYTHON=ON
cmake --build --preset release && ctest --preset release
PYTHONPATH=build/release/python python examples/python/robot_arm.py
```

[cibuildwheel](https://cibuildwheel.pypa.io) makes and tests the files with the extension `.whl` that
pip installs without a compiler. On Linux, it needs Docker: `pipx run cibuildwheel --platform linux`.

| File or folder | Contents |
|---|---|
| `pyproject.toml` | the name, the version and the dependencies of the package, and how it is built |
| `python/src` | the module in C++, which converts arguments and results |
| `python/package` | the files in Python |
| `python/tests` | the tests |
| `python/licenses` | the licenses of the libraries that are compiled into the package |
| `python/wheel_dependencies.cmake` | these libraries, if pip or cibuildwheel makes the package |
| `ruff.toml` | the style of all files in Python; `ruff check` and `ruff format` apply it |
