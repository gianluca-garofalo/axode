# Axode

Kinematics, dynamics and control of robots, for C++20 and [Eigen](https://eigen.tuxfamily.org).

- **Robot models** from URDF files, or built in the source code from any kind of joints
- **Kinematics and dynamics** with as many time derivatives as a controller needs
- **Control laws** that follow a motion and yield to forces, also for robots with elastic joints, a free
  base or wheels
- **Constraints and costs** for a solver of quadratic programs, with limits, contacts and distances
  between bodies
- **Real time:** no memory is allocated in a control loop, on a computer or on a
  [microcontroller](docs/real_time.md#zephyr)

This controller pulls the hand of a robot to a moving pose:

```cpp
const axode::RobotModel model = axode::LoadUrdf("arm.urdf");
const Eigen::Index nv = model.nv();      // number of joint velocities
axode::Kinematics<1> kinematics(model);  // with one time derivative
axode::DynamicMatrices dynamics(model);
axode::FrameMotion<1> hand(model, "hand");
axode::TrackingTask<1> task(6, nv);
axode::TaskDynamics task_dynamics(6, nv, 0.02);  // fails if the arm is almost stretched out
axode::PdPlus control(6, nv);

// In every cycle, with the measured positions q and velocities v
kinematics.Update(q, v);
dynamics.Update(kinematics);
hand.Update(kinematics);
const axode::EquationOfMotion<>& equation = dynamics.equation_of_motion();
task.Clear();
TrackPose(hand, desired_pose, task);
Check(task_dynamics.Update(equation, task));
// For motions that do not move the hand, such as those of the elbow of an arm with seven joints
others = equation.gravity_torques - joint_damping.cwiseProduct(v);
control.Update(task_dynamics, task, v, stiffness, damping, others);
SendToMotors(control.torques());
```

`desired_pose` also contains the velocity and the acceleration of the goal, so the hand does not lag
behind. [examples/robot_arm.cc](examples/robot_arm.cc) is a complete program of this kind.

The name comes from kinematics: a moving body turns about an axis and slides along it at every
instant, and the surface that this axis sweeps out is called an
[axode](https://en.wikipedia.org/wiki/Screw_axis).

## Parts

Axode consists of parts that you can use separately:

| Part | Contents | Needs |
|---|---|---|
| `spatial` | rotations, poses, twists and wrenches | Eigen |
| `mechanics` | moving frames, equations of motion and what can be done with them | `spatial`, [Overdot](https://github.com/gianluca-garofalo/overdot) |
| `robot` | robot models, their kinematics and dynamics | `mechanics` |
| `urdf` | import of robot models from URDF files | `robot`, [TinyXML-2](https://github.com/leethomason/tinyxml2) |
| `control` | tasks, constraints for optimization, collision avoidance and control laws | `mechanics` |

`robot` and `control` do not need each other. Both use the types of `mechanics`, so the control laws
also work with matrices from a model that is written by hand, or from another library.

Overdot is a small library for numbers that know their time derivatives, for C++20 and Eigen as well.

## Documentation

| Page | Contents |
|---|---|
| [Overview](docs/overview.md) | the functions and classes of each part, conventions, common mistakes |
| [Questions and answers](docs/questions.md) | what people often want to do, and how it is done |
| [Installation](docs/installation.md) | ROS 2, conda, Debian, Conan, vcpkg, CMake, Zephyr |
| [Python](docs/python.md) | the package for Python: what is different from C++, and how it is made |
| [Real-time control](docs/real_time.md) | what to do in a loop that must never be late, also on a microcontroller |
| [Robots](docs/theory/robots.md), [control](docs/theory/control.md) | the formulas, where they come from and why they were chosen |
| [Architecture](docs/architecture.md) | how the code is organized, and why |

## Examples

| Program | Shows |
|---|---|
| [robot_arm.cc](examples/robot_arm.cc) | an arm with seven joints whose hand follows a moving pose |
| [two_link_arm.cc](examples/two_link_arm.cc) | the same control law for a model that is written by hand |
| [elastic_joint.cc](examples/elastic_joint.cc) | a motor torque that contains the fourth derivative of a motion, without deriving anything by hand |
| [compliant_arm.cc](examples/compliant_arm.cc) | an arm in the simulator MuJoCo, which yields like a spring when somebody pushes it |
| [online_trajectory.cc](examples/online_trajectory.cc) | goals that change while the arm is moving, with motions from the library Ruckig |
| [whole_body_control.cc](examples/whole_body_control.cc) | a humanoid robot in MuJoCo; the solver DAQP finds its accelerations and contact forces |
| [zephyr](examples/zephyr) | the control loop of `robot_arm.cc` as a thread of the real-time operating system Zephyr |

The last four need other software. [examples/README.md](examples/README.md) tells how to get it. Two of
the others use the splines of [Knotwise](https://github.com/gianluca-garofalo/knotwise).

## Python

Axode is also a package for Python 3.10 or newer, with the same classes and functions, and with the
arrays of NumPy:

```python
import axode

model = axode.load_urdf("arm.urdf")
kinematics = axode.Kinematics(model, order=1)  # with one time derivative
dynamics = axode.DynamicMatrices(model)

# In every cycle
kinematics.update(q, v)
dynamics.update(kinematics)
torques = dynamics.equation_of_motion.gravity_torques
```

[python/README.md](python/README.md) tells how to install it and shows a controller,
[docs/python.md](docs/python.md) tells what is different from C++, and
[examples/python](examples/README.md#with-python) contains two of the programs above.

## Installation

Axode needs Eigen 3.4 or newer, and TinyXML-2 for URDF files. A CMake project can download Axode by
itself, together with Overdot:

```cmake
include(FetchContent)
FetchContent_Declare(
  axode
  GIT_REPOSITORY https://github.com/gianluca-garofalo/axode.git
  GIT_TAG v0.4.0)
FetchContent_MakeAvailable(axode)

target_link_libraries(my_program PRIVATE axode::urdf axode::control)
```

If it is installed, `find_package(axode REQUIRED COMPONENTS urdf control)` replaces the first part.
[docs/installation.md](docs/installation.md) shows the ways to install it.

## Tests

```bash
cmake --preset release && cmake --build --preset release && ctest --preset release
```

The tests need GoogleTest. On four cores, they take about six minutes to compile, with up to 2.5 GB of
memory per core. They run on Linux with GCC 11 to 14, with Clang 16, 18 and 20 and also with its library
libc++, with Eigen 3.4 and 5, and on processors of the types x86-64, with and without vector
instructions, and 64-bit ARM. For Windows, they were only tried with MinGW-w64 and Wine, and for macOS,
they were only compiled. Those that count allocations of memory only run on Linux.

## Status

Axode is complete, but its interface can still change before version 1.0. [CHANGELOG.md](CHANGELOG.md)
tells what a new version means for existing code.

## License

[BSD 2-Clause](LICENSE)
