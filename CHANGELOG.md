# Changes

## 0.5.0

Other libraries for robots have collected reports of problems and repairs for many years, and Robotics Stack
Exchange and Stack Overflow answer questions about them. For this version, all of them were searched for
situations that can also occur with Axode. 778 of them were tried, and so were the descriptions of
196 real robots and of 146 robots from questions. Most worked already, and are protected by tests now.
The others are repaired or explained.

### Changed

- `TaskDynamics::distance_to_singularity()` compares the rows with the same unit, and no longer depends on
  the choice of the axes. It notices an arm that is stretched out along an axis of the task, which it
  overlooked before. Check the limits that you have chosen for it: 0.02 is a good start. On a
  microcontroller, a control cycle takes 7 % more instructions because of it.
- `TaskDynamics::Update(equation, task)` takes a whole `TrackingTask`, which knows the units of its rows. A
  Jacobian is possible as before.
- The import of URDF files rejects some files that gave a robot without some or all of its parts: files with
  instructions for the program xacro, robots without links, two inertias in the same link, and an
  inertia outside of a link.
- `EncloseInCapsule` and the functions for constraints and costs reject numbers that are infinite or NaN.
- In Python, `DynamicMatrices(model, 1)` is an error. Write `order=1`.
- In Python, the functions of rotations and poses reject a matrix that is no rotation, for example because two
  axes are swapped, and a quaternion whose length is not 1. They returned plausible numbers for them.
- In vcpkg, the import of URDF files is the feature `urdf`.

### Repaired

- **Robots**
  - A `RobotModel` can be used after it was moved. It crashed.
  - `RobotBuilder` makes models with any number of links in a row. From about 15000 on, it ran out of
    memory on the stack.
  - The loop `for (const Body& body : LoadUrdf(file).bodies())` is valid. It read memory that was free
    already.
- **URDF files**
  - A missing moment of inertia is reported. It ended programs that were built for debugging.
  - Axes and quaternions can have any length, and files that give all nine entries of an inertia matrix are
    accepted.
  - The messages about the most frequent mistakes name the reason: an element without an end, a value that
    xacro has to replace first, and a file of xacro that only defines macros.
  - The name of a file can contain any letters on Windows.
- **Rotations**
  - Rotations with six digits or single precision are accepted.
  - `MeanPose` starts with the rotation closest to the sum of all. It could end in a wrong one.
  - `EulerRateMatrix` rejects axes that do not exist.
- **Mechanics**
  - `ConstrainedMotion` ignores constraints of which only rounding errors are left, and passes on NaN. It
    gave huge forces and accelerations, or ignored the constraint without a notice.
- **Control**
  - `DampingDesign` accepts several fast modes with the same frequency, and a task without rows.
  - The control laws no longer reject a correct program close to a singular configuration, for example
    if one row is in millimeters.
  - `FrictionPyramid` accepts axes with six digits or single precision.
  - `LargestViolation` is infinite if a number is NaN or infinite. It overlooked some of them.
  - Capsules whose axes touch each other are pushed apart, and not along one of the axes.
  - `EncloseInCapsule` finds smaller capsules, by up to a factor of five.
  - `Differentiate` never gives bounds that contradict each other.
  - `FeedbackLinearization` rejects a desired inertia that is not symmetric. It read only one half of it.
  - `ElasticTransmission` and `ControlElasticEnergy` reject a result that takes the place of an argument.
    If springs were coupled, the torques were wrong.
  - An `AdaptiveFeedback` without a lower limit keeps working when its range has vanished. It rejected the
    range or became NaN.
- **Microcontrollers**
  - Programs with a `RobotModel` can be linked for processors without atomic instructions, such as the
    Cortex-M0.
  - The warning about slow calculations in Zephyr only appears if the processor has no unit for double
    precision.
  - With the SDK of the Raspberry Pi Pico, FreeBSD and QNX, products of matrices take their memory from
    the stack and not from the heap.
- **Compilers and packages**
  - Before version 14.2, GCC for Windows can silently produce
    [wrong code](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=115049) if several files use the same inline
    functions. Axode, and the programs that use its CMake targets, are compiled without the optimization
    that leads to it.
  - Axode and programs for Windows can be compiled without optimization. They had too many functions for an
    object file.
  - The headers compile after `<windows.h>`, and Visual Studio reads them as UTF-8.
  - A program whose matrices have another storage order or type of index than the compiled library does not
    link. It read wrong numbers.
  - Shared libraries find each other after the installation, export their functions on Windows, and a program
    that hides its symbols can catch a `ModelError`.
  - A project that already has an older Overdot gets a message that says so.
- **Python**
  - An array of ctypes or multiprocessing no longer ends the interpreter.
  - `interpolate` accepts poses that move, as in C++.
  - Editors know the types of `Joint` and `BodyId`.
  - The package can be compiled with Clang.

### Explained

- [docs/questions.md](docs/questions.md) answers 62 questions that people ask most, such as how to find the
  joint positions for a pose of the hand, how to add friction and motor inertias, how to find the force at
  the hand without a sensor, how to describe wheels, drones and closed chains, and why another library has
  another Jacobian. All of its code is tested.
- The documentation of many functions, in C++ and in Python, warns of what users of other libraries have
  stumbled over, for example that the rate of a rotation vector is not the angular velocity.
- [docs/real_time.md](docs/real_time.md) names more calculations that allocate memory: three functions of
  Overdot, and the first product of two large matrices with derivatives. The page said that calculations
  with matrices of a fixed size never do.

## 0.4.0

The first public version.
