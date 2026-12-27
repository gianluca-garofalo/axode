# Real-time control

This page is for control loops that must never be late, on a computer with Linux or on a
microcontroller. The example [zephyr](../examples/zephyr) shows such a loop: a thread of the
real-time operating system [Zephyr](https://zephyrproject.org) that runs once per millisecond.

Axode and Overdot do not use any function of an operating system, except for `LoadUrdf`, which reads a
file.

## Memory

In general, there is no limit for the time that an allocation of memory takes. So create all objects
before the loop begins. They reserve the memory that they need, and from the first cycle on, none of
these allocates any:

- `Update` of all calculations, such as `Kinematics`, `ForwardDynamics`, `TaskDynamics` and `PdPlus`
- functions that add something to an object, such as `TrackPose` and `LimitMotion`
- functions that write into their last argument, such as `RobotModel::Integrate`
- calculations with numbers, poses, twists and matrices of a fixed size, except for `PseudoInverse`,
  `NullSpaceBasis` and `SmoothNullSpaceBasis` of Overdot
- `Spline::Evaluate`, `Spline::EvaluateDerivative` and `SmoothingFilter::Update` of the library
  [Knotwise](https://github.com/gianluca-garofalo/knotwise)

What returns a vector or a matrix whose size is not a part of its type allocates memory for it, and so
does a copy of an object. In formulas of your own, Eigen needs `noalias()` to calculate a product without
a temporary copy:

```cpp
torques.noalias() = gravity_torques - damping * v;
```

This works for a sum that begins with a vector, to which products of a matrix and a vector are added.
`damping * v + torques` and `damping * (v - desired_v)` need memory in spite of `noalias()`.

If an argument contains a product of matrices, calculate the product in this way before the call. Some
functions need a temporary copy of it otherwise.

On processors with vector instructions, such as those of a PC, a product of two matrices with derivatives
and more than about ten rows allocates memory in the first cycle, and again whenever its size differs from
the one before. `a.lazyProduct(b)` does not.

`Kinematics` and all others write their results into the same memory in every cycle. The control loop of
[robot_arm.cc](../examples/robot_arm.cc) needs neither allocations nor system calls. On Linux, lock the
memory with `mlockall` and give the thread the policy `SCHED_FIFO`, as in any other real-time program.
The first cycles take longer, because the processor does not have the program in its caches yet: on a PC,
the first one took 0.1 ms instead of 6 µs. So calculate a few before the motors are switched on.

The products of large matrices use some memory on the stack for a short time, about 16 n² bytes for
matrices with n rows and columns: 1 kB for 7 rows, and 18 kB for 33. Eigen takes it from the heap
instead if one of the matrices needs more than 128 kB, which can happen for robots with more than 128
degrees of freedom.

In a program that is compiled with OpenMP, Eigen divides such products among several threads, for example
in `TaskDynamics` with 25 rows for 50 velocities. That needs memory in every cycle, and the loop has to wait
for threads without its priority. Call `Eigen::setNbThreads(1)` before the loop to switch this off.

On a microcontroller, Eigen has to be told how to reserve memory on the stack. Overdot does this if the
program is built with CMake. Otherwise, for example with PlatformIO or the Arduino IDE, compile with
`-DEIGEN_ALLOCA=__builtin_alloca`, or every such product takes its memory from the heap. With Clang for a
Cortex-M, Eigen always takes the heap, so use GCC.

## Calculations that iterate

Most calculations consist of the same steps in every cycle. A few repeat a step until the result is
accurate enough. Their number of steps is limited, but it depends on the values:

- `DampingDesign`, `SmallestEigenvector` and `EncloseInCapsule` compute eigenvalues.
- `JointPositionsAtRest` and `MeanPose` stop after 100 steps at the latest.

## Errors

There are two kinds of errors:

- **What can happen in a correct program** is reported by a `Status`. For example, `TaskDynamics::Update`
  fails if an arm is almost stretched out, so that its hand cannot move in all directions.
- **Mistakes in the program**, such as a matrix of a wrong size, throw exceptions. They need memory and
  time, but they do not occur in a program that has been tested. Numbers that are infinite or not a
  number are rejected in the same way where measurements enter, that is, by `Kinematics` and
  `InverseDynamics`, and where torques leave, that is, by the control laws. Other functions pass them on.
  So check what the sensors deliver before you use it.

If the calculation for a task fails, the program can change to a control law for the joints, which works
in every configuration. This one lets the arm come to rest:

```cpp
axode::TaskDynamics task_dynamics(6, nv, 0.02);
// In every cycle
const axode::Status status = task_dynamics.Update(equation, task);
if (status.ok()) {
  control.Update(task_dynamics, task, v, stiffness, damping, others);
  torques = control.torques();
} else {
  torques = equation.gravity_torques - joint_damping.cwiseProduct(v);
}
```

The number `0.02` is the smallest distance to a singular configuration, see `task_dynamics.h`. Without it,
the update only fails if rounding errors would spoil the results. Long before that, the torques would
exceed the limits of a real robot.

The arm then stays where it came to rest, even if its goal returns. To let it follow the goal as far as it
can, and leave the singular configuration later, add the torques $-J^T K e$ of the spring between the hand
and its goal. They need the Jacobian and the error of the task, but not its dynamics.

Axode can also be compiled without exceptions, with `-fno-exceptions`. A mistake then writes the
message to `stderr` and calls `std::terminate`. The same happens to an exception that nobody
catches, so in both cases the program can install a function that stops the robot:

```cpp
std::set_terminate([] {
  SwitchOffMotors();
  std::abort();
});
```

Compile Axode and the program with the same setting. Otherwise, it is not certain that a
mistake leads to an exception in those parts of the program that could catch it.

Without exceptions, GCC 10 to 14 also need the option `-fno-allocation-dce`. Otherwise,
[Eigen 5.0 and older](https://gitlab.com/libeigen/eigen/-/merge_requests/3792) do not notice when
there is no memory left for a matrix, and the program writes to the address 0. The modules for Zephyr
add this option.

## Several threads

An object such as `Kinematics` belongs to one thread. A `RobotModel` never changes, so all threads can
use the same one.

The compilers for microcontrollers, such as the one in Zephyr's SDK, come with a C++ library for a
single thread (`Thread model: single`). Copies of a model share their data and count their owners, and
nothing protects this counter there. The same is true for exceptions that are being handled. So create
the objects of all threads before the other threads start, as the example does, and compile without
exceptions, or let only one thread handle them.

## Zephyr

[installation.md](installation.md#zephyr) shows how to add Axode to a workspace. The example
[zephyr](../examples/zephyr) contains most of the settings that are explained here.

- **Processor:** it needs a floating-point unit with double precision, for example a Cortex-M7 as in
  the STM32H7, the i.MX RT1060 and RT1170 or the SAM V71. Otherwise, the calculations take about 12
  times as many instructions. The compiler only uses this unit if Zephyr knows about it, and
  CMake prints a warning if it does not. This concerns most processors with a Cortex-M55 or
  Cortex-M85. The file [Kconfig](../examples/zephyr/Kconfig) of the example shows how an application
  changes it.
- **Period:** `K_MSEC` rounds up to whole ticks of the system clock. An emulated board has 100 of them
  per second, so that a loop with a period of 1 ms would take 10 ms. Set
  `CONFIG_SYS_CLOCK_TICKS_PER_SEC` to a multiple of the frequency of the loop.
- **Priority:** no thread interrupts a thread with a negative priority. The system work queue, which
  many drivers use, has the priority -1. With `CONFIG_SYSTEM_WORKQUEUE_PRIORITY=5`, a control thread
  with the priority 1 can interrupt it.
- **Stack:** Eigen puts intermediate results on the stack. In the example, 5 kB of 16 kB are used, but a
  single product of two matrices with 33 rows and columns needs 18 kB. `CONFIG_HW_STACK_PROTECTION=y`
  stops a thread whose stack is too small. On a Cortex-M7, however, it only guards the few bytes next to
  the stack, which a large matrix can skip. So measure how much of the stack is used, as the example
  does. By default, `main` only has 1 kB. To make a model takes about 3 kB for any number of joints, so
  set `CONFIG_MAIN_STACK_SIZE`.
- **Errors:** Zephyr calls `k_sys_fatal_error_handler` after errors that nobody handles, for example
  an overflow of a stack, or a mistake that ends in `std::terminate`. Define this function in the
  application and stop the motors there.
- **Exceptions:** Zephyr compiles without them. `CONFIG_CPP_EXCEPTIONS=y` switches them on, and the
  program needs 17 kB more flash memory.
- **Assertions:** `CONFIG_ASSERT=y` switches on those of Zephyr, and also those of Eigen, which find
  mistakes in formulas of your own. A cycle then takes about a fifth more instructions.
- **Optimization:** without `CONFIG_SPEED_OPTIMIZATIONS=y`, a cycle takes 2.7 times as many
  instructions. The program then needs 50 kB less flash memory.

This is what the control law of the example needs, with its arm and with a robot whose 33 joints form
one chain:

| | 7 joints | 33 joints |
|---|---|---|
| instructions per control cycle, on a Cortex-M7 | 130,000 | 611,000 |
| stack for a control cycle | 5 kB | 12 kB |
| stack to make the model | 3 kB | 3 kB |
| heap for the model | 7 kB | 40 kB |
| heap for the controller | 19 kB | 96 kB |

The number of instructions hardly changes: in 500 cycles of the example, it was between 129,300 and
131,000. The whole program needs 220 kB of flash memory, which includes Zephyr, a simulation of the arm
and the output of text. The number of joints makes no difference for it.

Models can be made with `RobotBuilder`, as in the example, or by `ParseUrdf` from a text in the flash
memory. `ParseUrdf` needs 2 kB more stack and 66 kB more flash memory, or 47 kB without
`CONFIG_SPEED_OPTIMIZATIONS`.

The example runs in an emulator, which counts instructions but does not know how long a real processor
takes for them. Measure the time of a cycle on your board.
