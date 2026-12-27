# Architecture

This page explains how the code is organized. The mathematics behind it is in the notes on
[robots](theory/robots.md) and [control](theory/control.md).

## Parts

```mermaid
graph BT
  overdot[Overdot] --> Eigen
  spatial --> Eigen
  subgraph Axode
    mechanics --> spatial
    robot --> mechanics
    control --> mechanics
    urdf --> robot
  end
  mechanics --> overdot
  urdf --> tinyxml2
```

An arrow means "needs".

Every part has its own folder and its own CMake target, and a program links only the parts it uses. The
part `urdf` can be left out, because it is the only one that needs TinyXML-2. All parts have the same
version and share the namespace `axode`.

**Libraries of their own** are what people also use without the rest.
[Overdot](https://github.com/gianluca-garofalo/overdot) provides numbers that know their time derivatives, which are
useful outside of robotics as well. Splines are useful even without derivatives, so
[Knotwise](https://github.com/gianluca-garofalo/knotwise) knows neither Overdot nor Axode: a spline accepts any type
of number as the time, and with the numbers of Overdot, it returns derivatives. Axode does not need
Knotwise. Only its examples do.

### What belongs where

- **`spatial`** describes rigid-body geometry for any type of number, so it does not need Overdot.
  Where a formula contains a rate of change, the function takes it as an argument.
- **`mechanics`** contains the types that `robot` provides and `control` needs, and calculations that
  turn equations of motion into others. Gains, errors and limits belong to `control`; links and joints
  belong to `robot`.
- **`robot` and `control` do not know each other.** Control laws receive matrices, whether they come
  from `robot`, from a hand-written model or from another library.

A forgotten dependency is an error of the compiler. Every part has its own include folder, before and
after the installation, and sees only those of the parts it needs.

## Time derivatives

Controllers need time derivatives of poses, Jacobians and matrices, often several orders of them. They
are part of the numbers. A formula that is written for `Number<k>` is therefore correct for every
order.

- The type states what is known. A result of Overdot knows as many derivatives as all of its inputs do,
  and asking for more does not compile.
- Fewer derivatives have to be requested with `Truncate`, so that none gets lost by accident.
- A plain matrix does not mix with numbers. It could be constant, or its derivatives could be unknown.

Where a closed formula is much faster than an algorithm that runs on such numbers, it is used instead.
For example, solving linear equations needs only one factorization of a plain matrix for all derivatives.

The types of Axode say how many derivatives they compute: `TaskDynamics<2>` provides two of them. The
default is none, and then all results are plain matrices. The arguments may know more than necessary,
but not less.

## Objects for control loops

A control loop must not allocate memory, because nobody can say how long this takes. On the other hand,
the sizes of the matrices depend on the robot, which may come from a file. So everything that belongs
into such a loop reserves its memory before the loop begins. There are three kinds of types:

| Kind | Examples | How it is used |
|---|---|---|
| Calculation | `Kinematics`, `TaskDynamics`, `PdPlus` | It is created once, for a robot or for given sizes. `Update` computes the results, and functions such as `torques()` return references to them |
| Collection | `TrackingTask`, `LinearConstraints`, `QuadraticCost` | It is created with room for a number of rows. In every cycle, `Clear` empties it, and functions such as `TrackPose(hand, goal, task)` add rows |
| Value | `Pose`, `Status`, the point that `MapPoint` returns | Its size is fixed by its type, so it needs no memory from the heap. It is passed and returned like a number |

- **The last argument** of a function is the one that it changes: a collection, or a vector or matrix of
  the right size that receives the result.
- **Nothing changes its size** after it was created. An argument of another size is an error.
- **A calculation copies its arguments.** It never refers to a matrix that no longer exists, and any
  expression of Eigen can be an argument.
- **Results stay valid** until the next `Update` of the same object. Make a copy to keep them longer.

The number of joints is not a part of the types. One compiled library therefore works for every robot,
also for one that is read from a file, and a program contains the code of a calculation only once.

## Robots

- **A model never changes** after `RobotBuilder` or `LoadUrdf` has checked and created it. Threads can
  share it, and a copy costs almost nothing. Functions such as `Reroot` return another model.
  [Microcontrollers](real_time.md#several-threads) are an exception: there, create all objects
  before the other threads start.
- **Bodies and frames know their model.** If one of another model is used by accident, for example of
  the arm before a gripper was attached, this is reported as an error. The library does not return the
  pose of the wrong body.
- **The kinematics are computed once** for every state of the robot, and the other calculations take
  them as their input. Only `InverseDynamics` does without them, because that is faster.
- **A joint that follows another one**, like the second finger of a gripper, has no coordinate of its
  own. It uses that of its leader, so the algorithms add up what all joints of a coordinate contribute.
  No constraint has to be solved, and every control law works without changes.

## What is compiled

`mechanics`, `robot`, `urdf` and `control` are compiled libraries. Their headers check the sizes of the
arguments and copy them; the calculations themselves are in the source files, for all orders of
derivatives that the documentation mentions. Programs therefore compile faster, and calculations for
several robots share the same code. `spatial` and Overdot consist of headers, because they accept any
type of number.

## The package for Python

The folder `python` contains the package `axode` for Python. Its functions only convert arguments and
results, with the help of [nanobind](https://nanobind.readthedocs.io); all calculations run in the
library. [python.md](python.md) describes the package for its users.

- **One class for all orders.** `Kinematics<0>` to `Kinematics<4>` are one class in Python, which asks
  for the order when an object is created.
- **Arrays with derivatives have a type of their own**, `overdot.Array`, like those of PyTorch or JAX.
  Arrays of NumPy could contain single numbers with derivatives as objects. But then an ordinary array
  would count as constant without a warning, and a product of matrices would take about 100 times as
  long.
- **One file per platform** fits all versions of Python from 3.10 on, because the module only uses the
  part of Python's interface that does not change. The code of nanobind is in a package of its own,
  `nanobind-backend`. All modules share it, so Axode recognizes the arrays of Overdot although the two
  are compiled separately. Both contain the C++ class of these arrays, and when it changes, so does a
  number that Axode compares when it is imported.

## Versions

Axode 0.5 works with every version 0.5 of Overdot, from the one that is named in
[CMakeLists.txt](../CMakeLists.txt) on. Before version 1.0, a new second number means that the interface
has changed, and a new third number that only errors were corrected or something was added.

## Style

- Names follow the
  [C++ style guide of Google](https://google.github.io/styleguide/cppguide.html#Naming). Functions
  that extend the standard library or Eigen keep the names they have there, such as `sin`.
- Functions check their arguments, such as the sizes of matrices or whether a mass matrix is symmetric,
  and throw `std::invalid_argument`. Where a matrix has to be positive definite, they also reject one
  that is singular apart from rounding errors, instead of returning huge numbers. Mistakes that the
  types reveal do not compile, and the message says what to do instead.
- Only `internal/require.h` throws exceptions, and nothing catches them. In a program that is compiled
  without exceptions, the same functions write the message to `stderr` and call `std::terminate`.
- What can fail although the program is correct returns a `Status`. The only reason is the configuration
  of the robot: the hand of an arm that is stretched out, for example, cannot move in all directions.
- What users must not rely on is in the folder `internal` and in the namespace of the same name.

`.clang-format`, `.clang-tidy` and, for Python, `ruff.toml` contain the rules that a program can check.

## Tests

- **Derivatives** are compared with those from Cauchy's integral formula. It evaluates the same
  formula for complex times around the instant and is accurate for all orders, in contrast to finite
  differences.
- **Algorithms for robots** are compared with a second implementation, which is slow but as simple as in
  a textbook. The robots have all kinds of joints, branches, and arbitrary axes and inertias.
- **Mistakes that must not compile** are in the files `misuse.cc`. The tests compile them one by one
  and compare the message of the compiler.
- **A program without exceptions**, `without_exceptions.cc`, is compiled together with the sources of the
  library. It checks that a mistake ends the program with a message.
- **Singular cases** are tested with hundreds of matrices each. With a single one, a wrong criterion
  can pass by luck, because the outcome depends on rounding errors.
- **Allocations of memory** are counted where a function promises that there are none.
- **Examples** check their own results.
- **The code of `README.md` and `questions.md`** is a part of the tests in `tests/questions`, between lines
  such as `// begin name` and `// end`. A test of the package for Python compares both.
- **The package for Python** has tests that compare its results with formulas in NumPy. The examples in
  its documentation are tests as well.
- **The installation** is tested by building the examples with the installed library.
