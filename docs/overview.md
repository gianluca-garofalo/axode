# Overview

What the parts of Axode contain. Every row of a table is a header, for example
`#include <axode/spatial/pose.h>`, and its comments explain the details.
[Questions and answers](questions.md) begins with the task instead, such as inverse kinematics or a load
in the hand.

## `spatial`

Poses, rotation matrices and quaternions are the types of Eigen. This part adds what Eigen does not
have. All functions accept any type of numbers.

| Header | Contents |
|---|---|
| `pose.h` | `Pose<Scalar>`, `Compose`, `MapPoint`, `MapTwist`, `MapWrench`, `Adjoint` |
| `twist.h` | `Skew`, `Hat`, `CrossMotion`, `CrossForce` |
| `exponential.h` | `Exp` and `Log` for rotations and poses |
| `rotation.h` | `AngularVelocity`, `QuaternionRate`, `EulerRateMatrix`, modified Rodrigues parameters |
| `interpolate.h` | `Interpolate`: a screw motion between two poses |
| `pose_error.h` | `PoseError`, `RotationError`: what a tracking controller feeds back |
| `mean_pose.h` | `MeanPose` |

`Exp` and `Log` are exact for every angle up to half a turn. With numbers that carry derivatives,
this includes the derivatives close to the identity, where a tracking controller works.

## `mechanics`

| Header | Contents |
|---|---|
| `moving_pose.h` | `Velocity` and `BodyTwist` of a pose with derivatives, and back |
| `moving_frame.h` | `MovingFrame`: a pose with its Jacobian; `Compose`, `Inverse`, `BodyJacobian` |
| `equation_of_motion.h` | `EquationOfMotion`: `M`, `C` and `g` |
| `velocity_change.h` | `VelocityChange`: the same equation for another velocity of the system |
| `decoupled_equation_of_motion.h` | `DecoupledEquationOfMotion`: a block-diagonal mass matrix, for example for a free base |
| `task_dynamics.h` | `TaskDynamics`: the equation of motion of a task, such as that of a hand |
| `constrained_motion.h` | `ConstrainedMotion`: acceleration and forces, for example of a standing robot |
| `status.h` | `Status`: whether a calculation was possible in the present configuration; `Check` |

`EquationOfMotion` and `MovingFrame` are what robot models provide and control laws need. The matrices
of another library can be filled in:

```cpp
axode::EquationOfMotion equation(nv);
axode::MovingFrame<1> hand(nv);
// In every cycle
equation.mass_matrix = mass_matrix;
equation.coriolis_matrix = coriolis_matrix;
equation.gravity_torques = gravity_torques;
hand.pose = axode::PoseFromVelocity(pose, jacobian * v);
hand.jacobian = overdot::views::WithDerivatives(jacobian, jacobian_rate);
```

Some libraries fill only the upper triangle of the mass matrix. Then use
`mass_matrix.selfadjointView<Eigen::Upper>()`; an incomplete matrix is rejected.

What is attached to a moving frame does not change with respect to it. This has to be said, because a
plain pose or point could also be one of which the velocity is not known:

```cpp
Compose(hand, overdot::Constant(tool_in_hand), tool);  // with its Jacobian
const auto tip = axode::MapPoint(hand.pose, overdot::Constant(tip_in_hand));
const Eigen::Vector3d velocity_of_the_tip = overdot::Derivative<1>(tip);
```

## `robot`

| Header | Contents |
|---|---|
| `robot_builder.h` | `RobotBuilder`: a robot that is described in the source code |
| `robot_model.h` | `RobotModel`: a tree of bodies; `Body`, `Mimic` for joints that follow others, `Frame`, `Limits` |
| `joint.h` | `Joint`: hinges, sliders, spherical and free joints, and any other sequence of screw motions |
| `inertia.h` | `Inertia` of a rigid body, `MapInertia` |
| `configuration.h` | `ConfigurationError` for controllers of all joints; `Velocity`, `ConfigurationRate`, `ConfigurationFromVelocity`, `DofPositions` |
| `kinematics.h` | `Kinematics`: poses and velocities of all bodies and frames |
| `frame_motion.h` | `FrameMotion`: the `MovingFrame` of a frame of the robot, or of one that is attached to it |
| `dynamic_matrices.h` | `DynamicMatrices`: the `EquationOfMotion`, with a choice of the Coriolis matrix |
| `centroidal_dynamics.h` | `CentroidalDynamics`: center of mass, momentum and potential energy |
| `inverse_dynamics.h` | `InverseDynamics`: the torques for a motion, without the matrices |
| `forward_dynamics.h` | `ForwardDynamics`: the acceleration for given torques, without the matrices |
| `external_wrench.h` | `AddExternalWrench`: the torques of a force and a moment that act on a frame |
| `jacobian_partials.h` | `JacobianPartials`: the derivatives of a Jacobian with respect to the coordinates |
| `linearization.h` | `Linearization` of the equation of motion, and its `StateSpace` |
| `regressor.h` | `Regressor`: the equation of motion as a linear function of the inertial parameters |
| `model_operations.h` | `MergeFixedJoints`, `LockJoints`, `WithInertialParameters`, `Reroot`, `Attach` |
| `graphviz.h` | `ToGraphviz`: a diagram of the bodies and joints |

A model never changes after it was created. A calculation, such as `Kinematics`, is an object that is
made for a model and reserves its memory for it.

The number in `Kinematics<1>` says how many time derivatives it computes. `Kinematics<2>` also needs
the acceleration, `kinematics.Update(q, v, a)`, or the configuration as a function of time,
`kinematics.Update(path(overdot::Time<2>(t)))`.

In a real arm, the motors behind the gears are often a large part of the inertia. A controller only needs
them in the mass matrix: add the inertia of each rotor, multiplied by the square of its gear ratio, to
the diagonal in a copy of the `EquationOfMotion`. If `ForwardDynamics`, `Linearization` and all others
have to know about it, describe the rotor as another link, with the same parent, joint and placement as
the link that it drives. Let it follow this joint, with the gear ratio as `multiplier`.

The joints appear in `q` and `v` in the order of the tree, which need not be the one in which they were
described: one branch after the other, and the branches of a link in the order of their description.
`model.SetJointPosition("elbow", position, q)` writes a position by the name of its joint, and
`model.FindJoint("elbow").q_index` says where it is. If a robot has spherical or free joints, `q` has more
entries than `v`, because their orientation is a quaternion. `joint.h` explains both. A joint that follows
another one, like the second finger of many grippers, has no entry of its own. `JointPosition`,
`SetJointPosition` and `JointLimits` take care of that.

## `urdf`

| Header | Contents |
|---|---|
| `urdf.h` | `LoadUrdf`, `ParseUrdf`: a `RobotModel` from a file or a text; `UrdfOptions` |

Shapes, materials, transmissions, and the damping and friction of joints are ignored. A xacro file has to
be processed first.

This is the only part that needs another library besides Eigen. The option
`-DAXODE_BUILD_URDF=OFF` leaves it out.

## `control`

| Header | Contents |
|---|---|
| `tracking_task.h` | `TrackingTask`: how far the robot is from its reference; `TrackPoint`, `TrackDirection`, `TrackOrientation`, `TrackPose`, `TrackJoints` and `TrackCoordinates` add rows to it |
| `tracking_control.h` | `PdPlus`, `FeedbackLinearization`: control laws that follow a reference |
| `damping_design.h` | `DampingDesign`: the damping that belongs to a stiffness |
| `linear_constraints.h` | `LinearConstraints`: `lower <= A x <= upper`; `FollowReference`, `KeepAtRest`, `LimitVariables` and others add rows; `Differentiate` (from velocities to accelerations), `Substitute` (from accelerations to torques); `LargestViolation` checks a solution |
| `quadratic_cost.h` | `QuadraticCost`: a sum of weighted squares |
| `motion_limits.h` | `LimitMotion`: limits of positions and velocities |
| `capsule.h` | `Capsule`, `EncloseInCapsule` |
| `collision_avoidance.h` | `ComputeDistance` between bodies that move, `AvoidCollision` |
| `contact.h` | `LimitContactForce` to a `FrictionPyramid`, `ResultantWrenchMatrix`, `ZeroMomentPoint` |
| `rolling.h` | `RollWheel`, `RollBall`: constraints for rolling without slipping |
| `steered_wheels.h` | `SteerWheel`, `ChassisDirection`: vehicles with steered wheels |
| `potential.h` | `Potential`: an energy and its gradient; `AddSpring`, `AddWall` |
| `energy_control.h` | `TaskRegulation`, `EnergyControl`: a task at rest while the system swings or hops |
| `elastic_joints.h` | `ElasticTransmission`, `ControlElasticEnergy`: motors that drive the joints through springs |
| `adaptive_feedback.h` | `AdaptiveFeedback`: a limited reaction to large errors |

A solver for quadratic programs can also respect limits and keep the robot away from obstacles. This
library formulates such problems, but it does not contain a solver.
[whole_body_control.cc](../examples/whole_body_control.cc) shows how to connect one.

```cpp
axode::BodyDistance distance(nv);
axode::LinearConstraints constraints(nv + 1, nv);  // has room for so many rows
axode::LinearConstraints goal(6, nv);
axode::QuadraticCost cost(nv);

// In every cycle
const axode::Limits& limits = model.limits();
constraints.Clear();
LimitMotion(q, limits.lower, limits.upper, limits.velocity, 10.0, constraints);
ComputeDistance(hand, hand_shape, overdot::Constant(table_pose), table_shape, distance);
AvoidCollision(distance, 0.02, 10.0, constraints);

// Velocities for which the error decays, or the best ones that the constraints allow
goal.Clear();
FollowReference(task, 5.0, goal);  // A v = b, so both bounds are b
cost.Clear();
cost.AddLeastSquares(goal.matrix(), goal.lower(), weights);
```

## Conventions

| Quantity | Convention |
|---|---|
| Units | radians for angles, and otherwise any that fit together, such as meters, kilograms and seconds. URDF files and the default gravity use these |
| Twist, wrench | `[v; ω]` and `[f; n]`, the linear part first |
| Pose | `H_ab` maps the coordinates of points in `b` to those in `a` |
| Velocity of a frame | `[ṗ; ω]`, with the velocity of its origin, along the axes of the frame of reference |
| Jacobian | `[ṗ; ω] = J v` |
| Along the axes of the frame itself | `BodyTwist`, `BodyJacobian`; the velocities of spherical and free joints in `v`; the errors and gains of `TrackPose` and `TrackOrientation` |
| Quaternion | the type of Eigen; as a part of the configuration of a robot, `[w, x, y, z]`, which `Joint::ConfigurationFromPose` writes |
| Coriolis matrix | `Ṁ - 2 C` is skew-symmetric. All functions preserve this property |

## Common mistakes

Most mistakes do not compile or throw an exception. These are frequent ones that the library cannot
recognize:

- **`auto` for a sum, a product or a part.** `const auto torques = Value(a) + Value(b);` is not a vector,
  but an expression of Eigen that refers to two matrices which no longer exist. `Value(a).head(3)` refers
  to one of them. Write `const Eigen::VectorXd torques = ...` instead, or append `.eval()`. `auto` is fine
  for a function that returns a new matrix, such as `Value(a)`.
- **An `Update` or a `Clear` that is missing.** A calculation only knows the arguments of its last
  `Update`: without that of `FrameMotion`, a controller uses an old pose of the hand. A `QuadraticCost`
  and a `Potential` add up everything since the last `Clear`, and `AddExternalWrench` adds to what the
  vector contains.
- **Results that change.** `control.torques()`, `task.error()` and other results refer to the object and
  show the state of its last `Update`, also if they are stored with `auto`. To keep one, make a copy:
  `const Eigen::VectorXd torques = control.torques();`. Before the first `Update`, results are zero or
  belong to the neutral configuration at rest.
- **A goal without derivatives.** If `t` is a `double`, `std::cos(t)` is a constant for Overdot, and a goal
  that consists of such numbers has the velocity zero. Write `cos(overdot::Time<2>(t))`.
- **A goal that jumps.** A spring pulls the robot to its goal, so the torques grow with the distance. Let
  the goal begin at the present pose, and move it on a smooth path, for example with the
  `SmoothingFilter` of Knotwise or as in [online_trajectory.cc](../examples/online_trajectory.cc).
- **A goal that follows the robot.** If a velocity is added to the measured pose in every cycle, the spring
  is never stretched. The robot hardly moves, and it sinks because of the errors of its model. Add the
  velocity to the previous goal.
- **Gravity that is compensated twice.** Some arms add gravity compensation to the torques that they
  receive. For them, subtract `equation.gravity_torques` from the result of a control law.
- **Joints that nobody moves.** The control laws calculate torques for all joints, also for those that have
  no motor, and they do not know the limits of the motors. For a robot with a free base, or if limits
  matter, formulate an optimization as in [whole_body_control.cc](../examples/whole_body_control.cc).
- **Single rows of an orientation error.** To point a tool in a direction, use `TrackDirection`. The
  other axes influence the rows of `TrackOrientation`, which can make the frame unstable.
- **The axes of a free base.** Its velocity in `v` is given along its own axes, but simulators and state
  estimators often use those of the world. `Joint::Free` shows the conversion.
- **`Constant` for something that moves.** Then a controller does not anticipate the motion, and an
  obstacle that approaches is avoided too late.
- **An angle that starts again after a turn.** The coordinate of a hinge counts all turns, so the way from
  179 to -179 degrees is 358 degrees long. If a joint without limits has a sensor that only knows one
  turn, let the coordinate continue: `q += std::remainder(angle - q, 2.0 * std::numbers::pi)`.
- **Steps of Euler for a body that spins.** The velocity of a free base is given along axes that turn with
  it, so `v += time_step * acceleration` makes a thrown body faster and faster: by 5 % per second if it
  turns at 10 rad/s and a step takes 1 ms. Use an integrator of higher order.
- **The option `-ffast-math`.** It removes the checks for NaN, so a broken measurement can lead to
  torques that look right. If a program needs it, see
  [installation.md](installation.md#same-compiler-options-for-axode-and-the-program).
- **`Integrate` inside of an integrator of higher order.** It is exact for a constant velocity. Methods
  such as those of Runge and Kutta need `ConfigurationRate` instead.
