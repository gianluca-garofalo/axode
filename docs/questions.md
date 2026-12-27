# Questions and answers

What people who work with models of robots often want to do, and how it is done with Axode. If a result
looks wrong, begin with [Common mistakes](overview.md#common-mistakes) instead.

In the code, `q`, `v` and `a` are the configuration, the velocity and the acceleration of all joints of the
robot `model`, and `nv` is the number of velocities. `kinematics` is its `Kinematics`, and `equation` the
equation of motion from its `DynamicMatrices`. `Value`, `Derivative` and `Constant` belong to Overdot, and
types such as `VectorXd` to Eigen. Complete programs with this code are in
[tests/questions](../tests/questions).

In Python, the names are the same in small letters. What already begins with a small letter in C++, such as
`hand.jacobian`, is an attribute there, without parentheses: see [python.md](python.md).

[Installation](#installation) · [Robots and files](#robots-and-files) ·
[Poses and Jacobians](#poses-and-jacobians) · [Robots with a free base](#robots-with-a-free-base) ·
[Inverse kinematics](#inverse-kinematics) · [Torques and forces](#torques-and-forces) ·
[Contacts and closed chains](#contacts-and-closed-chains) · [Control](#control) ·
[Optimization, speed and other software](#optimization-speed-and-other-software)

## Installation

### Does Axode run on my computer?

It runs on Linux with a compiler for C++20, such as GCC 11, Clang 16 or a newer one, on processors of the
types x86-64 and 64-bit ARM. For Windows, it was only tried with MinGW-w64 and Wine, and for macOS, it was only
compiled.
[installation.md](installation.md) shows the ways for CMake, ROS 2, conda, Debian, Conan, vcpkg and Zephyr.
For Python, there are compiled packages, see
[the README of the package](../python/README.md#installation).

## Robots and files

### My file is not a URDF file, but xacro, MJCF or SDF

A **xacro** file is a program that writes a URDF file, so run it first:
`xacro robot.urdf.xacro > robot.urdf`. In Python, this works without another file:

```python
import xacro

model = axode.parse_urdf(xacro.process_file("robot.urdf.xacro").toxml())
```

`LoadUrdf` rejects a file that still contains instructions for xacro. If it finds no links although xacro has
processed the file, the file only defines macros. Call one of them after its definition, for example with
`<xacro:my_arm prefix="left_"/>`.

There is no reader for **other formats**. Let a program that knows the format read the file, and hand its
numbers to a `RobotBuilder`. For a model of MuJoCo with at most one hinge or slider per body, this is all
that it takes:

```python
def from_mujoco(source):
    """The bodies of a model of MuJoCo, which can have one hinge or one slider each."""
    robot = axode.RobotBuilder("robot").set_gravity(source.opt.gravity)
    for i in range(1, source.nbody):
        body = source.body(i)
        turn = axode.rotation_from_quaternion(body.iquat)
        moments = turn @ np.diag(body.inertia) @ turn.T
        joint, name = axode.Joint.fixed(), f"{body.name} is fixed"
        if body.jntnum[0] > 0:
            source_joint = source.joint(body.jntadr[0])
            name = source_joint.name
            if source_joint.type[0] == mujoco.mjtJoint.mjJNT_HINGE:
                joint = axode.Joint.revolute(source_joint.axis, source_joint.pos)
            else:
                joint = axode.Joint.prismatic(source_joint.axis)
        robot.add_link(
            body.name,
            parent=source.body(body.parentid[0]).name,
            joint=joint,
            placement=axode.make_pose(body.pos, axode.rotation_from_quaternion(body.quat)),
            inertia=axode.Inertia.from_center_of_mass(body.mass[0], body.ipos, moments),
            joint_name=name,
        )
    return robot.build()
```

The `damping` and the `armature` of the joints are not a part of the result, see
[friction](#how-do-i-consider-friction) and [motors](#how-do-i-consider-the-inertia-of-the-motors).

The **shapes** in a URDF file are ignored, so it does not matter if meshes with addresses such as
`package://...` cannot be found.

### How do I describe a robot by its Denavit-Hartenberg parameters?

`RobotBuilder` needs the pose of each link in the one that carries it, for `q = 0`, and the axis of the
joint as seen from the link. So `theta` and `d` are the entries of the table for `q = 0`, including offsets.
All angles are in radians, although many tables contain degrees. With the *modified* parameters, the joint
turns about the z axis of the link itself, or slides along it:

```cpp
axode::Pose<double> placement(Eigen::AngleAxisd(alpha, Vector3d::UnitX()));
placement.translate(Vector3d(a, 0.0, d));
placement.rotate(Eigen::AngleAxisd(theta, Vector3d::UnitZ()));
const Vector3d axis = Vector3d::UnitZ();
builder.AddLink({.name = name,
                 .parent = parent,
                 .joint = slides ? axode::Joint::Prismatic(axis) : axode::Joint::Revolute(axis),
                 .placement = placement});
```

With the *classic* ones, this is the z axis of the link before:

```cpp
axode::Pose<double> placement(Eigen::AngleAxisd(theta, Vector3d::UnitZ()));
placement.translate(Vector3d(a, 0.0, d));
placement.rotate(Eigen::AngleAxisd(alpha, Vector3d::UnitX()));
const axode::Pose<double> back = placement.inverse();
const Vector3d axis = back.linear().col(2);
builder.AddLink({.name = name,
                 .parent = parent,
                 .joint = slides ? axode::Joint::Prismatic(axis)
                                 : axode::Joint::Revolute(axis, back.translation()),
                 .placement = placement});
```

### How do I describe a robot by its screw axes?

Books that use products of exponentials give the axes of all joints as seen from the base, and the pose of
the hand, both for `q = 0`. The frames of the links coincide with that of the base then, so they need no
placement:

```cpp
std::string parent = "world";
for (int i = 0; i < screws.cols(); ++i) {
  const std::string name = "link" + std::to_string(i + 1);
  builder.AddLink({.name = name, .parent = parent, .joint = axode::Joint::Screws(screws.col(i))});
  parent = name;
}
builder.AddFrame("hand", parent, hand_at_zero);
```

The columns are `[v; ω]`, but some books write `ω` first. For an axis through the point `p`, `v` is `p × ω`,
and for a slider, `ω` is zero.

### In which order are the joints?

In the order of the tree: one branch after the other, each from the base to its end. Branches of the same
link come in the order in which the file lists their joints. Other programs use other orders, for example
by name, and so do drivers. So do not copy whole vectors, but use the names:

```cpp
for (std::size_t i = 0; i < names.size(); ++i) {
  model.SetJointPosition(names[i], positions[i], q);
  v[model.FindJoint(names[i]).v_index] = velocities[i];
}
```

In a control loop, look up `q_index` and `v_index` once before it begins.

### Which numbers of my CAD program describe a link?

The moments of inertia about the center of mass, along the axes of the link. SolidWorks calls them "taken
at the center of mass and aligned with the output coordinate system". It shows the products of inertia as
`∫ x y dm` unless you choose the negative notation, but a matrix of inertia contains `-∫ x y dm`, and so does
`<inertia>` in a URDF file. So change their signs, and the units:

```cpp
const Matrix3d moments{{lxx, -lxy, -lxz}, {-lxy, lyy, -lyz}, {-lxz, -lyz, lzz}};  // in g mm²
const axode::Inertia inertia =
    axode::Inertia::FromCenterOfMass(1e-3 * grams, 1e-3 * center_in_mm, 1e-9 * moments);
```

Check the signs twice, because with the wrong ones the link becomes its mirror image, and no program can
notice that.

### How do I add a tool or a load?

Attach it. A thing without joints is a robot as well:

```cpp
const Vector3d center(0.0, 0.0, 0.05);  // of the mass, seen from the hand
const Vector3d moments(0.004, 0.004, 0.002);
const axode::RobotModel box =
    axode::RobotBuilder("box")
        .AddLink({.name = "box",
                  .inertia = axode::Inertia::FromCenterOfMass(2.0, center, moments.asDiagonal())})
        .AddFrame("tip", "box", axode::Pose<double>(Eigen::Translation3d(0.0, 0.0, 0.1)))
        .Build();
const axode::RobotModel loaded =
    axode::MergeFixedJoints(axode::Attach(arm, arm.FindFrame("hand"), box));
```

All calculations now know its mass, and `tip` is a frame like any other. `MergeFixedJoints` makes it a
part of the last link, so that nothing becomes slower. A gripper with a file of its own is attached in the
same way, after `LoadUrdf`.

### The load changes while the robot is working

A model never changes. Make one with the load and one without it before the loop, with all calculations
that belong to them, and switch between them.

If the load is only known later, its torques can be added to those of the robot without it. They are a
linear function of ten parameters. Here, `load` is its `Inertia` as seen from the hand:

```cpp
axode::Regressor regressor(model);
const axode::Frame& hand = model.FindFrame("hand");
const int index = model.body(hand.body).parameter_index;
const axode::InertialParameters parameters = axode::MapInertia(hand.offset, load).Parameters();
// In every cycle in which the hand holds the load
regressor.UpdateTorque(kinematics, v, a);
torques += regressor.torque().middleCols<10>(index) * parameters;
```

For a robot that stands still or moves slowly, the weight is enough:

```cpp
const Vector3d weight(0.0, 0.0, -2.0 * 9.81);
const Vector3d lever = Value(kinematics.PoseOf(hand)).linear() * center;  // from the hand
axode::Vector6<double> wrench;
wrench << weight, lever.cross(weight);
AddExternalWrench(kinematics, hand, -wrench, torques);  // what the motors need in addition
```

### The robot hangs from the ceiling, or stands on a slope

Attach it to a frame with this pose. Gravity still acts along the z axis of the world:

```cpp
axode::Pose<double> mounting(Eigen::Translation3d(0.0, 0.0, 2.5));
mounting.rotate(Eigen::AngleAxisd(std::numbers::pi, Vector3d::UnitX()));  // upside down
const axode::RobotModel room =
    axode::RobotBuilder("room").AddFrame("ceiling", "world", mounting).Build();
const axode::RobotModel hanging = axode::Attach(room, room.FindFrame("ceiling"), arm);
```

### I only need one arm of my robot

`LockJoints` blocks all joints that you name, in the given configuration. The names of the others stay the
same:

```cpp
std::vector<axode::BodyId> others;  // that do not belong to the left arm
for (const axode::Body& body : robot.bodies()) {
  const bool is_arm =
      body.joint_name.starts_with("left_shoulder") || body.joint_name.starts_with("left_elbow");
  if (body.joint.nv() > 0 && !is_arm) others.push_back(body.id);
}
const axode::RobotModel left_arm = axode::LockJoints(robot, others, q);
```

### Can a model contain two robots?

Yes. A prefix keeps their names apart:

```cpp
const axode::Pose<double> left(Eigen::Translation3d(0.0, 0.3, 0.0));
const axode::Pose<double> right(Eigen::Translation3d(0.0, -0.3, 0.0));
const axode::RobotModel table = axode::RobotBuilder("table")
                                    .AddFrame("left", "world", left)
                                    .AddFrame("right", "world", right)
                                    .Build();
axode::RobotModel both = axode::Attach(table, table.FindFrame("left"), arm, "left_");
both = axode::Attach(both, both.FindFrame("right"), arm, "right_");
```

`FrameMotion<1> grip(both, "left_hand", "right_hand")` is the motion of one hand as seen from the other.
This is what has to be zero as long as both hold the same thing.

### How can I see the robot?

Axode only draws its tree of links and joints:

```cpp
std::ofstream("robot.dot") << ToGraphviz(model);  // then: dot -Tsvg robot.dot > robot.svg
```

For a picture, send `q` to a program that shows the same URDF file, for example RViz, yourdfpy or the
viewer of MuJoCo. Its joints can have [another order](#in-which-order-are-the-joints).

## Poses and Jacobians

### Where is the hand?

```cpp
axode::Kinematics<0> kinematics(model);
kinematics.Update(q);
const axode::Pose<double> hand = kinematics.PoseOf(model.FindFrame("hand"));
const axode::Pose<double> from_elbow =
    kinematics.PoseOf(model.FindFrame("hand"), model.FindJoint("joint4").id);
```

`FindFrame` knows the names of all links, not those of the joints. The frame of a joint is the one of the
link that it moves, `model.FindJoint("joint4").id`. It lies at the joint, so the frame of the last link is not
at its tip, which needs [a frame of its own](#the-point-that-i-need-is-not-a-frame-of-the-model).

### Which Jacobian do I get, and how do I get the other ones?

`FrameMotion` gives the one for the velocity of the origin of the frame and its angular velocity, both
along the axes of the world. The others are made from it:

```cpp
axode::Kinematics<0> kinematics(model);
axode::FrameMotion<0> hand(model, "hand");
axode::FrameMotion<0> hand_from_elbow(model, "hand", "link4");  // relative to another link
Eigen::MatrixXd own_axes(6, model.nv());
// In every cycle
kinematics.Update(q);
hand.Update(kinematics);
hand_from_elbow.Update(kinematics);
axode::BodyJacobian(hand, own_axes);
const axode::Vector6<double> velocity =
    hand.jacobian * v;  // [velocity of the origin; angular velocity]
```

Some textbooks use the velocity of the point that passes the origin of the world:

```cpp
const Eigen::MatrixXd spatial = axode::Adjoint(hand.pose) * own_axes;
```

This table helps to compare results:

| | Pinocchio | Others |
|---|---|---|
| `hand.jacobian` | `LOCAL_WORLD_ALIGNED` | MuJoCo: `mj_jacBody`. Drake: `kV`, seen from and along the world frame, with the last three rows first |
| `own_axes` | `LOCAL` | |
| `spatial` | `WORLD` | |

### The point that I need is not a frame of the model

Add it to the model like a tool, or attach it to the moving frame:

```cpp
const axode::Pose<double> tool_in_hand(Eigen::Translation3d(0.0, 0.02, 0.15));
axode::MovingFrame<1> tool(model.nv());
// In every cycle, after hand.Update(kinematics)
Compose(hand, overdot::Constant(tool_in_hand), tool);
```

`tool.pose` and `tool.jacobian` are those of the point then. It can also move with respect to the hand,
if its pose has derivatives.

### How do I get the acceleration of the hand, or the derivative of its Jacobian?

Ask for one more derivative:

```cpp
axode::Kinematics<2> kinematics(model);
kinematics.Update(q, v, a);
const axode::Pose<overdot::Number<2>> pose = kinematics.PoseOf(model.FindFrame("hand"));
const axode::Vector6<double> acceleration = Derivative<1>(axode::Velocity(pose));
```

This is what an observer in the world sees. Some libraries also offer a *spatial* acceleration, which is
smaller by `ω × ṗ` in its first three rows. An accelerometer at this frame feels gravity as well and measures
along its own axes, so it shows `Rᵀ (p̈ - g)` with `g = model.gravity()`. A gyroscope shows `Rᵀ ω`.

The product `J̇ v`, which many controllers need, consists of:

```cpp
axode::FrameMotion<1> hand(model, "hand");
hand.Update(kinematics);
const Eigen::MatrixXd jacobian = Value(hand.jacobian);
const Eigen::MatrixXd jacobian_rate = Derivative<1>(hand.jacobian);
```

### How do I get roll, pitch and yaw?

As in a URDF file, `rpy` means that the frame turns about the fixed x axis first, then about y, and then
about z:

```cpp
const Eigen::Matrix3d rotation = axode::Exp(Vector3d(0.0, 0.0, yaw)) *
                                 axode::Exp(Vector3d(0.0, pitch, 0.0)) *
                                 axode::Exp(Vector3d(roll, 0.0, 0.0));
// The angles that belong to a rotation
const double z = std::atan2(rotation(1, 0), rotation(0, 0));
const Eigen::Matrix3d without_yaw = axode::Exp(Vector3d(0.0, 0.0, -z)) * rotation;
const double y = std::atan2(-without_yaw(2, 0), without_yaw(0, 0));
const double x = std::atan2(-without_yaw(1, 2), without_yaw(1, 1));
const Vector3d roll_pitch_yaw(x, y, z);
```

This is also right at a pitch of 90°, in contrast to the usual formula for the roll,
`atan2(rotation(2, 1), rotation(2, 2))`: both entries are zero there, so the angles would belong to another
orientation.

Eigen's `rotation.eulerAngles(2, 1, 0)` returns yaw, pitch and roll, but its first angle is never
negative. For a yaw of -0.1, it gives other angles for the same rotation: 3.04 for yaw, and about half a
turn for pitch and roll. Eigen 5 also has `canonicalEulerAngles`, which returns the usual ones.

The rates of these angles are not the angular velocity. This is how it depends on them:

```cpp
const Vector3d angular_velocity =
    axode::EulerRateMatrix(Vector3d(yaw, pitch, roll), 2, 1, 0) * rates;
```

Do not use such angles in a controller. At a pitch of 90°, they are not unique, and their rates become
infinite. `TrackPose` and `TrackOrientation` do not need them.

### How do I get an orientation from a direction?

A direction, such as the normal of a surface, does not tell how far the hand is turned about it. If this does
not matter, let the hand [track the direction only](#only-the-position-matters-or-the-direction-of-a-tool).
Otherwise, choose an orientation whose z axis points there, for example the one closest to the present one:

```cpp
const Matrix3d closest =
    Eigen::Quaterniond::FromTwoVectors(hand.linear().col(2), direction).normalized() *
    hand.linear();
```

Or say where the x axis points, as far as the direction permits it:

```cpp
Matrix3d rotation;
rotation.col(2) = direction.normalized();
rotation.col(1) = rotation.col(2).cross(forward).normalized();
rotation.col(0) = rotation.col(1).cross(rotation.col(2));
```

This does not work if `forward` is parallel to the direction. The angles between a direction and the axes
are not roll, pitch and yaw.

### How do I get the difference between two orientations?

```cpp
// The turn that leads from the first orientation to the second one: it points along the axis,
// and its length is the angle, which is at most half a turn
const Vector3d turn = axode::Log(second * first.transpose());
const double angle = turn.norm();
// The next orientation on the way there, if one step turns by at most `max_step`
const Eigen::Matrix3d next = axode::Exp(std::min(1.0, max_step / angle) * turn) * first;
// The same turn along the axes of the first orientation instead of those of the world
const Vector3d along_own_axes = axode::Log(first.transpose() * second);
// Only the part about the axis of a joint, a unit vector seen from the first orientation
const Eigen::Quaterniond q(first.transpose() * second);
const double joint_angle = 2.0 * std::atan(q.vec().dot(axis) / q.w());
```

Divided by the time between both, `turn` is the mean angular velocity. The difference of two quaternions
or of their Euler angles is not: the quaternions `q` and `-q` stand for the same orientation, and a yaw of
179° is close to one of -179°.

`MeanPose` is the mean of several orientations, and
`Eigen::Quaterniond::FromTwoVectors(from, to).normalized()` the smallest turn from one direction to another
one. Without `normalized()`, it is less exact for directions that are almost opposite.

### How do I integrate the angular velocity of a gyroscope?

It measures along its own axes, so its turn is the factor on the right:

```cpp
rotation = rotation * axode::Exp(dt * measured);
```

An angular velocity along the axes of the world, such as the one of `hand.jacobian * v`, comes from the
left:

```cpp
rotation = axode::Exp(dt * angular_velocity) * rotation;
```

Both are exact if the velocity does not change within `dt`. With the wrong order, the orientation is lost
after a few seconds.

The errors of the sensor still add up. An accelerometer measures
`rotation.transpose() * (acceleration + Vector3d(0.0, 0.0, 9.81))`. While the body does not accelerate, this
tells which direction points up, and corrects roll and pitch, but not the yaw:

```cpp
const Vector3d up = rotation * accelerometer.normalized();
rotation = axode::Exp(0.01 * up.cross(Vector3d::UnitZ())) * rotation;  // 1 % of the deviation
```

### How do I get the pose of a workpiece from measured points?

Measure at least three points of it that do not lie on a line, for example with the tip of the robot:

```cpp
// The points are columns: seen from the workpiece, and seen from the base of the robot
const axode::Pose<double> workpiece(
    Eigen::umeyama(points_of_workpiece, measured_points, false));
```

This is the pose that fits all points best, and every further point makes it more exact. The pose of a camera
follows in the same way from points that both the camera and the robot have measured.

### My data uses other axes, such as those of Unity, or north, east and down

Write the axes of the data into the columns of a matrix, and multiply the rotation by it from both sides.
For example, x points to the right, y up and z to the front in Unity, and we want x to the front, y to the
left and z up:

```cpp
// Right, up and front, the axes of Unity, in terms of front, left and up
const Eigen::Matrix3d axes{{0, 0, 1}, {-1, 0, 0}, {0, 1, 0}};
const Eigen::Matrix3d rotation = axes * unity_rotation * axes.transpose();
const Vector3d position = axes * unity_position;
// The determinant is -1 between left-handed and right-handed axes: turns change their sign
const Vector3d angular_velocity = axes.determinant() * axes * unity_angular_velocity;
```

The axes of the world and those of the body can also change in different ways. Autopilots count to the
north, east and down, with the axes of the body to the front, right and down. ROS counts to the east, north
and up, with the axes of the body to the front, left and up:

```cpp
const Eigen::Matrix3d world{{0, 1, 0}, {1, 0, 0}, {0, 0, -1}};
const Eigen::Matrix3d body{{1, 0, 0}, {0, -1, 0}, {0, 0, -1}};
const Eigen::Matrix3d rotation = world * autopilot_rotation * body.transpose();
```

Here, `world` belongs to positions, and `body` to what a sensor on the body measures.

## Robots with a free base

### Why does `q` have one entry more than `v`?

```cpp
const axode::RobotModel model =
    axode::LoadUrdf("humanoid.urdf", {.root_joint = axode::Joint::Free()});
```

The orientation of the base is a quaternion with four entries, but its angular velocity only has three. So
`q + v * dt` is not possible. `model.Integrate(q, v, dt, q)` does it right, and `model.Difference` is the
inverse. Begin with `model.NeutralConfiguration()`, because a quaternion that consists of zeros is none.

### How do I pass on the state of the base from a simulator or an estimator?

```cpp
// From a pose and a velocity along the axes of the world
const Eigen::Matrix3d to_base = measured.linear().transpose();
const axode::Body& base = model.FindJoint("root_joint");
q.segment<7>(base.q_index) = base.joint.ConfigurationFromPose(measured);
v.segment<3>(base.v_index) = to_base * linear_velocity;
v.segment<3>(base.v_index + 3) = to_base * angular_velocity;
```

This is for a velocity along the axes of the world. Every program has its own habits:

| | Quaternion in `q` | Velocity in `v` | Along the axes of |
|---|---|---|---|
| Axode | after the position, `[w, x, y, z]` | linear, then angular | the base |
| MuJoCo | after the position, `[w, x, y, z]` | linear, then angular | the world for the linear part, the base for the angular one |
| Pinocchio | after the position, `[x, y, z, w]` | linear, then angular | the base |
| Drake | before the position, `[w, x, y, z]` | angular, then linear | the world |

A message `nav_msgs/Odometry` of ROS contains the velocity along the axes of its `child_frame_id`.

### How do I describe a drone, or a robot in space?

Its base is free, and no motor holds it. The forces of the propellers take the place of motor torques.
Here, `propellers` are their poses in the base, with the thrust along the z axis:

```cpp
MatrixXd effect = MatrixXd::Zero(model.nv(), 4);  // of one newton from each propeller
int column = 0;
for (const axode::Pose<double>& propeller : propellers) {
  const double drag = column % 2 == 0 ? 0.02 : -0.02;  // neighbors turn in opposite directions
  const axode::Vector6<double> wrench{{0.0, 0.0, 1.0, 0.0, 0.0, drag}};
  effect.col(column++).head<6>() = axode::MapWrench(propeller, wrench);
}
// In every cycle
forward_dynamics.Update(kinematics, effect * thrusts);
```

The matrix is constant, because the velocity of the base is given along its own axes. The column of a
thruster at a moving link is `Jᵀ w` with the `BodyJacobian` of its frame, so it changes with the configuration.

For [an LQR](#how-do-i-balance-a-robot-with-an-lqr), `A` is the `state_matrix()` of a `StateSpace`, and `B` is
its `input_matrix() * effect`. The path of a drone determines its attitude and its thrust, see the
[answers of Overdot](https://github.com/gianluca-garofalo/overdot/blob/main/docs/questions.md#which-attitude-and-thrust-does-a-drone-need-on-its-path).

A robot in space moves its base as soon as it moves a joint, because its momentum stays the same.
`ForwardDynamics` considers this. If only the velocities of the joints are given, this is the one of the
base, for a robot that was at rest before:

```cpp
axode::DecoupledEquationOfMotion decoupled(model.nv());
// In every cycle, after dynamics.Update(kinematics)
decoupled.Update(dynamics.equation_of_motion());
v.head<6>() = -Value(decoupled.connection()) * v.tail(num_joints);
```

### Where is my robot after its wheels have turned?

If the left and the right wheel have rolled by `left` and `right` meters since the last time, the robot has
moved along an arc. `Exp` leads to its end, and also works for a straight line:

```cpp
axode::Vector6<double> way = axode::Vector6<double>::Zero();
way[0] = 0.5 * (left + right);
way[5] = (right - left) / track;  // the distance between both wheels
pose = pose * axode::Exp(way);
```

`pose` is that of the middle between both wheels, with the x axis to the front. The errors add up, because
wheels slip, above all in curves. [Another answer](#how-do-i-describe-wheels) is about other vehicles.

## Inverse kinematics

### How do I find the joint positions for a pose of the hand?

There is no function for it, but its parts are there. For an arm with ordinary joints, this is enough:

```cpp
/// Returns nothing if the goal is out of reach, or if the search gets stuck on the way.
std::optional<VectorXd> FindConfiguration(const axode::RobotModel& model, const axode::Frame& frame,
                                          const axode::Pose<double>& goal, VectorXd q,
                                          double tolerance = 1e-9) {
  const VectorXd& lower = model.limits().lower;
  const VectorXd& upper = model.limits().upper;
  axode::Kinematics<0> kinematics(model);
  axode::FrameMotion<0> motion(model, frame);
  axode::TrackingTask<0> task(6, model.nv());
  for (int i = 0; i < 100; ++i) {
    kinematics.Update(q);
    motion.Update(kinematics);
    task.Clear();
    TrackPose(motion, overdot::Constant(goal), task);
    const VectorXd error = task.error();
    if (error.norm() < tolerance) return q;
    // A joint at its limit rests while the error pushes it outward
    MatrixXd j = task.jacobian();
    const VectorXd pushed = (q - j.transpose() * error).cwiseMax(lower).cwiseMin(upper);
    j = j * (pushed.array() != q.array()).cast<double>().matrix().asDiagonal();
    // Damped least squares. The damping vanishes close to the goal.
    MatrixXd a = j * j.transpose();
    a.diagonal().array() += 1e-9 + 1e-2 * error.squaredNorm();
    VectorXd step = -j.transpose() * a.llt().solve(error);
    step *= std::min(1.0, 0.5 / step.cwiseAbs().maxCoeff());  // at most half a radian
    q = (q + step).cwiseMax(lower).cwiseMin(upper);
  }
  return std::nullopt;
}
```

The result depends on the start. For a path, begin with the solution for the point before, so that the
arm does not jump. Otherwise, the middle of the limits is a good place, or zero for joints without limits. If
the search finds nothing, others can succeed:

```cpp
std::optional<VectorXd> q = FindConfiguration(model, hand, goal, start);
for (int attempt = 0; !q && attempt < 20; ++attempt) {
  q = FindConfiguration(model, hand, goal, model.RandomConfiguration(generator));
}
```

We tried ten arms with three to seven joints, two of them with a slider: the first search found between half
and all of the poses within reach, and the others nearly all of the rest. Lengths have to be in meters,
because the search weighs them against radians. In millimeters, it finds much less.

Many arms reach the same pose in several ways, for example with the elbow up or down. The loop above finds the
others too if it goes on after the first result.

The page about Python contains [the same search in Python](python.md#inverse-kinematics).

### Only the position matters, or the direction of a tool

Then the task has fewer rows. This is enough for a drill, for example, which points along the z axis of the
hand:

```cpp
task.Clear();
TrackPoint(motion, overdot::Constant(position), task);
TrackDirection(motion, Vector3d::UnitZ(), overdot::Constant(direction), task);
```

The arm can use the rest of its freedom to come close to a posture. Add this to the step:

```cpp
// What is left of the motion towards a posture if it must not move the hand. The second half of
// the search does without it, so that it cannot keep the hand from its goal.
if (i < 50) {
  const VectorXd wish = 0.5 * (posture - q);
  step += wish - j.completeOrthogonalDecomposition().solve(j * wish);
}
```

### My arm has fewer than six joints

It cannot reach every pose. Rounded numbers are enough to put one out of its reach, and then the search finds
nothing. What helps depends on the goal:

- For numbers with three digits, choose a `tolerance` of `3e-3`.
- Leave out the rows that do not matter, as above. For most arms with five joints, a position and a direction
  are still too much, because the last joint only turns the tool about its own axis.
- Let the hand go to the position and turn as far as it can. For this, the orientation gets a small weight:

```cpp
VectorXd error = task.error();
MatrixXd j = task.jacobian();
// The position is a hundred times as important as the orientation
error.tail(error.size() - 3) *= 0.01;
j.bottomRows(error.size() - 3) *= 0.01;
// The error does not vanish, so remember the closest configuration
if (error.norm() < smallest) {
  smallest = error.norm();
  closest = q;
}
```

Keep `smallest` and `closest` for several starts. With its elbow on the other side, the arm may bring its hand
much closer to the goal. Do not combine this with the greater damping for
[goals that are out of reach](#what-if-the-goal-is-out-of-reach), or the search often ends too early.

### How do I point a camera at something?

The direction from the camera to the point changes when the camera moves. The Jacobian has to know this, or
the search ends next to the point:

```cpp
// The line from the camera to the point, as the z axis of a frame that the camera sees turning
const Vector3d line = point - camera.pose.translation();
const Matrix3d to_camera = camera.pose.linear().transpose();
sight.pose.linear() = Eigen::Quaterniond::FromTwoVectors(Vector3d::UnitZ(), to_camera * line)
                          .normalized()
                          .toRotationMatrix();
sight.jacobian.bottomRows<3>() =
    -to_camera * (camera.jacobian.bottomRows<3>() +
                  axode::Skew(line) * camera.jacobian.topRows<3>() / line.squaredNorm());
TrackDirection(sight, Vector3d::UnitZ(), overdot::Constant(Vector3d(0.0, 0.0, 1.0)), task);
```

Here, `camera` is a `FrameMotion<0>` whose z axis points forward, and `sight` a `MovingFrame<0>`.

### What if the goal is out of reach?

Then the search above jumps around the closest configuration. With more damping, it comes to rest there in
most cases, and its last `q` is the result:

```cpp
a.diagonal().array() += 1e-9 + 0.5 * error.norm();
```

All goals that are within reach then take about twice as many steps.

### How does a robot with a free base reach goals for its feet and hands?

Give `task` six rows for each of them, and call `TrackPose` for all. `q` has one entry more than the step
here, so `model.Integrate(q, step, 1.0, q)` takes the place of the sum. Only the joints behind the base can
have limits, which are the last `model.nv() - 6` entries.

### How do I calculate the kinematics of a parallel robot?

Describe it as a [closed chain](#my-robot-has-a-closed-chain-such-as-a-four-bar-linkage), and let Newton's
method close it, beginning with a similar configuration. For the forward kinematics, the joints that have a
motor stay where they are. Here, this is only the first one, the crank of the linkage:

```cpp
for (int i = 0; i < 20; ++i) {
  kinematics.Update(q, v);
  gap.Update(kinematics);
  const MatrixXd others = Value(gap.jacobian).topRightCorner(3, 2);
  const Vector3d opening = Value(gap.pose).translation();
  q.tail<2>() -= others.completeOrthogonalDecomposition().solve(opening);
}
```

For the inverse kinematics of a delta robot or of a Stewart platform, the platform stays where it is instead.
Several loops add more rows. The robot has as many degrees of freedom as `nv` minus the rank of all rows.

### How do I consider limits, obstacles or several goals at once?

With a solver for quadratic programs, which finds the best velocities or accelerations in every cycle.
Axode formulates the problem, see [`control`](overview.md#control), and
[whole_body_control.cc](../examples/whole_body_control.cc) shows how to connect a solver.

### Which joint velocities move the hand with a given velocity?

```cpp
const VectorXd v = hand.jacobian.completeOrthogonalDecomposition().solve(velocity);
```

If there are several, these are the smallest ones. An arm with more joints than necessary can use its
freedom, for example to stay away from its limits with `preferred = middle - q`:

```cpp
const auto solver = hand.jacobian.completeOrthogonalDecomposition();
const VectorXd v = preferred + solver.solve(velocity - hand.jacobian * preferred);
```

These are the velocities closest to `preferred` that move the hand as wanted. If `velocity` is zero, the
hand stands still, and only the elbow moves. Close to a singular configuration, velocities become huge. The
damping in the inverse kinematics above avoids that.

### How do I move the hand along a straight line?

If the joints simply turn to their last positions, the hand takes a curve. Let it follow a pose that moves
along the line instead, here within two seconds and from rest to rest:

```cpp
const auto s = overdot::Time<1>(time) / 2.0;
const auto progress = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);  // from 0 to 1
auto goal = axode::Interpolate(start, end, progress);
goal.translation() = Constant(start.translation()) +
                     progress * Constant(end.translation() - start.translation());
task.Clear();
TrackPose(hand, goal, task);
// The velocity of the goal, and a correction of the error
const VectorXd v = task.jacobian().completeOrthogonalDecomposition().solve(
    task.reference_velocity() - 5.0 * task.error());
model.Integrate(q, v, time_step, q);
```

`Interpolate` alone moves the hand along a screw. If one joint suddenly has to turn very quickly, the line
comes close to a singular configuration. Move slowly there, or choose another line.

### How do I recognize a singular configuration?

In such a configuration, the hand cannot move in every direction, for example because the arm is stretched
out. The smallest singular value of the Jacobian is zero then, and its vector is the direction that is lost:

```cpp
const Eigen::JacobiSVD<MatrixXd> svd(hand.jacobian, Eigen::ComputeThinU);
const double smallest = svd.singularValues().tail<1>().value();
const axode::Vector6<double> direction = svd.matrixU().rightCols<1>();
```

`direction` is a velocity `[ṗ; ω]`. Close to a singular configuration, the joints need velocities of the size
`1 / smallest` for it. These numbers depend on the unit of length. If only the position of the hand matters,
take the first three rows of the Jacobian.

## Torques and forces

### Which torques does the robot need?

```cpp
axode::InverseDynamics inverse_dynamics(model);
const VectorXd zero = VectorXd::Zero(model.nv());
inverse_dynamics.Update(q, v, a);
const VectorXd motion = inverse_dynamics.torques();  // M a + C v + g, for this motion
inverse_dynamics.Update(q, v, zero);
const VectorXd bias = inverse_dynamics.torques();  // C v + g, all that does not depend on a
inverse_dynamics.Update(q, zero, zero);
const VectorXd gravity = inverse_dynamics.torques();  // g, holds the robot where it is
```

If the robot moves along the same path with `c` times the speed, the acceleration is `c * c * a`, and the
torques are `gravity + c * c * (motion - gravity)`. This tells how fast a given motor permits it to be.

If you need the matrices, `DynamicMatrices` calculates them. Their inverse is hardly ever necessary:
`ForwardDynamics` gives the acceleration for given torques, and `mass_matrix.llt().solve(x)` solves an
equation. `CentroidalDynamics` calculates the center of mass, its Jacobian, and the momentum of the whole
robot.

### How do I consider the inertia of the motors?

The gears multiply it by the square of their ratio, so it is often a large part of the inertia of an arm. A
model does not contain it. The simplest way is to add it to the mass matrix:

```cpp
axode::EquationOfMotion equation(model.nv());  // before the loop
// In every cycle
kinematics.Update(q, v);
dynamics.Update(kinematics);
equation = dynamics.equation_of_motion();
equation.mass_matrix.diagonal() += gear_ratios.cwiseAbs2().cwiseProduct(rotor_inertias);
```

`InverseDynamics`, `ForwardDynamics` and `Linearization` do not use this matrix. For them, describe each
rotor as a link that turns faster than its joint:

```cpp
const double rotor_inertia = 5e-5;  // about the axis of the motor, in kg m^2
const Vector3d axis = Vector3d::UnitY();
builder.AddLink({.name = "elbow_rotor",
                 .parent = "upper",  // carries the motor
                 .joint = axode::Joint::Revolute(axis),
                 .placement = elbow,  // like the link that it drives
                 .inertia = axode::Inertia::FromCenterOfMass(
                     0.0, Vector3d::Zero(), rotor_inertia * axis * axis.transpose()),
                 .mimic = {.joint = "elbow", .multiplier = 100.0}});  // the gear ratio
```

In a URDF file, this is a link with `<mimic joint="elbow" multiplier="100"/>` in its joint.

### How do I consider friction?

Neither the model nor the control laws know it, and `<dynamics>` in a URDF file is ignored. It is one more
torque:

```cpp
// The function tanh avoids a jump of the dry friction at the velocity zero
const VectorXd losses =
    damping.cwiseProduct(v) + friction.cwiseProduct((v / 0.01).array().tanh().matrix());
```

A controller adds these torques to its own. There, the desired velocity is the better choice, because a
compensation with the measured one takes all damping away from the robot.

### How do I simulate the robot?

For a first test of a controller, a few lines are enough:

```cpp
kinematics.Update(q, v);
forward_dynamics.Update(kinematics, torques - losses);
v += time_step * forward_dynamics.acceleration();
model.Integrate(q, v, time_step, q);
```

If a light joint has a strong damping or a stiff spring, this explodes. Then both also belong into the
mass matrix. The springs pull towards the positions `rest`:

```cpp
MatrixXd mass_matrix = equation.mass_matrix;
mass_matrix.diagonal() += time_step * (damping + time_step * stiffness);
const VectorXd acceleration = mass_matrix.llt().solve(
    torques - equation.coriolis_matrix * v - equation.gravity_torques -
    damping.cwiseProduct(v) - stiffness.cwiseProduct(q - rest + time_step * v));
```

Nothing stops a joint at its limits. An end stop is such a spring that is only there as long as the joint
is beyond the limit, which is its `rest`. For contacts, use a simulator such as MuJoCo or Drake.
[compliant_arm.cc](../examples/compliant_arm.cc) shows this.

### How do I find the force that acts on the hand?

At rest, from the difference between the torques of gravity and those of the motors:

```cpp
const VectorXd difference = equation.gravity_torques - measured_torques;  // equal to Jᵀ [f; n]
const axode::Vector6<double> wrench =
    hand.jacobian.transpose().colPivHouseholderQr().solve(difference);
```

While the robot moves, an observer finds the same difference without accelerations. Before the loop:

```cpp
const double rate = 100.0;                     // of the observer, in 1/s
VectorXd momentum = equation.mass_matrix * v;  // that the model expects
```

And in every cycle, with the `torques` of the motors:

```cpp
const VectorXd external =
    rate * (equation.mass_matrix * v - momentum);  // the estimate of Jᵀ [f; n]
momentum += time_step * (torques + equation.coriolis_matrix.transpose() * v -
                         equation.gravity_torques + external);
```

It contains everything that the model does not know, such as friction and wrong masses. Close to a
singular configuration, small errors of the torques lead to large errors of the force.

A sensor in the wrist also feels the weight and the inertia of the tool behind it. This is what the tool
alone would need if it were a robot with a free base. Subtract it from the signal. Here, `sensor` is the
frame of the sensor, and `inertia` is the `Inertia` of the tool as seen from it:

```cpp
const axode::Joint free = axode::Joint::Free();
const axode::RobotModel tool = axode::RobotBuilder("tool")
                                   .AddLink({.name = "tool", .joint = free, .inertia = inertia})
                                   .Build();
axode::InverseDynamics at_sensor(tool);
// In every cycle, after the update of a Kinematics<2>
const axode::Pose<overdot::Number<2>> pose = kinematics.PoseOf(sensor);
const axode::Vector6<overdot::Number<1>> twist = axode::BodyTwist(pose);
at_sensor.Update(free.ConfigurationFromPose(Value(pose)), Value(twist), Derivative<1>(twist));
const VectorXd expected = at_sensor.torques();  // [f; n] along the axes of the sensor
```

In the same way, the force and the moment that any other joint transmits are the six torques of a
`Joint::Free()` that takes its place in a copy of the model.

### How do I find the masses of my robot, or of a load?

The torques are a linear function of all masses, centers of mass and moments of inertia. Measure a motion
in which all joints accelerate, and solve a least-squares problem. For a load in the hand:

```python
kinematics = axode.Kinematics(model, order=1)
regressor = axode.Regressor(model)
without_load = axode.InverseDynamics(model)
hand = model.find_frame("hand")
first = model.body(hand.body).parameter_index
matrices, vectors = [], []
for q, v, a, torques in samples:
    kinematics.update(q, v)
    regressor.update_torque(kinematics, v, a)
    without_load.update(q, v, a)
    matrices.append(regressor.torque[:, first : first + 10])
    vectors.append(torques - without_load.torques)
found = np.linalg.lstsq(np.vstack(matrices), np.concatenate(vectors), rcond=None)[0]
inertia = axode.map_inertia(axode.inverse(hand.offset), axode.Inertia.from_parameters(found))
print(inertia.mass, inertia.center_of_mass())
```

For the whole robot, use all columns of `regressor.torque`, and append `np.diag(v)`, `np.diag(np.sign(v))`
and `np.diag(a)` for the damping, the dry friction and the motors. Not every parameter has an influence, so
begin with the values from the CAD program and calculate the smallest change. `with_inertial_parameters`
makes a model of the result. Because of the noise, it can contain bodies that cannot exist, which
`Inertia.is_physically_consistent` tells.

### How do I calibrate the geometry of my robot?

The joints of a real robot are not exactly where the drawing has them, and the hand misses its goal by
millimeters. Measure the pose of the hand in about 40 very different configurations. Then find the errors with
a second model, which has a free joint at every placement:

```python
builder = axode.RobotBuilder("corrected")
for body in model.bodies[1:]:
    error = "error of " + body.name
    parent = model.body(body.parent).name
    builder.add_link(error, parent=parent, joint=axode.Joint.free(), placement=body.placement)
    builder.add_link(body.name, parent=error, joint=body.joint)
hand = model.find_frame("hand")
builder.add_frame("hand", model.body(hand.body).name, hand.offset)
corrected = builder.build()

kinematics = axode.Kinematics(corrected, order=0)
motion = axode.FrameMotion(corrected, "hand", order=0)
task = axode.TrackingTask(6, corrected.nv, order=0)
joints = [body for body in corrected.bodies if body.joint.nv == 1]
errors = np.setdiff1d(range(corrected.nv), [body.v_index for body in joints])
x = corrected.neutral_configuration()
for _ in range(5):
    matrices, vectors = [], []
    for q, pose in samples:
        x[[body.q_index for body in joints]] = q
        kinematics.update(x)
        motion.update(kinematics)
        task.clear()
        axode.track_pose(motion, overdot.constant(pose), task)
        matrices.append(task.jacobian[:, errors])
        vectors.append(task.error)
    step = np.zeros(corrected.nv)
    a, b = np.vstack(matrices), np.concatenate(vectors)
    step[errors] = -np.linalg.lstsq(a, b, rcond=1e-6)[0]
    x = corrected.integrate(x, step, 1.0)
```

This also corrects the zero positions of the joints. If you only measure the position, use `track_point`. The
result contains the new placements, for example that of `link4`, whose parent is `link3`:

```python
parent = kinematics.pose_of("link3")
placement = axode.inverse(parent) @ kinematics.pose_of("error of link4")
```

### I derived the equation of motion by hand. Is it right?

Describe the robot once more with a `RobotBuilder`, and compare both. Zero is a bad choice for the positions
and velocities, because many mistakes have no effect there:

```python
hinge = axode.Joint.revolute([0, -1, 0])  # lifts the x axis
builder = axode.RobotBuilder("two links")
builder.add_link("upper", joint=hinge, inertia=upper)
builder.add_link("lower", parent="upper", joint=hinge, placement=elbow, inertia=lower)
model = builder.build()
kinematics = axode.Kinematics(model, order=1)
dynamics = axode.DynamicMatrices(model)
kinematics.update(q, v)
dynamics.update(kinematics)
right = dynamics.equation_of_motion
np.testing.assert_allclose(overdot.value(mass_matrix(q)), right.mass_matrix, atol=1e-9)
np.testing.assert_allclose(coriolis_matrix(q, v) @ v, right.coriolis_matrix @ v, atol=1e-9)
np.testing.assert_allclose(gravity_torques(q), right.gravity_torques, atol=1e-9)
```

Many matrices `C` lead to the same torques, so compare the product `C v`. The one that the control laws need
follows from the mass matrix, if your function for it also accepts the numbers of Overdot:

```python
def coriolis_matrix(q, v):
    moving = [mass_matrix(overdot.with_derivatives(q, d)) for d in np.eye(len(q))]
    partials = np.array([overdot.derivative(m, 1) for m in moving])  # by q[0], q[1] and so on
    rows = partials @ v
    return 0.5 * (np.tensordot(v, partials, 1) + rows.T - rows)
```

A frequent mistake is to use half of `dM/dt`, which is only the first part of this sum.

## Contacts and closed chains

### Which torques and contact forces hold a standing robot?

There are many solutions. This one is small, above all in the moments at the feet. `left_foot` and
`right_foot` are the `FrameMotion<1>` of the feet:

```cpp
const Eigen::Index num_motors = nv - 6;  // the first six velocities are those of the free base
MatrixXd effect(nv, num_motors + 12);    // of the motors and of the wrenches at both feet
effect << MatrixXd::Identity(nv, nv).rightCols(num_motors), Value(left_foot.jacobian).transpose(),
    Value(right_foot.jacobian).transpose();
VectorXd cost = VectorXd::Ones(num_motors + 12);
cost.segment(num_motors + 3, 3).setConstant(100.0);  // of the moments, which could tip the feet
cost.tail(3).setConstant(100.0);
const MatrixXd scaled = effect * cost.cwiseInverse().asDiagonal();
const VectorXd smallest =
    scaled.completeOrthogonalDecomposition().solve(equation.gravity_torques).cwiseQuotient(cost);
const VectorXd torques = smallest.head(num_motors);
const VectorXd wrenches = smallest.tail(12);  // [f; n] of the left foot, then of the right one
```

This solution does not know that a foot can only push, that it can slip, and that it tips if the
`ZeroMomentPoint` of its wrench is outside of the sole. `LimitContactForce` turns the first two into
constraints for a solver. If the torques are given, there is only one answer:

```cpp
overdot::MatrixX<1> feet(12, nv);
feet << left_foot.jacobian, right_foot.jacobian;
VectorXd generalized_forces = VectorXd::Zero(nv);  // no motor moves the base
generalized_forces.tail(num_motors) = torques;
axode::ConstrainedMotion motion(12, nv);
motion.Update(equation, VectorXd::Zero(nv), generalized_forces, feet);
// motion.acceleration() and motion.constraint_force()
```

If a foot touches the ground while it moves, its velocity jumps. `constrained_motion.h` explains how the
same class calculates this jump.

A robot that stands on one foot is an arm that begins at this foot. Load it without a `root_joint`, and make
the foot the root of its tree:

```cpp
const axode::RobotModel robot = axode::LoadUrdf("humanoid.urdf");  // fixed to the world
const axode::RobotModel standing = axode::Reroot(robot, robot.FindBody("left_foot").id);
```

Then `InverseDynamics` gives the torques as for any arm, and the `StateSpace` of a `Linearization` is what
[an LQR](#how-do-i-balance-a-robot-with-an-lqr) needs to keep the balance.

### My robot has a closed chain, such as a four-bar linkage

A model is always a tree. Cut the chain at one of its joints, and demand that both ends stay together. A
frame marks each of them. In this example, `at(x)` is the pose of a point on the x axis, and `rod` returns
the inertia of a thin rod:

```cpp
const axode::Joint hinge = axode::Joint::Revolute(Vector3d::UnitY());
const axode::RobotModel linkage =
    axode::RobotBuilder("four-bar linkage")
        .AddLink({.name = "crank", .joint = hinge, .inertia = rod(0.2, 0.5)})
        .AddLink({.name = "coupler",
                  .parent = "crank",
                  .joint = hinge,
                  .placement = at(0.2),
                  .inertia = rod(0.5, 1.0)})
        .AddLink(
            {.name = "rocker", .joint = hinge, .placement = at(0.5), .inertia = rod(0.4, 0.8)})
        // The last hinge, where the chain is cut
        .AddFrame("end of coupler", "coupler", at(0.5))
        .AddFrame("end of rocker", "rocker", at(0.4))
        .Build();
axode::FrameMotion<1> gap(linkage, "end of coupler", "end of rocker");
axode::ConstrainedMotion motion(2, linkage.nv());
```

One step of a simulation then looks like this:

```cpp
kinematics.Update(q, v);
dynamics.Update(kinematics);
gap.Update(kinematics);
overdot::MatrixX<1> jacobian(2, linkage.nv());  // the end moves neither along x nor along z
jacobian << gap.jacobian.row(0), gap.jacobian.row(2);
const Eigen::Vector2d opening(Value(gap.pose).translation().x(),
                              Value(gap.pose).translation().z());
const VectorXd rate = -40.0 * Value(jacobian) * v - 400.0 * opening;  // closes it again
motion.Update(dynamics.equation_of_motion(), v, torques, jacobian, rate);
v += time_step * motion.acceleration();
linkage.Integrate(q, v, time_step, q);
```

`rate` keeps the gap small. Without it, the errors of the integration add up. Joints without a motor have the
torque zero. The simulation has to begin with a chain that is closed.
[Newton's method](#how-do-i-calculate-the-kinematics-of-a-parallel-robot) finds such a configuration.

Which torque does a desired motion need? The joints 1 and 2 follow the crank, so eliminate them. Here, `w` and
`dw` are the velocity and the acceleration of the crank, and `crank` is a `VelocityChange<>` from three
velocities to one:

```cpp
const overdot::MatrixX<1> t = overdot::SmoothNullSpaceBasis(jacobian, {1, 2});  // v = t * w
crank.Update(dynamics.equation_of_motion(), t);
const axode::EquationOfMotion<>& alone = crank.equation_of_motion();
const VectorXd torque =
    alone.mass_matrix * dw + alone.coriolis_matrix * w + alone.gravity_torques;
```

For a parallel robot, `w` contains the velocities of all motors.

### How do I describe wheels?

The chassis has a `Joint::Planar`, and each wheel turns about its axle. That they roll without slipping is
a constraint on the velocity. Here, `left` and `right` are the `FrameMotion<1>` of the wheels, and `rolling`
is an object of the type `LinearConstraints<1>`:

```cpp
// In every cycle
kinematics.Update(q, v);
left.Update(kinematics);
right.Update(kinematics);
rolling.Clear();
Check(RollWheel(left, Vector3d::UnitY(), radius, rolling));
Check(RollWheel(right, Vector3d::UnitY(), radius, rolling));
// The rates of the wheels for a motion of the chassis: rolling.matrix() * v has to be zero
const Vector3d chassis(speed * std::cos(q[2]), speed * std::sin(q[2]), turning);
const MatrixXd a = Value(rolling.matrix());
const Eigen::Vector2d rates =
    a.rightCols(2).colPivHouseholderQr().solve(-a.leftCols(3) * chassis);
```

`VelocityChange` with `overdot::NullSpaceBasis(rolling.matrix())` gives an equation of motion without the
forces at the wheels. `steered_wheels.h` is for wheels that can be steered.

The rollers of an omni wheel or a mecanum wheel leave a single constraint: the point that touches the ground
does not move along the axis of the roller there. So the `jacobian` of these constraints has one row per wheel:

```cpp
// In every cycle, for the wheel i. The axis of the roller at the ground is given in the chassis
wheel.Update(kinematics);
rolling.Clear();
Check(RollWheel(wheel, Vector3d::UnitY(), radius, rolling));
const Eigen::Vector3<overdot::Number<1>> roller =
    kinematics.PoseOf(chassis).linear() * overdot::Constant(axis_of_roller);
jacobian.row(i).noalias() = roller.transpose() * rolling.matrix();
```

It takes the place of `rolling.matrix()` above and in `ConstrainedMotion`.

### How do I balance a robot on two wheels?

An LQR needs a linear model, but a `StateSpace` does not know that the wheels roll without slipping. So only
consider the motions that they allow. The motors sit between the body and the wheels. Therefore, the wheels
are children of the body, and the body turns about a massless link with the `Joint::Planar`. For the robot
at rest and upright, with `rolling` from above:

```cpp
// Every column is a velocity that the wheels allow
MatrixXd n = MatrixXd::Zero(6, 3);
n(0, 0) = 1.0;  // driving
n(2, 1) = 1.0;  // turning
n(3, 2) = 1.0;  // tilting
const MatrixXd a = Value(rolling.matrix());
n.bottomRows(2) = a.rightCols(2).colPivHouseholderQr().solve(-a.leftCols(4) * n.topRows(4));

const Eigen::LLT<MatrixXd> mass(n.transpose() * linearization.mass_matrix() * n);
MatrixXd state_matrix = MatrixXd::Zero(6, 6);
state_matrix.topRightCorner(3, 3).setIdentity();
state_matrix.bottomLeftCorner(3, 3) =
    -mass.solve(n.transpose() * linearization.stiffness_matrix() * n);
MatrixXd input_matrix = MatrixXd::Zero(6, 2);  // for the torques of both motors
input_matrix.bottomRows(3) = mass.solve(n.bottomRows(2).transpose());
```

The state consists of the distances and angles that the robot has driven, turned and tilted, and of their
rates. The gains, which are constants, follow from both matrices
[as for other robots](#how-do-i-balance-a-robot-with-an-lqr). The same works for other constraints that need
no forces at rest.

### Two joints of my robot cannot move independently

If one follows the other, like the fingers of many grippers, the element `<mimic>` of a URDF file is all
that is needed, or the field `mimic` of a link in a `RobotBuilder`. Both have one entry in `q` and `v`
together, so use their names:

```cpp
model.SetJointPosition("right_finger", 0.02, q);  // also moves the other finger
const double left = model.JointPosition("left_finger", q);
```

For other couplings `v = T w`, for example by a differential gear, `VelocityChange` gives the equation of
motion for the velocities `w` of the motors.

## Control

### How do the joints follow a motion?

`InverseDynamics` gives the torques for the acceleration of this motion, corrected by the errors:

```cpp
// The positions as a function of time, for example a spline of Knotwise
const overdot::VectorX<2> goal = path(overdot::Time<2>(t));
const VectorXd corrected =
    Derivative<2>(goal) + 20.0 * (Derivative<1>(goal) - v) + 100.0 * (Value(goal) - q);
inverse_dynamics.Update(q, v, corrected);
const VectorXd torques = inverse_dynamics.torques();
```

This is known as computed torque. The factors are `2 w` and `w²`: then the joints do not swing, and 4 % of an
error is left after `5 / w`, here half a second. `PdPlus`, the control law of the [README](../README.md),
gives the joints springs with a chosen stiffness in N m/rad instead if `TrackJoints` takes the place of
`TrackPose`. This is better for a robot that touches something.

### How do I balance a robot with an LQR?

With the linear model of the robot at its goal, and a solver for the Riccati equation, such as the one of
SciPy:

```python
kinematics = axode.Kinematics(model, order=2)
linearization = axode.Linearization(model)
system = axode.StateSpace(model.nv)
zero = np.zeros(model.nv)
kinematics.update(goal, zero, zero)
linearization.update(kinematics)
system.update(linearization)
a, b = system.state_matrix, system.input_matrix[:, motors]
p = scipy.linalg.solve_continuous_are(a, b, state_weights, torque_weights)
gain = np.linalg.solve(torque_weights, b.T @ p)
```

`motors` are the places in `v` of the joints that have a motor, for example `[0]` for a cart with a pole. In
every cycle, change the torques of the motors that [hold the robot](#which-torques-does-the-robot-need) at
the goal:

```python
torques = holding_torques - gain @ np.concatenate([model.difference(goal, q), v])
```

`difference` is `q - goal` for ordinary joints, and also works for a free base, where `q` has one entry more
than `v`. If a joint without a motor needs a torque at the goal, the robot cannot rest there. For a robot on
wheels, the linear model has to know that they roll:
see [above](#how-do-i-balance-a-robot-on-two-wheels).

The linear model is wrong far away from the goal. A pendulum swings up if it gets the energy that it has at
the top, even if its motor is too weak to lift it:

```python
kinematics.update(q, v)
matrices.update(kinematics)
mass_matrix = matrices.equation_of_motion.mass_matrix
potential_energy = overdot.value(matrices.centroidal.potential_energy())
missing_energy = energy_at_top - (0.5 * v @ mass_matrix @ v + potential_energy)
torques = np.clip(factor * missing_energy * np.copysign(1.0, v), -max_torque, max_torque)
```

Change to the LQR where its torques are possible. The set of states with `x @ p @ x < limit`, where `x` contains
the error and the velocity as above, is a good choice, because the robot does not leave it again.

### The hand stays below its goal, or it moves up

If it stays **below** the goal, there is a weight that the model does not know. The controller is a spring,
which yields by `m g / K`: this is 25 mm for 1 kg and 400 N/m. Add the load to the model, or choose a larger
stiffness. An integral of the error lifts a load that nobody knows:

```cpp
// 2.0 per second; with a much larger factor, the hand begins to swing
integral += 2.0 * time_step * Value(task.error());
torques -= Value(task.jacobian()).transpose() * stiffness.asDiagonal() * integral;
```

But it also presses harder and harder against everything that the hand touches, so clear it there.

If it moves **up**, gravity is compensated twice. Some robots, such as those of Franka, do it on their own.
Then send only the rest:

```cpp
// The robot adds the torques of gravity on its own
const VectorXd command = control.torques() - equation.gravity_torques;
```

### The robot vibrates

The torque stays the same during a whole cycle, and this limits the damping. A joint with the inertia `m`
becomes unstable if its damping is larger than `2 m / T` for cycles of the duration `T`. If its velocity is
one cycle old, the limit is `m / T`, and if it is two cycles old, `0.6 m / T`. A filter is such a delay, too.
This happens to the light joints of the wrist first, above all in a simulation without the inertia of the
motors. `DampingDesign` chooses a damping that fits the present inertia:

```cpp
damping.Update(task_dynamics.inertia(), stiffness.asDiagonal(), 1.0);  // the damping ratio
control.Update(task_dynamics, task, v, stiffness.asDiagonal(), damping.matrix(), others);
```

Other frequent reasons are goals that jump instead of moving, an arm that is almost stretched out, which
`TaskDynamics` reports, and limits with a `rate` that is not much smaller than the number of cycles per
second.

### My robot only accepts positions or velocities

Then it needs a sensor to yield to a force. Simulate a robot that feels the measured force and obeys your
control law, and let the real one follow it:

```cpp
// q and v belong to the simulated robot, for which the control law calculates the torques
AddExternalWrench(kinematics, hand, measured, torques);
robot.Update(kinematics, torques);  // a ForwardDynamics
v += time_step * robot.acceleration();
model.Integrate(q, v, time_step, q);
arm.SendPositions(q);
```

A robot that only accepts velocities gets `v + 5.0 * (q - measured_q)`, so that it does not drift away.

`measured` contains the force and the moment of the environment without the weight of the tool, see
[above](#how-do-i-find-the-force-that-acts-on-the-hand). If only the joints have sensors, use the observer
from there. The torques of gravity minus the measured ones also contain the inertia of the arm, and the
simulated robot would react to its own motion.

The real robot is late. Its hand bounces off a hard surface unless the damping is larger than the stiffness
of this surface times the delay, for example 100 N s/m for 10 N/mm and 10 ms.

### A joint without limits turns the long way

The position of a `continuous` joint counts the turns, which matters for the cables of a real robot. So the
way from 3 to -3 rad is almost one turn long. If only the direction matters, use the shortest one:

```cpp
const double error = std::remainder(q[i] - goal, 2.0 * std::numbers::pi);
```

If the sensor of the joint only knows one turn, let the coordinate
[continue](overview.md#common-mistakes).

### How do I avoid collisions of shapes that are not capsules?

A library for collision detection, such as Coal, FCL or MuJoCo, calculates the distance of other shapes and
their closest points. The constraint follows from them in the same way as in `AvoidCollision`:

```python
normal = (on_hand - on_table) / distance  # both points along the axes of the world
lever = on_hand - hand.pose[:3, 3]
point_jacobian = hand.jacobian[:3] - axode.skew(lever) @ hand.jacobian[3:]
gradient = normal @ point_jacobian  # the rate of the distance is gradient @ v
constraints.clear()
axode.add_lower_bound(gradient[None], [-10.0 * (distance - 0.02)], constraints)
```

## Optimization, speed and other software

### Does Axode calculate derivatives for an optimization?

Yes, those of the equation of motion:

```cpp
axode::Kinematics<2> kinematics(model);
axode::Linearization linearization(model);
axode::StateSpace system(model.nv());
// In every step of the optimization
kinematics.Update(q, v, a);
linearization.Update(kinematics);  // of the inverse dynamics: M, D and K
system.Update(linearization);      // of the forward dynamics: A and B
```

and those of the Jacobian of a frame:

```cpp
axode::JacobianPartials hand(model, "hand");
hand.Update(kinematics);
Eigen::MatrixXd velocity_by_q(6, model.nv());  // how the velocity J v depends on the coordinates
int column = 0;
for (const auto& partial : hand.partials()) velocity_by_q.col(column++) = partial * v;
```

These derivatives are along the axes of `v`. This matters for a free base, where `q` has another size. For a
robot at rest, `linearization.stiffness_matrix()` is the gradient of the torques of gravity. If the torques are
given, `a` is the acceleration that `ForwardDynamics` finds for them: with zeros instead, `A` belongs to other
torques.

### Can I use CasADi, PyTorch or a GPU, or generate code?

No. A model only calculates with `double` and its time derivatives. For symbolic formulas, for the gradient
of a whole simulation, or for thousands of robots at once, use a library that is made for it. For example,
[adam](https://github.com/gbionics/adam) works with CasADi, JAX and PyTorch, and
[Pinocchio](https://github.com/stack-of-tasks/pinocchio) with CasADi and a generator of code.

### Can I use `float`, or several threads?

There is only `double`. In Python, arrays of other types are converted. Threads can share a model, but each
one needs calculations of its own:

```cpp
const axode::RobotModel model = axode::LoadUrdf("arm.urdf");
const auto work = [&model](const VectorXd& q, double& height) {
  axode::Kinematics<0> kinematics(model);  // one for each thread
  kinematics.Update(q);
  height = kinematics.PoseOf(model.FindFrame("hand")).translation().z();
};
```

[real_time.md](real_time.md) is about loops that must never be late.

### Another library gives a different result

These are the most frequent reasons, in the order in which to check them:

1. The joints have [another order](#in-which-order-are-the-joints).
2. The free base has
   [another convention](#how-do-i-pass-on-the-state-of-the-base-from-a-simulator-or-an-estimator).
3. It is [another Jacobian](#which-jacobian-do-i-get-and-how-do-i-get-the-other-ones), or its last three rows
   come first.
4. The other model contains the inertia of the motors (`armature` in MuJoCo and Pinocchio), or damping and
   friction from the file.
5. Gravity is different, or zero. Drake gives the torques of gravity with the opposite sign.
6. Only the Coriolis matrix is different. There are many of them, but the product `C v` has to be the same.

### What does Axode leave to others?

| Task | For example |
|---|---|
| Quadratic programs, and priorities between tasks | DAQP, OSQP, ProxQP, qpOASES |
| The optimization of whole motions | CasADi, Crocoddyl, Drake |
| Motions as fast as the limits allow | Ruckig between two states, TOPP-RA along a path |
| Plans around obstacles | MoveIt, OMPL |
| Simulation with contacts | MuJoCo, Drake |
| Distances between meshes | Coal, FCL |
| Pictures of the robot | RViz, yourdfpy, MuJoCo |
