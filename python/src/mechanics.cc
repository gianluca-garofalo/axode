#include "python/src/arguments.h"
#include "python/src/module.h"
#include "python/src/types.h"

#include <axode/mechanics/constrained_motion.h>
#include <axode/mechanics/decoupled_equation_of_motion.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/mechanics/velocity_change.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <overdot/order.h>
#include <overdot/python/arguments.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::Isometry3d;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::kConstant;
using overdot::python::ThrowPlainArray;

using AnyVelocityChange = AnyOrder<VelocityChange, kMaxForceOrder>;
using AnyDecoupledEquationOfMotion = AnyOrder<DecoupledEquationOfMotion, kMaxForceOrder>;

// ---------------------------------------------------------------------------------------------
// Moving frames
// ---------------------------------------------------------------------------------------------

/// A new frame, which `f(frame)` fills in, for a system with `nv` velocities.
template <int k, typename F>
AnyMovingFrame NewFrame(Eigen::Index nv, const F& f) {
  const auto frame = std::make_shared<MovingFrame<k>>(nv);
  f(*frame);
  return AnyMovingFrame(frame);
}

/// The two frames `ab` and `bc`, one after the other.
AnyMovingFrame ComposeFrames(const AnyMovingFrame& ab, const AnyMovingFrame& bc) {
  if (ab.order() != bc.order()) {
    throw nb::value_error("both frames have to know the same number of time derivatives");
  }
  // With "-> AnyMovingFrame" at one of these functions, Clang forgets to compile a part of
  // std::make_shared, and Python cannot load the module: https://github.com/llvm/llvm-project/issues/176023
  return ab.Visit([&]<int k>(const MovingFrame<k>& first, auto /*order*/) {
    return NewFrame<k>(first.jacobian.cols(), [&](MovingFrame<k>& result) {
      bc.Visit([&](const auto& second, auto order) {
        if constexpr (order == k) Compose(first, second, result);
      });
    });
  });
}

/// A pose that does not change, next to a frame of the given order.
Pose<overdot::Number<kConstant>> ConstantPose(const AnyArray& x, int order, const char* name) {
  if (!x.has_derivatives()) {
    // Nothing is said about derivatives if there are none
    if (order > 0) ThrowPlainArray(name);
    return overdot::Constant(PoseFromPython<0>(x, name));
  }
  if (nb::inst_ptr<Array>(x.object)->order() != kConstant) {
    const std::string message = std::string(name) +
                                " moves, so its Jacobian is needed as well: use MovingFrame(pose, "
                                "jacobian), or overdot.constant(pose) if it does not move";
    throw nb::value_error(message.c_str());
  }
  return overdot::Constant(PoseFromPython<0>(x, name));
}

void AddMovingFrame(nb::module_& m) {
  nb::class_<AnyMovingFrame>(m, "MovingFrame",
                             R"(Pose of a frame, and how its velocity depends on the velocity ``v``
of the system: ``[dp, omega] = jacobian @ v``.

A force ``f`` and a moment ``n`` that act at the origin of the frame have the same effect on the
system as the generalized forces ``jacobian.T @ [f, n]``. The frame of reference may move with the
system as well, like one hand that is seen from the other one.

``FrameMotion`` computes such a frame for a robot. One of a hand-written model or of another library
can be made from its matrices::

    hand = axode.MovingFrame(
        axode.pose_from_velocity(pose, jacobian @ v),
        overdot.with_derivatives(jacobian, jacobian_rate),
    )

The Jacobian changes whenever the system moves, so ``overdot.constant(jacobian)`` would be wrong. If
its rate is unknown, take the difference to the previous cycle, divided by the time step.)")
      .def(
          "__init__",
          [](AnyMovingFrame* self, const AnyArray& pose, const AnyArray& jacobian) {
            const int order = std::min({OrderOf(pose), OrderOf(jacobian), kMaxMotionOrder});
            WithOrder<kMaxMotionOrder>(order, [&](auto k) {
              new (self) AnyMovingFrame(std::make_shared<MovingFrame<k>>(
                  PoseFromPython<k>(pose, "pose"),
                  FromPython<Matrix6X<double>, k>(jacobian, "jacobian")));
            });
          },
          "pose"_a, "jacobian"_a,
          "The frame knows as many time derivatives as both of its arguments.")
      .def_prop_ro("order", &AnyMovingFrame::order, "Number of known time derivatives.")
      .def_prop_ro(
          "pose",
          [](const AnyMovingFrame& self) {
            return self.Visit([](const auto& frame, auto) { return ReadOnly(frame.pose); });
          },
          "Pose with respect to the frame of reference, as a 4 x 4 matrix.")
      .def_prop_ro(
          "jacobian",
          [](const AnyMovingFrame& self) {
            return self.Visit([](const auto& frame, auto) { return ReadOnly(frame.jacobian); });
          },
          "Jacobian along the axes of the frame of reference, with six rows.");

  m.def(
      "body_jacobian",
      [](const AnyMovingFrame& any_frame) {
        return any_frame.Visit([](const auto& frame, auto k) {
          MatrixWith<k> result(6, frame.jacobian.cols());
          BodyJacobian<k>(frame, result);
          return Result(result);
        });
      },
      "frame"_a,
      "The Jacobian of the ``body_twist`` of a frame, which is given along its own axes.");

  // The functions for frames have to come first, because those for arrays accept any object
  m.def("compose", ComposeFrames, "ab"_a, "bc"_a,
        "The frame c with respect to a, from b with respect to a and c with respect to b.\n\n"
        "One of them can also be a pose that does not move: ``compose(hand, "
        "overdot.constant(tool))``.");
  m.def(
      "compose",
      [](const AnyMovingFrame& ab, const AnyArray& bc) {
        const auto pose = ConstantPose(bc, ab.order(), "bc");
        return ab.Visit([&]<int k>(const MovingFrame<k>& frame, auto /*order*/) {
          return NewFrame<k>(frame.jacobian.cols(),
                             [&](MovingFrame<k>& result) { Compose(frame, pose, result); });
        });
      },
      "ab"_a, "bc"_a);
  m.def(
      "compose",
      [](const AnyArray& ab, const AnyMovingFrame& bc) {
        const auto pose = ConstantPose(ab, bc.order(), "ab");
        return bc.Visit([&]<int k>(const MovingFrame<k>& frame, auto /*order*/) {
          return NewFrame<k>(frame.jacobian.cols(),
                             [&](MovingFrame<k>& result) { Compose(pose, frame, result); });
        });
      },
      "ab"_a, "bc"_a);
  m.def(
      "compose",
      [](const AnyArray& ab, const AnyArray& bc) -> AnyResult {
        return {overdot::python::Call<Isometry3d, Isometry3d>(
            [](const auto& a, const auto& b) {
              RequireRigid(a, "ab");
              RequireRigid(b, "bc");
              return Compose(a, b);
            },
            ab, bc)};
      },
      "ab"_a, "bc"_a, "The product ``H_ab @ H_bc`` of two poses.");
  m.def(
      "inverse",
      [](const AnyMovingFrame& ab) {
        return ab.Visit([&]<int k>(const MovingFrame<k>& frame, auto /*order*/) {
          return NewFrame<k>(frame.jacobian.cols(),
                             [&](MovingFrame<k>& result) { Inverse(frame, result); });
        });
      },
      "ab"_a, "The frame a with respect to b, from b with respect to a.");
  m.def(
      "inverse",
      [](const AnyArray& ab) -> AnyResult {
        return {overdot::python::Call<Isometry3d>(
            [](const auto& pose) {
              RequireRigid(pose, "ab");
              return std::decay_t<decltype(pose)>(pose.inverse(Eigen::Isometry));
            },
            ab)};
      },
      "ab"_a, "The pose ``H_ba`` of a with respect to b, from ``H_ab``.");
}

void AddMovingPoses(nb::module_& m) {
  const auto evaluate = [](const AnyArray& pose, const auto& f) -> AnyResult {
    if (!pose.has_derivatives()) ThrowPlainArray("pose");
    const Array& array = *nb::inst_ptr<Array>(pose.object);
    RequireOrder(array.order(), 1, "pose");
    return overdot::python::WithOrder(array.order(), [&](auto k) -> AnyResult {
      if constexpr (k == 0) {
        throw nb::value_error("unreachable");
      } else {
        return Result(f(overdot::python::FromArray<Isometry3d, k>(array)));
      }
    });
  };
  m.def(
      "velocity",
      [=](const AnyArray& pose) {
        return evaluate(pose, [](const auto& x) { return Velocity(x); });
      },
      "pose"_a,
      "Velocity ``[dp, omega]`` of a pose with derivatives: the velocity of the origin and the "
      "angular velocity, both along the axes of the frame of reference.\n\n"
      "It knows one derivative less than the pose, and ``overdot.derivative(velocity(pose), 1)`` "
      "is the acceleration.");
  m.def(
      "body_twist",
      [=](const AnyArray& pose) {
        return evaluate(pose, [](const auto& x) { return BodyTwist(x); });
      },
      "pose"_a,
      "The same as ``velocity``, but along the axes of the moving frame.\n\n"
      "The derivative of its first part is not the acceleration of the origin along these axes, "
      "because the axes turn.");
  m.def(
      "pose_from_velocity",
      [](const Isometry3d& value, const AnyArray& velocity) -> AnyResult {
        using Twist = Vector6<double>;
        const int order = OrderOf(velocity);
        if (order == kConstant) {
          throw nb::value_error("give the velocity without overdot.constant, or with derivatives");
        }
        if (order >= overdot::python::kMaxOrder) {
          throw nb::value_error("the velocity knows too many time derivatives");
        }
        return WithOrder<overdot::python::kMaxOrder - 1>(order, [&](auto k) {
          return Result(PoseFromVelocity(value, FromPython<Twist, k>(velocity, "velocity")));
        });
      },
      "value"_a, "velocity"_a,
      "The pose with the given value and velocity ``[dp, omega]``; the inverse of ``velocity``.\n\n"
      "It knows one derivative more than the velocity.");
}

// ---------------------------------------------------------------------------------------------
// Equations of motion
// ---------------------------------------------------------------------------------------------

void AddEquationOfMotion(nb::module_& m) {
  nb::class_<AnyEquationOfMotion>(
      m, "EquationOfMotion",
      R"(The matrices of the equation of motion ``M dv + C v + g = tau`` of a mechanical system.

Here, ``v`` is the velocity and ``tau`` are the generalized forces. ``DynamicMatrices`` computes them
for a robot, but they can also come from a hand-written model or from another library.

``C`` is not unique. It has to be one for which ``dM - 2 C`` is skew-symmetric, that is, for which
``dM = C + C.T``. Control laws that are based on passivity need this property, and all functions of
this package preserve it. It can only be checked if all matrices come with their derivatives.
``dM / 2`` also has this property, but its torques ``C v`` are wrong.

If a library provides nothing but the sum ``C v + g``, it can take the place of ``g``, with a ``C``
that is zero. This is enough for ``FeedbackLinearization`` and ``ConstrainedMotion``.)")
      .def(
          "__init__",
          [](AnyEquationOfMotion* self, const AnyArray& mass_matrix,
             const AnyArray& coriolis_matrix, const AnyArray& gravity_torques) {
            const int order = std::min({OrderOf(mass_matrix), OrderOf(coriolis_matrix),
                                        OrderOf(gravity_torques), kMaxForceOrder});
            WithOrder<kMaxForceOrder>(order, [&](auto k) {
              const EquationOfMotion<k> equation(
                  FromPython<MatrixXd, k>(mass_matrix, "mass_matrix"),
                  FromPython<MatrixXd, k>(coriolis_matrix, "coriolis_matrix"),
                  FromPython<VectorXd, k>(gravity_torques, "gravity_torques"));
              const Eigen::Index nv = equation.gravity_torques.size();
              if (equation.mass_matrix.rows() != nv || equation.mass_matrix.cols() != nv ||
                  equation.coriolis_matrix.rows() != nv || equation.coriolis_matrix.cols() != nv) {
                throw nb::value_error(
                    "both matrices have to be square, with as many rows as gravity_torques");
              }
              new (self) AnyEquationOfMotion(equation);
            });
          },
          "mass_matrix"_a, "coriolis_matrix"_a, "gravity_torques"_a,
          "The equation knows as many time derivatives as all of its arguments.")
      .def_prop_ro("order", &AnyEquationOfMotion::order, "Number of known time derivatives.")
      .def_prop_ro("mass_matrix",
                   [](const AnyEquationOfMotion& self) {
                     return self.Visit([](const auto& x, auto) { return ReadOnly(x.mass_matrix); });
                   })
      .def_prop_ro(
          "coriolis_matrix",
          [](const AnyEquationOfMotion& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.coriolis_matrix); });
          })
      .def_prop_ro("gravity_torques", [](const AnyEquationOfMotion& self) {
        return self.Visit([](const auto& x, auto) { return ReadOnly(x.gravity_torques); });
      });
}

void AddTaskDynamics(nb::module_& m) {
  nb::class_<AnyTaskDynamics>(m, "TaskDynamics",
                              R"(Equation of motion of a task with the velocity ``dx = J v``.

It is ``inertia @ ddx + coriolis_matrix @ dx + coupling_matrix @ v + gravity_force = F`` with the
force ``F = jacobian_inverse.T @ tau``. The generalized forces ``tau = J.T @ F`` act on the task like
the force ``F``.

The coupling matrix contains the influence of the motions that the task does not see. If the task
determines the whole motion of the system, it is zero::

    task_dynamics = axode.TaskDynamics(6, nv, min_distance_to_singularity=0.02)
    # In every cycle
    task_dynamics.update(equation, task)

All of this needs a Jacobian whose rows are independent. Close to a singular configuration, for
example if an arm is almost stretched out, ``inertia`` and the torques of the control laws become
huge. ``distance_to_singularity`` tells how close it is.)")
      .def(
          "__init__",
          [](AnyTaskDynamics* self, std::uint32_t rows, std::uint32_t nv,
             double min_distance_to_singularity, int order) {
            new (self) AnyTaskDynamics(order, rows, nv, min_distance_to_singularity);
          },
          "rows"_a, "nv"_a, nb::kw_only(), "min_distance_to_singularity"_a = 1e-6, "order"_a = 0,
          R"(The results are zero until the first update.

Args:
    rows: Number of rows of the task.
    nv: Number of velocities of the system.
    min_distance_to_singularity: Updates fail if ``distance_to_singularity`` is smaller. By default,
        they only fail if rounding errors would spoil the results. A real robot reaches the limits
        of its torques long before that, so choose a larger distance for it, and try it in a
        simulation. 0.02 is a good start: the elbow of an arm is then bent by about five degrees,
        and it takes about five times the usual torques to accelerate the hand.
    order: Number of time derivatives of all results. The Jacobian has to know one more.)")
      .def_prop_ro("order", &AnyTaskDynamics::order, "Number of known time derivatives.")
      .def_prop_ro("rows",
                   [](const AnyTaskDynamics& self) {
                     return self.Visit([](const auto& x, auto) { return x.rows(); });
                   })
      .def_prop_ro("nv",
                   [](const AnyTaskDynamics& self) {
                     return self.Visit([](const auto& x, auto) { return x.nv(); });
                   })
      .def(
          "update",
          [](AnyTaskDynamics& self, const AnyEquationOfMotion& any_equation,
             const AnyTrackingTask& any_task) {
            self.Visit([&](auto& dynamics, auto k) {
              VisitKnowing<k>(any_equation, "equation", [&](const auto& equation) {
                VisitKnowing<k + 1>(any_task, "task", [&](const auto& task) {
                  CheckStatus(dynamics.Update(equation, task));
                });
              });
            });
          },
          "equation"_a, "task"_a,
          R"(Raises ``SingularityError`` if the system is too close to a singular configuration. The
results then stay the same as before, and the control laws do not accept them any more until the
next successful update. A controller has to decide what to do, for example to hold the joints
instead of the hand::

    try:
        task_dynamics.update(equation, task)
    except axode.SingularityError:
        return equation.gravity_torques - joint_damping * v)")
      .def(
          "update",
          [](AnyTaskDynamics& self, const AnyEquationOfMotion& any_equation,
             const std::optional<AnyArray>& any_jacobian) {
            self.Visit([&](auto& dynamics, auto k) {
              VisitKnowing<k>(any_equation, "equation", [&](const auto& equation) {
                if (any_jacobian) {
                  CheckStatus(dynamics.Update(
                      equation, FromPython<MatrixXd, k + 1>(*any_jacobian, "jacobian")));
                } else {
                  dynamics.Update(equation);
                }
              });
            });
          },
          "equation"_a, "jacobian"_a = nb::none(),
          R"(The same for a task that is given by its Jacobian. If there are six rows, they are those of a
frame, ``[velocity of a point; angular velocity]``. All rows of other matrices should have the same
unit. Otherwise, for example for the position and the angle of a small robot that moves in a plane,
use a ``TrackingTask``.

Without a Jacobian, the task consists of the velocity ``v`` itself. With it, the control laws for
tasks become control laws for joints.)")
      .def_prop_ro(
          "distance_to_singularity",
          [](const AnyTaskDynamics& self) {
            return self.Visit([](const auto& x, auto) { return x.distance_to_singularity(); });
          },
          R"(How far the system is from a singular configuration of the task, from zero to one. It is up to
date even if the update has failed.

This is the smallest singular value of the Jacobian after dividing each group of rows by the root
mean square of their lengths. So it is small if the joints can hardly move the task in some
direction. They need high velocities for it, and the torques for an acceleration grow with the
inverse. The number does not depend on the axes and on the units of the task.

It is not a limit of the torques. They are also large if heavy joints have to replace light ones,
such as those of a wrist. And if all rows of a group become short together, there is nothing to
compare them with, which matters for a task that consists of a single row, such as the height of a
hand. In these cases, compare ``inertia`` with a limit as well.)")
      .def_prop_ro("inertia",
                   [](const AnyTaskDynamics& self) {
                     return self.Visit([](const auto& x, auto) { return ReadOnly(x.inertia()); });
                   })
      .def_prop_ro(
          "coriolis_matrix",
          [](const AnyTaskDynamics& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.coriolis_matrix()); });
          })
      .def_prop_ro(
          "coupling_matrix",
          [](const AnyTaskDynamics& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.coupling_matrix()); });
          })
      .def_prop_ro(
          "gravity_force",
          [](const AnyTaskDynamics& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.gravity_force()); });
          })
      .def_prop_ro(
          "jacobian_inverse",
          [](const AnyTaskDynamics& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.jacobian_inverse()); });
          },
          "The consistent inverse ``inv(M) @ J.T @ inertia`` of the Jacobian.");
}

void AddVelocityChange(nb::module_& m) {
  nb::class_<AnyVelocityChange>(
      m, "VelocityChange",
      "The equation of motion in terms of another velocity ``w``, where ``v = T w``.\n\n"
      "``T`` may change over time. If it has fewer columns than rows, the result describes a "
      "system whose velocity is restricted to ``T w`` by constraints, without the forces of these "
      "constraints. The generalized forces become ``T.T @ tau``.\n\n"
      "For example, each motor of a differential gear moves two joints. If ``w`` are the "
      "velocities of the motors, the result shows how their torques move the robot.")
      .def(
          "__init__",
          [](AnyVelocityChange* self, std::uint32_t new_nv, std::uint32_t nv, int order) {
            new (self) AnyVelocityChange(order, new_nv, nv);
          },
          "new_nv"_a, "nv"_a, nb::kw_only(), "order"_a = 0,
          "For ``w`` with ``new_nv`` entries, and ``v`` with ``nv`` ones.")
      .def_prop_ro("order", &AnyVelocityChange::order, "Number of known time derivatives.")
      .def(
          "update",
          [](AnyVelocityChange& self, const AnyEquationOfMotion& any_equation,
             const AnyArray& transformation) {
            self.Visit([&](auto& change, auto k) {
              VisitKnowing<k>(any_equation, "equation", [&](const auto& equation) {
                change.Update(equation,
                              FromPython<MatrixXd, k + 1>(transformation, "transformation"));
              });
            });
          },
          "equation"_a, "transformation"_a,
          "The transformation has to know one time derivative more than the result.")
      .def_prop_ro(
          "equation_of_motion",
          [](const AnyVelocityChange& self) {
            return self.Visit(
                [](const auto& x, auto) { return AnyEquationOfMotion(x.equation_of_motion()); });
          },
          "The equation for ``w``.");
}

void AddDecoupledEquationOfMotion(nb::module_& m) {
  nb::class_<AnyDecoupledEquationOfMotion>(
      m, "DecoupledEquationOfMotion",
      R"(The equation of motion after the first velocities have been decoupled from the others.

With ``M = [M11, M12; M21, M22]``, the mass matrix becomes block-diagonal for the velocity
``[mu, v2]``, where ``mu = v1 + A v2`` with ``A = inv(M11) @ M12`` takes the place of ``v1``.

This is most useful for a robot with a free base and ``size=6``. There, ``mu`` is the locked
velocity: the twist of the base if all joints were blocked while the momentum is kept. ``M11`` is the
locked inertia, and the result are the reduced Euler-Lagrange equations.)")
      .def(
          "__init__",
          [](AnyDecoupledEquationOfMotion* self, std::uint32_t nv, std::uint32_t size, int order) {
            new (self) AnyDecoupledEquationOfMotion(order, nv, size);
          },
          "nv"_a, "size"_a = 6, nb::kw_only(), "order"_a = 0,
          "For a system with ``nv`` velocities, of which the first ``size`` are decoupled from the "
          "others.")
      .def_prop_ro("order", &AnyDecoupledEquationOfMotion::order,
                   "Number of known time derivatives.")
      .def(
          "update",
          [](AnyDecoupledEquationOfMotion& self, const AnyEquationOfMotion& any_equation) {
            self.Visit([&](auto& decoupled, auto k) {
              VisitKnowing<k>(any_equation, "equation",
                              [&](const auto& equation) { decoupled.Update(equation); });
            });
          },
          "equation"_a, "The equation may know more than ``order`` time derivatives.")
      .def_prop_ro(
          "equation_of_motion",
          [](const AnyDecoupledEquationOfMotion& self) {
            return self.Visit(
                [](const auto& x, auto) { return AnyEquationOfMotion(x.equation_of_motion()); });
          },
          "The equation for ``[mu, v2]``.")
      .def_prop_ro(
          "connection",
          [](const AnyDecoupledEquationOfMotion& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.connection()); });
          },
          "``A``. It knows one time derivative more than the equation.")
      .def(
          "decouple_velocity",
          [](const AnyDecoupledEquationOfMotion& self, const AnyArray& any_velocity) {
            return self.Visit([&](const auto& decoupled, auto k) {
              VectorWith<k> velocity = FromPython<VectorXd, k>(any_velocity, "velocity");
              decoupled.DecoupleVelocity(velocity, velocity);
              return Result(velocity);
            });
          },
          "velocity"_a, "The velocity ``[mu, v2]`` that corresponds to ``[v1, v2]``.")
      .def(
          "decouple_jacobian",
          [](const AnyDecoupledEquationOfMotion& self, const AnyArray& any_jacobian) {
            return self.Visit([&](const auto& decoupled, auto k) {
              MatrixWith<k + 1> jacobian = FromPython<MatrixXd, k + 1>(any_jacobian, "jacobian");
              decoupled.DecoupleJacobian(jacobian, jacobian);
              return Result(jacobian);
            });
          },
          "jacobian"_a,
          "The Jacobian with respect to ``[mu, v2]`` that corresponds to the one with respect to "
          "``[v1, v2]``.\n\n"
          "For a robot with a free base, its columns for ``v2`` form the generalized Jacobian. It "
          "knows one time derivative more than the equation, which ``TaskDynamics`` needs.");
}

void AddConstrainedMotion(nb::module_& m) {
  nb::class_<ConstrainedMotion>(
      m, "ConstrainedMotion",
      R"(Acceleration of a system that has to keep ``J v = 0``, for example because its feet stand on
the ground or because it forms a closed chain.

It solves ``M dv + C v + g = tau + J.T @ f`` together with ``J dv + dJ v = 0``. Constraints may be
redundant, like those of a flat foot that is described by four points. If they contradict each
other, they are satisfied as well as possible::

    motion = axode.ConstrainedMotion(rows, nv)
    # In every cycle
    motion.update(equation, v, torques, feet)
    v = v + time_step * motion.acceleration

The constraints work in both directions, so the ground can also pull at a foot. The sign of its force
tells whether the foot would lift off. In an optimization, ``limit_contact_force`` allows only forces
that the ground can provide.

If a foot lifts off, set its rows to zero: they have no effect then.

If a foot touches down, the velocity jumps. For this change instead of the acceleration, and the
impulse instead of the force, give an equation with the mass matrix alone, no velocity, no torques
and the rate ``-J @ v``. In a direction in which it bounces with the coefficient of restitution
``e``, the rate is ``-(1 + e) * J @ v``.

A wheel or a round foot touches the ground at a point that moves over its surface, so a frame that is
fixed to the wheel gives a wrong rate. Use a frame at its center, and the vector ``d`` from the point
of contact to the center::

    d = overdot.constant([0, 0, radius])
    jacobian = center.jacobian[:3] + axode.skew(d) @ center.jacobian[3:]

For a closed chain, ``J`` is the Jacobian of a ``FrameMotion`` whose frame and reference are the two
ends that are connected, without the rows of the motions that the connection allows.

If some joints follow a given motion, take their rows of the identity matrix, and their
accelerations as the rate. The force is what this motion needs in addition to ``tau``.)")
      .def(
          "__init__",
          [](ConstrainedMotion* self, std::uint32_t rows, std::uint32_t nv,
             double relative_tolerance) {
            new (self) ConstrainedMotion(rows, nv, relative_tolerance);
          },
          "rows"_a, "nv"_a, "relative_tolerance"_a = 1e-10,
          "Args:\n"
          "    rows: Number of rows of the Jacobian.\n"
          "    nv: Number of velocities of the system.\n"
          "    relative_tolerance: A singular value of the constraints counts as zero if it is "
          "smaller than the largest one times this number.")
      .def(
          "update",
          [](ConstrainedMotion& self, const AnyEquationOfMotion& any_equation,
             const AnyArray& any_velocity, const AnyArray& any_torques,
             const std::optional<AnyArray>& any_jacobian, const std::optional<AnyArray>& any_rate) {
            const VectorXd velocity = FromPython<VectorXd, 0>(any_velocity, "velocity");
            const VectorXd torques = FromPython<VectorXd, 0>(any_torques, "torques");
            any_equation.Visit([&](const auto& equation, auto) {
              if (!any_jacobian) {
                if (any_rate) throw nb::type_error("a rate needs a Jacobian");
                self.Update(equation, velocity, torques);
                return;
              }
              const auto jacobian = FromPython<MatrixXd, 1>(*any_jacobian, "jacobian");
              if (any_rate) {
                self.Update(equation, velocity, torques, jacobian,
                            FromPython<VectorXd, 0>(*any_rate, "rate"));
              } else {
                self.Update(equation, velocity, torques, jacobian);
              }
            });
          },
          "equation"_a, "velocity"_a, "torques"_a, "jacobian"_a = nb::none(), "rate"_a = nb::none(),
          R"(Computes the acceleration and the forces of the constraints.

Raises ``ValueError`` if the mass matrix is not positive definite.

Args:
    equation: The equation of motion of the system without the constraints.
    velocity: ``v``
    torques: The generalized forces ``tau``.
    jacobian: ``J`` with its first time derivative. It can only be left out if there are no rows.
    rate: The rate at which ``J v`` has to change, which is zero by default. Numerical errors let
        the system drift away from its constraints. They disappear with the rate ``-a * J @ v``, for
        example for ``a = 20`` per second. If the constraints restrict positions as well and ``e`` is
        their violation, use ``-2 * a * J @ v - a**2 * e``.)")
      .def_prop_ro("acceleration",
                   [](const ConstrainedMotion& self) { return ReadOnly(self.acceleration()); })
      .def_prop_ro(
          "constraint_force",
          [](const ConstrainedMotion& self) { return ReadOnly(self.constraint_force()); },
          "``f``, the smallest one if it is not unique.");
}

}  // namespace

void AddMechanics(nb::module_& m) {
  nb::exception<SingularityError>(m, "SingularityError", PyExc_RuntimeError).attr("__doc__") =
      "A calculation is not possible in the present configuration.\n\n"
      "For example, the hand of an arm that is stretched out cannot move in all directions. The "
      "results of the object stay the same as before.";
  AddMovingFrame(m);
  AddMovingPoses(m);
  AddEquationOfMotion(m);
  AddTaskDynamics(m);
  AddVelocityChange(m);
  AddDecoupledEquationOfMotion(m);
  AddConstrainedMotion(m);
}

}  // namespace axode::python
