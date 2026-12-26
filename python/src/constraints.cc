#include "python/src/arguments.h"
#include "python/src/module.h"
#include "python/src/types.h"

#include <axode/control/contact.h>
#include <axode/control/linear_constraints.h>
#include <axode/control/motion_limits.h>
#include <axode/control/quadratic_cost.h>
#include <axode/control/rolling.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <nanobind/nanobind.h>

#include <cstdint>
#include <optional>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using Eigen::VectorXd;

/// Points as Python writes them, one after the other, so that each of them is a row.
using Points = Eigen::Matrix<double, Eigen::Dynamic, 3>;

// ---------------------------------------------------------------------------------------------
// Constraints
// ---------------------------------------------------------------------------------------------

void AddLinearConstraints(nb::module_& m) {
  nb::class_<AnyLinearConstraints>(m, "LinearConstraints",
                                   R"(Constraints ``lower <= A x <= upper`` on some variables ``x``.

Together with a ``QuadraticCost``, they are the input of a solver for quadratic programs. This
package does not contain one, but there are several on PyPI, such as ``proxsuite`` and ``osqp``.
Others, such as ``daqp`` and ``quadprog``, only accept arrays that they could change, so give them
copies like ``np.array(cost.hessian)``. A bound that does not exist is infinite.

Functions such as ``limit_motion`` add their rows to the constraints, which have to be cleared in
every cycle. In this example, the foot of a robot stands still, and its joints respect their limits.
``differentiate`` turns these constraints on the velocity ``v`` into some on the acceleration, which
needs their time derivatives. The variables of the solver are ``[dv, f]``, the accelerations and the
force that acts on the foot::

    on_velocity = axode.LinearConstraints(6 + nv, nv, order=1)  # room for so many rows
    constraints = axode.LinearConstraints(6 + nv + 5, nv + 3)
    # In every cycle
    on_velocity.clear()
    axode.keep_at_rest(foot.jacobian, on_velocity)
    axode.limit_motion(q, limits.lower, limits.upper, limits.velocity, 10.0, on_velocity)
    constraints.clear()
    axode.differentiate(on_velocity, v, 10.0, 0, constraints)
    axode.limit_contact_force(nv, constraints, friction=0.6)

If a problem has several kinds of variables, like this one, the argument ``first_variable`` tells
where those of a function begin.)")
      .def(
          "__init__",
          [](AnyLinearConstraints* self, std::uint32_t max_rows, std::uint32_t num_variables,
             int order) { new (self) AnyLinearConstraints(order, max_rows, num_variables); },
          "max_rows"_a, "num_variables"_a, nb::kw_only(), "order"_a = 0,
          "Constraints without rows. There is room for ``max_rows`` of them.")
      .def_prop_ro("order", &AnyLinearConstraints::order, "Number of known time derivatives.")
      .def(
          "clear", [](AnyLinearConstraints& self) { self.Visit([](auto& x, auto) { x.Clear(); }); },
          "Removes all rows.")
      .def_prop_ro(
          "rows",
          [](const AnyLinearConstraints& self) {
            return self.Visit([](const auto& x, auto) { return x.rows(); });
          },
          "Number of rows since the last ``clear``.")
      .def_prop_ro("num_variables",
                   [](const AnyLinearConstraints& self) {
                     return self.Visit([](const auto& x, auto) { return x.num_variables(); });
                   })
      .def_prop_ro(
          "matrix",
          [](const AnyLinearConstraints& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.matrix()); });
          },
          "``A``")
      .def_prop_ro("lower",
                   [](const AnyLinearConstraints& self) {
                     return self.Visit([](const auto& x, auto) { return ReadOnly(x.lower()); });
                   })
      .def_prop_ro("upper", [](const AnyLinearConstraints& self) {
        return self.Visit([](const auto& x, auto) { return ReadOnly(x.upper()); });
      });
}

void AddGeneralConstraints(nb::module_& m) {
  m.def(
      "add_equality",
      [](const AnyArray& matrix, const AnyArray& value, AnyLinearConstraints& any_constraints) {
        any_constraints.Visit([&](auto& constraints, auto k) {
          AddEquality(FromPython<MatrixXd, k>(matrix, "matrix"),
                      FromPython<VectorXd, k>(value, "value"), constraints);
        });
      },
      "matrix"_a, "value"_a, "constraints"_a, "Adds ``matrix @ x == value``.");
  m.def(
      "add_lower_bound",
      [](const AnyArray& matrix, const AnyArray& lower, AnyLinearConstraints& any_constraints) {
        any_constraints.Visit([&](auto& constraints, auto k) {
          AddLowerBound(FromPython<MatrixXd, k>(matrix, "matrix"),
                        FromPython<VectorXd, k>(lower, "lower"), constraints);
        });
      },
      "matrix"_a, "lower"_a, "constraints"_a, "Adds ``matrix @ x >= lower``.");
  m.def(
      "add_upper_bound",
      [](const AnyArray& matrix, const AnyArray& upper, AnyLinearConstraints& any_constraints) {
        any_constraints.Visit([&](auto& constraints, auto k) {
          AddUpperBound(FromPython<MatrixXd, k>(matrix, "matrix"),
                        FromPython<VectorXd, k>(upper, "upper"), constraints);
        });
      },
      "matrix"_a, "upper"_a, "constraints"_a, "Adds ``matrix @ x <= upper``.");
  m.def(
      "add_bounds",
      [](const AnyArray& matrix, const AnyArray& lower, const AnyArray& upper,
         AnyLinearConstraints& any_constraints) {
        any_constraints.Visit([&](auto& constraints, auto k) {
          AddBounds(FromPython<MatrixXd, k>(matrix, "matrix"),
                    FromPython<VectorXd, k>(lower, "lower"),
                    FromPython<VectorXd, k>(upper, "upper"), constraints);
        });
      },
      "matrix"_a, "lower"_a, "upper"_a, "constraints"_a,
      "Adds ``lower <= matrix @ x <= upper``. If the bounds contradict each other, the solver will "
      "report it.\n\n"
      "All functions that add rows raise ``ValueError`` if there is no room for them.");
  m.def(
      "limit_variables",
      [](const AnyArray& lower, const AnyArray& upper, std::uint32_t first_variable,
         AnyLinearConstraints& any_constraints) {
        any_constraints.Visit([&](auto& constraints, auto k) {
          LimitVariables(FromPython<VectorXd, k>(lower, "lower"),
                         FromPython<VectorXd, k>(upper, "upper"), first_variable, constraints);
        });
      },
      "lower"_a, "upper"_a, "first_variable"_a, "constraints"_a,
      "Adds bounds for the variables themselves, ``lower <= x <= upper``. There is no row for a "
      "variable that has neither of them.\n\n"
      "Some robots stop if the torques jump. Bounds around those of the last cycle, ``torques - "
      "step`` and ``torques + step``, limit how fast they change.");
}

void AddCheck(nb::module_& m) {
  m.def(
      "largest_violation",
      [](const AnyLinearConstraints& any_constraints, const VectorXd& x) {
        return any_constraints.Visit(
            [&](const auto& constraints, auto) { return LargestViolation(constraints, x); });
      },
      "constraints"_a, "x"_a,
      "How much the variables ``x`` violate a constraint, at most. It is zero if they satisfy all "
      "of them, and infinite if a variable is not finite or a bound is NaN.\n\n"
      "This is a good last check of what a solver returns before it moves a robot. Solvers have a "
      "tolerance, and some return their last guess if there is no solution or not enough time.");
}

void AddMotionConstraints(nb::module_& m) {
  m.def(
      "keep_at_rest",
      [](const AnyArray& jacobian, AnyLinearConstraints& any_constraints) {
        any_constraints.Visit([&](auto& constraints, auto k) {
          KeepAtRest(FromPython<MatrixXd, k>(jacobian, "jacobian"), constraints);
        });
      },
      "jacobian"_a, "constraints"_a,
      "Adds ``jacobian @ v == 0``, for example for a foot that stands on the ground.\n\n"
      "This does not correct positions. If a robot is moved by integrating the velocities, the "
      "foot drifts a little in every time step. To keep it in place, use ``follow_reference`` with "
      "a task that tracks the pose that it had in the beginning.");
  m.def(
      "follow_reference",
      [](const AnyTrackingTask& any_task, const NumberOrArray& gain,
         AnyLinearConstraints& any_constraints) {
        any_constraints.Visit([&](auto& constraints, auto k) {
          VisitKnowing<k>(any_task, "task", [&](const auto& task) {
            VisitNumberOrArray<MatrixXd>(
                gain, [&](const auto& x) { FollowReference(task, x, constraints); });
          });
        });
      },
      "task"_a, "gain"_a, "constraints"_a,
      "Adds ``jacobian @ v == reference_velocity - gain @ error``. With this velocity, a task "
      "approaches its reference, and its error vanishes exponentially.\n\n"
      "The gain is a number, or a matrix such as ``np.diag(rates)``.");
  m.def(
      "limit_motion",
      [](const AnyArray& positions, const VectorXd& lower, const VectorXd& upper,
         const VectorXd& velocity_limits, double rate, AnyLinearConstraints& any_constraints) {
        any_constraints.Visit([&](auto& constraints, auto k) {
          LimitMotion(FromPython<VectorXd, k>(positions, "positions"), lower, upper,
                      velocity_limits, rate, constraints);
        });
      },
      "positions"_a, "lower"_a, "upper"_a, "velocity_limits"_a, "rate"_a, "constraints"_a,
      R"(Keeps joints within the limits of their positions ``q`` and of their velocities ``v = dq``:

    ``rate * (lower - q) <= v <= rate * (upper - q)``
    ``-velocity_limits <= v <= velocity_limits``

A joint approaches a limit at most exponentially with this rate and never passes it. In a control
loop, this needs a time step of at most ``1 / rate``. A joint that is out of its range moves back, but
not faster than permitted. So there always is a velocity that satisfies these constraints.

The joint may have to brake with ``rate * velocity_limits``. If the motors are not able to do that,
choose a smaller rate. Together with a robot::

    limits = model.limits
    positions = axode.dof_positions(kinematics)
    axode.limit_motion(
        positions, limits.lower, limits.upper, limits.velocity, 10.0, constraints
    )

There is no row for a joint without any limit. Without limits of its position, a joint may have the
position NaN, because the velocities of a ball joint, for example, do not belong to any coordinate.
For limits of other variables, such as torques, see ``limit_variables``.)");
  m.def(
      "roll_wheel",
      [](const AnyMovingFrame& any_frame, const Vector3d& axis, double radius,
         AnyLinearConstraints& any_constraints, const Vector3d& normal) {
        any_constraints.Visit([&](auto& constraints, auto k) {
          VisitKnowing<k>(any_frame, "center_frame", [&](const auto& frame) {
            CheckStatus(RollWheel(frame, axis, radius, normal, constraints));
          });
        });
      },
      "center_frame"_a, "axis"_a, "radius"_a, "constraints"_a, nb::kw_only(),
      "normal"_a = nb::make_tuple(0.0, 0.0, 1.0),
      R"(Adds the constraint on the velocity of a system with a thin wheel that rolls on a plane,
upright or inclined.

Raises ``SingularityError`` if the wheel lies flat on the plane, and no row is added then.

Args:
    center_frame: In the center of the wheel. Its frame of reference is fixed to the plane.
    axis: Of the wheel, along the axes of its frame. It may have any length.
    radius: Of the wheel.
    constraints: Three rows are added.
    normal: Of the plane, along the axes of the frame of reference. It may have any length.)");
  m.def(
      "roll_ball",
      [](const AnyMovingFrame& any_frame, double radius, AnyLinearConstraints& any_constraints,
         const Vector3d& normal) {
        any_constraints.Visit([&](auto& constraints, auto k) {
          VisitKnowing<k>(any_frame, "center_frame",
                          [&](const auto& frame) { RollBall(frame, radius, normal, constraints); });
        });
      },
      "center_frame"_a, "radius"_a, "constraints"_a, nb::kw_only(),
      "normal"_a = nb::make_tuple(0.0, 0.0, 1.0),
      "Adds the constraint on the velocity of a system with a ball that rolls on a plane. The "
      "arguments are those of ``roll_wheel``.");
}

void AddDerivedConstraints(nb::module_& m) {
  m.def(
      "add_constraints",
      [](const AnyLinearConstraints& any_constraints, std::uint32_t first_variable,
         AnyLinearConstraints& any_result) {
        any_result.Visit([&](auto& result, auto k) {
          VisitKnowing<k>(any_constraints, "constraints", [&](const auto& constraints) {
            AddConstraints(constraints, first_variable, result);
          });
        });
      },
      "constraints"_a, "first_variable"_a, "result"_a,
      "Adds the constraints of a smaller problem to ``result``. Their variables are a part of "
      "those of the larger problem.");
  m.def(
      "differentiate",
      [](const AnyLinearConstraints& any_constraints, const AnyArray& any_x, double rate,
         std::uint32_t first_variable, AnyLinearConstraints& any_result) {
        any_result.Visit([&](auto& result, auto k) {
          const auto x = FromPython<VectorXd, k>(any_x, "x");
          VisitKnowing<k + 1>(any_constraints, "constraints", [&](const auto& constraints) {
            Differentiate(constraints, x, rate, first_variable, result);
          });
        });
      },
      "constraints"_a, "x"_a, "rate"_a, "first_variable"_a, "result"_a,
      R"(Adds constraints on the rate of change ``dx`` to ``result`` that keep the given ones on ``x``
satisfied.

For the rate ``a > 0``, they are:

    ``d(lower) - dA @ x + a * (lower - A @ x) <= A @ dx <= d(upper) - dA @ x + a * (upper - A @ x)``

``A @ x`` cannot approach a bound faster than exponentially with this rate, so it never passes it. In
a control loop, this needs a time step of at most ``1 / a``. If a bound is violated from the
beginning, the violation decays with this rate. An equality remains an equality.

The constraints of ``limit_motion`` and ``avoid_collision`` already contain a rate ``b``. Then ``a``
should not be smaller than ``b``, and the time step may be at most ``1 / (a + b)``.

If the bounds on ``x`` approach each other faster than with this rate, those on ``dx`` contradict
each other, for example while somebody pushes a joint out of its range faster than its limit permits.
Then only the bound counts that ``A @ x`` violates or is closer to.

The constraints on ``x`` have to know one time derivative more than the result.)");
  m.def(
      "substitute",
      [](const AnyLinearConstraints& any_constraints, const AnyArray& any_transformation,
         const AnyArray& any_offset, std::uint32_t first_variable,
         AnyLinearConstraints& any_result) {
        any_result.Visit([&](auto& result, auto k) {
          const auto transformation = FromPython<MatrixXd, k>(any_transformation, "transformation");
          const auto offset = FromPython<VectorXd, k>(any_offset, "offset");
          VisitKnowing<k>(any_constraints, "constraints", [&](const auto& constraints) {
            Substitute(constraints, transformation, offset, first_variable, result);
          });
        });
      },
      "constraints"_a, "transformation"_a, "offset"_a, "first_variable"_a, "result"_a,
      "Adds the same constraints to ``result`` in terms of ``y``, where ``x = transformation @ y + "
      "offset``.\n\n"
      "With ``inv(M)`` and ``-inv(M) @ (C @ v + g)``, for example, constraints on the acceleration "
      "become some on the torques.");
}

// ---------------------------------------------------------------------------------------------
// Contact forces
// ---------------------------------------------------------------------------------------------

void AddContactForces(nb::module_& m) {
  const FrictionPyramid defaults;
  m.def(
      "limit_contact_force",
      [](std::uint32_t first_variable, AnyLinearConstraints& any_constraints, double friction,
         const std::optional<Matrix3d>& axes, int sides, double max_force) {
        const FrictionPyramid pyramid{.friction = friction,
                                      .axes = axes.value_or(Matrix3d::Identity()),
                                      .sides = sides,
                                      .max_force = max_force};
        any_constraints.Visit([&](auto& constraints, auto) {
          LimitContactForce(pyramid, first_variable, constraints);
        });
      },
      "first_variable"_a, "constraints"_a, nb::kw_only(), "friction"_a, "axes"_a = nb::none(),
      "sides"_a = defaults.sides, "max_force"_a = defaults.max_force,
      R"(Keeps a contact force within the pyramid that lies inside of the cone of friction, so that
the contact does not slip or lift off.

The variables are the three components of the force that acts on the robot, along the axes of the
frame of reference. This adds one row per side, and one that keeps the normal force between zero and
the largest one::

    constraints = axode.LinearConstraints(4 * 5, nv + 12)
    # In every cycle
    constraints.clear()
    for foot in range(4):
        axode.limit_contact_force(nv + 3 * foot, constraints, friction=0.7)

Args:
    first_variable: Where the three components of the force begin.
    constraints: ``sides + 1`` rows are added.
    friction: The coefficient of friction.
    axes: The axes of the contact as columns, along those of the frame of reference. The third one
        is the normal, along which the ground pushes, and with four sides, the edges of the pyramid
        are in the planes of the first two. By default, they are the axes of the frame of reference.
    sides: Of the pyramid. The more it has, the closer it is to the cone.
    max_force: Largest force along the normal. If it is zero, there is no force at all, for example
        while a foot is in the air, and the number of constraints stays the same. Let it grow from
        zero after the foot has touched the ground, so that the forces on the other feet do not
        jump.)");
  m.def(
      "resultant_wrench_matrix",
      [](const Points& points, const Vector3d& center) {
        MatrixXd result(6, 3 * points.rows());
        ResultantWrenchMatrix(points.transpose(), center, result);
        return result;
      },
      "points"_a, "center"_a,
      "The matrix ``G`` for which ``G @ [f1, f2, ...]`` is the total wrench ``[f, n]`` of the "
      "forces that act at the given points, one per row. The moment is about ``center``.");
  m.def(
      "zero_moment_point",
      [](const Vector6<double>& wrench, const Vector3d& point, const Vector3d& normal) {
        return ZeroMomentPoint(wrench, point, normal);
      },
      "wrench"_a, "point"_a = nb::make_tuple(0.0, 0.0, 0.0),
      "normal"_a = nb::make_tuple(0.0, 0.0, 1.0),
      R"(The point of a plane about which contact forces have no tipping moment, or ``None`` if there
is no force normal to the plane.

If the robot jumps, measured or calculated forces are small, but not exactly zero, and the point can
be anywhere. So compare the normal force with a part of the weight first.

A flat foot can only provide a wrench whose zero moment point is inside of its support area. If all
forces act in the plane, this is their center of pressure.

Args:
    wrench: ``[f, n]``, the total force and its moment about ``point``.
    point: Any point of the plane.
    normal: Of the plane. It may have any length.)");
}

// ---------------------------------------------------------------------------------------------
// Costs
// ---------------------------------------------------------------------------------------------

void AddQuadraticCost(nb::module_& m) {
  nb::class_<QuadraticCost>(
      m, "QuadraticCost",
      R"(The function ``0.5 * x @ H @ x + g @ x`` of some variables ``x``, as a
sum of weighted squares without their constant terms.

The variables are those of the ``LinearConstraints`` that belong to the same problem. In this
example, they are ``[dv, f]``, the accelerations of a robot and the forces that act on its feet. The
hand follows its reference as well as the constraints allow it, and the forces are small::

    velocity = axode.LinearConstraints(6, nv, order=1)
    acceleration = axode.LinearConstraints(6, nv)
    cost = axode.QuadraticCost(nv + num_forces)
    # In every cycle
    velocity.clear()
    axode.follow_reference(hand_task, 10.0, velocity)
    acceleration.clear()
    axode.differentiate(velocity, v, 10.0, 0, acceleration)
    cost.clear()
    cost.add_least_squares(acceleration.matrix, acceleration.lower, 1.0)
    cost.add_deviation(np.zeros(num_forces), 1e-6, nv))")
      .def(
          "__init__",
          [](QuadraticCost* self, std::uint32_t num_variables) {
            new (self) QuadraticCost(num_variables);
          },
          "num_variables"_a, "The function is zero at first.")
      .def("clear", &QuadraticCost::Clear, "Removes everything.")
      .def(
          "add_least_squares",
          [](QuadraticCost& self, const AnyArray& any_matrix, const AnyArray& any_target,
             const NumberOrArray& weights, std::uint32_t first_variable) {
            const MatrixXd matrix = FromPython<MatrixXd, 0>(any_matrix, "matrix");
            const VectorXd target = FromPython<VectorXd, 0>(any_target, "target");
            VisitNumberOrArray<VectorXd>(weights, [&](const auto& w) {
              self.AddLeastSquares(matrix, target, w, first_variable);
            });
          },
          "matrix"_a, "target"_a, "weights"_a, "first_variable"_a = 0,
          "Adds ``0.5 * sum(weights * (matrix @ x - target)**2)``, with one weight per row or a "
          "single one for all rows. The matrix belongs to the variables that begin with the given "
          "one.")
      .def(
          "add_deviation",
          [](QuadraticCost& self, const AnyArray& any_values, const NumberOrArray& weights,
             std::uint32_t first_variable) {
            const VectorXd values = FromPython<VectorXd, 0>(any_values, "values");
            VisitNumberOrArray<VectorXd>(
                weights, [&](const auto& w) { self.AddDeviation(values, w, first_variable); });
          },
          "values"_a, "weights"_a, "first_variable"_a = 0,
          R"(Adds ``0.5 * sum(weights * (x - values)**2)``, the deviation of some variables from the
given values. These variables begin with the given one.

If the variables are the velocities of an arm whose goal is out of reach, the arm trembles in its
stretched configuration. It comes to rest with a weight that grows with the square of the error, and
still reaches the goals that are within reach::

    cost.add_least_squares(velocity.matrix, velocity.lower, 1.0)
    cost.add_deviation(np.zeros(nv), 1e-8 + 0.01 * velocity.lower @ velocity.lower))")
      .def_prop_ro("num_variables", &QuadraticCost::num_variables)
      .def_prop_ro(
          "hessian", [](const QuadraticCost& self) { return ReadOnly(self.hessian()); },
          "``H``, a symmetric matrix.")
      .def_prop_ro(
          "gradient", [](const QuadraticCost& self) { return ReadOnly(self.gradient()); },
          "``g``, the gradient at ``x = 0``.");
}

}  // namespace

void AddConstraints(nb::module_& m) {
  AddLinearConstraints(m);
  AddGeneralConstraints(m);
  AddMotionConstraints(m);
  AddCheck(m);
  AddDerivedConstraints(m);
  AddContactForces(m);
  AddQuadraticCost(m);
}

}  // namespace axode::python
