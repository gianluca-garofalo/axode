#include "python/src/arguments.h"
#include "python/src/frame_argument.h"
#include "python/src/module.h"
#include "python/src/motion_arguments.h"
#include "python/src/types.h"

#include <axode/robot/external_wrench.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/inverse_dynamics.h>
#include <axode/robot/jacobian_partials.h>
#include <axode/robot/linearization.h>
#include <axode/robot/regressor.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>
#include <overdot/python/numpy.h>

#include <Eigen/Core>
#include <nanobind/nanobind.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::VectorXd;

using AnyInverseDynamics = AnyOrder<InverseDynamics, kMaxForceOrder>;

/// Calls `f(kinematics)` for kinematics that know the given number of time derivatives.
template <int kNeeded, typename F>
void WithKinematics(const AnyKinematics& any_kinematics, const F& f) {
  VisitKnowing<kNeeded>(any_kinematics, "kinematics", f);
}

// ---------------------------------------------------------------------------------------------
// Forces and accelerations
// ---------------------------------------------------------------------------------------------

void AddInverseDynamics(nb::module_& m) {
  nb::class_<AnyInverseDynamics>(
      m, "InverseDynamics",
      R"(The generalized forces ``tau = M dv + C v + g`` for a given motion.

This takes much less time than to compute the matrices, and it does not need the ``Kinematics``::

    inverse_dynamics = axode.InverseDynamics(model)
    # In every cycle
    inverse_dynamics.update(q, v, a)
    torques = inverse_dynamics.torques

The time derivatives of the torques are needed, for example, for robots with elastic joints. They
depend on more derivatives of the motion, which are given by a configuration or a velocity that
knows them: ``update(path(overdot.time(t, order=order + 2)))``.

For the wrench that a force-torque sensor measures, describe the sensor as a ``Joint.free()`` that
does not move: its torques are the force and the moment on everything behind it, along its axes.)")
      .def(
          "__init__",
          [](AnyInverseDynamics* self, const RobotModel& model, int order) {
            new (self) AnyInverseDynamics(order, model);
          },
          "model"_a, nb::kw_only(), "order"_a = 0, "At rest in the neutral configuration.")
      .def_prop_ro("order", &AnyInverseDynamics::order, "Number of known time derivatives.")
      .def(
          "update",
          [](AnyInverseDynamics& self, const AnyArray& q, const std::optional<AnyArray>& v,
             const std::optional<AnyArray>& a) {
            self.Visit([&](auto& dynamics, auto k) { UpdateWithMotion<k + 2>(dynamics, q, v, a); });
          },
          "q"_a, "v"_a = nb::none(), "a"_a = nb::none(),
          R"(Computes the torques. There are three ways to describe the motion:

- ``update(q, v, a)`` with plain arrays, only for the order 0. Zeros for ``v`` and ``a`` give the
  torques that compensate gravity.
- ``update(q, v)`` with a plain configuration, and a velocity that knows at least ``order + 1`` time
  derivatives.
- ``update(q)`` with a configuration that knows at least ``order + 2`` time derivatives.

Quaternions are normalized. Raises ``ValueError`` if one of them has the length zero, or if a number
is not finite; then nothing changes.)")
      .def_prop_ro("model",
                   [](const AnyInverseDynamics& self) {
                     return self.Visit([](const auto& x, auto) { return x.model(); });
                   })
      .def_prop_ro(
          "torques",
          [](const AnyInverseDynamics& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.torques()); });
          },
          "Result of the last update, or gravity compensation in the neutral configuration before "
          "the first one.");
}

void AddForwardDynamics(nb::module_& m) {
  nb::class_<ForwardDynamics>(m, "ForwardDynamics",
                              R"(The acceleration ``inv(M) @ (tau - C v - g)`` for the generalized
forces ``tau``.

For robots with many degrees of freedom, this takes much less time than to compute the matrices and
to solve the equation::

    kinematics = axode.Kinematics(model, order=1)
    forward_dynamics = axode.ForwardDynamics(model)
    # In every cycle
    kinematics.update(q, v)
    forward_dynamics.update(kinematics, torques)
    v = v + time_step * forward_dynamics.acceleration

Forces of the environment can be added to the torques, see ``external_torques``.)")
      .def(nb::init<RobotModel>(), "model"_a)
      .def(
          "update",
          [](ForwardDynamics& self, const AnyKinematics& any_kinematics, const AnyArray& torques) {
            const VectorXd tau = FromPython<VectorXd, 0>(torques, "torques");
            WithKinematics<1>(any_kinematics,
                              [&](const auto& kinematics) { self.Update(kinematics, tau); });
          },
          "kinematics"_a, "torques"_a,
          "The kinematics have to know at least one time derivative.\n\n"
          "Raises ``ValueError`` if a degree of freedom has no inertia, apart from rounding "
          "errors, "
          "because its acceleration would be infinite. This is a mistake in the model: it cannot "
          "happen if every link has the inertia of a real body.")
      .def_prop_ro("model", [](const ForwardDynamics& self) { return self.model(); })
      .def_prop_ro(
          "acceleration", [](const ForwardDynamics& self) { return ReadOnly(self.acceleration()); },
          "Result of the last update, or zero before the first one.");
}

void AddExternalTorques(nb::module_& m) {
  m.def(
      "external_torques",
      [](const AnyKinematics& any_kinematics, const FrameArgument& frame, const AnyArray& wrench) {
        return any_kinematics.Visit([&](const auto& kinematics, auto known) {
          const RobotModel& model = kinematics.model();
          const int order = std::min(OrderOf(wrench), any_kinematics.order());
          return WithOrder<known>(order, [&](auto k) {
            VectorWith<k> torques = VectorWith<k>::Zero(model.nv());
            AddExternalWrench(kinematics, frame.In(model),
                              FromPython<Vector6<double>, k>(wrench, "wrench"), torques);
            return Result(torques);
          });
        });
      },
      "kinematics"_a, "frame"_a, "wrench"_a,
      R"(The generalized forces ``J.T @ [f, n]`` of a force ``f`` at the origin of a frame and a
moment ``n``. Both are given along the axes of the world.

``J`` is the Jacobian of ``FrameMotion(model, frame)``, but it is not needed::

    torques = motor_torques + axode.external_torques(kinematics, "hand", wrench)

A force at another point, for example at a point of contact, also has the moment ``np.cross(r, f)``,
where ``r`` leads from the origin of the frame to this point.

The result knows as many time derivatives as the kinematics and the wrench. ``overdot.constant`` is
the right choice for a wrench that does not change.)");
}

// ---------------------------------------------------------------------------------------------
// Partial derivatives
// ---------------------------------------------------------------------------------------------

void AddLinearization(nb::module_& m) {
  nb::class_<Linearization>(
      m, "Linearization",
      R"(How the generalized forces ``tau = M(q) dv + C(q, v) v + g(q)`` depend on
small deviations ``δq``, ``δv`` and ``δa`` from a motion:

    ``δtau = mass_matrix @ δa + damping_matrix @ δv + stiffness_matrix @ δq``

The deviation ``δq`` has one entry per degree of freedom. It leads to the configuration
``model.integrate(q, δq, 1.0)``. Without spherical and free joints, it is the difference between the
coordinates::

    kinematics = axode.Kinematics(model, order=2)
    linearization = axode.Linearization(model)
    # In every cycle
    kinematics.update(q, v, a)
    linearization.update(kinematics)
    stiffness = linearization.stiffness_matrix

``StateSpace`` turns the matrices into those of a linear system.

``tau`` is the sum of all forces. If a part ``J.T @ w`` of it comes from a wrench of the environment
that does not change along the axes of the world, this part changes by the sum of
``partials[k].T @ w * δq[k]``, and the motors have to provide the rest; see ``JacobianPartials``. If
the wrench ``w = [f, n]`` turns with the link, like that of a thruster, ``J.T @ [δθ × f, δθ × n]``
is added, where ``δθ`` is the lower half of ``J @ δq``.)")
      .def(nb::init<RobotModel>(), "model"_a, "At rest in the neutral configuration.")
      .def(
          "update",
          [](Linearization& self, const AnyKinematics& any_kinematics) {
            WithKinematics<2>(any_kinematics,
                              [&](const auto& kinematics) { self.Update(kinematics); });
          },
          "kinematics"_a,
          "About a motion that is given by its configuration, velocity and acceleration, so the "
          "kinematics have to know at least two time derivatives.")
      .def_prop_ro("model", [](const Linearization& self) { return self.model(); })
      .def_prop_ro(
          "mass_matrix", [](const Linearization& self) { return ReadOnly(self.mass_matrix()); },
          "Partial derivatives with respect to the acceleration: the mass matrix.")
      .def_prop_ro(
          "damping_matrix",
          [](const Linearization& self) { return ReadOnly(self.damping_matrix()); },
          "Partial derivatives with respect to the velocity.")
      .def_prop_ro(
          "stiffness_matrix",
          [](const Linearization& self) { return ReadOnly(self.stiffness_matrix()); },
          "Partial derivatives with respect to the configuration.");

  nb::class_<StateSpace>(
      m, "StateSpace",
      R"(A robot as a linear system ``dx = A x + B u`` with the state ``x = [δq, δv]``:
how deviations from a motion develop if the generalized forces deviate by ``u`` from those that this
motion needs::

    system = axode.StateSpace(model.nv)
    # In every cycle
    linearization.update(kinematics)
    system.update(linearization)
    A, B = system.state_matrix, system.input_matrix

The model does not know the motors, dampers and springs of the joints. If they add
``u = T @ w - k @ δq - d @ δv`` for the inputs ``w``, the matrices are ``A - B @ np.hstack([k, d])``
and ``B @ T``.)")
      .def(
          "__init__", [](StateSpace* self, std::uint32_t nv) { new (self) StateSpace(nv); }, "nv"_a,
          "For a robot with ``nv`` degrees of freedom. Both matrices are zero until the first "
          "update.")
      .def(
          "update", &StateSpace::Update, "linearization"_a,
          "Raises ``ValueError`` if the mass matrix is not positive definite. This is a mistake in "
          "the model: it cannot happen if every link has the inertia of a real body.")
      .def_prop_ro(
          "state_matrix", [](const StateSpace& self) { return ReadOnly(self.state_matrix()); },
          "``A``")
      .def_prop_ro(
          "input_matrix", [](const StateSpace& self) { return ReadOnly(self.input_matrix()); },
          "``B``");
}

void AddRegressor(nb::module_& m) {
  nb::class_<Regressor>(
      m, "Regressor",
      R"(Matrices ``Y`` for which a term of the equation of motion is equal to ``Y @ p``.
The vector ``p`` holds the inertial parameters of all bodies, see ``RobotModel.inertial_parameters``.

They are the basis of adaptive control and of the identification of the parameters. Each of them has
``nv`` rows and ten columns per body, which begin at ``body.parameter_index``. It does not depend on
the inertias in the model::

    kinematics = axode.Kinematics(model, order=1)
    regressor = axode.Regressor(model)
    # In every cycle
    kinematics.update(q, v)
    regressor.update_torque(kinematics, reference_velocity, reference_acceleration)
    torques = regressor.torque @ parameters

Torques do not depend on all of the parameters, for example not on a mass on the axis of the first
joint. So let an identification by least squares find the smallest change of values from a drawing,
``p = p0 + np.linalg.pinv(Y) @ (tau - Y @ p0)``. Without them, masses often become negative, and
``with_inertial_parameters`` rejects those.

Each of the matrices has its own method for the update, which does not change the others. All of them
need kinematics with at least one time derivative.)")
      .def(nb::init<RobotModel>(), "model"_a, "All matrices are zero until their first update.")
      .def(
          "update_torque",
          [](Regressor& self, const AnyKinematics& any_kinematics,
             const AnyArray& reference_velocity, const AnyArray& reference_acceleration) {
            const auto velocity = FromPython<VectorXd, 0>(reference_velocity, "reference_velocity");
            const auto acceleration =
                FromPython<VectorXd, 0>(reference_acceleration, "reference_acceleration");
            WithKinematics<1>(any_kinematics, [&](const auto& kinematics) {
              self.UpdateTorque(kinematics, velocity, acceleration);
            });
          },
          "kinematics"_a, "reference_velocity"_a, "reference_acceleration"_a,
          "Computes ``torque``.\n\n"
          "The reference velocity ``v_r`` and its rate do not have to belong to the actual motion, "
          "as adaptive controllers in the style of J.-J. Slotine and W. Li require. If they do, "
          "``torque @ p`` are the torques of the inverse dynamics.")
      .def(
          "update_momentum",
          [](Regressor& self, const AnyKinematics& any_kinematics) {
            WithKinematics<1>(any_kinematics,
                              [&](const auto& kinematics) { self.UpdateMomentum(kinematics); });
          },
          "kinematics"_a, "Computes ``momentum``.")
      .def(
          "update_gravity",
          [](Regressor& self, const AnyKinematics& any_kinematics) {
            WithKinematics<1>(any_kinematics,
                              [&](const auto& kinematics) { self.UpdateGravity(kinematics); });
          },
          "kinematics"_a, "Computes ``gravity``.")
      .def(
          "update_coriolis_transposed",
          [](Regressor& self, const AnyKinematics& any_kinematics) {
            WithKinematics<1>(any_kinematics, [&](const auto& kinematics) {
              self.UpdateCoriolisTransposed(kinematics);
            });
          },
          "kinematics"_a, "Computes ``coriolis_transposed``.")
      .def_prop_ro("model", [](const Regressor& self) { return self.model(); })
      .def_prop_ro(
          "torque", [](const Regressor& self) { return ReadOnly(self.torque()); },
          "``torque @ p = M(q) dv_r + C(q, v) v_r + g(q)`` with the Coriolis matrix of the "
          "Christoffel symbols.")
      .def_prop_ro(
          "momentum", [](const Regressor& self) { return ReadOnly(self.momentum()); },
          "``momentum @ p = M(q) v``, the generalized momentum. So ``0.5 * v @ momentum @ p`` is "
          "the kinetic energy.")
      .def_prop_ro(
          "gravity", [](const Regressor& self) { return ReadOnly(self.gravity()); },
          "``gravity @ p = g(q)``")
      .def_prop_ro(
          "coriolis_transposed",
          [](const Regressor& self) { return ReadOnly(self.coriolis_transposed()); },
          "``coriolis_transposed @ p = C(q, v).T @ v``, which is the same for all factorizations "
          "of ``C``.\n\n"
          "Together with the previous two, it describes how the momentum changes. This relation "
          "does not contain accelerations, which are difficult to measure: the rate of ``M v`` is "
          "``tau + C.T @ v - g``.");
}

void AddJacobianPartials(nb::module_& m) {
  nb::class_<JacobianPartials>(
      m, "JacobianPartials",
      R"(The partial derivatives of the Jacobian of ``FrameMotion(model, frame)``.

For spherical and free joints, the derivative with respect to the coordinate ``k`` is the one along
the motion with a unit velocity of the degree of freedom ``k``::

    kinematics = axode.Kinematics(model, order=0)
    hand = axode.JacobianPartials(model, "hand")
    # In every cycle
    kinematics.update(q)
    hand.update(kinematics)
    by_first_joint = hand.partials[0]
    jacobian_rate = np.tensordot(v, hand.partials, 1))")
      .def(
          "__init__",
          [](JacobianPartials* self, const RobotModel& model, const FrameArgument& frame) {
            new (self) JacobianPartials(model, frame.In(model));
          },
          "model"_a, "frame"_a, "For the neutral configuration.")
      .def(
          "update",
          [](JacobianPartials& self, const AnyKinematics& any_kinematics) {
            WithKinematics<0>(any_kinematics,
                              [&](const auto& kinematics) { self.Update(kinematics); });
          },
          "kinematics"_a, "The kinematics do not have to know any time derivatives.")
      .def_prop_ro("model", [](const JacobianPartials& self) { return self.model(); })
      .def_prop_ro("frame", [](const JacobianPartials& self) { return self.frame(); })
      .def_prop_ro(
          "partials",
          [](const JacobianPartials& self) -> AnyResult {
            using RowMajor = Eigen::Matrix<double, 6, Eigen::Dynamic, Eigen::RowMajor>;
            const Eigen::Index nv = self.model().nv();
            auto [array, entries] = overdot::python::NewNumpy({nv, 6, nv});
            double* matrix = entries;
            for (const Matrix6X<double>& partial : self.partials()) {
              Eigen::Map<RowMajor>(matrix, 6, nv) = partial;
              matrix += 6 * nv;
            }
            array.attr("setflags")("write"_a = false);
            return {std::move(array)};
          },
          nb::sig("def partials(self) -> numpy.typing.NDArray[numpy.float64]"),
          "One matrix per degree of freedom: an array with the shape ``(nv, 6, nv)``.");
}

}  // namespace

void AddDynamics(nb::module_& m) {
  AddInverseDynamics(m);
  AddForwardDynamics(m);
  AddExternalTorques(m);
  AddLinearization(m);
  AddRegressor(m);
  AddJacobianPartials(m);
}

}  // namespace axode::python
