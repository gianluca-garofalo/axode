#include "python/src/arguments.h"
#include "python/src/module.h"
#include "python/src/types.h"

#include <axode/control/elastic_joints.h>
#include <axode/mechanics/types.h>
#include <overdot/matrix.h>
#include <overdot/order.h>

#include <Eigen/Core>
#include <nanobind/nanobind.h>

#include <algorithm>
#include <optional>
#include <type_traits>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::MatrixXd;
using Eigen::VectorXd;
using overdot::kConstant;
using overdot::python::kMaxOrder;

/// Calls `f(result)` for a vector that knows the given number of time derivatives, which `f` fills
/// in, and returns it for Python. If all arguments are constant, so is the result.
template <int kMaxOrderOfResult, typename F>
AnyResult ComputeVector(int order, Eigen::Index size, const F& f) {
  if (order == kConstant) {
    VectorXd result(size);
    f(result, std::integral_constant<int, 0>());
    return Result(overdot::Constant(result));
  }
  return WithOrder<kMaxOrderOfResult>(order, [&](auto k) {
    VectorWith<k> result(size);
    f(result, k);
    return Result(result);
  });
}

/// The order of the derivative of an array whose order has to be known, `needed` times. The
/// derivative of a constant is constant, too.
int OrderOfDerivative(const AnyArray& x, int needed, const char* name) {
  if (!x.has_derivatives()) overdot::python::ThrowPlainArray(name);
  const int order = OrderOf(x);
  RequireOrder(order, needed, name);
  return order == kConstant ? order : order - needed;
}

void AddElasticTransmission(nb::module_& m) {
  nb::class_<ElasticTransmission>(
      m, "ElasticTransmission",
      R"(The springs and dampers between the motors of a system and its joints.

With the positions ``q`` of the joints and ``r`` of the motors, both as seen from the joints, the
system and its motors satisfy

    ``M(q) ddq + C(q, dq) @ dq + g(q) = tau``
    ``motor_inertia @ ddr + tau = u``
    ``tau = stiffness @ (r - q) + damping @ (dr - dq)``

with the torques ``tau`` of the springs and ``u`` of the motors.

A desired motion of the joints determines the one of the motors, and hence their torques. If the
springs have no damping, all of this can be calculated::

    transmission = axode.ElasticTransmission(stiffness=k, motor_inertia=b)
    joints = axode.InverseDynamics(model, order=2)
    # In every cycle, for a desired motion that knows four time derivatives
    joints.update(q)
    r = transmission.motor_positions(q, joints.torques)
    u = transmission.motor_torques(r, joints.torques)

If the joints start at rest, they also have to start without acceleration and jerk. Otherwise, the
motors would have to start with another deflection of the springs, or with a velocity. The usual
polynomial of degree 5 does not satisfy this. One of degree 7 does, and one of degree 9 also avoids
that the torques of the motors jump.)")
      .def(
          "__init__",
          [](ElasticTransmission* self, const MatrixXd& stiffness, const MatrixXd& motor_inertia,
             const std::optional<MatrixXd>& damping) {
            new (self) ElasticTransmission({.stiffness = stiffness,
                                            .damping = damping.value_or(MatrixXd()),
                                            .motor_inertia = motor_inertia});
          },
          nb::kw_only(), "stiffness"_a, "motor_inertia"_a, "damping"_a = nb::none(),
          "All arguments are symmetric matrices as seen from the joints, with one row for each. "
          "The stiffness has to be positive definite. The damping is zero if it is left out.")
      .def_prop_ro("size", &ElasticTransmission::size, "Number of joints.")
      .def_prop_ro(
          "stiffness",
          [](const ElasticTransmission& self) { return ReadOnly(self.parameters().stiffness); })
      .def_prop_ro(
          "damping",
          [](const ElasticTransmission& self) { return ReadOnly(self.parameters().damping); })
      .def_prop_ro(
          "motor_inertia",
          [](const ElasticTransmission& self) { return ReadOnly(self.parameters().motor_inertia); })
      .def_prop_ro(
          "compliance", [](const ElasticTransmission& self) { return ReadOnly(self.compliance()); },
          "The inverse of the stiffness.")
      .def(
          "spring_torques",
          [](const ElasticTransmission& self, const AnyArray& any_q, const AnyArray& any_r) {
            if (self.parameters().damping.isZero(0.0)) {
              const int order = std::min(OrderOf(any_q), OrderOf(any_r));
              return ComputeVector<kMaxOrder>(order, self.size(), [&](auto& result, auto k) {
                self.SpringTorques(FromPython<VectorXd, k>(any_q, "joint_positions"),
                                   FromPython<VectorXd, k>(any_r, "motor_positions"), result);
              });
            }
            const int order = std::min(OrderOfDerivative(any_q, 1, "joint_positions"),
                                       OrderOfDerivative(any_r, 1, "motor_positions"));
            return ComputeVector<kMaxOrder - 1>(order, self.size(), [&](auto& result, auto k) {
              self.SpringTorques(FromPython<VectorXd, k + 1>(any_q, "joint_positions"),
                                 FromPython<VectorXd, k + 1>(any_r, "motor_positions"), result);
            });
          },
          "joint_positions"_a, "motor_positions"_a,
          R"(The torques of the springs and dampers.

The result knows as many time derivatives as both arguments. If there are dampers, it knows one less,
so the positions have to know at least one::

    tau = transmission.spring_torques(
        overdot.with_derivatives(q, dq), overdot.with_derivatives(r, dr)
    ))")
      .def(
          "spring_energy",
          [](const ElasticTransmission& self, const AnyArray& q, const AnyArray& r) {
            return self.SpringEnergy(FromPython<VectorXd, 0>(q, "joint_positions"),
                                     FromPython<VectorXd, 0>(r, "motor_positions"));
          },
          "joint_positions"_a, "motor_positions"_a,
          "The energy ``0.5 * (r - q) @ stiffness @ (r - q)`` of the springs.")
      .def(
          "motor_positions",
          [](const ElasticTransmission& self, const AnyArray& q, const AnyArray& tau) {
            const int order = std::min(OrderOf(q), OrderOf(tau));
            return ComputeVector<kMaxOrder>(order, self.size(), [&](auto& result, auto k) {
              self.MotorPositions(FromPython<VectorXd, k>(q, "joint_positions"),
                                  FromPython<VectorXd, k>(tau, "spring_torques"), result);
            });
          },
          "joint_positions"_a, "spring_torques"_a,
          "The positions ``q + compliance @ tau`` of the motors for which the springs have the "
          "torques ``tau``. This neglects the dampers, so if there are any, it is only exact while "
          "nothing moves.\n\n"
          "With the gravity torques for the positions ``q``, the springs hold the joints at rest "
          "there. The result knows as many time derivatives as both arguments.")
      .def(
          "motor_torques",
          [](const ElasticTransmission& self, const AnyArray& any_r, const AnyArray& any_tau) {
            const int order =
                std::min(OrderOfDerivative(any_r, 2, "motor_positions"), OrderOf(any_tau));
            return ComputeVector<kMaxOrder - 2>(order, self.size(), [&](auto& result, auto k) {
              self.MotorTorques(FromPython<VectorXd, k + 2>(any_r, "motor_positions"),
                                FromPython<VectorXd, k>(any_tau, "spring_torques"), result);
            });
          },
          "motor_positions"_a, "spring_torques"_a,
          "The torques ``motor_inertia @ ddr + tau`` of the motors for a motion that is known with "
          "at least two time derivatives.")
      .def(
          "joint_positions_at_rest",
          [](const ElasticTransmission& self, const VectorXd& motor_positions,
             const nb::callable& gravity) {
            VectorXd result(self.size());
            CheckStatus(self.JointPositionsAtRest(
                motor_positions,
                [&](const VectorXd& q) -> VectorXd {
                  return FromPython<VectorXd, 0>({gravity(ToPython(q))}, "the gravity torques");
                },
                result));
            return result;
          },
          "motor_positions"_a, "gravity"_a,
          nb::sig("def joint_positions_at_rest(self, motor_positions: numpy.typing.ArrayLike, "
                  "gravity: collections.abc.Callable[[numpy.typing.NDArray[numpy.float64]], "
                  "overdot.Array | numpy.typing.ArrayLike]) -> "
                  "numpy.typing.NDArray[numpy.float64]"),
          R"(Positions of the joints at which the springs balance gravity while the motors hold the
given positions.

The function ``gravity`` gets positions of the joints and returns the gravity torques there::

    def gravity(q):
        kinematics.update(q, np.zeros(model.nv))
        dynamics.update(kinematics)
        return dynamics.equation_of_motion.gravity_torques

    q = transmission.joint_positions_at_rest(r, gravity)

The solution is found by the iteration ``q = r - compliance @ gravity(q)``, which takes at most 100
steps. Raises ``SingularityError`` if the springs are not clearly stiffer than gravity. Such springs
cannot hold joints that stand upright. Joints that hang may still have a position at rest, but this
method does not find it.)");
}

void AddElasticEnergyControl(nb::module_& m) {
  m.def(
      "control_elastic_energy",
      [](const AnyArray& spring_torques, double energy_error, const AnyArray& gravity_at_rest,
         const AnyArray& motor_error, const AnyArray& motor_velocity, const MatrixXd& stiffness,
         const MatrixXd& damping, double energy_gain) {
        const VectorXd tau = FromPython<VectorXd, 0>(spring_torques, "spring_torques");
        VectorXd result(tau.size());
        ControlElasticEnergy(
            tau, energy_error, FromPython<VectorXd, 0>(gravity_at_rest, "gravity_at_rest"),
            FromPython<VectorXd, 0>(motor_error, "motor_error"),
            FromPython<VectorXd, 0>(motor_velocity, "motor_velocity"),
            {.stiffness = stiffness, .damping = damping, .energy = energy_gain}, result);
        return result;
      },
      "spring_torques"_a, "energy_error"_a, "gravity_at_rest"_a, "motor_error"_a,
      "motor_velocity"_a, nb::kw_only(), "stiffness"_a, "damping"_a, "energy_gain"_a,
      R"(Torques of the motors that let the joints swing with a given energy.

The motors stay close to the positions ``r_0``, and the joints swing about the positions
``transmission.joint_positions_at_rest(r, gravity)`` at which the springs balance gravity. The
energy of the joints, the springs and gravity is measured from there. Its deviation from the desired
one, the ``energy_error``, is fed back with

    ``u = tau - energy_gain * energy_error * (tau - gravity_at_rest) - stiffness @ (r - r_0) -
    damping @ dr``

Args:
    spring_torques: ``tau``
    energy_error: Present energy minus the desired one.
    gravity_at_rest: The gravity torques at the positions at which the springs balance gravity.
    motor_error: ``r - r_0``
    motor_velocity: ``dr``
    stiffness: A matrix for the positions of the motors.
    damping: A matrix for their velocities.
    energy_gain: For the energy.)");
}

}  // namespace

void AddElasticJoints(nb::module_& m) {
  AddElasticTransmission(m);
  AddElasticEnergyControl(m);
}

}  // namespace axode::python
