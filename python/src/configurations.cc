#include "python/src/arguments.h"
#include "python/src/module.h"
#include "python/src/types.h"

#include <axode/robot/configuration.h>
#include <axode/robot/robot_model.h>
#include <overdot/matrix.h>
#include <overdot/order.h>

#include <Eigen/Core>
#include <nanobind/nanobind.h>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::VectorXd;
using overdot::kConstant;

using AnyConfigurationError = AnyOrder<ConfigurationError, kMaxMotionOrder>;

void AddVelocity(nb::module_& m) {
  m.def(
      "velocity",
      [](const RobotModel& model, const AnyArray& q) -> AnyResult {
        if (!q.has_derivatives()) overdot::python::ThrowPlainArray("q");
        const Array& array = *nb::inst_ptr<Array>(q.object);
        RequireOrder(array.order(), 1, "q");
        if (array.order() == kConstant) {
          VectorXd zero(model.nv());
          Velocity(model, FromPython<VectorXd, 1>(q, "q"), zero);
          return Result(overdot::Constant(zero));
        }
        return WithOrder<overdot::python::kMaxOrder - 1>(array.order() - 1, [&](auto k) {
          VectorWith<k> result(model.nv());
          Velocity(model, overdot::python::FromArray<VectorXd, k + 1>(array), result);
          return Result(result);
        });
      },
      "model"_a, "q"_a,
      R"(The velocity ``v`` of a robot from its configuration, which knows one time derivative more.

The velocities of spherical and free joints are given along the axes of the body itself; see
``Joint``. This is different for ``velocity(pose)``, which is given along the axes of the reference.

The quaternions of these joints do not have to be exactly of unit length, so the configuration can
come from an interpolation that does not care about them.)");
  m.def(
      "configuration_from_velocity",
      [](const RobotModel& model, const VectorXd& q, const AnyArray& velocity) {
        const int order = OrderOf(velocity);
        if (order == kConstant) {
          throw nb::value_error("give the velocity without overdot.constant, or with derivatives");
        }
        return WithOrder<kMaxMotionOrder - 1>(order, [&](auto k) {
          VectorWith<k + 1> result(model.nq());
          ConfigurationFromVelocity(model, q, FromPython<VectorXd, k>(velocity, "velocity"),
                                    result);
          return Result(result);
        });
      },
      "model"_a, "q"_a, "velocity"_a,
      R"(The configuration that has the value ``q`` and changes with the given velocity; the inverse of
``velocity(model, q)``. Quaternions are normalized.

It knows one time derivative more than the velocity, and four at most::

    motion = axode.configuration_from_velocity(model, q, v)  # of the order 1)");
  m.def(
      "configuration_rate",
      [](const RobotModel& model, const VectorXd& q, const VectorXd& v) {
        VectorXd result(model.nq());
        ConfigurationRate(model, q, v, result);
        return result;
      },
      "model"_a, "q"_a, "v"_a,
      R"(The time derivative of the configuration for the velocity ``v``.

It is simply ``v`` if every joint has one coordinate per degree of freedom. It has another size if
there are spherical or free joints, whose quaternions change differently. This is what integrators
need that only know vectors, such as those of SciPy::

    def rate(t, x):  # of the state [q, v]
        q, v = np.split(x, [model.nq])
        kinematics.update(q, v)
        forward_dynamics.update(kinematics, torques)
        dq = axode.configuration_rate(model, q, v)
        return np.concatenate([dq, forward_dynamics.acceleration])

    solution = scipy.integrate.solve_ivp(rate, [0.0, 1.0], x0)

The quaternions keep their lengths, apart from the errors of the integrator. These do no harm,
because everything in this package normalizes quaternions.)");
  m.def(
      "dof_positions",
      [](const AnyKinematics& any_kinematics) {
        return any_kinematics.Visit([](const auto& kinematics, auto k) {
          VectorWith<k> result(kinematics.model().nv());
          DofPositions(kinematics, result);
          return Result(result);
        });
      },
      "kinematics"_a,
      "Positions of the degrees of freedom, one entry for each, with the velocity as their rate of "
      "change. They belong to the ``limits`` of a robot.\n\n"
      "The value is NaN for spherical and free joints, which have no coordinate per degree of "
      "freedom.");
}

void AddConfigurationError(nb::module_& m) {
  nb::class_<AnyConfigurationError>(
      m, "ConfigurationError",
      R"(How far a robot is from a desired configuration, with one entry per degree of freedom.

If a joint has one coordinate per degree of freedom, the error is ``q - q_d``, and the reference
velocity is the rate of change of ``q_d``. For spherical and free joints, the error is the
``rotation_error`` or the ``pose_error`` of the pose of the child with respect to the desired one.
The reference velocity is then the twist of the desired pose, given in the frame of the child::

    home = overdot.constant(model.neutral_configuration())
    posture = axode.ConfigurationError(model, order=1)
    # In every cycle
    kinematics.update(q, v)
    posture.update(kinematics, home)
    axode.track_joints(posture.error, posture.reference_velocity, task))")
      .def(
          "__init__",
          [](AnyConfigurationError* self, const RobotModel& model, int order) {
            new (self) AnyConfigurationError(order, model);
          },
          "model"_a, nb::kw_only(), "order"_a)
      .def_prop_ro("order", &AnyConfigurationError::order, "Number of known time derivatives.")
      .def(
          "update",
          [](AnyConfigurationError& self, const AnyKinematics& any_kinematics,
             const AnyArray& any_desired) {
            self.Visit([&](auto& error, auto k) {
              const auto desired = FromPython<VectorXd, k + 1>(any_desired, "desired");
              VisitKnowing<k>(any_kinematics, "kinematics",
                              [&](const auto& kinematics) { error.Update(kinematics, desired); });
            });
          },
          "kinematics"_a, "desired"_a,
          "The desired configuration has to know at least one time derivative more than the error, "
          "or to be constant.\n\n"
          "Raises ``ValueError`` if one of its quaternions has the length zero.")
      .def_prop_ro("model",
                   [](const AnyConfigurationError& self) {
                     return self.Visit([](const auto& x, auto) { return x.model(); });
                   })
      .def_prop_ro(
          "error",
          [](const AnyConfigurationError& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.error()); });
          },
          "Zero before the first update, and so is the reference velocity.")
      .def_prop_ro(
          "reference_velocity",
          [](const AnyConfigurationError& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.reference_velocity()); });
          },
          "With this velocity, the robot would follow the motion of the desired configuration, and "
          "the error would not change.");
}

}  // namespace

void AddConfigurations(nb::module_& m) {
  AddVelocity(m);
  AddConfigurationError(m);
}

}  // namespace axode::python
