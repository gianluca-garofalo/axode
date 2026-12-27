#include "python/src/arguments.h"
#include "python/src/module.h"
#include "python/src/types.h"

#include <axode/control/adaptive_feedback.h>
#include <axode/control/damping_design.h>
#include <axode/control/tracking_control.h>

#include <Eigen/Core>
#include <nanobind/nanobind.h>

#include <cstdint>
#include <optional>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::MatrixXd;
using Eigen::VectorXd;

using AnyAdaptiveFeedback = AnyOrder<AdaptiveFeedback, kMaxForceOrder>;
using AnyPdPlus = AnyOrder<PdPlus, kMaxForceOrder>;
using AnyFeedbackLinearization = AnyOrder<FeedbackLinearization, kMaxForceOrder>;

/// Calls `f(law, dynamics, task, v)` for arguments that know enough time derivatives for the
/// control law, or `f(law, dynamics, task, v, others)`.
template <typename Law, typename F>
void VisitTracking(Law& any_law, const AnyTaskDynamics& any_dynamics,
                   const AnyTrackingTask& any_task, const AnyArray& any_v,
                   const std::optional<AnyArray>& any_others, const F& f) {
  any_law.Visit([&](auto& law, auto k) {
    const auto v = FromPython<VectorXd, k>(any_v, "v");
    VisitDynamicsAndTask<k, k + 1>(
        any_dynamics, any_task, [&](const auto& dynamics, const auto& task) {
          if (any_others) {
            f(law, dynamics, task, v, FromPython<VectorXd, k>(*any_others, "others"));
          } else {
            f(law, dynamics, task, v);
          }
        });
  });
}

void AddTrackingControl(nb::module_& m) {
  nb::class_<AnyPdPlus>(m, "PdPlus",
                        R"(Passivity-based tracking, known as PD+ (B. Paden and R. Panja, 1988).

The task behaves like a mass that is attached to its reference by a spring and a damper. The inertia
of the system is left as it is. This makes the law robust, and safe in contact with the environment,
as long as the stiffness is constant: a spring that becomes stiffer while it is stretched gains
energy::

    control = axode.PdPlus(6, nv)
    # In every cycle
    task_dynamics.update(equation, task)
    control.update(task_dynamics, task, v, stiffness, damping, others)
    robot.send_torques(control.torques)

If a robot has more joints than its task has rows, there are motions that the task does not see. The
law does not even compensate gravity for them, so an elbow, for example, can fall down while the hand
follows its path. The torques ``others`` act on all motions that are left free, without any influence
on the task. They should contain at least gravity compensation and a damper in every joint::

    others = equation.gravity_torques - joint_damping * v

A joint that moves little inertia, such as the last one of a wrist, only permits a weak damper: with
the time step ``h`` of the controller, a damping above ``inertia / h`` lets it vibrate. A spring
``-joint_stiffness * (q - q_d)`` can also pull the joints towards a preferred posture, as far as the
task permits it.

All of this is for systems with a motor for each velocity. The base of a legged or flying robot has
none. For such robots, solve an optimization problem in every cycle, see ``LinearConstraints`` and
``QuadraticCost``.)")
      .def(
          "__init__",
          [](AnyPdPlus* self, std::uint32_t rows, std::uint32_t nv, int order) {
            new (self) AnyPdPlus(order, rows, nv);
          },
          "rows"_a, "nv"_a, nb::kw_only(), "order"_a = 0,
          "For a task with the given number of rows, and a system with ``nv`` velocities.")
      .def_prop_ro("order", &AnyPdPlus::order, "Number of known time derivatives.")
      .def(
          "update",
          [](AnyPdPlus& self, const AnyTaskDynamics& any_dynamics, const AnyTrackingTask& any_task,
             const AnyArray& any_v, const MatrixXd& stiffness, const MatrixXd& damping,
             const std::optional<AnyArray>& any_others) {
            VisitTracking(self, any_dynamics, any_task, any_v, any_others,
                          [&](auto& law, const auto& dynamics, const auto& task, const auto& v,
                              const auto&... others) {
                            law.Update(dynamics, task, v, stiffness, damping, others...);
                          });
          },
          "dynamics"_a, "task"_a, "v"_a, "stiffness"_a, "damping"_a, "others"_a = nb::none(),
          R"(Computes the torques.

Args:
    dynamics: The dynamics of the task, for the same Jacobian.
    task: Has to know one time derivative more than the torques.
    v: Velocity of the system.
    stiffness: A matrix, for example ``np.diag(gains)``.
    damping: A matrix as well; see ``DampingDesign``.
    others: Torques that act on the motions that the task does not see. They can only be left out if
        there are none, that is, if the task has as many rows as the system has velocities.)")
      .def_prop_ro(
          "torques",
          [](const AnyPdPlus& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.torques()); });
          },
          "Result of the last update, or zero before the first one.");

  nb::class_<AnyFeedbackLinearization>(
      m, "FeedbackLinearization",
      R"(Tracking by feedback linearization (B. Siciliano et al., "Robotics").

It cancels the dynamics of the task and replaces them by a linear system with a desired inertia. This
one can be diagonal, for example, so that the rows of the task do not influence each other. In
return, the law is more sensitive to errors of the model than ``PdPlus``, whose arguments it
shares.

Without a sensor, an external force ``f`` on the task counts as ``desired @ inv(inertia) @ f``. If a
sensor measures it, these torques make it count as ``f`` itself::

    inertia = task_dynamics.inertia
    torques = control.torques + jacobian.T @ (inertia @ np.linalg.solve(desired, f) - f))")
      .def(
          "__init__",
          [](AnyFeedbackLinearization* self, std::uint32_t rows, std::uint32_t nv, int order) {
            new (self) AnyFeedbackLinearization(order, rows, nv);
          },
          "rows"_a, "nv"_a, nb::kw_only(), "order"_a = 0,
          "For a task with the given number of rows, and a system with ``nv`` velocities.")
      .def_prop_ro("order", &AnyFeedbackLinearization::order, "Number of known time derivatives.")
      .def(
          "update",
          [](AnyFeedbackLinearization& self, const AnyTaskDynamics& any_dynamics,
             const AnyTrackingTask& any_task, const AnyArray& any_v,
             const MatrixXd& desired_inertia, const MatrixXd& stiffness, const MatrixXd& damping,
             const std::optional<AnyArray>& any_others) {
            VisitTracking(self, any_dynamics, any_task, any_v, any_others,
                          [&](auto& law, const auto& dynamics, const auto& task, const auto& v,
                              const auto&... others) {
                            law.Update(dynamics, task, v, desired_inertia, stiffness, damping,
                                       others...);
                          });
          },
          "dynamics"_a, "task"_a, "v"_a, "desired_inertia"_a, "stiffness"_a, "damping"_a,
          "others"_a = nb::none(),
          "Computes the torques. See ``PdPlus.update``; in addition, the desired inertia has to be "
          "symmetric and positive definite.")
      .def_prop_ro(
          "torques",
          [](const AnyFeedbackLinearization& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.torques()); });
          },
          "Result of the last update, or zero before the first one.");
}

void AddDampingDesign(nb::module_& m) {
  nb::class_<DampingDesign>(
      m, "DampingDesign",
      R"(The symmetric damping matrix that gives the same damping ratio to all modes of a system
``M ddx + D dx + K x = 0``.

With a ratio of one, the error of a task vanishes as fast as possible without overshooting. The
inertia depends on the configuration, so the damping is usually computed in every control cycle::

    damping = axode.DampingDesign(6)
    # In every cycle
    damping.update(task_dynamics.inertia, stiffness, 0.7)
    control.update(task_dynamics, task, v, stiffness, damping.matrix))")
      .def(
          "__init__",
          [](DampingDesign* self, std::uint32_t rows) { new (self) DampingDesign(rows); }, "rows"_a,
          "For matrices with the given number of rows. The damping is zero until the first update.")
      .def(
          "update",
          [](DampingDesign& self, const AnyArray& inertia, const MatrixXd& stiffness,
             double damping_ratio) {
            self.Update(FromPython<MatrixXd, 0>(inertia, "inertia"), stiffness, damping_ratio);
          },
          "inertia"_a, "stiffness"_a, "damping_ratio"_a,
          "The inertia has to be positive definite. The stiffness may be zero in some directions, "
          "but not negative. If the inertia has time derivatives, they are ignored.")
      .def_prop_ro("rows", &DampingDesign::rows)
      .def_prop_ro("matrix", [](const DampingDesign& self) { return ReadOnly(self.matrix()); });
}

void AddAdaptiveFeedback(nb::module_& m) {
  const AdaptiveFeedbackGains defaults;
  nb::class_<AdaptiveFeedbackGains>(m, "AdaptiveFeedbackGains",
                                    "Gains of an ``AdaptiveFeedback``, one per coordinate.")
      .def(
          "__init__",
          [](AdaptiveFeedbackGains* self, const VectorXd& linear, const VectorXd& saturation,
             const VectorXd& growth, const VectorXd& shrinkage, double min_deviation,
             double excitation) {
            new (self) AdaptiveFeedbackGains{.linear = linear,
                                             .saturation = saturation,
                                             .growth = growth,
                                             .shrinkage = shrinkage,
                                             .min_deviation = min_deviation,
                                             .excitation = excitation};
          },
          nb::kw_only(), "linear"_a, "saturation"_a, "growth"_a, "shrinkage"_a,
          "min_deviation"_a = defaults.min_deviation, "excitation"_a = defaults.excitation,
          R"(Args:
    linear: Gain for errors within the working range.
    saturation: Limit of the feedback for errors far outside of it.
    growth: Rate at which the range grows if the error is outside.
    shrinkage: Larger than ``growth``. The range shrinks at the rate ``shrinkage - growth``.
    min_deviation: Lower limit of the working range.
    excitation: A small rate that lets the range grow after it has vanished.)")
      .def_prop_ro("linear", [](const AdaptiveFeedbackGains& x) { return ReadOnly(x.linear); })
      .def_prop_ro("saturation",
                   [](const AdaptiveFeedbackGains& x) { return ReadOnly(x.saturation); })
      .def_prop_ro("growth", [](const AdaptiveFeedbackGains& x) { return ReadOnly(x.growth); })
      .def_prop_ro("shrinkage",
                   [](const AdaptiveFeedbackGains& x) { return ReadOnly(x.shrinkage); })
      .def_ro("min_deviation", &AdaptiveFeedbackGains::min_deviation)
      .def_ro("excitation", &AdaptiveFeedbackGains::excitation);

  nb::class_<AnyAdaptiveFeedback>(
      m, "AdaptiveFeedback",
      R"(Feedback that is linear for small errors and limited for large ones.
This is known as the adaptive variance algorithm.

For every coordinate, a Gaussian function of the error ``e`` with the deviation ``s`` distinguishes
both cases:

    ``w = exp(-0.5 * e**2 / (s**2 + min_deviation**2))``
    ``value = w * linear * e + (1 - w) * saturation * tanh(e)``
    ``deviation_rate = (growth - shrinkage * w) * s + excitation``

The deviation is a state of the controller. It follows the size of the error, so that large
disturbances are answered with a limited reaction at first. The steps of the integration below keep
it positive if they are shorter than ``1 / (shrinkage - growth)``.

Two of them give a cascade in which ``x`` follows ``x_d``. The derivatives of the outer feedback,
which contain those of the deviation, are the feedforward for the inner one::

    outer = axode.AdaptiveFeedback(size, order=1)
    inner = axode.AdaptiveFeedback(size)
    # In every cycle
    outer.update(position_gains, x - x_d, sigma)
    v_d = overdot.dt(x_d) - outer.value
    inner.update(velocity_gains, overdot.dt(x) - v_d, rho)
    acceleration = overdot.derivative(v_d, 1) - inner.value
    sigma = sigma + time_step * outer.deviation_rate
    rho = rho + time_step * inner.deviation_rate)")
      .def(
          "__init__",
          [](AnyAdaptiveFeedback* self, std::uint32_t size, int order) {
            new (self) AnyAdaptiveFeedback(order, size);
          },
          "size"_a, nb::kw_only(), "order"_a = 0, "For the given number of coordinates.")
      .def_prop_ro("order", &AnyAdaptiveFeedback::order, "Number of known time derivatives.")
      .def(
          "update",
          [](AnyAdaptiveFeedback& self, const AdaptiveFeedbackGains& gains, const AnyArray& error,
             const VectorXd& deviation) {
            self.Visit([&](auto& feedback, auto k) {
              feedback.Update(gains, FromPython<VectorXd, k>(error, "error"), deviation);
            });
          },
          "gains"_a, "error"_a, "deviation"_a, "The deviation must not be negative.")
      .def_prop_ro(
          "size",
          [](const AnyAdaptiveFeedback& self) {
            return self.Visit([](const auto& x, auto) { return x.size(); });
          },
          "Number of coordinates.")
      .def_prop_ro(
          "value",
          [](const AnyAdaptiveFeedback& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.value()); });
          },
          "The feedback.")
      .def_prop_ro(
          "deviation_rate",
          [](const AnyAdaptiveFeedback& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.deviation_rate()); });
          },
          "The rate of change of the deviation, to be integrated by the controller.");
}

}  // namespace

void AddControlLaws(nb::module_& m) {
  AddTrackingControl(m);
  AddDampingDesign(m);
  AddAdaptiveFeedback(m);
}

}  // namespace axode::python
