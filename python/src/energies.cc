#include "python/src/arguments.h"
#include "python/src/module.h"
#include "python/src/types.h"

#include <axode/control/energy_control.h>
#include <axode/control/internal/arguments.h>
#include <axode/control/potential.h>

#include <Eigen/Core>
#include <nanobind/nanobind.h>

#include <cstdint>
#include <optional>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::MatrixXd;
using Eigen::VectorXd;

using AnyPotential = AnyOrder<Potential, kMaxMotionOrder>;
using AnyTaskRegulation = AnyOrder<TaskRegulation, kMaxForceOrder>;
using AnyEnergyControl = AnyOrder<EnergyControl, kMaxForceOrder>;

void AddPotential(nb::module_& m) {
  nb::class_<AnyPotential>(
      m, "Potential",
      R"(An energy that depends on the configuration of a system, and its gradient
with respect to the velocity ``v`` of the system: the energy changes at the rate ``gradient @ v``.

With the torques ``-gradient``, the system behaves as if it had this energy. It is the sum of all
energies that have been added since the last ``clear``::

    potential = axode.Potential(nv)
    # In every cycle
    potential.clear()
    axode.add_spring(height, height_jacobian, stiffness, potential)
    axode.add_wall(distance, distance_jacobian, potential, strength=20.0, sharpness=50.0)
    torques = torques - potential.gradient)")
      .def(
          "__init__",
          [](AnyPotential* self, std::uint32_t nv, int order) {
            new (self) AnyPotential(order, nv);
          },
          "nv"_a, nb::kw_only(), "order"_a = 0,
          "No energy at all, for a system with ``nv`` velocities.")
      .def_prop_ro("order", &AnyPotential::order, "Number of known time derivatives.")
      .def(
          "clear", [](AnyPotential& self) { self.Visit([](auto& x, auto) { x.Clear(); }); },
          "Removes all energies.")
      .def(
          "add",
          [](AnyPotential& self, const AnyArray& value, const AnyArray& gradient) {
            self.Visit([&](auto& potential, auto k) {
              potential.Add(FromPython<double, k>(value, "value"),
                            FromPython<VectorXd, k>(gradient, "gradient"));
            });
          },
          "value"_a, "gradient"_a, "Adds any other energy.")
      .def_prop_ro(
          "nv",
          [](const AnyPotential& self) {
            return self.Visit([](const auto& x, auto) { return x.nv(); });
          },
          "Number of velocities of the system.")
      .def_prop_ro(
          "value",
          [](const AnyPotential& self) {
            return self.Visit([](const auto& x, auto) { return NumberResult(x.value()); });
          },
          "The energy.")
      .def_prop_ro("gradient", [](const AnyPotential& self) {
        return self.Visit([](const auto& x, auto) { return ReadOnly(x.gradient()); });
      });
  m.def(
      "add_spring",
      [](const AnyArray& x, const AnyArray& jacobian, const MatrixXd& stiffness,
         AnyPotential& any_potential) {
        any_potential.Visit([&](auto& potential, auto k) {
          AddSpring(FromPython<VectorXd, k>(x, "x"), FromPython<MatrixXd, k>(jacobian, "jacobian"),
                    stiffness, potential);
        });
      },
      "x"_a, "jacobian"_a, "stiffness"_a, "potential"_a,
      "Adds the energy ``0.5 * x @ stiffness @ x`` of a spring that pulls the coordinates ``x`` "
      "with the velocity ``jacobian @ v`` to zero.\n\n"
      "The stiffness can be any symmetric matrix, for example ``np.diag(gains)``. Raises "
      "``ValueError`` if it is not symmetric: no energy belongs to it.");
  m.def(
      "add_wall",
      [](const AnyArray& x, const AnyArray& jacobian, AnyPotential& any_potential, double strength,
         double sharpness) {
        any_potential.Visit([&](auto& potential, auto k) {
          AddWall(FromPython<VectorXd, k>(x, "x"), FromPython<MatrixXd, k>(jacobian, "jacobian"),
                  {.strength = strength, .sharpness = sharpness}, potential);
        });
      },
      "x"_a, "jacobian"_a, "potential"_a, nb::kw_only(), "strength"_a, "sharpness"_a,
      R"(Adds the energy of soft walls that keep the coordinates ``x`` with the velocity
``jacobian @ v`` positive.

Every coordinate contributes ``strength * log(1 + exp(-sharpness * x)) / sharpness``, a smooth
version of ``strength * max(0, -x)``. A measure of the distance to a singular configuration is a
possible coordinate, too.

Args:
    x: The coordinates.
    jacobian: One row per coordinate.
    potential: The energy is added to it.
    strength: Upper limit of the force of a wall. At ``x = 0``, it is half as large.
    sharpness: The force acts within about ``4 / sharpness`` of the wall.)");
}

void AddTaskRegulation(nb::module_& m) {
  nb::class_<AnyTaskRegulation>(m, "TaskRegulation",
                                R"(Keeps a task at rest and leaves all other motions to the natural
dynamics of the system.

This is useful, for example, to swing or to hop periodically. The task is a ``TrackingTask`` whose
reference does not move::

    regulation = axode.TaskRegulation(3, nv)
    # In every cycle
    task.clear()
    axode.track_point(foot, overdot.constant(foothold), task)
    task_dynamics.update(equation, task.jacobian)
    regulation.update(task_dynamics, task, v, stiffness, damping)
    robot.send_torques(regulation.torques)

The task and the free motions do not influence each other, apart from the energy that the gain
``a = transfer_gain`` transfers. If the error ``x`` belongs to the task, and ``n`` is the part of the
velocity ``v`` that the task does not see, the task behaves like this:

    ``inertia @ ddx + (coriolis_matrix + damping + a * (n @ n) * I) @ dx + stiffness @ x = 0``

This is only true if ``dM - 2 C`` is skew-symmetric. The system needs a motor for each velocity; the
free motions are not those of joints without a motor.)")
      .def(
          "__init__",
          [](AnyTaskRegulation* self, std::uint32_t rows, std::uint32_t nv, int order) {
            new (self) AnyTaskRegulation(order, rows, nv);
          },
          "rows"_a, "nv"_a, nb::kw_only(), "order"_a = 0,
          "For a task with the given number of rows, and a system with ``nv`` velocities.")
      .def_prop_ro("order", &AnyTaskRegulation::order, "Number of known time derivatives.")
      .def(
          "update",
          [](AnyTaskRegulation& self, const AnyTaskDynamics& any_dynamics,
             const AnyTrackingTask& any_task, const AnyArray& any_v, const MatrixXd& stiffness,
             const MatrixXd& damping, const std::optional<AnyArray>& any_passive_torques,
             double transfer_gain) {
            self.Visit([&](auto& regulation, auto k) {
              const VectorWith<k> v = FromPython<VectorXd, k>(any_v, "v");
              const VectorWith<k> passive_torques =
                  any_passive_torques
                      ? FromPython<VectorXd, k>(*any_passive_torques, "passive_torques")
                      : VectorWith<k>(VectorWith<k>::Zero(v.size()));
              VisitDynamicsAndTask<k, k>(any_dynamics, any_task,
                                         [&](const auto& dynamics, const auto& task) {
                                           regulation.Update(dynamics, task, v, stiffness, damping,
                                                             passive_torques, transfer_gain);
                                         });
            });
          },
          "dynamics"_a, "task"_a, "v"_a, "stiffness"_a, "damping"_a,
          "passive_torques"_a = nb::none(), "transfer_gain"_a = 0.0,
          R"(Computes the torques.

Raises ``ValueError`` if the reference of the task moves, or if the dynamics do not belong to the
Jacobian of the task.

Args:
    dynamics: The dynamics of the task, for the same Jacobian.
    task: Has to be at rest.
    v: Velocity of the system.
    stiffness: A matrix, for example ``np.diag(gains)``.
    damping: A matrix as well.
    passive_torques: Act on the system in addition to the result, for example those of springs in
        the joints. The control law compensates them, and gravity, as far as they concern the task.
    transfer_gain: How fast the free motions take the energy of the task, without loss.)")
      .def_prop_ro(
          "torques",
          [](const AnyTaskRegulation& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.torques()); });
          },
          "Result of the last update, or zero before the first one.");
}

void AddEnergyControl(nb::module_& m) {
  nb::class_<AnyEnergyControl>(
      m, "EnergyControl",
      R"(Keeps a task at rest while the system oscillates with a given energy in
all other directions.

Gravity is replaced by a potential of your choice. The energy ``0.5 * v @ M @ v + potential.value``
approaches the desired one because of a damping that depends on it and is negative if there is too
little energy. If one direction is free and the potential has a minimum along it, the result is a
periodic motion. The system must not start at rest in this minimum::

    control = axode.EnergyControl(3, nv)
    potential = axode.Potential(nv)
    # In every cycle
    potential.clear()
    axode.add_spring(height, height_jacobian, spring_stiffness, potential)
    control.update(task_dynamics, task, v, stiffness, damping, equation, potential,
                   desired_energy=2.0, energy_gain=0.3)
    robot.send_torques(control.torques)

Everything else is the same as for ``TaskRegulation``.)")
      .def(
          "__init__",
          [](AnyEnergyControl* self, std::uint32_t rows, std::uint32_t nv, int order) {
            new (self) AnyEnergyControl(order, rows, nv);
          },
          "rows"_a, "nv"_a, nb::kw_only(), "order"_a = 0,
          "For a task with the given number of rows, and a system with ``nv`` velocities.")
      .def_prop_ro("order", &AnyEnergyControl::order, "Number of known time derivatives.")
      .def(
          "update",
          [](AnyEnergyControl& self, const AnyTaskDynamics& any_dynamics,
             const AnyTrackingTask& any_task, const AnyArray& any_v, const MatrixXd& stiffness,
             const MatrixXd& damping, const AnyEquationOfMotion& any_equation,
             const AnyPotential& any_potential, double desired_energy, double energy_gain,
             double transfer_gain) {
            const EnergySettings settings{.desired_energy = desired_energy,
                                          .energy_gain = energy_gain,
                                          .transfer_gain = transfer_gain};
            self.Visit([&](auto& control, auto k) {
              const VectorWith<k> v = FromPython<VectorXd, k>(any_v, "v");
              std::optional<Potential<k>> potential;
              VisitKnowing<k>(any_potential, "potential", [&](const auto& x) {
                potential.emplace(x.nv()).Add(internal::NumberWithOrder<k>(x.value()),
                                              x.gradient());
              });
              VisitTruncated<k>(any_equation, "equation", [&](const auto& equation) {
                VisitDynamicsAndTask<k, k>(any_dynamics, any_task,
                                           [&](const auto& dynamics, const auto& task) {
                                             control.Update(dynamics, task, v, stiffness, damping,
                                                            equation, *potential, settings);
                                           });
              });
            });
          },
          "dynamics"_a, "task"_a, "v"_a, "stiffness"_a, "damping"_a, "equation"_a, "potential"_a,
          nb::kw_only(), "desired_energy"_a, "energy_gain"_a, "transfer_gain"_a = 0.0,
          R"(Computes the torques. The first arguments are those of ``TaskRegulation.update``.

Args:
    dynamics: Of the task. They have to belong to the given equation of motion.
    task: Has to be at rest.
    v: Velocity of the system.
    stiffness: A matrix, for example ``np.diag(gains)``.
    damping: A matrix as well.
    equation: The equation of motion of the system.
    potential: Takes the place of gravity.
    desired_energy: Of the system.
    energy_gain: How fast the energy approaches the desired one.
    transfer_gain: How fast the free motions take the energy of the task.)")
      .def_prop_ro(
          "torques",
          [](const AnyEnergyControl& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.torques()); });
          },
          "Result of the last update, or zero before the first one.")
      .def_prop_ro(
          "energy",
          [](const AnyEnergyControl& self) {
            return self.Visit([](const auto& x, auto) { return NumberResult(x.energy()); });
          },
          "The energy at the last update.");
}

}  // namespace

void AddEnergies(nb::module_& m) {
  AddPotential(m);
  AddTaskRegulation(m);
  AddEnergyControl(m);
}

}  // namespace axode::python
