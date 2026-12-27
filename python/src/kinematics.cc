#include "python/src/arguments.h"
#include "python/src/frame_argument.h"
#include "python/src/module.h"
#include "python/src/motion_arguments.h"
#include "python/src/types.h"

#include <axode/robot/centroidal_dynamics.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>

#include <Eigen/Core>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <memory>
#include <optional>
#include <string>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using AnyCentroidalDynamics = AnyOrder<CentroidalDynamics, kMaxMotionOrder>;
using AnyDynamicMatrices = AnyOrder<DynamicMatrices, kMaxForceOrder>;

// ---------------------------------------------------------------------------------------------
// Kinematics
// ---------------------------------------------------------------------------------------------

void AddKinematicsClass(nb::module_& m) {
  nb::class_<AnyKinematics>(m, "Kinematics",
                            R"(Motion of all bodies of a robot, with ``order`` time derivatives.

It is updated once for every state of the robot. Afterwards, it is the input of all other
calculations, such as ``FrameMotion`` and ``DynamicMatrices``::

    kinematics = axode.Kinematics(model, order=1)
    hand = axode.FrameMotion(model, "hand", order=1)
    # In every cycle
    kinematics.update(q, v)
    hand.update(kinematics)
    velocity = overdot.value(hand.jacobian) @ v  # [dp, omega]

The derivatives of the results depend on those of the motion, which can be given in two ways::

    kinematics = axode.Kinematics(model, order=2)
    kinematics.update(q, v, a)
    kinematics.update(path(overdot.time(t, order=2)))  # q as a function of time

Before the first update, the robot is at rest in its neutral configuration.)")
      .def(
          "__init__",
          [](AnyKinematics* self, const RobotModel& model, int order) {
            new (self) AnyKinematics(order, model);
          },
          "model"_a, nb::kw_only(), "order"_a,
          "Args:\n"
          "    model: The robot.\n"
          "    order: Number of time derivatives, between 0 and 4. The order 1 knows the velocity, "
          "and ``DynamicMatrices`` needs it.")
      .def_prop_ro("order", &AnyKinematics::order, "Number of known time derivatives.")
      .def(
          "update",
          [](AnyKinematics& self, const AnyArray& q, const std::optional<AnyArray>& v,
             const std::optional<AnyArray>& a) {
            self.Visit([&](auto& kinematics, auto k) { UpdateWithMotion<k>(kinematics, q, v, a); });
          },
          "q"_a, "v"_a = nb::none(), "a"_a = nb::none(),
          R"(Evaluates everything for a configuration.

There are three ways to describe the motion:

- ``update(q)`` with a configuration that knows at least ``order`` time derivatives. For the order
  0, it can be a plain array.
- ``update(q, v)`` with a plain configuration, and a velocity that knows at least ``order - 1`` time
  derivatives. For the order 1, it can be a plain array.
- ``update(q, v, a)`` with plain arrays, only for the order 2.

Quaternions are normalized. Raises ``ValueError`` if one of them has the length zero, or if a number
is not finite; then nothing changes.)")
      .def_prop_ro("model",
                   [](const AnyKinematics& self) {
                     return self.Visit([](const auto& x, auto) { return x.model(); });
                   })
      .def_prop_ro(
          "configuration",
          [](const AnyKinematics& self) {
            return self.Visit([](const auto& x, auto) { return ReadOnly(x.configuration()); });
          },
          "Configuration of the last update, with quaternions of unit length.")
      .def_prop_ro(
          "velocity",
          [](const AnyKinematics& self) {
            return self.Visit([](const auto& x, auto k) -> AnyResult {
              if constexpr (k > 0) {
                return ReadOnly(x.velocity());
              } else {
                throw nb::value_error("kinematics of the order 0 do not know the velocity");
              }
            });
          },
          "Velocity of the last update with ``order - 1`` time derivatives.")
      .def(
          "pose_of",
          [](const AnyKinematics& self, const FrameArgument& frame,
             const FrameArgument& reference) {
            return self.Visit([&](const auto& x, auto) {
              return Result(x.PoseOf(frame.In(x.model()), reference.In(x.model())));
            });
          },
          "frame"_a, "reference"_a = BodyId::kWorld,
          nb::sig(
              "def pose_of(self, frame: Frame | BodyId | str, reference: Frame | BodyId | str = "
              "axode._axode.BodyId.WORLD) -> numpy.typing.NDArray[numpy.float64] | overdot.Array"),
          "Pose of a frame with respect to a frame of reference, which is the world or any other "
          "frame of the robot. ``FrameMotion`` computes the Jacobian as well.");
}

void AddFrameMotion(nb::module_& m) {
  nb::class_<AnyFrameMotion, AnyMovingFrame>(
      m, "FrameMotion",
      R"(Pose and Jacobian of a frame of a robot with respect to a frame of reference.

Both are given along the axes of the reference, which is the world or any other frame of the robot.
It is a ``MovingFrame``, so the tasks and the control laws can use it directly::

    hand = axode.FrameMotion(model, "hand", order=1)
    # In every cycle
    kinematics.update(q, v)
    hand.update(kinematics)
    axode.track_pose(hand, desired_pose, task)

Only joints that move one of the two frames, but not the other one, have columns in the Jacobian that
are not zero.

If two links of the robot touch each other, ``jacobian.T @ [f, n]`` contains the wrench on the frame
and the opposite one, at the same point, on the link of the reference.)")
      .def(
          "__init__",
          [](AnyFrameMotion* self, const RobotModel& model, const FrameArgument& frame,
             const FrameArgument& reference, int order) {
            WithOrder<kMaxMotionOrder>(order, [&](auto k) {
              new (self) AnyFrameMotion(
                  std::make_shared<FrameMotion<k>>(model, frame.In(model), reference.In(model)));
            });
          },
          "model"_a, "frame"_a, "reference"_a = BodyId::kWorld, nb::kw_only(), "order"_a,
          nb::sig("def __init__(self, model: RobotModel, frame: Frame | BodyId | str, reference: "
                  "Frame | BodyId | str = axode._axode.BodyId.WORLD, *, order: int) -> None"),
          "Before the first update, the robot is at rest in its neutral configuration.")
      .def(
          "update",
          [](AnyFrameMotion& self, const AnyKinematics& any_kinematics) {
            self.VisitMotion([&](auto& motion, auto k) {
              VisitKnowing<k>(any_kinematics, "kinematics",
                              [&](const auto& kinematics) { motion.Update(kinematics); });
            });
          },
          "kinematics"_a, "The kinematics may know more than ``order`` time derivatives.")
      .def_prop_ro("model",
                   [](const AnyFrameMotion& self) {
                     return self.VisitMotion([](const auto& x, auto) { return x.model(); });
                   })
      .def_prop_ro("frame",
                   [](const AnyFrameMotion& self) {
                     return self.VisitMotion([](const auto& x, auto) { return x.frame(); });
                   })
      .def_prop_ro("reference", [](const AnyFrameMotion& self) {
        return self.VisitMotion([](const auto& x, auto) { return x.reference(); });
      });
}

// ---------------------------------------------------------------------------------------------
// Dynamics
// ---------------------------------------------------------------------------------------------

/// Calls a function that writes a matrix into its last argument, and returns this matrix.
template <int k, typename F>
AnyResult ComputeMatrix(int rows, int cols, const F& f) {
  MatrixWith<k> result(rows, cols);
  f(result);
  return Result(result);
}

void AddCentroidalDynamics(nb::module_& m) {
  nb::class_<AnyCentroidalDynamics>(
      m, "CentroidalDynamics",
      R"(Center of mass, momentum and potential energy of a robot, with ``order`` time derivatives.

Everything is given along the axes of the world::

    kinematics = axode.Kinematics(model, order=1)
    centroidal = axode.CentroidalDynamics(model, order=1)
    # In every cycle
    kinematics.update(q, v)
    centroidal.update(kinematics)
    velocity = overdot.derivative(centroidal.center_of_mass(), 1)

``DynamicMatrices`` contains such an object, so it is not necessary to compute both of them.

For the quantities of a part, such as an arm, use a model in which all other bodies have no mass;
see ``with_inertial_parameters``.)")
      .def(
          "__init__",
          [](AnyCentroidalDynamics* self, const RobotModel& model, int order) {
            new (self) AnyCentroidalDynamics(order, model);
          },
          "model"_a, nb::kw_only(), "order"_a, "For the neutral configuration.")
      .def_prop_ro("order", &AnyCentroidalDynamics::order, "Number of known time derivatives.")
      .def(
          "update",
          [](AnyCentroidalDynamics& self, const AnyKinematics& any_kinematics) {
            self.Visit([&](auto& centroidal, auto k) {
              VisitKnowing<k>(any_kinematics, "kinematics",
                              [&](const auto& kinematics) { centroidal.Update(kinematics); });
            });
          },
          "kinematics"_a, "The kinematics may know more than ``order`` time derivatives.")
      .def_prop_ro("model",
                   [](const AnyCentroidalDynamics& self) {
                     return self.Visit([](const auto& x, auto) { return x.model(); });
                   })
      .def_prop_ro(
          "mass",
          [](const AnyCentroidalDynamics& self) {
            return self.Visit([](const auto& x, auto) { return x.mass(); });
          },
          "Mass of all bodies.")
      .def(
          "center_of_mass",
          [](const AnyCentroidalDynamics& self) {
            return self.Visit([](const auto& x, auto) { return Result(x.CenterOfMass()); });
          },
          "Position in the world.\n\n"
          "This and the following functions raise ``ValueError`` if the robot has no mass.")
      .def(
          "center_of_mass_jacobian",
          [](const AnyCentroidalDynamics& self) {
            return self.Visit([](const auto& x, auto k) {
              return ComputeMatrix<k>(3, x.model().nv(),
                                      [&](auto& result) { x.CenterOfMassJacobian(result); });
            });
          },
          "The velocity of the center of mass per unit velocity of each degree of freedom, a "
          "matrix "
          "with three rows.")
      .def(
          "centroidal_momentum_matrix",
          [](const AnyCentroidalDynamics& self) {
            return self.Visit([](const auto& x, auto k) {
              return ComputeMatrix<k>(6, x.model().nv(),
                                      [&](auto& result) { x.CentroidalMomentumMatrix(result); });
            });
          },
          "The matrix with six rows that turns the velocity ``v`` into the momentum ``[p, l]`` of "
          "the robot. The angular momentum is the one about the center of mass.")
      .def(
          "spatial_momentum_matrix",
          [](const AnyCentroidalDynamics& self) {
            return self.Visit([](const auto& x, auto k) {
              return ComputeMatrix<k>(6, x.model().nv(),
                                      [&](auto& result) { x.SpatialMomentumMatrix(result); });
            });
          },
          "The same with the angular momentum about the origin of the world. The robot does not "
          "need a mass.")
      .def(
          "potential_energy",
          [](const AnyCentroidalDynamics& self) {
            return self.Visit(
                [](const auto& x, auto) -> nb::object { return ToPython(x.PotentialEnergy()); });
          },
          nb::sig("def potential_energy(self) -> float | overdot.Array"),
          "Energy due to gravity, which is zero if the center of mass is at the origin of the "
          "world.");
}

void AddDynamicMatrices(nb::module_& m) {
  nb::enum_<CoriolisFactorization>(
      m, "CoriolisFactorization",
      "Which of the possible Coriolis matrices is computed.\n\n"
      "The torques ``C v`` are unique, but the matrix ``C`` is not. ``dM - 2 C`` is skew-symmetric "
      "for every choice.")
      .value("CHRISTOFFEL", CoriolisFactorization::kChristoffel,
             "The one of the Christoffel symbols.")
      .value("ADJOINT", CoriolisFactorization::kAdjoint,
             "The one of the Newton-Euler equation ``B ad(V) - ad(V).T B`` of a body.")
      .value("MOMENTUM", CoriolisFactorization::kMomentum,
             "The one that contains the momentum of a body. The one of the Christoffel symbols is "
             "the mean of the last two.")
      .value("ROTATIONAL", CoriolisFactorization::kRotational,
             "Used by the Jet Propulsion Laboratory. Unlike the others, it depends on the choice "
             "of the frames of the bodies.");

  nb::class_<AnyDynamicMatrices>(m, "DynamicMatrices",
                                 R"(Mass matrix, Coriolis matrix and gravity torques of a robot.

They know ``order`` time derivatives. The Coriolis matrix contains the velocity, so the kinematics
have to know at least one time derivative more::

    kinematics = axode.Kinematics(model, order=1)
    dynamics = axode.DynamicMatrices(model)
    # In every cycle
    kinematics.update(q, v)
    dynamics.update(kinematics)
    equation = dynamics.equation_of_motion

The formulas are those of G. Garofalo, C. Ott and A. Albu-Schäffer, "On the closed form computation
of the dynamic matrices and their differentiations", IROS 2013.)")
      .def(
          "__init__",
          [](AnyDynamicMatrices* self, const RobotModel& model, CoriolisFactorization factorization,
             int order) { new (self) AnyDynamicMatrices(order, model, factorization); },
          "model"_a, "factorization"_a.noconvert() = CoriolisFactorization::kChristoffel,
          nb::kw_only(), "order"_a = 0, "At rest in the neutral configuration.")
      .def_prop_ro("order", &AnyDynamicMatrices::order, "Number of known time derivatives.")
      .def(
          "update",
          [](AnyDynamicMatrices& self, const AnyKinematics& any_kinematics) {
            self.Visit([&](auto& dynamics, auto k) {
              VisitKnowing<k + 1>(any_kinematics, "kinematics",
                                  [&](const auto& kinematics) { dynamics.Update(kinematics); });
            });
          },
          "kinematics"_a, "The kinematics have to know at least ``order + 1`` time derivatives.")
      .def_prop_ro("model",
                   [](const AnyDynamicMatrices& self) {
                     return self.Visit([](const auto& x, auto) { return x.model(); });
                   })
      .def_prop_ro(
          "equation_of_motion",
          [](const AnyDynamicMatrices& self) {
            return self.Visit(
                [](const auto& x, auto) { return AnyEquationOfMotion(x.equation_of_motion()); });
          },
          "Result of the last update. It stays the same if the matrices are updated again.")
      .def_prop_ro(
          "centroidal",
          [](const AnyDynamicMatrices& self) {
            return self.Visit(
                [](const auto& x, auto) { return AnyCentroidalDynamics(x.centroidal()); });
          },
          "Center of mass, momentum and potential energy of the last update, which are "
          "by-products.\n\n"
          "They know one time derivative more than the matrices.");
}

}  // namespace

void AddKinematics(nb::module_& m) {
  AddKinematicsClass(m);
  AddFrameMotion(m);
  AddCentroidalDynamics(m);
  AddDynamicMatrices(m);
}

}  // namespace axode::python
