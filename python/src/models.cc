#include "python/src/arguments.h"
#include "python/src/frame_argument.h"
#include "python/src/module.h"

#include <axode/robot/graphviz.h>
#include <axode/robot/inertia.h>
#include <axode/robot/joint.h>
#include <axode/robot/model_operations.h>
#include <axode/robot/robot_builder.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>
#include <overdot/python/numpy.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::Isometry3d;
using Eigen::Matrix3d;
using Eigen::Vector3d;
using Eigen::VectorXd;

/// An object as an expression of Python.
template <typename T>
std::string Repr(const T& x) {
  return nb::cast<std::string>(nb::repr(nb::cast(x)));
}

// ---------------------------------------------------------------------------------------------
// Joints
// ---------------------------------------------------------------------------------------------

void AddJoint(nb::module_& m) {
  nb::class_<Joint> joint(m, "Joint",
                          R"(The motion that is possible between a body, the child, and its parent.

The geometry is given in the frame of the child. Its pose in the parent is
``placement @ joint.transform(q)``, where the placement belongs to the robot model.

================  =============================================  =============================
type              configuration ``q``                            velocity ``v``
================  =============================================  =============================
``FIXED``
``SCREWS``        one coordinate per screw                       rates of the coordinates
``SPHERICAL``     unit quaternion, scalar part first             angular velocity of the child
``FREE``          position, unit quaternion (scalar part first)  twist ``[v, omega]``
================  =============================================  =============================

The velocities of spherical and free joints are given along the axes of the child, relative to the
parent. Their configurations have one coordinate more than their velocities, so ``q`` and ``v`` are
vectors of different sizes. All joints that consist of rotations about axes and of translations have
the type ``SCREWS``.)");

  nb::enum_<Joint::Type>(joint, "Type", "How the configuration of a joint is described.")
      .value("FIXED", Joint::Type::kFixed)
      .value("SCREWS", Joint::Type::kScrews)
      .value("SPHERICAL", Joint::Type::kSpherical)
      .value("FREE", Joint::Type::kFree);

  const Vector3d origin = Vector3d::Zero();
  joint.def(nb::init<>(), "A fixed joint.")
      .def_static("fixed", &Joint::Fixed, "The child cannot move with respect to its parent.")
      .def_static("revolute", &Joint::Revolute, "axis"_a, "point"_a = origin,
                  "Rotation about an axis through a point. The axis can have any length except "
                  "zero, and the coordinate is the angle.")
      .def_static("prismatic", &Joint::Prismatic, "direction"_a,
                  "Translation along a direction. It can have any length except zero, and the "
                  "coordinate is the distance.")
      .def_static("helical", &Joint::Helical, "axis"_a, "pitch"_a, "point"_a = origin,
                  "Rotation about an axis, together with a translation along it by ``pitch`` per "
                  "radian.")
      .def_static("universal", &Joint::Universal, "first"_a, "second"_a, "center"_a = origin,
                  "Rotation about a first axis, which is fixed to the parent, and a second one, "
                  "which is fixed to the child.")
      .def_static("planar", &Joint::Planar, "normal"_a,
                  "Translation along two directions of a plane, followed by a rotation about its "
                  "normal.\n\n"
                  "The two directions and the normal form a right-handed frame: they are y and z "
                  "if the normal is x, z and x if it is y, and x and y if it is z.")
      .def_static("screws", &Joint::Screws, "twists"_a,
                  "Any sequence of one to six screw motions, given by their twists ``[v, omega]``, "
                  "one per column.\n\n"
                  "Their length determines the unit of the coordinate: it is an angle in radians "
                  "if ``omega`` has the length one.")
      .def_static("spherical", &Joint::Spherical, "center"_a = origin,
                  "Any rotation about a point.")
      .def_static("free", &Joint::Free,
                  R"(Any motion, for example of the base of a mobile robot or of an object.

The scalar part of a quaternion comes first in ``q``. The velocity is given along the axes of the
body itself, but simulators and state estimators often report the one of its origin along the axes
of the world. A pose and a velocity ``[dp, omega]`` along the axes of the world become::

    base = model.find_body("base")
    to_body = pose[:3, :3].T
    pose_of_joint = axode.inverse(base.placement) @ pose
    q[base.q_index : base.q_index + 7] = base.joint.configuration_from_pose(pose_of_joint)
    v[base.v_index : base.v_index + 3] = to_body @ linear_velocity
    v[base.v_index + 3 : base.v_index + 6] = to_body @ angular_velocity

The axes of the body turn, so there is another term for an acceleration ``[ddp, domega]``::

    turning = np.cross(angular_velocity, linear_velocity)
    a[base.v_index : base.v_index + 3] = to_body @ (linear_acceleration - turning)
    a[base.v_index + 3 : base.v_index + 6] = to_body @ angular_acceleration)")
      .def_prop_ro("type", &Joint::type)
      .def_prop_ro("nq", &Joint::nq, "Number of coordinates of the configuration.")
      .def_prop_ro("nv", &Joint::nv, "Number of degrees of freedom.")
      .def(
          "twists", [](const Joint& self) { return self.Twists(); },
          "Twists ``[v, omega]`` of the child in the neutral configuration, along its own axes, "
          "one per degree of freedom.")
      .def(
          "transform", [](const Joint& self, const VectorXd& q) { return self.Transform(q); },
          "q"_a, "Pose of the child with respect to its pose in the neutral configuration.")
      .def(
          "configuration_from_pose",
          [](const Joint& self, const Isometry3d& pose) -> VectorXd {
            return self.ConfigurationFromPose(pose);
          },
          "pose"_a,
          "The configuration in which ``transform`` is the given pose; for spherical and free "
          "joints.\n\n"
          "The pose is the one in the placement of the body, ``inverse(placement) @ "
          "pose_in_parent``. In the case of a spherical joint, only the rotation counts.")
      .def(
          "neutral_configuration",
          [](const Joint& self) -> VectorXd { return self.NeutralConfiguration(); },
          "The configuration in which ``transform`` is the identity.")
      .def(
          "integrate",
          [](const Joint& self, const VectorXd& q, const VectorXd& v) -> VectorXd {
            return self.Integrate(q, v);
          },
          "q"_a, "v"_a,
          "The configuration that is reached from ``q`` by moving with the constant velocity "
          "``v`` for one unit of time.")
      .def(
          "difference",
          [](const Joint& self, const VectorXd& start, const VectorXd& end) -> VectorXd {
            return self.Difference(start, end);
          },
          "start"_a, "end"_a,
          "The constant velocity that leads from one configuration to another in one unit of "
          "time.\n\n"
          "Spherical and free joints turn the shorter way, by at most half a turn. For all "
          "others, it is the difference of the coordinates.")
      .def(
          "normalize",
          [](const Joint& self, const VectorXd& q) -> VectorXd { return self.Normalize(q); }, "q"_a,
          "The same configuration with a quaternion of unit length.")
      .def("__repr__", [](nb::handle self) {
        const auto& x = *nb::inst_ptr<Joint>(self);
        return "<Joint " + nb::cast<std::string>(self.attr("type").attr("name")) +
               " with nq=" + std::to_string(x.nq()) + ", nv=" + std::to_string(x.nv()) + ">";
      });
}

// ---------------------------------------------------------------------------------------------
// Inertias
// ---------------------------------------------------------------------------------------------

void AddInertia(nb::module_& m) {
  nb::class_<Inertia>(m, "Inertia",
                      R"(Inertia of a rigid body with respect to the origin of its frame.

As a matrix, it turns the twist ``[v, omega]`` of the frame into the momentum ``[p, l]`` of the
body: ``momentum = inertia @ twist``. The inertia of several bodies that move together is the sum of
their inertias, if they are given in the same frame::

    inertia = axode.Inertia.from_center_of_mass(1.5, [0, 0, 0.2], np.diag([0.02, 0.02, 0.001])))")
      .def(nb::init<>(), "No mass.")
      .def_static("from_center_of_mass", &Inertia::FromCenterOfMass, "mass"_a, "center_of_mass"_a,
                  "inertia_about_center_of_mass"_a,
                  "From the rotational inertia about the center of mass, along the axes of the "
                  "frame.\n\n"
                  "The entries beside its diagonal are ``-∫ x y dm`` and so on. Some CAD programs "
                  "report them with the opposite sign.")
      .def_static("from_origin", &Inertia::FromOrigin, "mass"_a, "center_of_mass"_a,
                  "inertia_about_origin"_a,
                  "From the rotational inertia about the origin of the frame.\n\n"
                  "Raises ``ValueError`` if it is smaller than the one of a point with the same "
                  "mass and center, which usually means that it is given about the center of mass.")
      .def_static(
          "from_matrix", &Inertia::FromMatrix, "m"_a,
          "The inverse of ``matrix``. Raises ``ValueError`` if the matrix does not have its "
          "form, for example because the angular part comes first.")
      .def_static("from_parameters", &Inertia::FromParameters, "p"_a,
                  "The inverse of ``parameters``.")
      .def_static("from_pseudo_inertia", &Inertia::FromPseudoInertia, "j"_a,
                  "The inverse of ``pseudo_inertia``.")
      .def_prop_ro("mass", &Inertia::mass)
      .def_prop_ro(
          "first_moment", [](const Inertia& self) { return ReadOnly(self.first_moment()); },
          "Mass times center of mass.")
      .def_prop_ro(
          "rotational_inertia",
          [](const Inertia& self) { return ReadOnly(self.rotational_inertia()); },
          "Rotational inertia about the origin of the frame.")
      .def("center_of_mass", &Inertia::CenterOfMass, "Raises ``ValueError`` if there is no mass.")
      .def("inertia_about_center_of_mass", &Inertia::InertiaAboutCenterOfMass,
           "Rotational inertia about the center of mass, along the axes of the frame. Raises "
           "``ValueError`` if there is no mass.")
      .def("matrix", &Inertia::Matrix,
           "The matrix ``[m E, -S(h); S(h), I]`` with the first moment ``h`` and the rotational "
           "inertia ``I``, where ``S`` is ``skew``.")
      .def("parameters", &Inertia::Parameters,
           "The parameters ``[m, m cx, m cy, m cz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`` with the center "
           "of mass ``c`` and the rotational inertia ``I`` about the origin. The dynamics of a "
           "robot depend linearly on them.")
      .def("pseudo_inertia", &Inertia::PseudoInertia,
           "The matrix ``[tr(I) / 2 E - I, h; h.T, m]``, which is linear in the parameters.")
      .def("is_physically_consistent", &Inertia::IsPhysicallyConsistent,
           "Whether a real body can have this inertia, which means that the ``pseudo_inertia`` is "
           "positive definite.\n\n"
           "Idealized bodies without volume, such as a point mass or a thin rod, do not count as "
           "real.")
      .def(
          "__add__", [](const Inertia& a, const Inertia& b) { return a + b; }, nb::is_operator())
      .def(
          "__matmul__",
          [](const Inertia& self, const Vector6<double>& twist) -> Vector6<double> {
            return self * twist;
          },
          nb::is_operator(),
          "Momentum ``[p, l]`` of a body whose frame moves with the given twist.")
      .def("__repr__",
           [](const Inertia& self) { return "<Inertia with mass=" + Repr(self.mass()) + ">"; });
  m.def("map_inertia", &MapInertia, "pose"_a, "inertia"_a,
        "Inertia of the same body with respect to a from the one with respect to b, for the pose "
        "``H_ab``.");
}

// ---------------------------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------------------------

void AddBody(nb::module_& m) {
  nb::class_<BodyId> body_id(
      m, "BodyId",
      "Identifies a body of a ``RobotModel``. It equals ``Body.id``, but never the ``Body`` "
      "itself.\n\n"
      "It remembers its model, so a body of one robot cannot be mistaken for one of another. A "
      "model that is made from another one has its own bodies as well: find them there by their "
      "names. ``BodyId.WORLD`` is the body that does not move, and belongs to every model.");
  body_id.def_prop_ro("number", &BodyId::number,
                      "Position of the body in ``RobotModel.bodies``.\n\n"
                      "The world has the number zero. The other bodies are numbered depth first, "
                      "so a parent always comes before its children, and the bodies of a subtree "
                      "have consecutive numbers.");
  body_id.def("__eq__", [](const BodyId& a, const BodyId& b) { return a == b; }, nb::is_operator());
  body_id.def("__hash__", [](const BodyId& self) { return std::hash<int>()(self.number()); });
  body_id.def("__repr__", [](const BodyId& self) {
    return "<BodyId with number=" + std::to_string(self.number()) + ">";
  });
  // An attribute would be an object that is a part of its own class, and never be deleted
  body_id.def_prop_ro_static(
      "WORLD", [](nb::handle /*cls*/) { return BodyId::kWorld; },
      "The body that does not move. It belongs to every model.");

  nb::class_<Mimic>(m, "Mimic",
                    "Makes a joint follow another one, as gears, belts and the fingers of many "
                    "grippers do.\n\n"
                    "Its position is always ``multiplier * position of the other joint + offset``.")
      .def(
          "__init__",
          [](Mimic* self, std::string joint, double multiplier, double offset) {
            new (self) Mimic{std::move(joint), multiplier, offset};
          },
          "joint"_a, "multiplier"_a = 1.0, "offset"_a = 0.0,
          "Args:\n"
          "    joint: Name of the joint that it follows.\n"
          "    multiplier: Ratio of both velocities.\n"
          "    offset: In radians or meters.")
      .def_ro("joint", &Mimic::joint, "Name of the joint that it follows.")
      .def_ro("multiplier", &Mimic::multiplier)
      .def_ro("offset", &Mimic::offset);

  nb::class_<Body>(m, "Body",
                   R"(A rigid body, and the joint that connects it to its parent.

A joint that follows another one has no coordinate of its own: its ``q_index`` and ``v_index`` are
those of the other joint. The multiplier is already a part of ``joint``, and the offset is a part of
``placement``. ``RobotModel.joint_position``, ``set_joint_position`` and ``joint_limits`` take care
of all this.)")
      .def_ro("id", &Body::id)
      .def_ro("name", &Body::name)
      .def_ro("joint_name", &Body::joint_name)
      .def_ro("parent", &Body::parent)
      .def_ro("joint", &Body::joint)
      .def_prop_ro(
          "placement", [](const Body& self) { return ReadOnly(self.placement); },
          "Pose in the parent if the joint is neutral.")
      .def_ro("inertia", &Body::inertia, "With respect to the frame of the body.")
      .def_ro("q_index", &Body::q_index,
              "Position of the first coordinate of the joint in the configuration.")
      .def_ro("v_index", &Body::v_index,
              "Position of the first degree of freedom of the joint in velocities, torques and "
              "limits. A joint without any has the index of the next one.")
      .def_ro("parameter_index", &Body::parameter_index,
              "Position of the first of its ten entries in ``RobotModel.inertial_parameters``, and "
              "of its columns in a ``Regressor``.")
      .def_ro("subtree_size", &Body::subtree_size,
              "Number of bodies in the subtree that begins here, including this one.")
      .def_prop_ro(
          "mimic",
          [](const Body& self) -> const Mimic* {
            return self.mimic.joint.empty() ? nullptr : &self.mimic;
          },
          nb::rv_policy::reference_internal, nb::sig("def mimic(self) -> Mimic | None"),
          "How the joint follows another one, or ``None`` if it moves on its own.\n\n"
          "If that joint follows another one in turn, it is the last one, which moves on its own.")
      .def("__repr__", [](const Body& self) { return "<Body " + Repr(self.name) + ">"; });

  nb::class_<Frame>(
      m, "Frame",
      "A frame that is fixed to a body.\n\n"
      "It only says where the frame is. Tasks and distances need to know how it moves, which "
      "``FrameMotion`` calculates.\n\n"
      "Functions that deal with a point of the robot take such a frame, the ``BodyId`` "
      "of a body, or the name of a frame of the model.")
      .def(
          "__init__",
          [](Frame* self, BodyId body, const std::optional<Isometry3d>& offset, std::string name) {
            new (self) Frame(body, offset.value_or(Isometry3d::Identity()), std::move(name));
          },
          "body"_a, "offset"_a = nb::none(), "name"_a = "",
          "Args:\n"
          "    body: The body that the frame is fixed to.\n"
          "    offset: Pose of the frame in the body. By default, it is the frame of the body.\n"
          "    name: Can be empty.")
      .def_ro("body", &Frame::body)
      .def_prop_ro(
          "offset", [](const Frame& self) { return ReadOnly(self.offset); },
          "Pose of the frame in the body.")
      .def_ro("name", &Frame::name, "Can be empty.")
      .def("__repr__", [](const Frame& self) { return "<Frame " + Repr(self.name) + ">"; });

  constexpr double kNone = DofLimits::kNone;
  nb::class_<DofLimits>(m, "DofLimits",
                        "Limits of one degree of freedom, in SI units. There are none by default.")
      .def(
          "__init__",
          [](DofLimits* self, double lower, double upper, double velocity, double effort) {
            new (self) DofLimits{lower, upper, velocity, effort};
          },
          nb::kw_only(), "lower"_a = -kNone, "upper"_a = kNone, "velocity"_a = kNone,
          "effort"_a = kNone,
          "Args:\n"
          "    lower: Smallest position.\n"
          "    upper: Largest position.\n"
          "    velocity: Largest velocity in both directions.\n"
          "    effort: Largest force or torque in both directions.")
      .def_ro("lower", &DofLimits::lower)
      .def_ro("upper", &DofLimits::upper)
      .def_ro("velocity", &DofLimits::velocity)
      .def_ro("effort", &DofLimits::effort);

  nb::class_<Limits>(m, "Limits",
                     "Limits of all degrees of freedom of a robot, one entry for each. The ones of "
                     "a joint begin at the ``v_index`` of its body.")
      .def_prop_ro("lower", [](const Limits& self) { return ReadOnly(self.lower); })
      .def_prop_ro("upper", [](const Limits& self) { return ReadOnly(self.upper); })
      .def_prop_ro("velocity", [](const Limits& self) { return ReadOnly(self.velocity); })
      .def_prop_ro("effort", [](const Limits& self) { return ReadOnly(self.effort); });
}

/// A list of objects that belong to a model.
template <typename T>
nb::list ListOf(std::span<const T> items, nb::handle model) {
  nb::list list;
  for (const T& item : items) {
    list.append(nb::cast(&item, nb::rv_policy::reference_internal, model));
  }
  return list;
}

/// Changes an entry of an array of the caller.
void SetJointPosition(const RobotModel& model, std::string_view joint, double position,
                      nb::handle q) {
  nb::ndarray<double, nb::ndim<1>, nb::device::cpu> array;
  if (!overdot::python::IsNumpyArray(q) || !nb::try_cast(q, array, /*convert=*/false)) {
    throw nb::type_error(
        "set_joint_position changes q, so it has to be a NumPy array with one dimension that has "
        "the dtype float64 and is not read-only");
  }
  VectorXd changed(static_cast<Eigen::Index>(array.shape(0)));
  for (Eigen::Index i = 0; i < changed.size(); ++i) changed[i] = array(i);
  model.SetJointPosition(joint, position, changed);
  for (Eigen::Index i = 0; i < changed.size(); ++i) array(i) = changed[i];
}

void AddRobotModel(nb::module_& m) {
  constexpr auto kPartOfModel = nb::rv_policy::reference_internal;
  nb::class_<RobotModel>(m, "RobotModel",
                         R"(The constant description of a robot: bodies, joints, frames and limits.

Models are made by ``RobotBuilder``, or read from a file by ``load_urdf``. They never change
afterwards.

The configuration ``q`` and the velocity ``v`` are vectors with ``nq`` and ``nv`` entries. ``Joint``
explains what they mean for each type of joint, and every body knows where the ones of its joint
are. For joints with a single coordinate, the name is enough::

    q = model.neutral_configuration()
    model.set_joint_position("elbow", 0.5, q)

The joints appear in the order of their bodies, which is depth first and may differ from the order
in which they were described. A joint that follows another one has no entry of its own.)")
      .def(nb::init<>(), "Nothing but the world.")
      .def(
          "__eq__", [](const RobotModel& a, const RobotModel& b) { return a == b; },
          nb::is_operator(),
          "Whether both are the same model. Models that were made independently of each other "
          "differ, even if they describe the same robot.")
      .def("__hash__",
           [](const RobotModel& self) { return std::hash<const void*>()(&self.name()); })
      .def("__repr__",
           [](const RobotModel& self) {
             return "<RobotModel " + Repr(self.name()) + " with " +
                    std::to_string(self.num_bodies()) + " bodies, nq=" + std::to_string(self.nq()) +
                    ", nv=" + std::to_string(self.nv()) + ">";
           })
      .def_prop_ro("name", &RobotModel::name)
      .def_prop_ro("nq", &RobotModel::nq, "Number of coordinates of the configuration.")
      .def_prop_ro("nv", &RobotModel::nv, "Number of degrees of freedom.")
      .def_prop_ro("num_bodies", &RobotModel::num_bodies, "Number of bodies without the world.")
      .def_prop_ro(
          "bodies",
          [](nb::handle self) { return ListOf(nb::inst_ptr<RobotModel>(self)->bodies(), self); },
          nb::sig("def bodies(self) -> list[Body]"),
          "All bodies in the order of their numbers, beginning with the world.")
      .def("body", &RobotModel::body, "id"_a, kPartOfModel,
           "The body with the given identifier. Raises ``ValueError`` if it belongs to another "
           "model.")
      .def("find_body", &RobotModel::FindBody, "name"_a, kPartOfModel,
           "The body with the given name. Raises ``ValueError`` if there is none.")
      .def("find_joint", &RobotModel::FindJoint, "name"_a, kPartOfModel,
           "The body that is moved by the joint with the given name. Raises ``ValueError`` if "
           "there is none.")
      .def_prop_ro(
          "frames",
          [](nb::handle self) { return ListOf(nb::inst_ptr<RobotModel>(self)->frames(), self); },
          nb::sig("def frames(self) -> list[Frame]"),
          "All frames that have a name, beginning with those of the bodies.")
      .def("find_frame", &RobotModel::FindFrame, "name"_a, kPartOfModel,
           "The frame with the given name, which can be the one of a body. Raises ``ValueError`` "
           "if there is none.")
      .def("has_frame", &RobotModel::HasFrame, "name"_a,
           "Whether there is a frame with the given name, which can be the one of a body.")
      .def("is_ancestor", &RobotModel::IsAncestor, "ancestor"_a, "descendant"_a,
           "Whether ``ancestor`` is the body itself or lies between it and the world.")
      .def("leaves", &RobotModel::Leaves, "The bodies without children.")
      .def("body_of_dof", &RobotModel::BodyOfDof, "dof"_a,
           "The body whose joint has the given degree of freedom. Bodies whose joints follow this "
           "one do not count.")
      .def(
          "joint_position",
          [](const RobotModel& self, std::string_view joint, const VectorXd& q) {
            return self.JointPosition(joint, q);
          },
          "joint"_a, "q"_a,
          "The position of a joint with a single coordinate, also if it follows another one. "
          "Raises "
          "``ValueError`` if there is no such joint, or if it has none or several coordinates.")
      .def("set_joint_position", &SetJointPosition, "joint"_a, "position"_a, "q"_a,
           nb::sig("def set_joint_position(self, joint: str, position: float, "
                   "q: numpy.typing.NDArray[numpy.float64]) -> None"),
           "Writes the position of a joint with a single coordinate into the configuration ``q``, "
           "for example a measured one.\n\n"
           "If the joint follows another one, the other one gets the position that belongs to it.")
      .def("joint_limits", &RobotModel::JointLimits, "joint"_a,
           "The limits of a joint with a single coordinate. For a joint that follows another one, "
           "they are what the limits of the other one mean for it.")
      .def_prop_ro("limits", &RobotModel::limits, kPartOfModel,
                   "The control laws do not know the limits. Pass them to functions such as "
                   "``limit_motion``.")
      .def_prop_ro(
          "gravity", [](const RobotModel& self) { return ReadOnly(self.gravity()); },
          "Gravitational acceleration along the axes of the world, by default ``(0, 0, -9.81)``.")
      .def("total_mass", &RobotModel::TotalMass, "Mass of all bodies.")
      .def("inertial_parameters", &RobotModel::InertialParameters,
           "The ``Inertia.parameters`` of all bodies except for the world, one after the other.\n\n"
           "The ten parameters of a body begin at its ``parameter_index``.")
      .def("neutral_configuration", &RobotModel::NeutralConfiguration,
           "The configuration in which every body is at its placement: all coordinates are zero, "
           "and the quaternions are ``(1, 0, 0, 0)``.\n\n"
           "It can be outside of the limits. Some arms, for example, cannot be stretched out.")
      .def(
          "integrate",
          [](const RobotModel& self, const VectorXd& q, const VectorXd& v, double duration) {
            VectorXd result(self.nq());
            self.Integrate(q, v, duration, result);
            return result;
          },
          "q"_a, "v"_a, "duration"_a,
          "The configuration that is reached from ``q`` by moving with the constant velocity "
          "``v`` for some time.\n\n"
          "This is exact for a constant velocity. An integrator of higher order for ``q`` as a "
          "vector, for example of Runge and Kutta, needs ``configuration_rate`` instead.")
      .def(
          "difference",
          [](const RobotModel& self, const VectorXd& start, const VectorXd& end) {
            VectorXd result(self.nv());
            self.Difference(start, end, result);
            return result;
          },
          "start"_a, "end"_a,
          "The constant velocity that leads from one configuration to another in one unit of "
          "time.\n\n"
          "Spherical and free joints turn the shorter way, by at most half a turn. For all "
          "others, it is the difference of the coordinates.")
      .def(
          "normalize",
          [](const RobotModel& self, VectorXd q) {
            self.Normalize(q);
            return q;
          },
          "q"_a,
          "The same configuration with quaternions of unit length. Raises ``ValueError`` if one of "
          "them is zero.")
      .def(
          "random_configuration",
          [](const RobotModel& self, nb::handle generator) {
            if (!nb::hasattr(generator, "integers")) {
              throw nb::type_error(
                  "random_configuration needs a generator like np.random.default_rng(seed=0)");
            }
            const auto seed = nb::cast<std::uint32_t>(
                nb::int_(generator.attr("integers")(std::uint64_t{1} << 32U)));
            std::mt19937 engine(seed);
            return self.RandomConfiguration(engine);
          },
          "generator"_a,
          nb::sig("def random_configuration(self, generator: numpy.random.Generator) -> "
                  "numpy.typing.NDArray[numpy.float64]"),
          "A random configuration, uniformly distributed between the position limits and over all "
          "orientations::\n\n"
          "    generator = np.random.default_rng(seed=0)\n"
          "    q = model.random_configuration(generator)\n\n"
          "The range is one turn wide if a limit is missing, and it is ``[-pi, pi]`` without "
          "limits.");
}

// ---------------------------------------------------------------------------------------------
// Creation of models
// ---------------------------------------------------------------------------------------------

void AddRobotBuilder(nb::module_& m) {
  nb::class_<RobotBuilder>(m, "RobotBuilder",
                           R"(Assembles a ``RobotModel`` link by link.

The links can be added in any order. The model sorts them depth first, and the children of a link
keep the order in which they were added::

    hinge = axode.Joint.revolute([1, 0, 0])
    rod = axode.Inertia.from_center_of_mass(1.0, [0, 0, -0.5], moments)
    end = axode.make_pose([0, 0, -1])  # of a rod
    builder = axode.RobotBuilder("double pendulum")
    builder.add_link("upper", joint=hinge, inertia=rod)
    builder.add_link("lower", parent="upper", joint=hinge, placement=end, inertia=rod)
    builder.add_frame("tip", "lower", end)
    model = builder.build()

All functions raise ``ModelError`` if the description does not make sense.)")
      .def(nb::init<std::string, std::string>(), "name"_a, "context"_a = "",
           "Args:\n"
           "    name: Of the robot.\n"
           "    context: What precedes the messages of all errors, for example ``\"arm.xml: \"``.")
      .def(
          "add_link",
          [](RobotBuilder& self, std::string name, std::string parent, const Joint& joint,
             const std::optional<Isometry3d>& placement, const Inertia& inertia,
             std::string joint_name, std::vector<DofLimits> limits,
             const std::optional<Mimic>& mimic) -> RobotBuilder& {
            return self.AddLink({.name = std::move(name),
                                 .parent = std::move(parent),
                                 .joint = joint,
                                 .placement = placement.value_or(Isometry3d::Identity()),
                                 .inertia = inertia,
                                 .joint_name = std::move(joint_name),
                                 .limits = std::move(limits),
                                 .mimic = mimic.value_or(Mimic())});
          },
          "name"_a, nb::kw_only(), "parent"_a = std::string(kWorldName), "joint"_a = Joint(),
          "placement"_a = nb::none(), "inertia"_a = Inertia(), "joint_name"_a = "",
          "limits"_a = nb::list(), "mimic"_a = nb::none(),
          // Names in default values need their module, or the type hints would import "Joint"
          nb::sig("def add_link(self, name: str, *, parent: str = 'world', joint: Joint = "
                  "axode._axode.Joint.fixed(), placement: numpy.typing.ArrayLike | None = None, "
                  "inertia: Inertia = Inertia(), joint_name: str = '', limits: "
                  "collections.abc.Sequence[DofLimits] = [], mimic: Mimic | None = None) -> "
                  "RobotBuilder"),
          nb::rv_policy::none,
          R"(Adds a body, and the joint that connects it to its parent. Returns the builder.

The names of all links and frames have to be different, and so have those of all joints.

Args:
    name: Of the link.
    parent: Name of the link that carries it, or ``"world"``.
    joint: Fixed by default.
    placement: Pose in the parent if the joint is in its neutral configuration, for example
        ``axode.make_pose([0, 0, 0.3])``.
    inertia: With respect to the frame of the link. There is no mass by default.
    joint_name: By default, the name of the link followed by ``_joint``.
    limits: One for every degree of freedom, or none at all. A joint that follows another one has
        none; give those of the other one.
    mimic: Makes the joint follow another one. Both of them must have one degree of freedom.)")
      .def("add_frame", &RobotBuilder::AddFrame, "name"_a, "link"_a, "offset"_a,
           nb::rv_policy::none,
           "Adds a frame that is fixed to a link or to the world, for example a tool. Returns the "
           "builder.")
      .def("set_gravity", &RobotBuilder::SetGravity, "acceleration"_a, nb::rv_policy::none,
           "Sets the gravitational acceleration along the axes of the world, which is "
           "``(0, 0, -9.81)`` by default. Returns the builder.")
      .def(
          "build", [](const RobotBuilder& self) { return self.Build(); },
          "The model. Every link has to be connected to the world, directly or by other links.");
}

void AddModelOperations(nb::module_& m) {
  m.def(
      "merge_fixed_joints", &MergeFixedJoints, "model"_a,
      "The same robot with fewer bodies: every body that is fixed to another one becomes a part "
      "of it.\n\n"
      "The degrees of freedom stay the same, and so do all names: a body that disappears leaves a "
      "frame with its name behind. Bodies that are fixed to the world are kept.");
  m.def(
      "lock_joints",
      [](const RobotModel& model, const std::vector<BodyId>& bodies, const VectorXd& q) {
        return LockJoints(model, bodies, q);
      },
      "model"_a, "bodies"_a, "q"_a,
      "The same robot after the joints that move the given bodies have been blocked in the "
      "configuration ``q`` of the whole robot.\n\n"
      "Joints that follow a blocked one, or that it follows, are blocked as well.");
  m.def(
      "with_inertial_parameters",
      [](const RobotModel& model, const VectorXd& parameters) {
        return WithInertialParameters(model, parameters);
      },
      "model"_a, "parameters"_a,
      "The same robot with other inertias, given as in ``RobotModel.inertial_parameters``.\n\n"
      "Calculations keep the model with which they were made, so the new one needs its own "
      "``Kinematics`` and so on.");
  m.def("reroot", &Reroot, "model"_a, "new_root"_a,
        "The same robot, described by a tree that grows from another body.\n\n"
        "This reverses the joints between the old and the new root. Their coordinates keep their "
        "signs, but the degrees of freedom get other numbers, and the coordinates of a reversed "
        "joint with several degrees of freedom appear in the opposite order. For spherical and "
        "free joints, the inverse motion has other coordinates.\n\n"
        "The joint between the robot and the world now moves the new root. In the neutral "
        "configuration, all bodies are at the same places as before.");
  m.def(
      "attach",
      [](const RobotModel& base, const FrameArgument& mount, const RobotModel& attachment,
         const std::string& prefix) { return Attach(base, mount.In(base), attachment, prefix); },
      "base"_a, "mount"_a, "attachment"_a, "prefix"_a = "",
      R"(A robot with another one attached to it, for example an arm with a gripper.

Everything that is connected to the world in ``attachment`` is connected to the frame ``mount`` of
``base`` instead. The names of the attachment are preceded by ``prefix``. Raises ``ModelError`` if
they are still the same as names of the base.

The gravity is that of the base. So this is also the way to change the gravity of a robot, or to
mount it somewhere else, for example on a wall::

    moon = axode.RobotBuilder("moon").set_gravity([0, 0, -1.62]).build()
    robot = axode.attach(moon, axode.Frame(axode.BodyId.WORLD, pose_of_the_robot), model))");
  m.def("to_graphviz", &ToGraphviz, "model"_a,
        "Description of the tree of bodies in the language DOT of Graphviz. The command ``dot "
        "-Tsvg robot.dot > robot.svg`` turns it into a drawing.");
}

}  // namespace

void AddModels(nb::module_& m) {
  nb::exception<ModelError>(m, "ModelError", PyExc_RuntimeError).attr("__doc__") =
      "The description of a robot does not make sense.";
  AddJoint(m);
  AddInertia(m);
  AddBody(m);
  AddRobotModel(m);
  AddRobotBuilder(m);
  AddModelOperations(m);
}

}  // namespace axode::python
