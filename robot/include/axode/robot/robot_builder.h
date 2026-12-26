/// @file
/// Robot models that are described in the source code.
#ifndef AXODE_ROBOT_ROBOT_BUILDER_H_
#define AXODE_ROBOT_ROBOT_BUILDER_H_

#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/robot/inertia.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>

#include <Eigen/Core>

#include <string>
#include <unordered_set>
#include <vector>

namespace axode {

/// A body, and how it is connected to its parent.
///
/// Every field except for the name has a default value. Those that are given have to appear in this
/// order.
struct Link {
  std::string name;
  std::string parent = std::string(kWorldName);
  /// Fixed by default.
  Joint joint = {};
  /// Pose in the parent if the joint is in its neutral configuration, for example
  /// `Pose<double>(Eigen::Translation3d(0.0, 0.0, 0.3))`.
  Pose<double> placement = Pose<double>::Identity();
  /// With respect to the frame of the link. There is no mass by default.
  Inertia inertia = {};
  /// By default, the name of the link followed by `_joint`.
  std::string joint_name = {};
  /// One for every degree of freedom, or none at all. A joint that follows another one has none;
  /// give those of the other one.
  std::vector<DofLimits> limits = {};
  /// Makes the joint follow another one, for example
  /// `{.joint = "left_finger", .multiplier = -1.0}`. Both of them must have one degree of freedom.
  /// The other one may follow a third one in turn.
  Mimic mimic = {};
};

/// Assembles a `RobotModel` link by link.
///
/// The links can be added in any order. The model sorts them depth first, and the children of a
/// link keep the order in which they were added.
///
/// @code
/// const Joint hinge = Joint::Revolute(Eigen::Vector3d::UnitX());
/// const auto rod = Inertia::FromCenterOfMass(1.0, {0.0, 0.0, -0.5}, moments);
/// const Pose<double> end(Eigen::Translation3d(0.0, 0.0, -1.0));  // of a rod
/// const RobotModel pendulum =
///     RobotBuilder("double pendulum")
///         .AddLink({.name = "upper", .joint = hinge, .inertia = rod})
///         .AddLink({.name = "lower",
///                   .parent = "upper",
///                   .joint = hinge,
///                   .placement = end,
///                   .inertia = rod})
///         .AddFrame("tip", "lower", end)
///         .Build();
/// @endcode
///
/// All functions throw `ModelError` if the description does not make sense.
class RobotBuilder {
 public:
  /// @param name     of the robot
  /// @param context  what precedes the messages of all errors, for example `"arm.xml: "`
  explicit RobotBuilder(std::string name, std::string context = {});

  /// The names of all links and frames have to be different, and so have those of all joints. The
  /// inertia has to be finite and symmetric, with a mass that is not negative.
  RobotBuilder& AddLink(Link link);
  /// A frame that is fixed to a link or to the world, for example `tool`.
  RobotBuilder& AddFrame(std::string name, std::string link, const Pose<double>& offset);
  /// Gravitational acceleration along the axes of the world, by default `(0, 0, -9.81)`.
  RobotBuilder& SetGravity(const Eigen::Vector3d& acceleration);

  /// The model. Every link has to be connected to the world, directly or by other links.
  [[nodiscard]] EIGEN_ALWAYS_INLINE RobotModel Build() const {
    internal::CheckBinaryCompatibility();
    return Assemble();
  }

 private:
  struct NamedFrame {
    std::string name;
    std::string link;
    Pose<double> offset;
  };

  class TreeAssembler;

  void CheckName(const std::string& name) const;
  [[nodiscard]] RobotModel Assemble() const;

  std::string name_;
  std::string context_;
  std::vector<Link> links_;
  std::vector<NamedFrame> frames_;
  std::unordered_set<std::string> names_ = {std::string(kWorldName)};
  std::unordered_set<std::string> joint_names_;
  Eigen::Vector3d gravity_;
};

}  // namespace axode

#endif  // AXODE_ROBOT_ROBOT_BUILDER_H_
