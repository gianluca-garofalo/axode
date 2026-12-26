/// @file
/// Import of robot models from URDF files.
#ifndef AXODE_URDF_URDF_H_
#define AXODE_URDF_URDF_H_

#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_model.h>

#include <Eigen/Core>

#include <filesystem>
#include <string>
#include <string_view>

namespace axode {

/// What a URDF file does not say, or what a program may want to be different.
struct UrdfOptions {
  /// The joint between the world and the root link, for example `Joint::Free()` for a robot that
  /// can move around. A root link with the name `world` is the world itself. It needs no joint, and
  /// its inertia does not matter.
  Joint root_joint = {};
  /// Whether links that are fixed to each other become a single body, see `MergeFixedJoints`. The
  /// names of all links stay available as frames.
  bool merge_fixed_joints = true;
  /// Whether to throw `ModelError` if no real body can have the inertia of a link, see
  /// `Inertia::IsPhysicallyConsistent`. Links without mass and links that cannot move are exempt.
  /// Files from CAD programs often contain such inertias.
  bool require_physical_inertias = false;
  /// Whether to ignore the element `<mimic>`, so that a joint moves independently of the one that
  /// it should follow. The robot then has more degrees of freedom.
  bool ignore_mimic = false;
};

namespace internal {

/// The text of a file. Throws `ModelError` if it cannot be read.
[[nodiscard]] std::string ReadFile(const std::filesystem::path& file);
/// The name of a file in UTF-8, for messages. On Windows, `path::string` throws an exception if a
/// character does not exist in the language of the system.
[[nodiscard]] std::string NameOf(const std::filesystem::path& file);
/// `source` is what the messages call the text.
[[nodiscard]] RobotModel ReadUrdf(std::string_view xml, std::string source,
                                  const UrdfOptions& options);

}  // namespace internal

/// The robot that is described by a text in the Unified Robot Description Format, version 1.0 to
/// 1.2.
///
/// The model contains all links with their inertias, all joints with their limits, and the names of
/// both. The joint between the world and the root link gets the name `root_joint`. The type
/// `planar` leaves open what the coordinates mean; they are the ones of `Joint::Planar`.
///
/// The joints of a link are numbered in the order of the file, each one followed by all joints
/// behind it. Other programs may sort them by name, so use the names to exchange configurations.
///
/// Joints for which the file gives no `<limit>` have none, and those of the type `continuous` never
/// have position limits. If there is a `<limit>` that does not mention `lower` or `upper`, these
/// are zero, as the format says. Zeros count as well, although many files from CAD programs contain
/// `effort="0"` and `velocity="0"` only because nobody has chosen these limits.
///
/// A joint with the element `<mimic>` follows another one and has no degree of freedom of its own,
/// see `Body`. Its `<limit>` is ignored: in most files, it is only a copy of the one of the other
/// joint, no matter what the multiplier is.
///
/// Shapes, materials, transmissions, and the damping and friction of joints are ignored, and so are
/// extensions of the format. An unknown name that is similar to a known one, such as `<inertail>`
/// or `<limits>`, counts as a mistake and not as an extension. The exception is an attribute next
/// to the right one, for example `iyx` if there is also `ixy`. An instruction for the program
/// xacro, such as `<xacro:include>`, is a mistake as well, because parts of the robot would be
/// missing. So is an element such as `<inertial>` or `<axis>` that the same link or joint contains
/// twice, and an `<inertial>` outside of a link.
///
/// Throws `ModelError` if the text does not describe a robot. The message contains the number of
/// the line with the mistake.
[[nodiscard]] EIGEN_ALWAYS_INLINE RobotModel ParseUrdf(std::string_view xml,
                                                       const UrdfOptions& options = {}) {
  internal::CheckBinaryCompatibility();
  return internal::ReadUrdf(xml, "URDF", options);
}

/// The same for a file. Throws `ModelError` if it cannot be read.
///
/// @code
/// const RobotModel arm = LoadUrdf("arm.urdf");
/// const RobotModel humanoid = LoadUrdf("humanoid.urdf", {.root_joint = Joint::Free()});
/// @endcode
[[nodiscard]] EIGEN_ALWAYS_INLINE RobotModel LoadUrdf(const std::filesystem::path& file,
                                                      const UrdfOptions& options = {}) {
  internal::CheckBinaryCompatibility();
  return internal::ReadUrdf(internal::ReadFile(file), internal::NameOf(file), options);
}

}  // namespace axode

#endif  // AXODE_URDF_URDF_H_
