/// @file
/// Robot models that are made from other ones.
#ifndef AXODE_ROBOT_MODEL_OPERATIONS_H_
#define AXODE_ROBOT_MODEL_OPERATIONS_H_

#include <axode/robot/robot_model.h>

#include <Eigen/Core>

#include <string>
#include <vector>

namespace axode {

/// The same robot with fewer bodies: every body that is fixed to another one becomes a part of it.
///
/// The degrees of freedom stay the same, and so do all names: a body that disappears leaves a frame
/// with its name behind. Bodies that are fixed to the world are kept.
[[nodiscard]] RobotModel MergeFixedJoints(const RobotModel& model);

/// The same robot after the joints that move the given bodies have been blocked in the
/// configuration `q` of the whole robot, for example to obtain a single arm of a humanoid robot.
/// Joints that follow a blocked one, or that it follows, are blocked as well.
[[nodiscard]] RobotModel LockJoints(const RobotModel& model, const std::vector<BodyId>& bodies,
                                    const Eigen::Ref<const Eigen::VectorXd>& q);

/// The same robot with other inertias, given as in `RobotModel::InertialParameters`.
[[nodiscard]] RobotModel WithInertialParameters(
    const RobotModel& model, const Eigen::Ref<const Eigen::VectorXd>& parameters);

/// The same robot, described by a tree that grows from another body.
///
/// This reverses the joints between the old and the new root. Their coordinates keep their signs,
/// but the degrees of freedom get other numbers, and the coordinates of a reversed joint with
/// several degrees of freedom appear in the opposite order. For spherical and free joints, the
/// inverse motion has other coordinates.
///
/// The joint between the robot and the world now moves the new root. In the neutral configuration,
/// all bodies are at the same places as before, and this joint has the same axes.
[[nodiscard]] RobotModel Reroot(const RobotModel& model, BodyId new_root);

/// A robot with another one attached to it, for example an arm with a gripper.
///
/// Everything that is connected to the world in `attachment` is connected to the frame `mount` of
/// `base` instead. The names of the attachment are preceded by `prefix`. Throws `ModelError` if
/// they are still the same as names of the base.
[[nodiscard]] RobotModel Attach(const RobotModel& base, const Frame& mount,
                                const RobotModel& attachment, const std::string& prefix = {});

}  // namespace axode

#endif  // AXODE_ROBOT_MODEL_OPERATIONS_H_
