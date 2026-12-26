/// @file
/// Checks of the arguments that all control laws for tasks have in common.
#ifndef AXODE_CONTROL_SRC_REQUIRE_SAME_TASK_H_
#define AXODE_CONTROL_SRC_REQUIRE_SAME_TASK_H_

#include <axode/spatial/internal/require.h>

#include <Eigen/Core>

namespace axode::internal {

/// Throws `std::invalid_argument` unless all torques are finite. NaN in any argument ends up here.
inline void RequireFinite(const Eigen::VectorXd& torques) {
  Require(torques.allFinite(),
          "an argument of the control law contains a number that is infinite or NaN");
}

/// Throws `std::invalid_argument` if the torques `Jᵀ F` do not have the effect of the force `F`,
/// which is `J̄ᵀ Jᵀ F`.
///
/// It is easy to compute the dynamics with the Jacobian of a frame instead of the one of its task,
/// which has the same size. The last argument is a workspace with the size of the force.
inline void RequireSameTask(const Eigen::MatrixXd& jacobian_inverse,
                            const Eigen::MatrixXd& jacobian, const Eigen::VectorXd& torques,
                            const Eigen::VectorXd& force, Eigen::VectorXd& effect) {
  RequireFinite(torques);
  effect.noalias() = jacobian_inverse.transpose() * torques;
  effect -= force;
  // The rows of a task can have different units, so compare the torques of both forces. Rounding
  // errors are much smaller than this tolerance
  double squared_difference = 0.0;
  for (Eigen::Index i = 0; i < jacobian.cols(); ++i) {
    const double difference = jacobian.col(i).dot(effect);
    squared_difference += difference * difference;
  }
  Require(
      squared_difference <= 1e-4 * torques.squaredNorm(),
      "the TaskDynamics belong to another Jacobian than the one of the TrackingTask, or the mass "
      "matrix is almost singular");
}

}  // namespace axode::internal

#endif  // AXODE_CONTROL_SRC_REQUIRE_SAME_TASK_H_
