// Mistakes that must not compile, one per section. The comment after the name of a section is a
// regular expression for the message of the compiler.
#include <axode/mechanics/constrained_motion.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/status.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/mechanics/velocity_change.h>
#include <axode/spatial/exponential.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>

namespace axode {

using overdot::Number;

const Pose<double> kPlainPose = Pose<double>::Identity();
const Eigen::MatrixXd kPlainJacobian = Eigen::MatrixXd::Identity(6, 6);
const EquationOfMotion<1> kEquation(6);
const MovingFrame<1> kFrame(6);
MovingFrame<1> result(6);

#ifdef PLAIN_JACOBIAN_IN_TASK_DYNAMICS  // say what is known about the derivatives of a plain number
const Status kStatus = TaskDynamics<0>(6, 6).Update(kEquation, kPlainJacobian);
#endif

#ifdef JACOBIAN_WITHOUT_RATE  // the Jacobian has to know its rate of change
const Status kStatus = TaskDynamics<0>(6, 6).Update(kEquation, overdot::ValueOnly(kPlainJacobian));
#endif

#ifdef EQUATION_WITH_TOO_FEW_DERIVATIVES  // the equation of motion knows too few time derivatives
void Function() { TaskDynamics<2>(6, 6).Update(kEquation); }
#endif

#ifdef IGNORED_STATUS                           // nodiscard|unused|warn_unused_result
#pragma GCC diagnostic error "-Wunused-result"  // otherwise, it is only a warning
#pragma GCC diagnostic error "-Wunused-value"   // the same for Clang 20
void Function() { TaskDynamics<0>(6, 6).Update(kEquation, overdot::Constant(kPlainJacobian)); }
#endif

#ifdef TOO_MANY_DERIVATIVES  // TaskDynamics is available with up to three time derivatives
const TaskDynamics<4> kDynamics(6, 6);
#endif

#ifdef PLAIN_CHANGE_OF_VELOCITY  // say what is known about the derivatives of a plain number
void Function() { VelocityChange<0>(6, 6).Update(kEquation, kPlainJacobian); }
#endif

#ifdef CONSTRAINT_WITHOUT_RATE  // say what is known about the derivatives of a plain number
void Function() {
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(6);
  ConstrainedMotion(6, 6).Update(kEquation, zero, zero, kPlainJacobian);
}
#endif

#ifdef PLAIN_JACOBIAN_OF_A_FRAME  // static assertion|no viable|no match|YOU_MIXED_DIFFERENT_NUMERIC_TYPES
void Function() { result.jacobian = kPlainJacobian; }
#endif

#ifdef PLAIN_POSE_NEXT_TO_A_FRAME  // the plain pose does not tell how it moves: use overdot::Constant
void Function() { Compose(kFrame, kPlainPose, result); }
#endif

#ifdef FRAME_NEXT_TO_A_PLAIN_POSE  // the plain pose does not tell how it moves: use overdot::Constant
void Function() { Compose(kPlainPose, kFrame, result); }
#endif

#ifdef PLAIN_POSE_NEXT_TO_A_MOVING_ONE  // the plain pose does not tell how it moves: use overdot::Constant
const auto kResult = Compose(kFrame.pose, kPlainPose);
#endif

#ifdef MOVING_POSE_NEXT_TO_A_PLAIN_ONE  // the plain pose does not tell how it moves: use overdot::Constant
const auto kResult = Compose(kPlainPose, kFrame.pose);
#endif

#ifdef PLAIN_POINT_OF_A_FRAME  // say what is known about the derivatives of a plain number
const auto kResult = MapPoint(kFrame.pose, Eigen::Vector3d(1.0, 2.0, 3.0));
#endif

#ifdef VELOCITY_OF_A_POSE_WITHOUT_RATE  // the time derivative of this matrix is not known
const auto kResult = Velocity(Pose<Number<0>>(Pose<Number<0>>::Identity()));
#endif

#ifdef WRONG_SIZE_OF_A_TWIST  // THIS_METHOD_IS_ONLY_FOR_VECTORS_OF_A_SPECIFIC_SIZE
const auto kResult = MapTwist(kPlainPose, Eigen::Vector3d(1.0, 2.0, 3.0));
#endif

#ifdef EXPONENTIAL_OF_FOUR_NUMBERS  // no matching function|no instance
const auto kResult = Exp(Eigen::Vector4d(1.0, 2.0, 3.0, 4.0));
#endif

}  // namespace axode
