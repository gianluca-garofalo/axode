// Mistakes that must not compile, one per section. The comment after the name of a section is a
// regular expression for the message of the compiler.
#include <axode/control/capsule.h>
#include <axode/control/collision_avoidance.h>
#include <axode/control/elastic_joints.h>
#include <axode/control/energy_control.h>
#include <axode/control/linear_constraints.h>
#include <axode/control/potential.h>
#include <axode/control/tracking_control.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/spatial/pose.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>

namespace axode {

const Pose<double> kPlainPose = Pose<double>::Identity();
const Eigen::Vector3d kPlainPoint = Eigen::Vector3d::Zero();
const Eigen::MatrixXd kGain = Eigen::MatrixXd::Identity(3, 3);
const Eigen::VectorXd kVelocity = Eigen::VectorXd::Zero(7);
const MovingFrame<2> kFrame(7);
const TaskDynamics<1> kDynamics(3, 7);
TrackingTask<2> task(6, 7);
BodyDistance<2> distance(7);
LinearConstraints<1> constraints(3, 3);

#ifdef PLAIN_DESIRED_POSITION  // say what is known about the derivatives of a plain .* use Constant
void Function() { TrackPoint(kFrame, kPlainPoint, task); }
#endif

#ifdef PLAIN_DESIRED_POSE  // the plain pose does not tell how it moves: use overdot::Constant
void Function() { TrackPose(kFrame, kPlainPose, task); }
#endif

#ifdef PLAIN_DESIRED_ROTATION  // say what is known about the derivatives of a plain .* use Constant
void Function() { TrackOrientation(kFrame, kPlainPose.linear(), task); }
#endif

#ifdef DESIRED_MOTION_WITH_TOO_FEW_DERIVATIVES  // the desired motion has to know one time derivative more
void Function() {
  TrackPoint(kFrame, overdot::WithDerivatives(kPlainPoint, kPlainPoint, kPlainPoint), task);
}
#endif

#ifdef FRAME_WITH_TOO_FEW_DERIVATIVES  // an argument knows too few time derivatives
void Function() { TrackPose(MovingFrame<1>(7), overdot::Constant(kPlainPose), task); }
#endif

#ifdef TASK_WITHOUT_ACCELERATION  // the control laws need the acceleration of the reference
void Function() { PdPlus(3, 7).Update(kDynamics, TrackingTask<0>(3, 7), kVelocity, kGain, kGain); }
#endif

#ifdef DYNAMICS_WITH_TOO_FEW_DERIVATIVES  // the TaskDynamics know too few time derivatives
void Function() {
  PdPlus<2>(3, 7).Update(kDynamics, TrackingTask<3>(3, 7), kVelocity, kGain, kGain);
}
#endif

#ifdef TOO_MANY_DERIVATIVES  // PdPlus is available with up to three time derivatives
const PdPlus<4> kControl(3, 7);
#endif

#ifdef PLAIN_POSE_OF_AN_OBSTACLE  // the plain pose does not tell how it moves: use overdot::Constant
void Function() { ComputeDistance(kFrame, Capsule(), kPlainPose, Capsule(), distance); }
#endif

#ifdef OBSTACLE_WITHOUT_VELOCITY  // the pose of the obstacle has to know one time derivative more
void Function() { ComputeDistance(kFrame, Capsule(), kFrame.pose, Capsule(), distance); }
#endif

#ifdef PLAIN_MATRIX_OF_CONSTRAINTS  // say what is known about the derivatives of a plain .* use Constant
void Function() { KeepAtRest(kGain, constraints); }
#endif

#ifdef CONSTRAINTS_WITH_TOO_FEW_DERIVATIVES  // the constraints have to know one time derivative more
void Function() { Differentiate(constraints, kPlainPoint, 1.0, 0, constraints); }
#endif

#ifdef TOO_MANY_DERIVATIVES_OF_CONSTRAINTS  // LinearConstraints are available with up to four time
const LinearConstraints<5> kConstraints(3, 7);
#endif

#ifdef TOO_MANY_DERIVATIVES_OF_A_REGULATION  // TaskRegulation is available with up to three time
const TaskRegulation<4> kRegulation(3, 7);
#endif

#ifdef TOO_MANY_DERIVATIVES_OF_AN_ENERGY_CONTROL  // EnergyControl is available with up to three time
const EnergyControl<4> kEnergyControl(3, 7);
#endif

#ifdef POTENTIAL_WITH_TOO_FEW_DERIVATIVES  // the Potential knows too few time derivatives
void Function() {
  EnergyControl<1>(3, 7).Update(kDynamics, TrackingTask<2>(3, 7), kVelocity, kGain, kGain,
                                EquationOfMotion<1>(7), Potential<0>(7), {});
}
#endif

#ifdef SPRING_WITH_TOO_FEW_DERIVATIVES  // say what is known about the derivatives of a plain
void Function(Potential<2>& potential) { AddSpring(kPlainPoint, kGain, kGain, potential); }
#endif

}  // namespace axode
