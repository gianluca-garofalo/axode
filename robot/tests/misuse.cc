// Mistakes that must not compile, one per section. The comment after the name of a section is a
// regular expression for the message of the compiler.
#include <axode/robot/centroidal_dynamics.h>
#include <axode/robot/configuration.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/external_wrench.h>
#include <axode/robot/forward_dynamics.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/inverse_dynamics.h>
#include <axode/robot/jacobian_partials.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/linearization.h>
#include <axode/robot/regressor.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>

#include <Eigen/Core>

namespace axode {

using overdot::VectorX;

const RobotModel kModel;
const Eigen::VectorXd kPlain;
const VectorX<1> kKnownRate;
Eigen::VectorXd plain_result;
VectorX<1> result;

// --- Description of the motion ------------------------------------------------------------------

#ifdef PLAIN_CONFIGURATION  // a plain configuration does not tell how it changes: use Update.q, v.
void Function() { Kinematics<1>(kModel).Update(kPlain); }
#endif

#ifdef CONFIGURATION_WITH_TOO_FEW_DERIVATIVES  // the configuration knows too few time derivatives
void Function() { Kinematics<2>(kModel).Update(kKnownRate); }
#endif

#ifdef VELOCITY_THAT_IS_NOT_NEEDED  // the velocity is not needed: use Update.q.
void Function() { Kinematics<0>(kModel).Update(kPlain, kPlain); }
#endif

#ifdef TWO_VELOCITIES  // the velocity already tells how the configuration changes
void Function() { Kinematics<1>(kModel).Update(kKnownRate, kPlain); }
#endif

#ifdef PLAIN_VELOCITY  // a plain velocity does not tell how it changes: use Update.q, v, a., or
void Function() { Kinematics<2>(kModel).Update(kPlain, kPlain); }
#endif

#ifdef ACCELERATION_THAT_IS_NOT_NEEDED  // the acceleration is not needed: use Update.q, v.
void Function() { Kinematics<1>(kModel).Update(kPlain, kPlain, kPlain); }
#endif

#ifdef PLAIN_ACCELERATION  // a plain acceleration does not tell how it changes: use
void Function() { Kinematics<3>(kModel).Update(kPlain, kPlain, kPlain); }
#endif

#ifdef VELOCITY_THAT_KNOWS_ITS_RATE_BESIDES_AN_ACCELERATION  // needs plain vectors
void Function() { Kinematics<2>(kModel).Update(kPlain, kKnownRate, kPlain); }
#endif

#ifdef VELOCITY_WITH_TOO_FEW_DERIVATIVES  // the velocity knows too few time derivatives
void Function() { Kinematics<3>(kModel).Update(kPlain, kKnownRate); }
#endif

#ifdef VELOCITY_OF_KINEMATICS_WITHOUT_DERIVATIVES  // does not know the velocity: use Kinematics<1>
const auto& kResult = Kinematics<0>(kModel).velocity();
#endif

#ifdef INVERSE_DYNAMICS_OF_A_PLAIN_CONFIGURATION  // use Update.q, v, a.. Zeros .* torques of gravity
void Function() { InverseDynamics(kModel).Update(kPlain); }
#endif

#ifdef INVERSE_DYNAMICS_WITHOUT_AN_ACCELERATION  // use Update.q, v, a.. Zeros .* torques of gravity
void Function() { InverseDynamics(kModel).Update(kPlain, kPlain); }
#endif

// --- Functions for configurations ---------------------------------------------------------------

#ifdef VELOCITY_OF_A_PLAIN_CONFIGURATION  // say what is known about the derivatives of a plain
void Function() { Velocity(kModel, kPlain, plain_result); }
#endif

#ifdef RATE_OF_THE_VELOCITY_FROM_THE_FIRST_DERIVATIVE  // too few time derivatives
void Function() { Velocity(kModel, kKnownRate, result); }
#endif

#ifdef CONFIGURATION_FROM_A_PLAIN_VELOCITY  // say what is known about the derivatives of a plain
void Function() {
  VectorX<2> two_derivatives;
  ConfigurationFromVelocity(kModel, kPlain, kPlain, two_derivatives);
}
#endif

#ifdef CONFIGURATION_FROM_VELOCITY_WITHOUT_DERIVATIVES  // available with one to four
void Function() { ConfigurationFromVelocity(kModel, kPlain, kPlain, plain_result); }
#endif

#ifdef RATE_OF_POSITIONS_WITHOUT_A_VELOCITY  // the kinematics know too few time derivatives
void Function() { DofPositions(Kinematics<0>(kModel), result); }
#endif

#ifdef PLAIN_DESIRED_CONFIGURATION  // say what is known about the derivatives of a plain number
void Function() { ConfigurationError<0>(kModel).Update(Kinematics<0>(kModel), kPlain); }
#endif

#ifdef DESIRED_CONFIGURATION_WITHOUT_ITS_ACCELERATION  // has to know its velocity, that is, one
void Function() { ConfigurationError<1>(kModel).Update(Kinematics<1>(kModel), kKnownRate); }
#endif

#ifdef CONFIGURATION_ERROR  // the kinematics know too few time derivatives
void Function() { ConfigurationError<1>(kModel).Update(Kinematics<0>(kModel), VectorX<2>()); }
#endif

#ifdef CONFIGURATION_ERROR_WITH_TOO_MANY_DERIVATIVES  // available with up to four time derivatives
const ConfigurationError<5> kResult(kModel);
#endif

// --- Kinematics with too few derivatives --------------------------------------------------------

#ifdef FRAME_MOTION  // needs the kinematics with at least kOrder time derivatives
void Function() { FrameMotion<1>(kModel, "world").Update(Kinematics<0>(kModel)); }
#endif

#ifdef DYNAMIC_MATRICES  // the kinematics have to know the velocity, that is, one time derivative
void Function() { DynamicMatrices<1>(kModel).Update(Kinematics<1>(kModel)); }
#endif

#ifdef CENTROIDAL_DYNAMICS  // needs the kinematics with at least kOrder time derivatives
void Function() { CentroidalDynamics<1>(kModel).Update(Kinematics<0>(kModel)); }
#endif

#ifdef EXTERNAL_WRENCH  // needs the kinematics with at least kOrder time derivatives
void Function() {
  const Vector6<overdot::Number<1>> wrench = Vector6<overdot::Number<1>>::Zero();
  AddExternalWrench(Kinematics<0>(kModel), BodyId::kWorld, wrench, result);
}
#endif

#ifdef FORWARD_DYNAMICS  // needs the kinematics with at least kOrder time derivatives
void Function() { ForwardDynamics(kModel).Update(Kinematics<0>(kModel), kPlain); }
#endif

#ifdef LINEARIZATION  // needs the kinematics with at least kOrder time derivatives
void Function() { Linearization(kModel).Update(Kinematics<1>(kModel)); }
#endif

#ifdef REGRESSOR  // needs the kinematics with at least kOrder time derivatives
void Function() { Regressor(kModel).UpdateGravity(Kinematics<0>(kModel)); }
#endif

// --- More derivatives than available ------------------------------------------------------------

#ifdef KINEMATICS_WITH_TOO_MANY_DERIVATIVES  // available with up to four time derivatives
const Kinematics<5> kResult(kModel);
#endif

#ifdef DYNAMIC_MATRICES_WITH_TOO_MANY_DERIVATIVES  // available with up to three time derivatives
const DynamicMatrices<4> kResult(kModel);
#endif

#ifdef INVERSE_DYNAMICS_WITH_TOO_MANY_DERIVATIVES  // available with up to three time derivatives
const InverseDynamics<4> kResult(kModel);
#endif

}  // namespace axode
