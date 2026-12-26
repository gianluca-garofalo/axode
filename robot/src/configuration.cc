#include <axode/mechanics/internal/taylor.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_pose.h>
#include <axode/mechanics/types.h>
#include <axode/robot/configuration.h>
#include <axode/robot/internal/quaternion.h>
#include <axode/robot/internal/quaternion_motion.h>
#include <axode/robot/internal/robot_state.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/pose_error.h>
#include <axode/spatial/types.h>
#include <overdot/functions.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <utility>

namespace axode {

using Eigen::VectorXd;
using internal::RequireSize;

void ConfigurationRate(const RobotModel& model, const Eigen::Ref<const VectorXd>& q,
                       const Eigen::Ref<const VectorXd>& v, Eigen::Ref<VectorXd> result) {
  RequireSize(q, model.nq(), "ConfigurationRate: the configuration");
  RequireSize(v, model.nv(), "ConfigurationRate: the velocity");
  RequireSize(result, model.nq(), "ConfigurationRate: the result");
  for (const Body& body : model.bodies()) {
    const int nv = body.joint.nv();
    if (!internal::HasQuaternion(body.joint)) {
      result.segment(body.q_index, nv) = v.segment(body.v_index, nv);
      continue;
    }
    internal::Taylor<Vector6<double>, 0> twist(Vector6<double>::Zero());
    twist[0].tail(nv) = v.segment(body.v_index, nv);
    const internal::QuaternionMotion<1> motion(q.segment(body.q_index, nv + 1), twist);
    const int i = body.q_index + nv - 3;  // where the quaternion begins
    // If it is longer than one, its coordinates change faster
    result.segment<4>(i) = q.segment<4>(i).norm() * motion.quaternion(1);
    if (i > body.q_index) result.segment<3>(i - 3) = motion.position(1);
  }
}

template <int kOrder>
ConfigurationError<kOrder>::ConfigurationError(RobotModel model)
    : model_(std::move(model)),
      velocity_(VectorXd::Zero(model_.nv())),
      desired_(VectorXd::Zero(model_.nq())),
      error_(VectorWith<kOrder>::Zero(model_.nv())),
      reference_velocity_(error_) {}

template <int kOrder>
void ConfigurationError<kOrder>::Compute(const VectorXd& configuration) {
  using internal::SetCoefficient;
  for (const Body& body : model_.bodies()) {
    if (internal::HasQuaternion(body.joint)) {
      ComputeQuaternionJoint(body, configuration);
      continue;
    }
    for (int i = 0; i < body.joint.nv(); ++i) {
      const int dof = body.v_index + i;
      const int coordinate = body.q_index + i;
      SetCoefficient(error_[dof], 0, configuration[coordinate] - desired_[0][coordinate]);
      for (int k = 0; k <= kOrder; ++k) {
        SetCoefficient(reference_velocity_[dof], k, (k + 1) * desired_[k + 1][coordinate]);
      }
      for (int k = 1; k <= kOrder; ++k) {
        SetCoefficient(error_[dof], k, velocity_[k - 1][dof] / k - desired_[k][coordinate]);
      }
    }
  }
}

template <int kOrder>
void ConfigurationError<kOrder>::ComputeQuaternionJoint(const Body& body,
                                                        const VectorXd& configuration) {
  const int nq = body.joint.nq();
  const int nv = body.joint.nv();
  internal::Taylor<Vector6<double>, kOrder - 1> twist(Vector6<double>::Zero());
  for (int k = 0; k < kOrder; ++k) twist[k].tail(nv) = velocity_[k].segment(body.v_index, nv);
  const internal::QuaternionMotion<kOrder> motion(configuration.segment(body.q_index, nq), twist);

  Eigen::Matrix<overdot::Number<kOrder + 1>, Eigen::Dynamic, 1, Eigen::ColMajor, 7, 1> coordinates(
      nq);
  for (int k = 0; k <= kOrder + 1; ++k) {
    internal::SetCoefficients(coordinates, k, desired_[k].segment(body.q_index, nq));
  }
  const Pose<overdot::Number<kOrder + 1>> goal = internal::PoseFromCoordinates(coordinates);

  const PoseWith<kOrder> relative =
      Compose(internal::WithOrder<kOrder>(goal).inverse(), motion.ToPose());
  const Vector6<NumberWith<kOrder>> goal_twist = internal::WithOrder<kOrder>(BodyTwist(goal));
  error_.segment(body.v_index, nv) = PoseError(relative).tail(nv);
  reference_velocity_.segment(body.v_index, nv) = MapTwist(relative.inverse(), goal_twist).tail(nv);
}

template class ConfigurationError<0>;
template class ConfigurationError<1>;
template class ConfigurationError<2>;
template class ConfigurationError<3>;
template class ConfigurationError<4>;

}  // namespace axode
