#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <overdot/matrix.h>
#include <overdot/number.h>
#include <overdot/order.h>
#include <overdot/transform.h>

#include <Eigen/Core>

namespace axode {

using Eigen::Index;
using ConstantPose = Pose<overdot::Number<overdot::kConstant>>;

namespace {

/// The parts of the velocity of a frame that belong to one velocity of the system.
template <int kOrder>
struct Velocities {
  explicit Velocities(const MovingFrame<kOrder>& frame, Index column)
      : linear(frame.jacobian.col(column).template head<3>()),
        angular(frame.jacobian.col(column).template tail<3>()) {}

  Eigen::Vector3<NumberWith<kOrder>> linear;
  Eigen::Vector3<NumberWith<kOrder>> angular;
};

template <int kOrder>
void RequireSameSystem(const MovingFrame<kOrder>& frame, const MovingFrame<kOrder>& other) {
  internal::Require(frame.jacobian.cols() == other.jacobian.cols(),
                    "MovingFrame: the frames belong to different systems, or the Jacobian of the "
                    "result has a wrong size");
}

}  // namespace

template <int kOrder>
void BodyJacobian(const MovingFrame<kOrder>& frame,
                  Eigen::Ref<MatrixWith<kOrder>, 0, Eigen::OuterStride<>> result) {
  internal::RequireSize(result, 6, frame.jacobian.cols(), "BodyJacobian: the result");
  const Eigen::Matrix3<NumberWith<kOrder>> to_body = frame.pose.linear().transpose();
  for (Index j = 0; j < result.cols(); ++j) {
    const Velocities<kOrder> velocity(frame, j);
    result.col(j).template head<3>().noalias() = to_body * velocity.linear;
    result.col(j).template tail<3>().noalias() = to_body * velocity.angular;
  }
}

template <int kOrder>
void Compose(const MovingFrame<kOrder>& ab, const MovingFrame<kOrder>& bc,
             MovingFrame<kOrder>& ac) {
  RequireSameSystem(ab, bc);
  RequireSameSystem(ab, ac);
  const Eigen::Matrix3<NumberWith<kOrder>> rotation = ab.pose.linear();
  const Eigen::Vector3<NumberWith<kOrder>> lever = rotation * bc.pose.translation();
  for (Index j = 0; j < ac.jacobian.cols(); ++j) {
    const Velocities<kOrder> first(ab, j);
    const Velocities<kOrder> second(bc, j);
    ac.jacobian.col(j).template head<3>() =
        first.linear + first.angular.cross(lever) + rotation * second.linear;
    ac.jacobian.col(j).template tail<3>() = first.angular + rotation * second.angular;
  }
  ac.pose = Compose(ab.pose, bc.pose);
}

template <int kOrder>
void Compose(const MovingFrame<kOrder>& ab, const ConstantPose& bc, MovingFrame<kOrder>& ac) {
  RequireSameSystem(ab, ac);
  const PoseWith<kOrder> pose = internal::WithOrder<kOrder>(bc);
  const Eigen::Vector3<NumberWith<kOrder>> lever = ab.pose.linear() * pose.translation();
  for (Index j = 0; j < ac.jacobian.cols(); ++j) {
    const Velocities<kOrder> velocity(ab, j);
    ac.jacobian.col(j).template head<3>() = velocity.linear + velocity.angular.cross(lever);
    ac.jacobian.col(j).template tail<3>() = velocity.angular;
  }
  ac.pose = Compose(ab.pose, pose);
}

template <int kOrder>
void Compose(const ConstantPose& ab, const MovingFrame<kOrder>& bc, MovingFrame<kOrder>& ac) {
  RequireSameSystem(bc, ac);
  const PoseWith<kOrder> pose = internal::WithOrder<kOrder>(ab);
  const Eigen::Matrix3<NumberWith<kOrder>> rotation = pose.linear();
  for (Index j = 0; j < ac.jacobian.cols(); ++j) {
    const Velocities<kOrder> velocity(bc, j);
    ac.jacobian.col(j).template head<3>().noalias() = rotation * velocity.linear;
    ac.jacobian.col(j).template tail<3>().noalias() = rotation * velocity.angular;
  }
  ac.pose = Compose(pose, bc.pose);
}

template <int kOrder>
void Inverse(const MovingFrame<kOrder>& ab, MovingFrame<kOrder>& ba) {
  RequireSameSystem(ab, ba);
  const Eigen::Matrix3<NumberWith<kOrder>> minus_rotation = -ab.pose.linear().transpose();
  const Eigen::Vector3<NumberWith<kOrder>> translation = ab.pose.translation();
  for (Index j = 0; j < ba.jacobian.cols(); ++j) {
    const Velocities<kOrder> velocity(ab, j);
    const Eigen::Vector3<NumberWith<kOrder>> linear =
        velocity.linear + translation.cross(velocity.angular);
    ba.jacobian.col(j).template head<3>().noalias() = minus_rotation * linear;
    ba.jacobian.col(j).template tail<3>().noalias() = minus_rotation * velocity.angular;
  }
  ba.pose = ab.pose.inverse();
}

#define AXODE_INSTANTIATE(kOrder)                                                               \
  template void BodyJacobian(const MovingFrame<kOrder>&,                                        \
                             Eigen::Ref<MatrixWith<kOrder>, 0, Eigen::OuterStride<>>);          \
  template void Compose(const MovingFrame<kOrder>&, const MovingFrame<kOrder>&,                 \
                        MovingFrame<kOrder>&);                                                  \
  template void Compose(const MovingFrame<kOrder>&, const ConstantPose&, MovingFrame<kOrder>&); \
  template void Compose(const ConstantPose&, const MovingFrame<kOrder>&, MovingFrame<kOrder>&); \
  template void Inverse(const MovingFrame<kOrder>&, MovingFrame<kOrder>&)

AXODE_INSTANTIATE(0);
AXODE_INSTANTIATE(1);
AXODE_INSTANTIATE(2);
AXODE_INSTANTIATE(3);
AXODE_INSTANTIATE(4);

#undef AXODE_INSTANTIATE

}  // namespace axode
