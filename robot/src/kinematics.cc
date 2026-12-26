#include "robot/src/working_pose.h"

#include <axode/mechanics/types.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/screw_motion.h>
#include <axode/robot/internal/screw_tree.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <span>
#include <utility>

namespace axode {

template <int kOrder>
Kinematics<kOrder>::Kinematics(RobotModel model)
    : state_(std::move(model), "Kinematics"), poses_(state_.model(), Pose<double>::Identity()) {
  for (auto& twists : twists_) twists = {state_.model(), Vector6<double>::Zero()};
  const int num_screws = internal::ScrewTree(state_.model()).size();
  for (auto& screws : screws_) screws.resize(6, num_screws);
  Compute();
}

template <int kOrder>
void Kinematics<kOrder>::Compute() {
  using Eigen::Vector3d;
  using internal::Angular;
  using internal::Linear;
  using Twist = internal::Taylor<Vector6<double>, kOrder - 1>;

  // A screw S moves with the twist V of the body it is fixed to: Ṡ = V × S
  const internal::ScrewTree tree(model());
  const auto advance_screw = [&](int s, const Twist& twist, int k) {
    Vector3d linear = Vector3d::Zero();
    Vector3d angular = Vector3d::Zero();
    for (int i = 0; i <= k; ++i) {
      const auto screw = screws_[k - i].col(s);
      linear += Angular(twist[i]).cross(Linear(screw)) + Linear(twist[i]).cross(Angular(screw));
      angular += Angular(twist[i]).cross(Angular(screw));
    }
    Linear(screws_[k + 1].col(s)) = linear / (k + 1);
    Angular(screws_[k + 1].col(s)) = angular / (k + 1);
  };
  // It contributes S v to the twist of the bodies behind it
  const auto add_velocity = [&](int s, Twist& twist, int k) {
    const auto& velocity = state_.velocity()[tree[s].dof];
    for (int i = 0; i <= k; ++i) {
      const double v = internal::CoefficientOf(velocity, k - i);
      Linear(twist[k]) += v * Linear(screws_[i].col(s));
      Angular(twist[k]) += v * Angular(screws_[i].col(s));
    }
  };

  const Eigen::VectorXd& q = configuration();
  const std::span<const Body> bodies = model().bodies();
  if (bodies.size() > 1) {
    const Body& first = bodies[1];
    const auto q_first = q.segment(first.q_index, first.joint.nq());
    origin_ = first.placement * first.joint.Transform(q_first).translation();
  }
  poses_[BodyId::kWorld] = Pose<double>(Eigen::Translation3d(-origin_));

  for (const Body& body : bodies.subspan(1)) {
    const Matrix6X<double>& twists_in_body = body.joint.Twists();
    Pose<double> pose = poses_[body.parent] * body.placement;
    Twist twist;
    for (int k = 0; k < kOrder; ++k) twist[k] = twists_[k][body.parent];

    const int begin = tree.First(body);
    if (body.joint.type() == Joint::Type::kScrews) {
      // Every screw is fixed to the frame before it
      for (int i = 0; i < body.joint.nv(); ++i) {
        const Vector6<double> screw = MapTwist(pose, twists_in_body.col(i));
        Linear(screws_[0].col(begin + i)) = Linear(screw);
        Angular(screws_[0].col(begin + i)) = Angular(screw);
        for (int k = 0; k < kOrder; ++k) advance_screw(begin + i, twist, k);
        for (int k = 0; k < kOrder; ++k) add_velocity(begin + i, twist, k);
        pose = pose * internal::ScrewMotion(twists_in_body.col(i), q[body.q_index + i]);
      }
    } else if (body.joint.type() != Joint::Type::kFixed) {
      // All of them are fixed to the body itself, so its twist and the screws have to take turns
      const int end = begin + body.joint.nv();
      pose = pose * body.joint.Transform(q.segment(body.q_index, body.joint.nq()));
      screws_[0].middleCols(begin, body.joint.nv()).noalias() = Adjoint(pose) * twists_in_body;
      for (int k = 0; k < kOrder; ++k) {
        for (int s = begin; s < end; ++s) add_velocity(s, twist, k);
        for (int s = begin; s < end; ++s) advance_screw(s, twist, k);
      }
    }

    poses_[body.id] = pose;
    for (int k = 0; k < kOrder; ++k) twists_[k][body.id] = twist[k];
  }
}

template <int kOrder>
PoseWith<kOrder> Kinematics<kOrder>::PoseOf(const Frame& frame, const Frame& reference) const {
  const internal::KinematicsView<kOrder> view(*this, model());
  return internal::WorkingPose<kOrder>(view, model(), reference)
      .Relative(internal::WorkingPose<kOrder>(view, model(), frame));
}

template class Kinematics<0>;
template class Kinematics<1>;
template class Kinematics<2>;
template class Kinematics<3>;
template class Kinematics<4>;

}  // namespace axode
