#include <axode/robot/inertia.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/moving_inertia.h>
#include <axode/robot/robot_model.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstddef>
#include <span>

namespace axode::internal {

template <int kOrder>
MovingInertia<kOrder>::MovingInertia(const KinematicsView<kOrder>& kinematics, const Body& body)
    : size_(kinematics.pose(body.id), body.inertia) {
  const Inertia inertia = MapInertia(kinematics.pose(body.id), body.inertia);
  mass_ = inertia.mass();
  first_moment_[0] = inertia.first_moment();
  rotational_inertia_[0] = inertia.rotational_inertia();
  for (int k = 0; k < kOrder; ++k) {
    Eigen::Vector3d h_rate = mass_ * Linear(kinematics.twist(body.id, k));
    Eigen::Matrix3d half_i_rate = Eigen::Matrix3d::Zero();  // the other half is its transpose
    Eigen::Vector3d l = Eigen::Vector3d::Zero();
    for (int j = 0; j <= k; ++j) {
      const Eigen::Vector3d v = Linear(kinematics.twist(body.id, j));
      const Eigen::Vector3d w = Angular(kinematics.twist(body.id, j));
      const Eigen::Vector3d& h = first_moment_[k - j];
      const Eigen::Matrix3d& i = rotational_inertia_[k - j];
      h_rate += w.cross(h);
      for (int col = 0; col < 3; ++col) half_i_rate.col(col) += w.cross(i.col(col));
      half_i_rate.noalias() -= h * v.transpose();
      half_i_rate.diagonal().array() += h.dot(v);
      l += h.cross(v) + i * w;
    }
    first_moment_[k + 1] = h_rate / (k + 1);
    rotational_inertia_[k + 1] = (half_i_rate + half_i_rate.transpose()) / (k + 1);
    angular_momentum_[k] = l;
  }
}

template <int kOrder>
void ComputeSubtrees(const KinematicsView<kOrder>& kinematics, const RobotModel& model,
                     BodyArray<MovingInertia<kOrder>>& subtrees) {
  const std::span<const Body> bodies = model.bodies();
  subtrees[BodyId::kWorld] = {};
  for (const Body& body : bodies.subspan(1)) {
    subtrees[body.id] = MovingInertia<kOrder>(kinematics, body);
  }
  for (std::size_t i = bodies.size() - 1; i > 0; --i) {
    subtrees[bodies[i].parent] += subtrees[bodies[i].id];
  }
}

// NOLINTBEGIN(bugprone-macro-parentheses): declarations cannot be in parentheses
#define AXODE_INSTANTIATE(kOrder)                                                 \
  template class MovingInertia<kOrder>;                                           \
  template void ComputeSubtrees(const KinematicsView<kOrder>&, const RobotModel&, \
                                BodyArray<MovingInertia<kOrder>>&)
// NOLINTEND(bugprone-macro-parentheses)

AXODE_INSTANTIATE(0);
AXODE_INSTANTIATE(1);
AXODE_INSTANTIATE(2);
AXODE_INSTANTIATE(3);
AXODE_INSTANTIATE(4);

#undef AXODE_INSTANTIATE

}  // namespace axode::internal
