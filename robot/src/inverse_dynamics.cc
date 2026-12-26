#include <axode/mechanics/types.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/inverse_dynamics.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace axode {

namespace {

/// The cross product. The first vector is parallel to the z-axis if `kAlongZ` is true.
template <bool kAlongZ>
Eigen::Vector3d Cross(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
  if constexpr (kAlongZ) {
    return {-a[2] * b[1], a[2] * b[0], 0.0};
  } else {
    return a.cross(b);
  }
}

}  // namespace

template <int kOrder>
InverseDynamics<kOrder>::InverseDynamics(RobotModel model)
    : state_(std::move(model), "InverseDynamics"),
      segments_(MakeSegments(state_.model())),
      torques_(state_.model().nv()) {
  Compute();
}

template <int kOrder>
auto InverseDynamics<kOrder>::MakeSegments(const RobotModel& model) -> std::vector<Segment> {
  std::vector<Segment> segments(1);
  Segment& world = segments.front();
  for (int k = 0; k <= kTwistOrder; ++k) {
    world.linear[k].setZero();
    world.angular[k].setZero();
  }
  // Instead of being pulled down, the robot may as well stand on a floor that accelerates upwards
  world.linear[1] = -model.gravity();

  // The segment that a body belongs to, and the pose of the body in the frame of the segment
  internal::BodyArray<std::size_t> segment_of(model, 0);
  internal::BodyArray<Pose<double>> pose_in_segment(model, Pose<double>::Identity());
  for (const Body& body : model.bodies().subspan(1)) {
    std::size_t last = segment_of[body.parent];
    Pose<double> pose = pose_in_segment[body.parent] * body.placement;
    if (body.joint.type() == Joint::Type::kScrews) {
      for (int i = 0; i < body.joint.nv(); ++i) {
        const Vector6<double> twist = body.joint.Twists().col(i);
        const Eigen::Vector3d v = twist.head<3>();
        const Eigen::Vector3d w = twist.tail<3>();
        // The z-axis of the frame is the axis of the screw, unless it is so far away that positions
        // with respect to it would lose their digits
        constexpr double kFarAway = 1e3;
        Pose<double> frame = Pose<double>::Identity();
        const bool is_translation = w.isZero(0.0);
        const bool is_along_z = is_translation || w.cross(v).norm() < kFarAway * w.squaredNorm();
        if (is_along_z) {
          const Eigen::Vector3d z = (is_translation ? v : w).normalized();
          const Eigen::Vector3d x = z.unitOrthogonal();
          frame.linear().col(0) = x;
          frame.linear().col(1) = z.cross(x);
          frame.linear().col(2) = z;
          if (!is_translation) frame.translation() = w.cross(v) / w.squaredNorm();
        }
        const Vector6<double> twist_in_frame = MapTwist(frame.inverse(), twist);
        segments.push_back({.parent = last,
                            .placement = pose * frame,
                            .joint = Joint::Screws(twist_in_frame),
                            .q_index = body.q_index + i,
                            .v_index = body.v_index + i,
                            .is_along_z = is_along_z,
                            .slide = twist_in_frame[2],
                            .turn = twist_in_frame[5]});
        last = segments.size() - 1;
        pose = frame.inverse();
      }
    } else if (body.joint.type() != Joint::Type::kFixed) {
      segments.push_back({.parent = last,
                          .placement = pose,
                          .joint = body.joint,
                          .q_index = body.q_index,
                          .v_index = body.v_index});
      last = segments.size() - 1;
      pose.setIdentity();
    }
    segments[last].inertia += MapInertia(pose, body.inertia);
    segment_of[body.id] = last;
    pose_in_segment[body.id] = pose;
  }
  return segments;
}

template <int kOrder>
void InverseDynamics<kOrder>::Compute() {
  torques_.setZero();
  for (std::size_t i = 1; i < segments_.size(); ++i) {
    if (segments_[i].is_along_z) {
      ComputeMotion<true>(segments_[i]);
    } else {
      ComputeMotion<false>(segments_[i]);
    }
  }
  for (std::size_t i = segments_.size() - 1; i > 0; --i) {
    if (segments_[i].is_along_z) {
      ComputeTorques<true>(segments_[i]);
    } else {
      ComputeTorques<false>(segments_[i]);
    }
  }
}

template <int kOrder>
template <bool kAlongZ>
void InverseDynamics<kOrder>::ComputeMotion(Segment& segment) const {
  if constexpr (kAlongZ) {
    const double q = state_.configuration()[segment.q_index];
    const double cosine = std::cos(segment.turn * q);
    const double sine = std::sin(segment.turn * q);
    const auto axes = segment.placement.linear();
    segment.rotation.col(0) = cosine * axes.col(0) + sine * axes.col(1);
    segment.rotation.col(1) = cosine * axes.col(1) - sine * axes.col(0);
    segment.rotation.col(2) = axes.col(2);
    segment.position = segment.placement.translation() + segment.slide * q * axes.col(2);
    for (int k = 0; k <= kTwistOrder; ++k) {
      const double rate = internal::CoefficientOf(state_.velocity()[segment.v_index], k);
      segment.joint_linear[k] = {0.0, 0.0, segment.slide * rate};
      segment.joint_angular[k] = {0.0, 0.0, segment.turn * rate};
    }
  } else {
    const Joint& joint = segment.joint;
    const auto q = state_.configuration().segment(segment.q_index, joint.nq());
    const Pose<double> pose = segment.placement * joint.Transform(q);
    segment.rotation = pose.linear();
    segment.position = pose.translation();
    for (int k = 0; k <= kTwistOrder; ++k) {
      Vector6<double> twist = Vector6<double>::Zero();
      for (int i = 0; i < joint.nv(); ++i) {
        twist += joint.Twists().col(i) *
                 internal::CoefficientOf(state_.velocity()[segment.v_index + i], k);
      }
      segment.joint_linear[k] = twist.head<3>();
      segment.joint_angular[k] = twist.tail<3>();
    }
  }

  // The twist of the parent as it is seen from the segment. Let Yⱼ = [vⱼ; ωⱼ] be the j-th
  // derivative of the twist, divided by j!. The segment moves with the twist V of the joint, so
  // what it sees of Yⱼ changes at the rate (j + 1) Yⱼ₊₁ - V × Yⱼ.
  const Segment& parent = segments_[segment.parent];
  internal::Taylor<Vectors<kTwistOrder>, kTwistOrder> v;  // v[k][j] is the coefficient k of vⱼ
  internal::Taylor<Vectors<kTwistOrder>, kTwistOrder> w;
  for (int j = 0; j <= kTwistOrder; ++j) {
    v[0][j] = segment.rotation.transpose() *
              (parent.linear[j] + parent.angular[j].cross(segment.position));
    w[0][j] = segment.rotation.transpose() * parent.angular[j];
  }
  for (int k = 0; k < kTwistOrder; ++k) {
    for (int j = 0; j + k < kTwistOrder; ++j) {
      Eigen::Vector3d v_rate = (j + 1) * v[k][j + 1];
      Eigen::Vector3d w_rate = (j + 1) * w[k][j + 1];
      for (int i = 0; i <= k; ++i) {
        v_rate -= Cross<kAlongZ>(segment.joint_angular[i], v[k - i][j]) +
                  Cross<kAlongZ>(segment.joint_linear[i], w[k - i][j]);
        w_rate -= Cross<kAlongZ>(segment.joint_angular[i], w[k - i][j]);
      }
      v[k + 1][j] = v_rate / (k + 1);
      w[k + 1][j] = w_rate / (k + 1);
    }
  }
  for (int k = 0; k <= kTwistOrder; ++k) {
    segment.linear[k] = v[k][0];
    segment.angular[k] = w[k][0];
  }

  // The wrench is the rate of change of the momentum [p; l], ṗ + ω × p and l̇ + ω × l + v × p
  Vectors<kTwistOrder> p;
  Vectors<kTwistOrder> l;
  const Eigen::Vector3d& h = segment.inertia.first_moment();
  for (int k = 0; k <= kTwistOrder; ++k) {
    segment.linear[k] += segment.joint_linear[k];
    segment.angular[k] += segment.joint_angular[k];
    p[k] = segment.inertia.mass() * segment.linear[k] - h.cross(segment.angular[k]);
    l[k] = h.cross(segment.linear[k]) + segment.inertia.rotational_inertia() * segment.angular[k];
  }
  for (int k = 0; k <= kOrder; ++k) {
    Eigen::Vector3d force = (k + 1) * p[k + 1];
    Eigen::Vector3d moment = (k + 1) * l[k + 1];
    for (int i = 0; i <= k; ++i) {
      force += segment.angular[i].cross(p[k - i]);
      moment += segment.angular[i].cross(l[k - i]) + segment.linear[i].cross(p[k - i]);
    }
    segment.force[k] = force;
    segment.moment[k] = moment;
  }
}

template <int kOrder>
template <bool kAlongZ>
void InverseDynamics<kOrder>::ComputeTorques(Segment& segment) {
  Vectors<kOrder>& f = segment.force;
  Vectors<kOrder>& n = segment.moment;
  // The torques are added up, because joints that follow each other share a degree of freedom
  if constexpr (kAlongZ) {
    NumberWith<kOrder> torque;
    for (int k = 0; k <= kOrder; ++k) {
      internal::SetCoefficient(torque, k, segment.slide * f[k][2] + segment.turn * n[k][2]);
    }
    torques_[segment.v_index] += torque;
  } else {
    for (int i = 0; i < segment.joint.nv(); ++i) {
      const Vector6<double> twist = segment.joint.Twists().col(i);
      NumberWith<kOrder> torque;
      for (int k = 0; k <= kOrder; ++k) {
        internal::SetCoefficient(torque, k, twist.head<3>().dot(f[k]) + twist.tail<3>().dot(n[k]));
      }
      torques_[segment.v_index + i] += torque;
    }
  }
  if (segment.parent == 0) return;

  // The wrench as it is seen from the parent. Its j-th derivative, divided by j!, is the one of
  // what the segment sees: each time, the wrench W is replaced by its rate of change Ẇ + V ×* W,
  // divided by j + 1.
  Segment& parent = segments_[segment.parent];
  for (int j = 0; j <= kOrder; ++j) {
    const Eigen::Vector3d force = segment.rotation * f[0];
    parent.force[j] += force;
    parent.moment[j] += segment.rotation * n[0] + segment.position.cross(force);
    Vectors<kOrder> next_f;
    Vectors<kOrder> next_n;
    for (int k = 0; k < kOrder - j; ++k) {
      Eigen::Vector3d f_rate = (k + 1) * f[k + 1];
      Eigen::Vector3d n_rate = (k + 1) * n[k + 1];
      for (int i = 0; i <= k; ++i) {
        f_rate += Cross<kAlongZ>(segment.joint_angular[i], f[k - i]);
        n_rate += Cross<kAlongZ>(segment.joint_angular[i], n[k - i]) +
                  Cross<kAlongZ>(segment.joint_linear[i], f[k - i]);
      }
      next_f[k] = f_rate / (j + 1);
      next_n[k] = n_rate / (j + 1);
    }
    for (int k = 0; k < kOrder - j; ++k) {
      f[k] = next_f[k];
      n[k] = next_n[k];
    }
  }
}

template class InverseDynamics<0>;
template class InverseDynamics<1>;
template class InverseDynamics<2>;
template class InverseDynamics<3>;

}  // namespace axode
