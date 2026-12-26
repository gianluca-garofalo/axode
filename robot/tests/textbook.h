/// @file
/// Mechanics of robots as in a textbook: slow, but simple, and for any type of numbers.
///
/// It serves as a reference for the algorithms of the library, which find the same results in a
/// different way. The time derivatives of the reference come from Cauchy's integral formula, which
/// evaluates it at complex times. That is why nothing here uses `dot` and `cross` of Eigen for the
/// numbers that change: they take the conjugate of complex ones.
#ifndef AXODE_ROBOT_TESTS_TEXTBOOK_H_
#define AXODE_ROBOT_TESTS_TEXTBOOK_H_

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/internal/as_numbers.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/types.h>
#include <axode/robot/dynamic_matrices.h>
#include <axode/robot/inertia.h>
#include <axode/robot/internal/robot_state.h>
#include <axode/robot/joint.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>
#include <cstddef>
#include <vector>

namespace axode::textbook {

/// The exponential `exp(ξ q)` for a twist `ξ` that does not change, equation (2.36) in R. M.
/// Murray, Z. Li and S. S. Sastry, "A Mathematical Introduction to Robotic Manipulation", 1994.
template <typename Scalar>
[[nodiscard]] Pose<Scalar> ScrewMotion(const Vector6<double>& twist, const Scalar& q) {
  using std::cos;
  using std::sin;
  const double rate = twist.tail<3>().norm();
  Pose<Scalar> pose;
  pose.setIdentity();
  if (rate == 0.0) {
    pose.translation() = twist.head<3>().cast<Scalar>() * q;
    return pose;
  }
  const Scalar angle = rate * q;
  const Eigen::Vector3d v = twist.head<3>() / rate;
  const Eigen::Vector3d w = twist.tail<3>() / rate;
  const Eigen::Matrix3<Scalar> s = Skew(w).cast<Scalar>();
  const Eigen::Matrix3<Scalar> turn = s * sin(angle) + s * s * (Scalar(1.0) - cos(angle));
  pose.linear() += turn;
  pose.translation() = (w * w.dot(v)).cast<Scalar>() * angle - turn * w.cross(v).cast<Scalar>();
  return pose;
}

/// Rotation matrix of the quaternion `[w; x; y; z]`, which can have any length.
template <typename Scalar>
[[nodiscard]] Eigen::Matrix3<Scalar> RotationMatrix(const Eigen::Vector4<Scalar>& q) {
  const Scalar w = q[0];
  const Eigen::Vector3<Scalar> v = q.template tail<3>();
  const Eigen::Matrix3<Scalar> twice = Skew(v) * (w + w) + Skew(v) * Skew(v) * Scalar(2.0);
  return Eigen::Matrix3<Scalar>::Identity() +
         twice / (w * w + v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

/// Kinematics of all bodies.
template <typename Scalar>
struct Kinematics {
  /// For the configuration `q`. In addition, every degree of freedom may be displaced by an entry
  /// of `displacement`, which is needed for partial derivatives.
  Kinematics(const RobotModel& robot, const Eigen::VectorX<Scalar>& q,
             const Eigen::VectorX<Scalar>& displacement)
      : model(robot) {
    // One for each column of `Twists()`. Several of them have the same `dof` if joints follow
    // others
    struct MovingScrew {
      BodyId body;
      Vector6<double> twist;
      int dof;
      Pose<Scalar> pose;  // of the frame that the screw is fixed to
    };
    std::vector<MovingScrew> screws;
    for (const Body& body : model.bodies()) {
      const auto parent = static_cast<std::size_t>(body.parent.number());
      const Matrix6X<double>& twists = body.joint.Twists();
      Pose<Scalar> pose = body.placement.template cast<Scalar>();
      if (body.id != BodyId::kWorld) pose = poses[parent] * pose;
      if (body.joint.type() == Joint::Type::kScrews) {
        for (int i = 0; i < body.joint.nv(); ++i) {
          screws.push_back({body.id, twists.col(i), body.v_index + i, pose});
          pose = pose * ScrewMotion<Scalar>(twists.col(i),
                                            q[body.q_index + i] + displacement[body.v_index + i]);
        }
      } else if (body.joint.type() != Joint::Type::kFixed) {
        Pose<Scalar> motion;
        motion.setIdentity();
        motion.linear() =
            RotationMatrix<Scalar>(q.segment(body.q_index, body.joint.nq()).template tail<4>());
        if (body.joint.type() == Joint::Type::kFree) {
          motion.translation() = q.template segment<3>(body.q_index);
        } else {  // the center keeps its place
          const Eigen::Vector3<Scalar> center =
              Unskew(twists.topLeftCorner<3, 3>()).template cast<Scalar>();
          motion.translation() = center - motion.linear() * center;
        }
        pose = pose * motion;
        for (int i = 0; i < body.joint.nv(); ++i) {
          screws.push_back({body.id, twists.col(i), body.v_index + i, pose});
          pose = pose * ScrewMotion<Scalar>(twists.col(i), displacement[body.v_index + i]);
        }
      }
      poses.push_back(pose);

      Matrix6X<Scalar> jacobian = Matrix6X<Scalar>::Zero(6, model.nv());
      for (const MovingScrew& screw : screws) {
        if (!model.IsAncestor(screw.body, body.id)) continue;
        jacobian.col(screw.dof) +=
            Adjoint(pose.inverse() * screw.pose) * screw.twist.template cast<Scalar>();
      }
      jacobians.push_back(jacobian);
    }
  }
  Kinematics(const RobotModel& robot, const Eigen::VectorX<Scalar>& q)
      : Kinematics(robot, q, Eigen::VectorX<Scalar>::Zero(robot.nv())) {}

  const RobotModel& model;
  /// Poses of the bodies in the world.
  std::vector<Pose<Scalar>> poses;
  /// The twists of the bodies along their own axes are `J v`.
  std::vector<Matrix6X<Scalar>> jacobians;
};

/// `Σ Jᵀ B J` for the inertias `B` of the bodies.
template <typename Scalar>
[[nodiscard]] Eigen::MatrixX<Scalar> MassMatrix(const Kinematics<Scalar>& kinematics) {
  const RobotModel& model = kinematics.model;
  Eigen::MatrixX<Scalar> mass_matrix = Eigen::MatrixX<Scalar>::Zero(model.nv(), model.nv());
  for (const Body& body : model.bodies()) {
    const Matrix6X<Scalar>& jacobian =
        kinematics.jacobians[static_cast<std::size_t>(body.id.number())];
    const Matrix6<Scalar> inertia = body.inertia.Matrix().template cast<Scalar>();
    mass_matrix += jacobian.transpose() * (inertia * jacobian).eval();
  }
  return mass_matrix;
}

/// `-Σ m γ·c` for the centers of mass `c` of the bodies in the world.
template <typename Scalar>
[[nodiscard]] Scalar PotentialEnergy(const Kinematics<Scalar>& kinematics) {
  Scalar energy(0.0);
  for (const Body& body : kinematics.model.bodies()) {
    const Pose<Scalar>& pose = kinematics.poses[static_cast<std::size_t>(body.id.number())];
    const Eigen::Vector3<Scalar> moment =
        pose.linear() * body.inertia.first_moment().template cast<Scalar>() +
        pose.translation() * Scalar(body.inertia.mass());
    energy -= kinematics.model.gravity().template cast<Scalar>().dot(moment);
  }
  return energy;
}

/// The matrix `Ψ` in the equation of motion `B V̇ + Ψ V = F` of a body with the given inertia and
/// the twist `V` along its own axes.
template <int kOrder>
[[nodiscard]] Matrix6<overdot::Number<kOrder>> CoriolisMatrixOfBody(
    const Inertia& inertia, const Vector6<overdot::Number<kOrder>>& twist,
    CoriolisFactorization factorization) {
  using Matrix = Matrix6<overdot::Number<kOrder>>;
  const auto b = overdot::Constant(inertia.Matrix());
  const Matrix ad = CrossMotionMatrix(twist);
  const Vector6<overdot::Number<kOrder>> momentum = b * twist;
  const Matrix adjoint = b * ad - ad.transpose() * b;
  Matrix momentum_form;
  momentum_form.template topLeftCorner<3, 3>().setZero();
  momentum_form.template topRightCorner<3, 3>() = -Skew(momentum.template head<3>());
  momentum_form.template bottomLeftCorner<3, 3>() = -Skew(momentum.template head<3>());
  momentum_form.template bottomRightCorner<3, 3>() = -Skew(momentum.template tail<3>());
  Matrix result = 0.5 * (adjoint + momentum_form);
  if (factorization == CoriolisFactorization::kAdjoint) result = adjoint;
  if (factorization == CoriolisFactorization::kMomentum) result = momentum_form;
  if (factorization == CoriolisFactorization::kRotational) {
    result.template bottomRightCorner<3, 3>() +=
        0.5 * inertia.rotational_inertia().trace() * Skew(twist.template tail<3>());
  }
  return result;
}

/// The equation of motion of a robot from those of its bodies: `M = Σ Jᵀ B J`,
/// `C = Σ Jᵀ (B J̇ + Ψ J)` and `g = -Σ Jᵀ B [Rᵀ γ; 0]`.
///
/// The configuration knows one derivative more than the matrices.
template <int kMotion>
[[nodiscard]] EquationOfMotion<kMotion - 1> ComputeEquationOfMotion(
    const RobotModel& model, const overdot::VectorX<kMotion>& q,
    CoriolisFactorization factorization = CoriolisFactorization::kChristoffel) {
  constexpr int kOrder = kMotion - 1;
  using Number = overdot::Number<kOrder>;
  const Kinematics<overdot::Number<kMotion>> kinematics(model, q);
  VectorWith<kOrder> plain_or_not(model.nv());
  internal::ComputeVelocity<kOrder>(model, q, plain_or_not);
  const overdot::VectorX<kOrder> v = internal::AsNumbers(plain_or_not);
  const overdot::MatrixX<kOrder> m = overdot::Truncate<kOrder>(MassMatrix(kinematics));
  overdot::MatrixX<kOrder> c = overdot::MatrixX<kOrder>::Zero(model.nv(), model.nv());
  overdot::VectorX<kOrder> g = overdot::VectorX<kOrder>::Zero(model.nv());
  for (const Body& body : model.bodies()) {
    const auto i = static_cast<std::size_t>(body.id.number());
    const auto inertia = overdot::Constant(body.inertia.Matrix());
    const Matrix6X<Number> j = kinematics.jacobians[i].template cast<Number>();
    const Vector6<Number> twist = j * v;
    const Matrix6<Number> psi = CoriolisMatrixOfBody<kOrder>(body.inertia, twist, factorization);
    c += j.transpose() * (inertia * Dt(kinematics.jacobians[i]) + psi * j).eval();

    Vector6<Number> upwards = Vector6<Number>::Zero();
    upwards.template head<3>() =
        -overdot::Truncate<kOrder>(kinematics.poses[i].linear().transpose().eval()) *
        overdot::Constant(model.gravity());
    g += j.transpose() * (inertia * upwards).eval();
  }
  using internal::WithOrder;
  return {WithOrder<kOrder>(m), WithOrder<kOrder>(c), WithOrder<kOrder>(g)};
}

}  // namespace axode::textbook

#endif  // AXODE_ROBOT_TESTS_TEXTBOOK_H_
