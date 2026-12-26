#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/moving_inertia.h>
#include <axode/robot/internal/screw_tree.h>
#include <axode/robot/joint.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/linearization.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstddef>
#include <utility>

namespace axode {

using Eigen::Matrix3d;
using Eigen::MatrixXd;
using Eigen::Vector3d;
using internal::Angular;
using internal::Linear;

Linearization::Linearization(RobotModel model)
    : model_(std::move(model)),
      velocity_(Eigen::VectorXd::Zero(model_.nv())),
      subtrees_(model_),
      variations_(static_cast<std::size_t>(internal::ScrewTree(model_).size())),
      // Entries for degrees of freedom on different branches stay zero
      mass_matrix_(MatrixXd::Zero(model_.nv(), model_.nv())),
      damping_matrix_(mass_matrix_),
      stiffness_matrix_(mass_matrix_),
      rounding_errors_(Eigen::VectorXd::Zero(model_.nv())) {
  Update(Kinematics<2>(model_));
}

// Let S be a screw with the number h, and V₀ and A₀ the twist and the acceleration of what precedes
// it. If the coordinate of h changes by one unit, everything behind it is moved rigidly.
// In addition, the twists V of these bodies change by Ψ = V₀ × S, and their accelerations by
// Ψ × V + A₀ × S + V₀ × Ψ. The rigid motion does not change the torque of a joint that moves along.
// With the inertia B of the subtree that is moved by both j and h, the wrench F that it needs, and
// the matrix K of `DynamicMatrices`:
//
//     ∂τⱼ/∂vₕ = Sⱼᵀ (B (Ṡ + Ψ) + 2 K S)
//     ∂τⱼ/∂qₕ = Sⱼᵀ (B (S × γ + A₀ × S + V₀ × Ψ) + 2 K Ψ)  [+ Sⱼᵀ (S × F) if h does not move j]
//
// If several screws share a degree of freedom, their rows and columns are added up.
void Linearization::Compute(const internal::KinematicsView<2>& kinematics) {
  internal::ComputeSubtrees(kinematics, model_, subtrees_);
  ComputeVariations(kinematics);
  const internal::ScrewTree tree(model_);
  tree.Prepare(mass_matrix_);
  tree.Prepare(damping_matrix_);
  tree.Prepare(stiffness_matrix_);
  tree.Prepare(rounding_errors_);

  for (int j = tree.size() - 1; j >= 0; --j) {
    const int dof_j = tree[j].dof;
    const internal::MovingInertia<2>& inertia = subtrees_[tree[j].body];
    const Variation& variation = variations_[static_cast<std::size_t>(j)];
    const Vector3d p = inertia.LinearMomentum(0);
    const Vector3d& l = inertia.angular_momentum(0);
    const Matrix3d& inertia_rate = inertia.rotational_inertia(1);

    const auto twice_k_times = [&](const Vector6<double>& x) {
      Vector6<double> result;
      Linear(result) = 2.0 * Angular(x).cross(p);
      Angular(result) = inertia_rate * Angular(x) - l.cross(Angular(x));
      return result;
    };
    const Vector6<double> force = inertia.Multiply(0, variation.screw);
    const Vector6<double> damping =
        inertia.Multiply(0, variation.acceleration_by_velocity) + twice_k_times(variation.screw);
    const Vector6<double> stiffness = inertia.Multiply(0, variation.acceleration_by_position) +
                                      twice_k_times(variation.twist_by_position);
    const Vector3d transposed =  // 2 Kᵀ S, whose linear part is zero
        2.0 * p.cross(Linear(variation.screw)) + inertia_rate * Angular(variation.screw) +
        l.cross(Angular(variation.screw));
    Vector6<double> wrench;
    Linear(wrench) = inertia.LinearMomentum(1) - inertia.mass() * model_.gravity();
    Angular(wrench) = inertia.angular_momentum(1) - inertia.first_moment(0).cross(model_.gravity());
    const Vector6<double> turned = CrossForce(variation.screw, wrench);

    for (int i = j; i >= 0; i = tree[i].parent) {
      const int dof_i = tree[i].dof;
      const Variation& other = variations_[static_cast<std::size_t>(i)];
      const double m = other.screw.dot(force);
      double k_ij = other.screw.dot(stiffness);
      if (!tree.Moves(j, i)) k_ij += other.screw.dot(turned);
      tree.Add(m, mass_matrix_(dof_i, dof_j));
      tree.Add(other.screw.dot(damping), damping_matrix_(dof_i, dof_j));
      tree.Add(k_ij, stiffness_matrix_(dof_i, dof_j));
      if (i == j) continue;
      tree.Add(m, mass_matrix_(dof_j, dof_i));
      tree.Add(force.dot(other.acceleration_by_velocity) + transposed.dot(Angular(other.screw)),
               damping_matrix_(dof_j, dof_i));
      tree.Add(force.dot(other.acceleration_by_position) +
                   transposed.dot(Angular(other.twist_by_position)),
               stiffness_matrix_(dof_j, dof_i));
    }
    // The error of the sum of n² terms is not larger than n times that of the ones on the diagonal
    const int num_steps = tree.size() * tree.MaxNumSharing();
    tree.Add(inertia.size().RoundingError(variation.screw, num_steps), rounding_errors_[dof_j]);
  }

  // Without inertia, the whole row is zero
  for (int j = 0; j < model_.nv(); ++j) {
    if (mass_matrix_(j, j) > rounding_errors_[j]) continue;
    mass_matrix_.row(j).setZero();
    mass_matrix_.col(j).setZero();
  }
}

void Linearization::ComputeVariations(const internal::KinematicsView<2>& kinematics) {
  const internal::ScrewTree tree(model_);
  for (const Body& body : model_.bodies().subspan(1)) {
    Vector6<double> twist = kinematics.twist(body.parent, 0);
    Vector6<double> acceleration = kinematics.twist(body.parent, 1);
    for (int h = tree.First(body); h <= tree.Last(body.id); ++h) {
      const Vector6<double> screw = kinematics.screws(0).col(h);
      const Vector6<double> screw_rate = kinematics.screws(1).col(h);
      Variation& variation = variations_[static_cast<std::size_t>(h)];
      variation.screw = screw;
      variation.twist_by_position = CrossMotion(twist, screw);
      variation.acceleration_by_velocity = screw_rate + variation.twist_by_position;
      variation.acceleration_by_position =
          CrossMotion(acceleration, screw) + CrossMotion(twist, variation.twist_by_position);
      Linear(variation.acceleration_by_position) += Angular(screw).cross(model_.gravity());
      if (body.joint.type() == Joint::Type::kScrews) {  // the next one comes after this one
        const double v = velocity_[0][tree[h].dof];
        const double a = velocity_[1][tree[h].dof];
        twist += screw * v;
        acceleration += screw * a + screw_rate * v;
      }
    }
  }
}

StateSpace::StateSpace(Eigen::Index nv)
    : mass_matrix_(nv),
      solution_(nv, nv),
      state_matrix_(MatrixXd::Zero(2 * nv, 2 * nv)),
      input_matrix_(MatrixXd::Zero(2 * nv, nv)) {}

void StateSpace::Update(const Linearization& linearization) {
  const Eigen::Index n = solution_.rows();
  internal::Require(linearization.model().nv() == n,
                    "StateSpace: the robot has another number of degrees of freedom");
  internal::Require(mass_matrix_.Compute(linearization.mass_matrix()),
                    "StateSpace: the mass matrix is not positive definite");
  state_matrix_.leftCols(n).setZero();
  state_matrix_.topRightCorner(n, n).setIdentity();
  const auto solve = [&](const auto& right) {
    solution_ = right;
    mass_matrix_.SolveLower(solution_);
    mass_matrix_.SolveUpper(solution_);
  };
  solve(-linearization.stiffness_matrix());
  state_matrix_.bottomLeftCorner(n, n) = solution_;
  solve(-linearization.damping_matrix());
  state_matrix_.bottomRightCorner(n, n) = solution_;
  solve(MatrixXd::Identity(n, n));
  input_matrix_.bottomRows(n) = solution_;

  // The deviation of a spherical or a free joint is given along the axes of the child, which turn
  const Eigen::VectorXd& velocity = linearization.velocity_[0];
  for (const Body& body : linearization.model().bodies()) {
    const int i = body.v_index;
    if (body.joint.type() == Joint::Type::kFree) {
      state_matrix_.block<6, 6>(i, i) = -CrossMotionMatrix(velocity.segment<6>(i));
    } else if (body.joint.type() == Joint::Type::kSpherical) {
      state_matrix_.block<3, 3>(i, i) = -Skew(velocity.segment<3>(i));
    }
  }
}

}  // namespace axode
