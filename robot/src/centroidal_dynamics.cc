#include <axode/mechanics/types.h>
#include <axode/robot/centroidal_dynamics.h>
#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/moving_inertia.h>
#include <axode/robot/internal/screw_tree.h>
#include <axode/robot/kinematics.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <utility>

namespace axode {

template <int kOrder>
CentroidalDynamics<kOrder>::CentroidalDynamics(RobotModel model)
    : model_(std::move(model)), subtrees_(model_) {
  for (auto& matrix : momentum_matrix_) matrix.resize(6, internal::ScrewTree(model_).size());
  Update(Kinematics<kOrder>(model_));
}

template <int kOrder>
void CentroidalDynamics<kOrder>::Compute(const internal::KinematicsView<kOrder>& kinematics) {
  origin_ = kinematics.origin();
  internal::ComputeSubtrees(kinematics, model_, subtrees_);
  const internal::ScrewTree tree(model_);
  for (int j = 0; j < tree.size(); ++j) {
    const internal::MovingInertia<kOrder>& inertia = subtrees_[tree[j].body];
    for (int k = 0; k <= kOrder; ++k) {
      Vector6<double> momentum = inertia.Multiply(0, kinematics.screws(k).col(j));
      for (int i = 1; i <= k; ++i) {
        momentum += inertia.Multiply(i, kinematics.screws(k - i).col(j));
      }
      momentum_matrix_[k].col(j) = momentum;
    }
  }
}

template <int kOrder>
void CentroidalDynamics<kOrder>::RequireMass() const {
  internal::Require(mass() > 0.0, "CentroidalDynamics: a robot without mass has no center of mass");
}

template <int kOrder>
Eigen::Vector3<NumberWith<kOrder>> CentroidalDynamics<kOrder>::CenterOfMass() const {
  RequireMass();
  Eigen::Vector3<NumberWith<kOrder>> position;
  for (int k = 0; k <= kOrder; ++k) {
    Eigen::Vector3d coefficient = whole().first_moment(k) / mass();
    if (k == 0) coefficient += origin_;
    internal::SetCoefficients(position, k, coefficient);
  }
  return position;
}

template <int kOrder>
void CentroidalDynamics<kOrder>::CenterOfMassJacobian(Eigen::Ref<MatrixWith<kOrder>> result) const {
  RequireMass();
  internal::RequireSize(result, 3, model_.nv(), "CenterOfMassJacobian: the result");
  result.setZero();
  const internal::ScrewTree tree(model_);
  for (int j = 0; j < tree.size(); ++j) {
    Eigen::Vector3<NumberWith<kOrder>> velocity;
    for (int k = 0; k <= kOrder; ++k) {
      internal::SetCoefficients(velocity, k, internal::Linear(momentum_matrix_[k].col(j)) / mass());
    }
    result.col(tree[j].dof) += velocity;
  }
}

template <int kOrder>
void CentroidalDynamics<kOrder>::CentroidalMomentumMatrix(
    Eigen::Ref<MatrixWith<kOrder>> result) const {
  RequireMass();
  internal::Taylor<Eigen::Vector3d, kOrder> center;
  for (int k = 0; k <= kOrder; ++k) center[k] = whole().first_moment(k) / mass();
  MomentumMatrixAbout(center, result);
}

template <int kOrder>
void CentroidalDynamics<kOrder>::SpatialMomentumMatrix(
    Eigen::Ref<MatrixWith<kOrder>> result) const {
  internal::Taylor<Eigen::Vector3d, kOrder> origin_of_the_world(Eigen::Vector3d::Zero());
  origin_of_the_world[0] = -origin_;
  MomentumMatrixAbout(origin_of_the_world, result);
}

template <int kOrder>
void CentroidalDynamics<kOrder>::MomentumMatrixAbout(
    const internal::Taylor<Eigen::Vector3d, kOrder>& point,
    Eigen::Ref<MatrixWith<kOrder>> result) const {
  using internal::Angular;
  using internal::Linear;
  internal::RequireSize(result, 6, model_.nv(), "CentroidalDynamics: the momentum matrix");
  result.setZero();
  const internal::ScrewTree tree(model_);
  for (int j = 0; j < tree.size(); ++j) {
    Vector6<NumberWith<kOrder>> column;
    for (int k = 0; k <= kOrder; ++k) {
      Vector6<double> momentum = momentum_matrix_[k].col(j);
      for (int i = 0; i <= k; ++i) {
        Angular(momentum) -= point[i].cross(Linear(momentum_matrix_[k - i].col(j)));
      }
      internal::SetCoefficients(column, k, momentum);
    }
    result.col(tree[j].dof) += column;
  }
}

template <int kOrder>
NumberWith<kOrder> CentroidalDynamics<kOrder>::PotentialEnergy() const {
  Eigen::Vector<NumberWith<kOrder>, 1> energy;
  for (int k = 0; k <= kOrder; ++k) {
    Eigen::Vector3d moment = whole().first_moment(k);
    if (k == 0) moment += mass() * origin_;
    internal::SetCoefficients(energy, k, -model_.gravity().transpose() * moment);
  }
  return energy[0];
}

template class CentroidalDynamics<0>;
template class CentroidalDynamics<1>;
template class CentroidalDynamics<2>;
template class CentroidalDynamics<3>;
template class CentroidalDynamics<4>;

}  // namespace axode
