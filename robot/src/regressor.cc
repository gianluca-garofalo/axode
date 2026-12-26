#include <axode/robot/internal/arrays.h>
#include <axode/robot/internal/kinematics_view.h>
#include <axode/robot/internal/screw_tree.h>
#include <axode/robot/regressor.h>
#include <axode/robot/robot_model.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <utility>

namespace axode {

using Eigen::MatrixXd;
using Eigen::Vector3d;
using internal::Angular;
using internal::Linear;

namespace {

/// A wrench or a momentum as a function of the inertial parameters of a body.
using BodyRegressor = Eigen::Matrix<double, 6, 10>;

/// The matrix `L` with `L [Ixx; Iyy; Izz; Ixy; Ixz; Iyz] = I ω`.
Eigen::Matrix<double, 3, 6> InertiaRegressor(const Vector3d& w) {
  Eigen::Matrix<double, 3, 6> l;
  l << w[0], 0.0, 0.0, w[1], w[2], 0.0,  //
      0.0, w[1], 0.0, w[0], 0.0, w[2],   //
      0.0, 0.0, w[2], 0.0, w[0], w[1];
  return l;
}

/// The matrix `A` with `A π = B V` for the inertia `B` of the body.
BodyRegressor MomentumRegressor(const Vector6<double>& twist) {
  BodyRegressor a = BodyRegressor::Zero();
  a.block<3, 1>(0, 0) = Linear(twist);
  a.block<3, 3>(0, 1) = Skew(Angular(twist));
  a.block<3, 3>(3, 1) = -Skew(Linear(twist));
  a.block<3, 6>(3, 4) = InertiaRegressor(Angular(twist));
  return a;
}

/// The matrix `A` with `A π = B V̇ᵣ + ½ (B ad(V) - ad(V)ᵀ B) Vᵣ - ½ ad(Vᵣ)ᵀ B V`, which contains
/// the Christoffel factorization of the Coriolis forces. All twists are given along the axes of the
/// body, and `V̇ᵣ` is the rate of change of the components of `Vᵣ`.
BodyRegressor WrenchRegressor(const Vector6<double>& twist, const Vector6<double>& reference_twist,
                              const Vector6<double>& reference_rate) {
  const Vector3d w = Angular(twist);
  const Vector3d wr = Angular(reference_twist);
  const Vector3d wr_rate = Angular(reference_rate);
  const Vector3d acceleration = Linear(reference_rate) + w.cross(Linear(reference_twist));
  BodyRegressor a = BodyRegressor::Zero();
  a.block<3, 1>(0, 0) = acceleration;
  a.block<3, 3>(0, 1) = Skew(wr_rate) + Skew(w) * Skew(wr);
  a.block<3, 3>(3, 1) = -Skew(acceleration);
  a.block<3, 6>(3, 4) = InertiaRegressor(wr_rate + 0.5 * w.cross(wr)) +
                        0.5 * (Skew(w) * InertiaRegressor(wr) + Skew(wr) * InertiaRegressor(w));
  return a;
}

/// Projects the wrenches of all bodies on their screws, or on the rates of change of the screws.
/// `wrench(body, to_body)` returns the one of a body along its own axes, where the matrix `to_body`
/// turns twists in the working frame into twists along these axes.
template <typename Wrench>
void Project(const RobotModel& model, const Matrix6X<double>& screws,
             const internal::KinematicsView<1>& kinematics, const Wrench& wrench,
             MatrixXd& regressor) {
  const internal::ScrewTree tree(model);
  tree.Prepare(regressor);
  for (const Body& body : model.bodies().subspan(1)) {
    const Matrix6<double> to_body = Adjoint(kinematics.pose(body.id).inverse());
    const BodyRegressor in_working_frame = to_body.transpose() * wrench(body.id, to_body);
    for (int j = tree.Last(body.id); j >= 0; j = tree[j].parent) {
      const Eigen::RowVector<double, 10> row = screws.col(j).transpose() * in_working_frame;
      tree.Add(row, regressor.block<1, 10>(tree[j].dof, body.parameter_index));
    }
  }
}

/// Acceleration that has the same effect as gravity.
Vector6<double> UpwardAcceleration(const RobotModel& model) {
  Vector6<double> acceleration = Vector6<double>::Zero();
  Linear(acceleration) = -model.gravity();
  return acceleration;
}

}  // namespace

Regressor::Regressor(RobotModel model)
    : model_(std::move(model)),
      reference_velocity_(Eigen::VectorXd::Zero(model_.nv())),
      reference_acceleration_(reference_velocity_),
      references_(model_),
      // Entries for bodies that a degree of freedom does not move stay zero
      torque_(MatrixXd::Zero(model_.nv(), 10 * model_.num_bodies())),
      momentum_(torque_),
      gravity_(torque_),
      coriolis_transposed_(torque_) {}

void Regressor::ComputeTorque(const View& kinematics) {
  references_[BodyId::kWorld] = {.twist = Vector6<double>::Zero(),
                                 .acceleration = UpwardAcceleration(model_)};
  const internal::ScrewTree tree(model_);
  for (const Body& body : model_.bodies().subspan(1)) {
    Reference reference = references_[body.parent];
    for (int j = tree.First(body); j <= tree.Last(body.id); ++j) {
      const double v = reference_velocity_[0][tree[j].dof];
      const double a = reference_acceleration_[0][tree[j].dof];
      reference.twist += kinematics.screws(0).col(j) * v;
      reference.acceleration += kinematics.screws(0).col(j) * a + kinematics.screws(1).col(j) * v;
    }
    references_[body.id] = reference;
  }
  const auto wrench = [&](BodyId body, const Matrix6<double>& to_body) {
    const Vector6<double> twist = to_body * kinematics.twist(body, 0);
    const Vector6<double> reference_twist = to_body * references_[body].twist;
    const Vector6<double> reference_rate =
        to_body * references_[body].acceleration - CrossMotion(twist, reference_twist);
    return WrenchRegressor(twist, reference_twist, reference_rate);
  };
  Project(model_, kinematics.screws(0), kinematics, wrench, torque_);
}

void Regressor::ComputeMomentum(const View& kinematics) {
  const auto momentum = [&](BodyId body, const Matrix6<double>& to_body) {
    return MomentumRegressor(to_body * kinematics.twist(body, 0));
  };
  Project(model_, kinematics.screws(0), kinematics, momentum, momentum_);
}

void Regressor::ComputeGravity(const View& kinematics) {
  const auto weight = [&](BodyId /*body*/, const Matrix6<double>& to_body) {
    return MomentumRegressor(to_body * UpwardAcceleration(model_));
  };
  Project(model_, kinematics.screws(0), kinematics, weight, gravity_);
}

// In an inertial frame, Cᵀ v is the sum of Ṡᵀ P over all bodies with the momenta P
void Regressor::ComputeCoriolisTransposed(const View& kinematics) {
  const auto momentum = [&](BodyId body, const Matrix6<double>& to_body) {
    return MomentumRegressor(to_body * kinematics.twist(body, 0));
  };
  Project(model_, kinematics.screws(1), kinematics, momentum, coriolis_transposed_);
}

}  // namespace axode
