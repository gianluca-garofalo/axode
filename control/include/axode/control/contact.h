/// @file
/// Contact forces: what a contact can transmit, and what several of them do together.
#ifndef AXODE_CONTROL_CONTACT_H_
#define AXODE_CONTROL_CONTACT_H_

#include <axode/control/internal/arguments.h>
#include <axode/control/linear_constraints.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

#include <optional>

namespace axode {

/// The forces that a contact can transmit without slipping or lifting off, as a pyramid that lies
/// inside of the cone of friction. The more sides it has, the closer it is to the cone.
struct FrictionPyramid {
  /// The coefficient of friction.
  double friction = 0.0;
  /// The axes of the contact as columns, along those of the frame of reference. The third one is
  /// the normal, along which the ground pushes, and with four sides, the edges of the pyramid are
  /// in the planes of the first two.
  Eigen::Matrix3d axes = Eigen::Matrix3d::Identity();
  int sides = 4;
  /// Largest force along the normal. If it is zero, there is no force at all, for example while a
  /// foot is in the air, and the number of constraints stays the same. Let it grow from zero after
  /// the foot has touched the ground, so that the forces on the other feet do not jump.
  double max_force = kUnbounded;
};

/// Keeps a contact force within a pyramid. The variables are its three components, along the axes
/// of the frame of reference, and begin with the given one. It is the force that acts on the robot.
///
/// This adds one row per side, and one that keeps the normal force between zero and the largest
/// one.
///
/// @code
/// const axode::FrictionPyramid ground{.friction = 0.7};
/// axode::LinearConstraints constraints(4 * (ground.sides + 1), nv + 12);
/// // In every cycle
/// constraints.Clear();
/// for (int i = 0; i < 4; ++i) LimitContactForce(ground, nv + 3 * i, constraints);
/// @endcode
template <int kOrder>
void LimitContactForce(const FrictionPyramid& pyramid, Eigen::Index first_variable,
                       LinearConstraints<kOrder>& constraints);

/// Writes the matrix `G` for which `G * [f₁; f₂; ...]` is the total wrench `[f; n]` of the forces
/// that act at the given points, one per column. The moment is about `center`.
void ResultantWrenchMatrix(const Eigen::Ref<const Eigen::Matrix3Xd>& points,
                           const Eigen::Vector3d& center, Eigen::Ref<Eigen::MatrixXd> result);

/// The point of a plane about which contact forces have no tipping moment, or nothing if there is
/// no force normal to the plane.
///
/// If the robot jumps, measured or calculated forces are small, but not exactly zero, and the point
/// can be anywhere. So compare the normal force with a part of the weight first.
///
/// A flat foot can only provide a wrench whose zero moment point is inside of its support area. If
/// all forces act in the plane, this is their center of pressure.
///
/// The wrench `[f; n]` consists of the total force and its moment about `point`, which is any point
/// of the plane. The normal of the plane may have any length.
[[nodiscard]] std::optional<Eigen::Vector3d> ZeroMomentPoint(
    const Vector6<double>& wrench, const Eigen::Vector3d& point = Eigen::Vector3d::Zero(),
    const Eigen::Vector3d& normal = Eigen::Vector3d::UnitZ());

// ---------------------------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------------------------

namespace internal {

/// Throws `std::invalid_argument` if there is no such pyramid.
void RequireValid(const FrictionPyramid& pyramid);
/// The normal of a side, where the forces inside satisfy `normal * f <= 0`.
[[nodiscard]] Eigen::RowVector3d NormalOfSide(const FrictionPyramid& pyramid, int side);

}  // namespace internal

template <int kOrder>
void LimitContactForce(const FrictionPyramid& pyramid, Eigen::Index first_variable,
                       LinearConstraints<kOrder>& constraints) {
  internal::RequireValid(pyramid);
  internal::RequireVariables(first_variable, 3, constraints.num_variables(),
                             "LimitContactForce: the constraints have too few variables");
  ConstraintRows<kOrder> rows = constraints.Append(pyramid.sides + 1);
  for (int i = 0; i <= pyramid.sides; ++i) {
    const Eigen::RowVector3d row = i < pyramid.sides ? internal::NormalOfSide(pyramid, i)
                                                     : pyramid.axes.col(2).transpose().eval();
    for (int j = 0; j < 3; ++j) rows.matrix(i, first_variable + j) = row[j];
    rows.upper[i] = 0.0;
  }
  rows.lower[pyramid.sides] = 0.0;
  rows.upper[pyramid.sides] = pyramid.max_force;
}

}  // namespace axode

#endif  // AXODE_CONTROL_CONTACT_H_
