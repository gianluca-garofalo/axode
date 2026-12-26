/// @file
/// Mass, center of mass and rotational inertia of a rigid body.
#ifndef AXODE_ROBOT_INERTIA_H_
#define AXODE_ROBOT_INERTIA_H_

#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

namespace axode {

/// The inertial parameters `[m, m cx, m cy, m cz, Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` of a rigid body
/// with the mass `m`, the center of mass `c` and the rotational inertia `I` about the origin of its
/// frame. The dynamics of a robot depend linearly on them.
using InertialParameters = Eigen::Matrix<double, 10, 1>;

/// Inertia of a rigid body with respect to the origin of its frame.
///
/// As a matrix, it turns the twist `[v; ω]` of the frame into the momentum `[p; l]` of the body:
///
///     [m E, -S(h); S(h), I]
///
/// Here, `h = m c` is the first moment of mass for the center of mass `c`, and `I` is the
/// rotational inertia about the *origin* of the frame, not about the center of mass. The inertia of
/// several bodies that move together is the sum of their inertias, if they are given in the same
/// frame.
///
/// @code
/// const Eigen::Vector3d principal_moments(0.02, 0.02, 0.001);
/// const Inertia inertia =
///     Inertia::FromCenterOfMass(1.5, {0.0, 0.0, 0.2}, principal_moments.asDiagonal());
/// @endcode
class Inertia {
 public:
  /// No mass.
  Inertia() = default;

  /// From the rotational inertia about the *center of mass*, along the axes of the frame. The
  /// entries beside its diagonal are `-∫ x y dm` and so on. Some CAD programs report them with the
  /// opposite sign.
  [[nodiscard]] static Inertia FromCenterOfMass(
      double mass, const Eigen::Vector3d& center_of_mass,
      const Eigen::Matrix3d& inertia_about_center_of_mass);
  /// From the rotational inertia about the *origin* of the frame. Throws `std::invalid_argument` if
  /// it is smaller than the one of a point with the same mass and center, which usually means that
  /// it is given about the center of mass.
  [[nodiscard]] static Inertia FromOrigin(double mass, const Eigen::Vector3d& center_of_mass,
                                          const Eigen::Matrix3d& inertia_about_origin);
  /// The inverse of `Matrix`. Throws `std::invalid_argument` if the matrix does not have its form,
  /// for example because the angular part comes first.
  [[nodiscard]] static Inertia FromMatrix(const Matrix6<double>& m);
  /// The inverse of `Parameters`.
  [[nodiscard]] static Inertia FromParameters(const InertialParameters& p);
  /// The inverse of `PseudoInertia`.
  [[nodiscard]] static Inertia FromPseudoInertia(const Eigen::Matrix4d& j);

  [[nodiscard]] double mass() const { return mass_; }
  /// Mass times center of mass.
  [[nodiscard]] const Eigen::Vector3d& first_moment() const { return first_moment_; }
  /// Rotational inertia about the origin of the frame.
  [[nodiscard]] const Eigen::Matrix3d& rotational_inertia() const { return rotational_inertia_; }

  /// Throws `std::invalid_argument` if there is no mass.
  [[nodiscard]] Eigen::Vector3d CenterOfMass() const;
  /// Rotational inertia about the center of mass, along the axes of the frame. Throws
  /// `std::invalid_argument` if there is no mass.
  [[nodiscard]] Eigen::Matrix3d InertiaAboutCenterOfMass() const;

  /// The matrix `[m E, -S(h); S(h), I]`.
  [[nodiscard]] Matrix6<double> Matrix() const;
  [[nodiscard]] InertialParameters Parameters() const;
  /// The matrix `[½ tr(I) E - I, h; hᵀ, m]`. It is the integral of `x xᵀ` over the mass, where `x`
  /// are the homogeneous coordinates `[r; 1]` of its points, and it is linear in the inertial
  /// parameters.
  [[nodiscard]] Eigen::Matrix4d PseudoInertia() const;

  /// Whether a real body can have this inertia, which means that the `PseudoInertia` is positive
  /// definite. Idealized bodies without volume, such as a point mass or a thin rod, do not count as
  /// real.
  [[nodiscard]] bool IsPhysicallyConsistent() const;

  Inertia& operator+=(const Inertia& other);
  [[nodiscard]] friend Inertia operator+(Inertia a, const Inertia& b) {
    a += b;
    return a;
  }

 private:
  Inertia(double mass, const Eigen::Vector3d& first_moment, const Eigen::Matrix3d& rotational)
      : mass_(mass), first_moment_(first_moment), rotational_inertia_(rotational) {}

  friend Inertia MapInertia(const Pose<double>& pose, const Inertia& inertia);

  double mass_ = 0.0;
  Eigen::Vector3d first_moment_ = Eigen::Vector3d::Zero();
  Eigen::Matrix3d rotational_inertia_ = Eigen::Matrix3d::Zero();
};

/// Momentum `[p; l]` of a body whose frame moves with the given twist.
[[nodiscard]] Vector6<double> operator*(const Inertia& inertia, const Vector6<double>& twist);

/// Inertia of the same body with respect to `a` from the one with respect to `b`, for the pose
/// `H_ab`.
[[nodiscard]] Inertia MapInertia(const Pose<double>& pose, const Inertia& inertia);

}  // namespace axode

#endif  // AXODE_ROBOT_INERTIA_H_
