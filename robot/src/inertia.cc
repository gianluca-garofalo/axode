#include <axode/robot/inertia.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>
#include <overdot/solve.h>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>

namespace axode {

using Eigen::Matrix3d;
using Eigen::Vector3d;

Inertia Inertia::FromCenterOfMass(double mass, const Vector3d& center_of_mass,
                                  const Matrix3d& inertia_about_center_of_mass) {
  const Matrix3d s = Skew(center_of_mass);
  return {mass, mass * center_of_mass, inertia_about_center_of_mass - mass * (s * s)};
}

Inertia Inertia::FromOrigin(double mass, const Vector3d& center_of_mass,
                            const Matrix3d& inertia_about_origin) {
  // About the two axes that are orthogonal to the center of mass, up to rounded numbers
  const double squared_distance = center_of_mass.squaredNorm();
  const double inertia = inertia_about_origin.trace() * squared_distance -
                         center_of_mass.dot(inertia_about_origin * center_of_mass);
  internal::Require(
      !(inertia < 1.98 * mass * squared_distance * squared_distance),
      "Inertia::FromOrigin: the rotational inertia is too small for this mass and "
      "center of mass; if it is given about the center of mass, use FromCenterOfMass");
  return {mass, mass * center_of_mass, inertia_about_origin};
}

Inertia Inertia::FromMatrix(const Matrix6<double>& m) {
  const Inertia inertia(m(0, 0), Unskew(m.bottomLeftCorner<3, 3>()), m.bottomRightCorner<3, 3>());
  internal::Require((inertia.Matrix() - m).norm() <= 1e-9 * m.norm(),
                    "Inertia::FromMatrix: the matrix is not of the form [m E, -S(h); S(h), I]");
  return inertia;
}

Inertia Inertia::FromParameters(const InertialParameters& p) {
  Matrix3d rotational;
  rotational << p[4], p[7], p[8],  //
      p[7], p[5], p[9],            //
      p[8], p[9], p[6];
  return {p[0], p.segment<3>(1), rotational};
}

Inertia Inertia::FromPseudoInertia(const Eigen::Matrix4d& j) {
  const Matrix3d sigma = j.topLeftCorner<3, 3>();
  return {j(3, 3), j.topRightCorner<3, 1>(), sigma.trace() * Matrix3d::Identity() - sigma};
}

Vector3d Inertia::CenterOfMass() const {
  internal::Require(mass_ != 0.0, "Inertia: without mass, there is no center of mass");
  return first_moment_ / mass_;
}

Matrix3d Inertia::InertiaAboutCenterOfMass() const {
  const Matrix3d s = Skew(CenterOfMass());
  return rotational_inertia_ + mass_ * (s * s);
}

Matrix6<double> Inertia::Matrix() const {
  Matrix6<double> m;
  m.topLeftCorner<3, 3>() = mass_ * Matrix3d::Identity();
  m.bottomLeftCorner<3, 3>() = Skew(first_moment_);
  m.topRightCorner<3, 3>() = -m.bottomLeftCorner<3, 3>();
  m.bottomRightCorner<3, 3>() = rotational_inertia_;
  return m;
}

InertialParameters Inertia::Parameters() const {
  const Matrix3d& i = rotational_inertia_;
  InertialParameters p;
  p << mass_, first_moment_, i(0, 0), i(1, 1), i(2, 2), i(0, 1), i(0, 2), i(1, 2);
  return p;
}

Eigen::Matrix4d Inertia::PseudoInertia() const {
  Eigen::Matrix4d j;
  j.topLeftCorner<3, 3>() =
      0.5 * rotational_inertia_.trace() * Matrix3d::Identity() - rotational_inertia_;
  j.topRightCorner<3, 1>() = first_moment_;
  j.bottomLeftCorner<1, 3>() = first_moment_.transpose();
  j(3, 3) = mass_;
  return j;
}

bool Inertia::IsPhysicallyConsistent() const {
  return overdot::IsPositiveDefinite(Eigen::LLT<Eigen::Matrix4d>(PseudoInertia()));
}

Inertia& Inertia::operator+=(const Inertia& other) {
  mass_ += other.mass_;
  first_moment_ += other.first_moment_;
  rotational_inertia_ += other.rotational_inertia_;
  return *this;
}

Vector6<double> operator*(const Inertia& inertia, const Vector6<double>& twist) {
  const auto v = twist.head<3>();
  const auto w = twist.tail<3>();
  const Vector3d& h = inertia.first_moment();
  Vector6<double> momentum;
  momentum.head<3>() = inertia.mass() * v - h.cross(w);
  momentum.tail<3>() = h.cross(v) + inertia.rotational_inertia() * w;
  return momentum;
}

Inertia MapInertia(const Pose<double>& pose, const Inertia& inertia) {
  const Matrix3d r = pose.linear();
  const Vector3d h = r * inertia.first_moment_;
  // I + S(p) S(h)ᵀ + S(h) S(p)ᵀ + m S(p) S(p)ᵀ
  const Matrix3d sp = Skew(pose.translation());
  const Matrix3d cross = sp * Skew(h);
  return {inertia.mass_, h + inertia.mass_ * pose.translation(),
          r * inertia.rotational_inertia_ * r.transpose() - cross - cross.transpose() -
              inertia.mass_ * (sp * sp)};
}

}  // namespace axode
