#include <axode/robot/internal/quaternion.h>
#include <axode/robot/internal/screw_motion.h>
#include <axode/robot/joint.h>
#include <axode/spatial/exponential.h>
#include <axode/spatial/internal/is_rigid.h>
#include <axode/spatial/internal/require.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace axode {

using Eigen::Index;
using Eigen::Vector3d;
using Eigen::VectorXd;
using internal::Require;
using internal::RequireSize;
using ConstRef = Eigen::Ref<const VectorXd>;

namespace {

Vector3d Unit(const Vector3d& axis) {
  const double length = axis.norm();
  Require(length > 0.0, "Joint: the axis must not be zero");
  return axis / length;
}

Vector6<double> RotationAbout(const Vector3d& unit_axis, const Vector3d& point) {
  Vector6<double> twist;
  twist.head<3>() = point.cross(unit_axis);
  twist.tail<3>() = unit_axis;
  return twist;
}

Vector6<double> TranslationAlong(const Vector3d& direction) {
  Vector6<double> twist = Vector6<double>::Zero();
  twist.head<3>() = direction;
  return twist;
}

}  // namespace

Joint Joint::Revolute(const Vector3d& axis, const Vector3d& point) {
  return Screws(RotationAbout(Unit(axis), point));
}

Joint Joint::Prismatic(const Vector3d& direction) {
  return Screws(TranslationAlong(Unit(direction)));
}

Joint Joint::Helical(const Vector3d& axis, double pitch, const Vector3d& point) {
  return Screws(RotationAbout(Unit(axis), point) + TranslationAlong(pitch * Unit(axis)));
}

Joint Joint::Universal(const Vector3d& first, const Vector3d& second, const Vector3d& center) {
  Matrix6X<double> twists(6, 2);
  twists << RotationAbout(Unit(first), center), RotationAbout(Unit(second), center);
  return Screws(twists);
}

Joint Joint::Planar(const Vector3d& normal) {
  const Vector3d n = Unit(normal);
  Index closest = 0;  // axis to the normal
  n.cwiseAbs().maxCoeff(&closest);
  const Vector3d next = Vector3d::Unit((closest + 1) % 3);
  const Vector3d first = Unit(next - n.dot(next) * n);
  Matrix6X<double> twists(6, 3);
  twists << TranslationAlong(first), TranslationAlong(n.cross(first)),
      RotationAbout(n, Vector3d::Zero());
  return Screws(twists);
}

Joint Joint::Screws(const Matrix6X<double>& twists) {
  Require(1 <= twists.cols() && twists.cols() <= 6, "Joint: one to six screws are needed");
  Require(twists.allFinite(), "Joint: the screws have to be finite");
  Require(twists.colwise().norm().minCoeff() > 0.0, "Joint: a screw must not be zero");
  return {Type::kScrews, twists};
}

Joint Joint::Spherical(const Vector3d& center) {
  Matrix6X<double> twists(6, 3);
  twists << Skew(center), Eigen::Matrix3d::Identity();
  return {Type::kSpherical, twists};
}

Joint Joint::Free() { return {Type::kFree, Matrix6<double>::Identity()}; }

Pose<double> Joint::Transform(const ConstRef& q) const {
  RequireSize(q, nq(), "Joint::Transform: the configuration");
  Pose<double> pose = Pose<double>::Identity();
  if (type_ == Type::kScrews) {
    for (Index i = 0; i < nv(); ++i) pose = pose * internal::ScrewMotion(twists_.col(i), q[i]);
  } else if (HasQuaternion()) {
    pose = internal::PoseFromCoordinates(q);
    if (type_ == Type::kSpherical) {
      const Vector3d center = Unskew(twists_.topLeftCorner<3, 3>());
      pose.translation() = center - pose.linear() * center;
    }
  }
  return pose;
}

Joint::Vector Joint::CoordinatesOf(const Pose<double>& pose) const {
  Vector q(nq());
  if (type_ == Type::kFree) q.head<3>() = pose.translation();
  q.tail<4>() = internal::CoordinatesOf(Eigen::Quaterniond(pose.linear()).normalized());
  return q;
}

Joint::Vector Joint::ConfigurationFromPose(const Pose<double>& pose) const {
  Require(HasQuaternion(),
          "Joint::ConfigurationFromPose: this is only possible for spherical and free joints");
  Require(internal::IsRigid(pose),
          "Joint::ConfigurationFromPose: the pose is no rigid transformation; its rotation matrix "
          "has to consist of orthogonal unit vectors that form a right-handed frame");
  return CoordinatesOf(pose);
}

Joint::Vector Joint::NeutralConfiguration() const {
  if (HasQuaternion()) return CoordinatesOf(Pose<double>::Identity());
  return Vector::Zero(nq());
}

Joint::Vector Joint::Integrate(const ConstRef& q, const ConstRef& v) const {
  RequireSize(q, nq(), "Joint::Integrate: the configuration");
  RequireSize(v, nv(), "Joint::Integrate: the velocity");
  if (!HasQuaternion()) return q + v;
  Vector result = CoordinatesOf(Transform(q) * Exp(twists_ * v));
  // The opposite quaternion stands for the same rotation. This one does not jump
  if (result.tail<4>().dot(q.tail<4>()) < 0.0) result.tail<4>() *= -1.0;
  return result;
}

Joint::Vector Joint::Difference(const ConstRef& from, const ConstRef& to) const {
  RequireSize(from, nq(), "Joint::Difference: the first configuration");
  RequireSize(to, nq(), "Joint::Difference: the second configuration");
  if (!HasQuaternion()) return to - from;
  const Vector6<double> twist = Log(Transform(from).inverse() * Transform(to));
  Vector difference(nv());
  if (type_ == Type::kFree) difference.head<3>() = twist.head<3>();
  difference.tail<3>() = twist.tail<3>();
  return difference;
}

Joint::Vector Joint::Normalize(const ConstRef& q) const {
  RequireSize(q, nq(), "Joint::Normalize: the configuration");
  Vector result = q;
  if (HasQuaternion()) {
    result.tail<4>() = internal::CoordinatesOf(internal::UnitQuaternion(q.tail<4>()));
  }
  return result;
}

}  // namespace axode
