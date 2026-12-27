/// @file
/// Joints: how a body can move with respect to its parent.
#ifndef AXODE_ROBOT_JOINT_H_
#define AXODE_ROBOT_JOINT_H_

#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>

namespace axode {

/// The motion that is possible between a body, the child, and its parent.
///
/// The geometry is given in the frame of the *child*. Its pose in the parent is
/// `placement * joint.Transform(q)`, where the placement belongs to the robot model.
///
/// | type         | configuration `q`                           | velocity `v`                  |
/// |--------------|---------------------------------------------|-------------------------------|
/// | `kFixed`     |                                             |                               |
/// | `kScrews`    | one coordinate per screw                    | rates of the coordinates      |
/// | `kSpherical` | unit quaternion, scalar part first          | angular velocity of the child |
/// | `kFree`      | position, unit quaternion (scalar part first) | twist `[v; ω]` of the child |
///
/// The velocities of spherical and free joints are given along the axes of the child, relative to
/// the parent. Their configurations have one coordinate more than their velocities, so `q` and `v`
/// are vectors of different sizes. Quaternions do not have to be exactly of unit length.
///
/// Every joint that consists of rotations about axes and of translations is a product of
/// exponentials `exp(ξ₁ q₁) exp(ξ₂ q₂) ...` and has the type `kScrews`. This includes a base that
/// can move freely and whose orientation is described by Euler angles.
class Joint {
 public:
  enum class Type { kFixed, kScrews, kSpherical, kFree };

  /// The part of `q` or `v` that belongs to one joint. It has at most seven entries, which are
  /// stored in the object itself, so functions that return it do not allocate memory.
  using Vector = Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, 7, 1>;

  /// A fixed joint.
  Joint() = default;

  /// The child cannot move with respect to its parent.
  [[nodiscard]] static Joint Fixed() { return {}; }
  /// Rotation about an axis through a point. The axis can have any length except zero, and the
  /// coordinate is the angle.
  [[nodiscard]] static Joint Revolute(const Eigen::Vector3d& axis,
                                      const Eigen::Vector3d& point = Eigen::Vector3d::Zero());
  /// Translation along a direction. It can have any length except zero, and the coordinate is the
  /// distance.
  [[nodiscard]] static Joint Prismatic(const Eigen::Vector3d& direction);
  /// Rotation about an axis, together with a translation along it by `pitch` per radian.
  [[nodiscard]] static Joint Helical(const Eigen::Vector3d& axis, double pitch,
                                     const Eigen::Vector3d& point = Eigen::Vector3d::Zero());
  /// Rotation about a first axis, which is fixed to the parent, and a second one, which is fixed to
  /// the child.
  [[nodiscard]] static Joint Universal(const Eigen::Vector3d& first, const Eigen::Vector3d& second,
                                       const Eigen::Vector3d& center = Eigen::Vector3d::Zero());
  /// Translation along two directions of a plane, followed by a rotation about its normal.
  ///
  /// The two directions and the normal form a right-handed frame: they are y and z if the normal is
  /// x, z and x if it is y, and x and y if it is z.
  [[nodiscard]] static Joint Planar(const Eigen::Vector3d& normal);
  /// Any sequence of one to six screw motions, given by their twists `[v; ω]`, one per column. None
  /// of them may be zero. Their length determines the unit of the coordinate: it is an angle in
  /// radians if `ω` has the length one.
  [[nodiscard]] static Joint Screws(const Matrix6X<double>& twists);
  /// Any rotation about a point.
  [[nodiscard]] static Joint Spherical(const Eigen::Vector3d& center = Eigen::Vector3d::Zero());
  /// Any motion, for example of the base of a mobile robot or of an object.
  ///
  /// The scalar part of a quaternion comes first in `q`, but last in the memory of
  /// `Eigen::Quaterniond` and in many messages. The velocity is given along the axes of the body
  /// *itself*, but simulators and state estimators often report the one of its origin along the
  /// axes of the world. A pose and a velocity `[ṗ; ω]` along the axes of the world become
  ///
  /// @code
  /// const Body& base = model.FindBody("base");
  /// const Eigen::Matrix3d to_body = pose.linear().transpose();
  /// q.segment<7>(base.q_index) =
  ///     base.joint.ConfigurationFromPose(base.placement.inverse() * pose);
  /// v.segment<3>(base.v_index) = to_body * linear_velocity;
  /// v.segment<3>(base.v_index + 3) = to_body * angular_velocity;
  /// @endcode
  ///
  /// The axes of the body turn, so there is another term for an acceleration `[p̈; ω̇]`:
  ///
  /// @code
  /// a.segment<3>(base.v_index) =
  ///     to_body * (linear_acceleration - angular_velocity.cross(linear_velocity));
  /// a.segment<3>(base.v_index + 3) = to_body * angular_acceleration;
  /// @endcode
  [[nodiscard]] static Joint Free();

  [[nodiscard]] Type type() const { return type_; }
  /// Number of coordinates of the configuration.
  [[nodiscard]] int nq() const { return nv() + (HasQuaternion() ? 1 : 0); }
  /// Number of degrees of freedom.
  [[nodiscard]] int nv() const { return static_cast<int>(twists_.cols()); }

  /// Twists `[v; ω]` of the child in the neutral configuration, along its own axes, one per degree
  /// of freedom: the child moves with the twist `Twists() * v`.
  [[nodiscard]] const Matrix6X<double>& Twists() const { return twists_; }

  /// Pose of the child with respect to its pose in the neutral configuration.
  [[nodiscard]] Pose<double> Transform(const Eigen::Ref<const Eigen::VectorXd>& q) const;
  /// The configuration in which `Transform` is the given pose; for spherical and free joints. In
  /// the case of a spherical joint, only the rotation counts.
  ///
  /// The pose is the one in the *placement* of the body, `placement.inverse() * pose_in_parent`.
  ///
  /// Throws `std::invalid_argument` for other joints, and if the pose is no rigid transformation.
  [[nodiscard]] Vector ConfigurationFromPose(const Pose<double>& pose) const;

  /// The configuration in which `Transform` is the identity.
  [[nodiscard]] Vector NeutralConfiguration() const;
  /// The configuration that is reached from `q` by moving with the constant velocity `v` for one
  /// unit of time.
  [[nodiscard]] Vector Integrate(const Eigen::Ref<const Eigen::VectorXd>& q,
                                 const Eigen::Ref<const Eigen::VectorXd>& v) const;
  /// The constant velocity that leads from one configuration to another in one unit of time.
  ///
  /// Spherical and free joints turn the shorter way, by at most half a turn. For all others, it is
  /// the difference of the coordinates.
  [[nodiscard]] Vector Difference(const Eigen::Ref<const Eigen::VectorXd>& from,
                                  const Eigen::Ref<const Eigen::VectorXd>& to) const;
  /// The same configuration with a quaternion of unit length. Throws `std::invalid_argument` if its
  /// length is zero.
  [[nodiscard]] Vector Normalize(const Eigen::Ref<const Eigen::VectorXd>& q) const;

 private:
  Joint(Type type, const Matrix6X<double>& twists) : type_(type), twists_(twists) {}

  [[nodiscard]] bool HasQuaternion() const {
    return type_ == Type::kSpherical || type_ == Type::kFree;
  }
  [[nodiscard]] Vector CoordinatesOf(const Pose<double>& pose) const;

  Type type_ = Type::kFixed;
  Matrix6X<double> twists_ = Matrix6X<double>(6, 0);
};

}  // namespace axode

#endif  // AXODE_ROBOT_JOINT_H_
