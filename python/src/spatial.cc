#include "python/src/arguments.h"
#include "python/src/module.h"

#include <axode/spatial/exponential.h>
#include <axode/spatial/interpolate.h>
#include <axode/spatial/mean_pose.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/pose_error.h>
#include <axode/spatial/rotation.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>
#include <overdot/python/arguments.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <nanobind/nanobind.h>

#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace axode::python {
namespace {

using namespace nanobind::literals;  // NOLINT(google-build-using-namespace)

using Eigen::Isometry3d;
using Eigen::Matrix3d;
using Eigen::Matrix4d;
using Eigen::Vector3d;
using Eigen::Vector4d;
using Twist = Vector6<double>;

/// Turns a function that is written for any type of numbers into one for Python. `Ts` are the types
/// of its arguments for plain numbers.
template <typename... Ts, typename F>
auto ForPython(F f) {
  return [f](const typename overdot::python::ArgumentFor<Ts>::type&... arguments) -> AnyResult {
    return {overdot::python::Call<Ts...>(f, arguments...)};
  };
}

/// Raises an error if a matrix is far from any rotation. A few digits are enough, because `log` and
/// `quaternion_from_rotation` are used to repair a rounded matrix.
void RequireRotation(const Matrix3d& matrix) {
  if (matrix.allFinite() && matrix.isUnitary(0.1) && matrix.determinant() > 0.0) return;
  throw nb::value_error(
      "the matrix is no rotation: its columns have to be orthogonal unit vectors that form a "
      "right-handed frame");
}

/// Like `ForPython`, for functions of a rotation matrix or a pose that they check.
template <typename T, typename F>
auto ForRotation(F f) {
  return [f](const AnyArray& x) -> AnyResult {
    const T value = FromPython<T, 0>(x, "x");
    if constexpr (std::is_same_v<T, Isometry3d>) {
      RequireRotation(value.linear());
    } else {
      RequireRotation(value);
    }
    return ForPython<T>(f)(x);
  };
}

/// Quaternions are vectors in Python, with the scalar part first.
template <typename Scalar>
Eigen::Quaternion<Scalar> ToQuaternion(const Eigen::Vector4<Scalar>& x) {
  return {x[0], x[1], x[2], x[3]};
}
template <typename Scalar>
Eigen::Vector4<Scalar> FromQuaternion(const Eigen::Quaternion<Scalar>& q) {
  return {q.w(), q.x(), q.y(), q.z()};
}

/// Raises an error if the length of a quaternion is far from 1. Two digits of each entry are enough.
void RequireUnitQuaternion(const AnyArray& x) {
  const double length = FromPython<Vector4d, 0>(x, "q").norm();
  if (std::abs(length - 1.0) < 0.02) return;  // not if it is NaN
  const std::string message =
      "the length of the quaternion has to be 1, but it is " + std::to_string(length);
  throw nb::value_error(message.c_str());
}

void AddRotations(nb::module_& m) {
  m.def(
      "angular_velocity",
      [](const AnyArray& rotation, const AnyArray& rate) -> AnyResult {
        if (nb::len(rotation.object) == 4) {
          RequireUnitQuaternion(rotation);
          return ForPython<Vector4d, Vector4d>([](const auto& q, const auto& q_rate) {
            return AngularVelocity(ToQuaternion(q), ToQuaternion(q_rate));
          })(rotation, rate);
        }
        RequireRotation(FromPython<Matrix3d, 0>(rotation, "rotation"));
        return ForPython<Matrix3d, Matrix3d>([](const auto& r, const auto& r_rate) {
          return AngularVelocity(r, r_rate);
        })(rotation, rate);
      },
      "rotation"_a, "rate"_a,
      "Angular velocity of a rotation matrix or a unit quaternion with the given rate of change.\n"
      "\n"
      "It is given along the axes of the frame of reference. Conversely, the rate of a rotation "
      "matrix is ``skew(angular_velocity) @ rotation``.");
  m.def("quaternion_rate", ForPython<Vector4d, Vector3d>([](const auto& q, const auto& velocity) {
          return FromQuaternion(QuaternionRate(ToQuaternion(q), velocity));
        }),
        "q"_a, "angular_velocity"_a,
        "Rate of change of a unit quaternion with the given angular velocity, which is given along "
        "the axes of the frame of reference.\n"
        "\n"
        "To integrate an angular velocity in small steps, use ``exp(dt * omega) @ rotation``. A "
        "quaternion to which ``dt`` times this rate is added again and again becomes longer.");
  m.def(
      "euler_rate_matrix",
      [](const AnyArray& angles, int a0, int a1, int a2) -> AnyResult {
        for (const int axis : {a0, a1, a2}) {
          if (axis < 0 || axis > 2) throw nb::value_error("an axis has to be 0, 1 or 2");
        }
        return ForPython<Vector3d>([=](const auto& x) { return EulerRateMatrix(x, a0, a1, a2); })(
            angles);
      },
      "angles"_a, "a0"_a, "a1"_a, "a2"_a,
      "Matrix that turns the rates of Euler angles into the angular velocity.\n"
      "\n"
      "The rotation is the product of three rotations by ``angles`` about the axes ``a0``, ``a1`` "
      "and ``a2``, where 0 stands for x, 1 for y and 2 for z. The matrix is singular if the first "
      "and the third axis coincide, which is known as gimbal lock.");
  m.def(
      "rotation_from_quaternion",
      [](const AnyArray& x) -> AnyResult {
        RequireUnitQuaternion(x);
        return ForPython<Vector4d>(
            [](const auto& q) { return ToQuaternion(q).toRotationMatrix(); })(x);
      },
      "q"_a,
      "Rotation matrix of the unit quaternion ``[w, x, y, z]``. Those of SciPy and ROS end with "
      "``w``.");
  m.def("quaternion_from_rotation", ForRotation<Matrix3d>([](const auto& rotation) {
          using Scalar = typename std::decay_t<decltype(rotation)>::Scalar;
          return FromQuaternion(Eigen::Quaternion<Scalar>(rotation));
        }),
        "rotation"_a, "Unit quaternion ``[w, x, y, z]`` of a rotation matrix.");
  m.def("quaternion_from_mrp",
        ForPython<Vector3d>([](const auto& psi) { return FromQuaternion(QuaternionFromMrp(psi)); }),
        "psi"_a, "Unit quaternion of the modified Rodrigues parameters ``tan(angle / 4) * axis``.");
  m.def("mrp_from_quaternion",
        ForPython<Vector4d>([](const auto& q) { return MrpFromQuaternion(ToQuaternion(q)); }),
        "q"_a, "Modified Rodrigues parameters of a unit quaternion, with a length of at most one.");
}

void AddPoses(nb::module_& m) {
  m.def(
      "make_pose",
      [](const std::optional<AnyArray>& position,
         const std::optional<AnyArray>& rotation) -> AnyResult {
        const auto make_pose = [](const auto& r, const auto& p) {
          using Scalar = typename std::decay_t<decltype(p)>::Scalar;
          Pose<Scalar> pose;
          pose.setIdentity();
          pose.linear() = r;
          pose.translation() = p;
          return pose;
        };
        AnyResult pose;
        if (!position && !rotation) {
          return Result(Isometry3d(Isometry3d::Identity()));
        } else if (!rotation) {
          pose = ForPython<Vector3d>([&](const auto& p) {
            using Scalar = typename std::decay_t<decltype(p)>::Scalar;
            return make_pose(Eigen::Matrix3<Scalar>::Identity(), p);
          })(*position);
        } else if (!position) {
          pose = ForPython<Matrix3d>([&](const auto& r) {
            using Scalar = typename std::decay_t<decltype(r)>::Scalar;
            return make_pose(r, Eigen::Vector3<Scalar>(Eigen::Vector3<Scalar>::Zero()));
          })(*rotation);
        } else {
          pose = ForPython<Matrix3d, Vector3d>(make_pose)(*rotation, *position);
        }
        (void)PoseFromPython<0>({pose.object}, "the pose");  // raises an error if it is not rigid
        return pose;
      },
      "position"_a = nb::none(), "rotation"_a = nb::none(),
      "The pose with the given position and rotation matrix, as a 4 x 4 matrix.\n"
      "\n"
      "A pose ``H_ab`` of a frame b with respect to a frame a maps the coordinates of points in b "
      "to those in a. Consecutive poses are combined to ``H_ac = H_ab @ H_bc``. For the parts of a "
      "pose, use ``pose[:3, 3]`` and ``pose[:3, :3]``.\n"
      "\n"
      "Raises ``ValueError`` if the matrix is no rotation. One that has lost digits, for example "
      "in a text file, becomes a rotation again with ``axode.exp(axode.log(rotation))``.");
  m.def(
      "exp",
      [](const AnyArray& x) -> AnyResult {
        const auto exp = [](const auto& y) { return Exp(y); };
        return nb::len(x.object) == 6 ? ForPython<Twist>(exp)(x) : ForPython<Vector3d>(exp)(x);
      },
      "x"_a,
      "The exponential map: a rotation matrix or a pose from a vector.\n"
      "\n"
      "A rotation vector with three entries points along the axis, and its length is the angle: "
      "``exp(angle * axis)``. A twist ``[v, omega]`` leads to the pose that is reached from the "
      "identity by moving with this constant twist for one unit of time.\n"
      "\n"
      "A frame that turns with the constant angular velocity ``omega`` has the orientation "
      "``exp(dt * omega) @ rotation`` after the time ``dt``, or ``rotation @ exp(dt * omega)`` if "
      "``omega`` is given along its own axes, as a gyroscope measures it. One that moves with the "
      "constant twist ``V`` along its own axes has the pose ``pose @ exp(dt * V)``. If it turns by "
      "the rotation vector ``phi`` about the point ``p``, it has the pose "
      "``exp(numpy.append(numpy.cross(p, phi), phi)) @ pose``.");
  m.def(
      "log",
      [](const AnyArray& x) -> AnyResult {
        const auto log = [](const auto& y) { return Log(y); };
        return nb::len(x.object) == 4 ? ForRotation<Isometry3d>(log)(x)
                                      : ForRotation<Matrix3d>(log)(x);
      },
      "x"_a,
      "The inverse of ``exp``: the rotation vector of a rotation matrix, or the twist of a pose, "
      "with an angle between zero and half a turn.\n"
      "\n"
      "The constant angular velocity that leads from the orientation ``R1`` to ``R2`` within the "
      "time ``dt`` is ``log(R2 @ R1.T) / dt``, and ``log(R1.T @ R2) / dt`` along the axes of the "
      "frame itself. The constant twist along the axes of the moving frame that leads from the "
      "pose ``H1`` to ``H2`` is ``log(inverse(H1) @ H2) / dt``. The rate of change of a rotation "
      "vector is not the angular velocity, unless the axis stays the same.");
  m.def(
      "interpolate",
      [](const AnyArray& start, const AnyArray& end, const AnyArray& progress) -> AnyResult {
        const Isometry3d from = PoseFromPython<0>(start, "start");
        const Isometry3d to = PoseFromPython<0>(end, "end");
        if (start.has_derivatives() || end.has_derivatives()) {
          return ForPython<Isometry3d, Isometry3d, double>(
              [](const auto& a, const auto& b, const auto& x) { return Interpolate(a, b, x); })(
              start, end, progress);
        }
        return ForPython<double>([&](const auto& x) { return Interpolate(from, to, x); })(progress);
      },
      "start"_a, "end"_a, "progress"_a,
      "Pose on the screw motion between two poses, where ``progress`` is 0 at the start and 1 at "
      "the end.\n"
      "\n"
      "With a progress that has time derivatives, the result can be the reference of a controller. "
      "The poses may move as well: if one of them has derivatives, use ``overdot.constant`` for "
      "one that is at rest. With plain numbers, this is a low-pass filter for poses that are "
      "measured one after the other: ``estimate = axode.interpolate(estimate, measurement, "
      "0.1)``.\n"
      "\n"
      "The frame turns the shorter way. Close to half a turn, tiny changes of the poses can "
      "reverse its direction. The origin moves along a helix. For a straight line, replace the "
      "position of the result by ``p0 + (p1 - p0) * progress``. For orientations alone, use "
      "``make_pose(rotation=R)``.");
  m.def(
      "mean_pose",
      [](const std::vector<Isometry3d>& poses, const std::optional<Eigen::VectorXd>& weights) {
        if (!weights) return MeanPose(poses);
        return MeanPose(poses, {weights->data(), static_cast<std::size_t>(weights->size())});
      },
      "poses"_a, "weights"_a = nb::none(),
      "The mean position, and the orientation with the smallest sum of squared angles to all "
      "others.\n"
      "\n"
      "All poses have the same weight if no weights are given. For orientations alone, use "
      "``make_pose(rotation=R)``.");
  m.def("map_point", ForPython<Isometry3d, Vector3d>([](const auto& pose, const auto& point) {
          RequireRigid(pose, "pose");
          return MapPoint(pose, point);
        }),
        "pose"_a, "point"_a,
        "The coordinates of a point in the frame a from those in b, for the pose ``H_ab``.\n"
        "\n"
        "For a direction or a velocity, which has no place, use ``pose[:3, :3] @ v`` instead.");
  m.def("map_twist", ForPython<Isometry3d, Twist>([](const auto& pose, const auto& twist) {
          RequireRigid(pose, "pose");
          return MapTwist(pose, twist);
        }),
        "pose"_a, "twist"_a,
        "Twist ``[v, omega]`` in the coordinates of a from the one in b, for the pose ``H_ab``.");
  m.def("map_wrench", ForPython<Isometry3d, Twist>([](const auto& pose, const auto& wrench) {
          RequireRigid(pose, "pose");
          return MapWrench(pose, wrench);
        }),
        "pose"_a, "wrench"_a,
        "Wrench ``[f, n]`` in the coordinates of a from the one in b, for the pose ``H_ab``. This "
        "does not change the power.");
  m.def("adjoint", ForPython<Isometry3d>([](const auto& pose) {
          RequireRigid(pose, "pose");
          return Adjoint(pose);
        }),
        "pose"_a,
        "The matrix of ``map_twist``: ``adjoint(H) @ V == map_twist(H, V)``. The one of "
        "``map_wrench`` is ``adjoint(inverse(H)).T``.\n"
        "\n"
        "If the twist is uncertain, its covariance ``C`` in b becomes ``A @ C @ A.T`` in a, for "
        "``A = adjoint(H)``.");
  m.def("rotation_error",
        ForRotation<Matrix3d>([](const auto& rotation) { return RotationError(rotation); }),
        "rotation"_a,
        "Deviation of a rotation from the identity: ``2 * sin(angle / 2) * axis``.\n"
        "\n"
        "For the rotation ``R_d.T @ R`` of a frame with respect to a desired one, it is the "
        "gradient of the energy ``4 * (1 - cos(angle / 2))``.");
  m.def("pose_error", ForPython<Isometry3d>([](const auto& pose) {
          RequireRigid(pose, "pose");
          return PoseError(pose);
        }),
        "pose"_a,
        "Deviation of a pose from the identity: ``[R.T @ p, rotation_error(R)]`` for the position "
        "``p`` and the rotation ``R``.\n"
        "\n"
        "For the pose ``inverse(H_d) @ H`` of a frame with respect to a desired one, both parts "
        "are given along the axes of the frame itself. A control law of your own needs the "
        "Jacobian along the same axes, ``body_jacobian``. With another one, the frame can turn "
        "away from its goal.");
}

void AddTwists(nb::module_& m) {
  m.def("skew", ForPython<Vector3d>([](const auto& v) { return Skew(v); }), "v"_a,
        "Skew-symmetric matrix of a vector: ``skew(a) @ b == np.cross(a, b)``.");
  m.def("unskew", ForPython<Matrix3d>([](const auto& matrix) { return Unskew(matrix); }), "m"_a,
        "Vector of the skew-symmetric part of a matrix; the inverse of ``skew``.");
  m.def("hat", ForPython<Twist>([](const auto& twist) { return Hat(twist); }), "twist"_a,
        "Matrix ``[skew(omega), v; 0, 0]`` of a twist. A pose ``H`` that moves with this twist "
        "along its own axes changes at the rate ``H @ hat(twist)``.");
  m.def("vee", ForPython<Matrix4d>([](const auto& matrix) { return Vee(matrix); }), "m"_a,
        "Twist of a matrix ``[skew(omega), v; 0, 0]``; the inverse of ``hat``.");
  m.def("cross_motion",
        ForPython<Twist, Twist>([](const auto& x, const auto& y) { return CrossMotion(x, y); }),
        "x"_a, "y"_a,
        "Lie bracket of two twists. If ``y`` is fixed to a body that moves with the twist ``x``, "
        "it changes at this rate.");
  m.def("cross_force",
        ForPython<Twist, Twist>([](const auto& x, const auto& p) { return CrossForce(x, p); }),
        "x"_a, "p"_a,
        "The same for a wrench or a momentum ``p``: if it is fixed to a body that moves with the "
        "twist ``x``, it changes at this rate.");
  m.def("cross_motion_matrix", ForPython<Twist>([](const auto& x) { return CrossMotionMatrix(x); }),
        "x"_a,
        "The matrix of the Lie bracket: ``cross_motion_matrix(x) @ y == cross_motion(x, y)``.");
}

}  // namespace

void AddSpatial(nb::module_& m) {
  AddRotations(m);
  AddPoses(m);
  AddTwists(m);
}

}  // namespace axode::python
