// Whether the functions of the spatial part compute the right derivatives. It does not know the
// numbers of Overdot, so its own tests cannot tell.
#include "test_support/expect_derivatives.h"
#include "test_support/samples.h"

#include <axode/mechanics/moving_pose.h>
#include <axode/spatial/exponential.h>
#include <axode/spatial/interpolate.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/pose_error.h>
#include <axode/spatial/rotation.h>
#include <axode/spatial/twist.h>
#include <axode/spatial/types.h>
#include <overdot/functions.h>
#include <overdot/matrix.h>
#include <overdot/number.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <array>
#include <numbers>

namespace axode {
namespace {

using overdot::kOrderOf;
using overdot::Number;
using overdot::Time;
using overdot::Truncate;
using test_support::ExpectEqualDerivatives;
using test_support::SomeMatrix;
using test_support::SomePose;

constexpr int kOrder = 6;

/// A twist that changes over time and has the given angle at the present instant.
Vector6<Number<kOrder>> TwistWithAngle(double angle, int seed) {
  const auto time = Time<kOrder>(0.0);
  Vector6<Number<kOrder>> twist = SomeMatrix(time, 6, 1, seed);
  const Eigen::Vector3d axis = overdot::Value(twist).tail<3>();
  twist.tail<3>() += overdot::Constant(Eigen::Vector3d((angle / axis.norm() - 1.0) * axis));
  return twist;
}

// Around the identity, where neither the angle nor the axis has a derivative, and beyond
constexpr std::array kAngles = {0.0, 1e-12, 1e-6, 1e-3, 0.03, 0.1, 0.5, 1.0, 2.0, 3.0};

TEST(SpatialDerivativesTest, ExponentialOfATwist) {
  for (const double angle : kAngles) {
    const auto twist = TwistWithAngle(angle, 1);
    // The series of the exponential of a matrix
    const Eigen::Matrix4<Number<kOrder>> x = Hat(twist);
    Eigen::Matrix4<Number<kOrder>> term = Eigen::Matrix4<Number<kOrder>>::Identity();
    Eigen::Matrix4<Number<kOrder>> sum = term;
    for (int k = 1; k < 60; ++k) {
      term = (term * x / k).eval();
      sum += term;
    }
    ExpectEqualDerivatives(Exp(twist).matrix(), sum, 1e-12);
    ExpectEqualDerivatives(Exp(twist.tail<3>()), sum.topLeftCorner<3, 3>().eval(), 1e-12);
  }
}

TEST(SpatialDerivativesTest, LogarithmOfAPose) {
  for (const double angle : kAngles) {
    for (int seed = 1; seed < 6; ++seed) {
      const auto twist = TwistWithAngle(angle, seed);
      ExpectEqualDerivatives(Log(Exp(twist)), twist, 1e-11);
      ExpectEqualDerivatives(Log(Exp(twist.tail<3>())), twist.tail<3>().eval(), 1e-11);
    }
  }
}

// The division by the sine of the angle failed here elsewhere:
// https://github.com/jrl-umi3218/SpaceVecAlg/issues/42
TEST(SpatialDerivativesTest, LogarithmCloseToHalfATurn) {
  for (const double distance : {1e-3, 1e-6, 1e-10, 1e-13}) {
    const auto twist = TwistWithAngle(std::numbers::pi - distance, 1);
    ExpectEqualDerivatives(Log(Exp(twist)), twist, 1e-10);
    const Eigen::Vector3<Number<kOrder>> phi = twist.tail<3>();
    const auto angle = sqrt(phi.dot(phi));
    const auto scale = 2.0 * sin(0.5 * angle) / angle;
    ExpectEqualDerivatives(RotationError(Exp(phi)), (phi * scale).eval(), 1e-12);
  }
}

TEST(SpatialDerivativesTest, Interpolation) {
  const Pose<double> from = SomePose(0.0, 1);
  const Pose<double> to = SomePose(0.0, 2);
  const auto progress = 0.5 + 0.4 * sin(Time<4>(0.2));
  const Pose<Number<4>> pose = Interpolate(from, to, progress);
  // A screw motion has a constant twist along its own axes
  const Vector6<double> screw = Log(from.inverse() * to);
  ExpectEqualDerivatives(BodyTwist(pose), (overdot::Constant(screw) * Dt(progress)).eval(), 1e-11);

  // Both poses can move as well
  const Pose<Number<4>> a = SomePose(Time<4>(0.2), 1);
  const Pose<Number<4>> b = SomePose(Time<4>(0.2), 2);
  ExpectEqualDerivatives(Interpolate(a, b, 1.0).matrix(), b.matrix(), 1e-11);
  const Number<4> rest = 1.0 - progress;
  ExpectEqualDerivatives(Interpolate(a, b, progress).matrix(), Interpolate(b, a, rest).matrix(),
                         1e-11);
}

TEST(SpatialDerivativesTest, MapsAcceptDifferentOrders) {
  const Pose<Number<3>> pose = SomePose(Time<3>(0.2));
  const Vector6<Number<3>> x = SomeMatrix(Time<3>(0.2), 6, 1, 1);
  const Vector6<Number<1>> y = SomeMatrix(Time<1>(0.2), 6, 1, 2);
  static_assert(kOrderOf<decltype(MapTwist(pose, y))> == 1);
  ExpectEqualDerivatives(MapTwist(pose, y), (Adjoint(pose) * y).eval());
  ExpectEqualDerivatives(MapWrench(pose, y), (Adjoint(pose.inverse()).transpose() * y).eval());
  ExpectEqualDerivatives(CrossMotion(x, y), (CrossMotionMatrix(x) * y).eval());
  ExpectEqualDerivatives(CrossForce(x, y), (-CrossMotionMatrix(x).transpose() * y).eval());
  ExpectEqualDerivatives(CrossForce(y, x), CrossForce(y, Truncate<1>(x)));
}

TEST(SpatialDerivativesTest, ErrorOfAPose) {
  for (const double angle : kAngles) {
    const auto twist = TwistWithAngle(angle, 1);
    const Pose<Number<kOrder>> pose = Exp(twist);
    // `sin(θ) a = cos(θ/2) 2 sin(θ/2) a`, and the trace of the matrix is `4 cos²(θ/2) - 1`
    const Eigen::Vector3<Number<kOrder>> sine = Unskew(pose.linear());
    const auto cosine = 0.5 * sqrt(1.0 + pose.linear().trace());
    ExpectEqualDerivatives((RotationError(pose.linear()) * cosine).eval(), sine, 1e-11);
    ExpectEqualDerivatives((pose.linear() * PoseError(pose).head<3>()).eval(),
                           pose.translation().eval(), 1e-11);
  }
}

TEST(SpatialDerivativesTest, RepresentationsOfARotation) {
  const auto time = Time<3>(0.2);
  const Eigen::Vector3<Number<3>> angles = SomeMatrix(time, 3, 1);
  const auto turn = [&](int i, int axis) {
    return Eigen::AngleAxis<Number<3>>(angles[i], Eigen::Vector3<Number<3>>::Unit(axis));
  };
  const Eigen::Quaternion<Number<3>> q = turn(0, 2) * turn(1, 1) * turn(2, 0);
  const Eigen::Matrix3<Number<3>> r = q.toRotationMatrix();
  const auto velocity = AngularVelocity(r, Dt(r));
  static_assert(kOrderOf<decltype(velocity)> == 2);
  ExpectEqualDerivatives((EulerRateMatrix(angles, 2, 1, 0) * Dt(angles)).eval(), velocity, 1e-11);

  using Quaternion = Eigen::Quaternion<Number<2>>;
  const Quaternion value(Truncate<2>(q.coeffs()));
  const Quaternion rate(Dt(q.coeffs()));
  ExpectEqualDerivatives(AngularVelocity(value, rate), velocity, 1e-11);
  ExpectEqualDerivatives(QuaternionRate(value, velocity).coeffs(), rate.coeffs(), 1e-11);
  ExpectEqualDerivatives(QuaternionFromMrp(MrpFromQuaternion(q)).toRotationMatrix(), r, 1e-11);
}

}  // namespace
}  // namespace axode
