#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/control/capsule.h>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>

namespace axode {
namespace {

using Eigen::Vector3d;
using test_support::ExpectMessage;
using test_support::IsNear;
using test_support::SomeMatrix;

double DistanceToAxis(const Vector3d& p, const Capsule& capsule) {
  const Vector3d u = capsule.b - capsule.a;
  const double squared_length = u.squaredNorm();
  const double s =
      squared_length > 0.0 ? std::clamp(u.dot(p - capsule.a) / squared_length, 0.0, 1.0) : 0.0;
  return (p - capsule.a - s * u).norm();
}

TEST(EncloseInCapsuleTest, ContainsAllPointsAndTouchesOne) {
  for (int i = 0; i < 200; ++i) {
    const Vector3d size = (SomeMatrix(0.0, 3, 1, i).cwiseAbs() * 3.0).array() + 0.1;
    const Eigen::Matrix3Xd cloud = size.asDiagonal() * SomeMatrix(0.0, 3, 30, i);
    std::vector<Vector3d> points;
    for (const auto& p : cloud.colwise()) points.emplace_back(p + Vector3d(5.0, -3.0, 2.0));
    const Capsule capsule = EncloseInCapsule(points);
    double farthest = 0.0;
    for (const Vector3d& p : points) farthest = std::max(farthest, DistanceToAxis(p, capsule));
    EXPECT_NEAR(farthest, capsule.radius, 1e-12) << i;
  }
}

TEST(EncloseInCapsuleTest, RecoversACapsuleFromPointsOnItsSurface) {
  constexpr double kRadius = 0.5;
  std::vector<Vector3d> points;
  for (int i = 0; i <= 12; ++i) {
    for (int j = 0; j < 8; ++j) {
      const double latitude = 0.5 * std::numbers::pi * i / 12;
      const double longitude = 2.0 * std::numbers::pi * j / 8;
      const Vector3d p =
          kRadius * Vector3d(std::cos(latitude), std::sin(latitude) * std::cos(longitude),
                             std::sin(latitude) * std::sin(longitude));
      points.emplace_back(Vector3d(4.0, 0.0, 0.0) + p);
      points.emplace_back(Vector3d(1.0, 0.0, 0.0) - p);
    }
  }
  // More points on one side do not pull the axis there
  for (const double x : {1.0, 2.0, 3.0, 4.0}) points.emplace_back(x, kRadius, 0.0);
  Capsule capsule = EncloseInCapsule(points);
  if (capsule.a.x() > capsule.b.x()) std::swap(capsule.a, capsule.b);
  EXPECT_NEAR(capsule.radius, kRadius, 1e-12);
  EXPECT_TRUE(IsNear(capsule.a, Vector3d(1.0, 0.0, 0.0), 1e-6));
  EXPECT_TRUE(IsNear(capsule.b, Vector3d(4.0, 0.0, 0.0), 1e-6));
}

// Small details of a mesh can have most of its vertices, here a flange at one end of a rod
TEST(EncloseInCapsuleTest, HasTheDirectionOfABodyAndNotOfItsDetails) {
  std::vector<Vector3d> points;
  const auto add_circle = [&](double x, double radius, int count) {
    for (int i = 0; i < count; ++i) {
      const double angle = 2.0 * std::numbers::pi * i / count;
      points.emplace_back(x, radius * std::cos(angle), radius * std::sin(angle));
    }
  };
  add_circle(0.0, 0.1, 1000);
  add_circle(1.0, 0.05, 4);
  const Capsule capsule = EncloseInCapsule(points);
  EXPECT_NEAR(capsule.radius, 0.1, 1e-12);
  EXPECT_LT((capsule.a - capsule.b).norm(), 1.0);
}

TEST(EncloseInCapsuleTest, OneOrTwoPoints) {
  const Vector3d p(1.0, 2.0, 3.0);
  const Capsule sphere = EncloseInCapsule(std::vector<Vector3d>{p});
  EXPECT_EQ(sphere.a, p);
  EXPECT_EQ(sphere.b, p);
  EXPECT_EQ(sphere.radius, 0.0);
  const Capsule segment = EncloseInCapsule(std::vector<Vector3d>{p, p + Vector3d(3.0, 4.0, 0.0)});
  EXPECT_NEAR(segment.radius, 0.0, 1e-7);
  EXPECT_NEAR((segment.a - segment.b).norm(), 5.0, 1e-7);
}

TEST(EncloseInCapsuleTest, RejectsWrongPoints) {
  ExpectMessage("EncloseInCapsule: there are no points", [] { (void)EncloseInCapsule({}); });
  for (const double wrong :
       {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    const std::vector<Vector3d> points{Vector3d::Zero(), {0.0, wrong, 0.0}, Vector3d::Ones()};
    ExpectMessage("EncloseInCapsule: a point is NaN or infinite",
                  [&] { (void)EncloseInCapsule(points); });
  }
}

}  // namespace
}  // namespace axode
