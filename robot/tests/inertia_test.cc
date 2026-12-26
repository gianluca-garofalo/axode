#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/robot/inertia.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <stdexcept>

namespace axode {
namespace {

using Eigen::Index;
using Eigen::Matrix3d;
using Eigen::Vector3d;
using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

/// A rigid body that consists of point masses: one per column, `[x; y; z; mass]`.
using Points = Eigen::Matrix4Xd;

Points SomePoints(int seed = 0) {
  Points points = SomeMatrix(0.0, 4, 7, seed);
  points.row(3) = points.row(3).cwiseAbs().array() + 0.1;
  return points;
}

Inertia InertiaOf(const Points& points) {
  Inertia inertia;
  for (const auto& p : points.colwise()) {
    inertia += Inertia::FromCenterOfMass(p[3], p.head<3>(), Matrix3d::Zero());
  }
  return inertia;
}

const Points kPoints = SomePoints();
const Inertia kInertia = InertiaOf(kPoints);
const Pose<double> kPose = SomePose(0.0);
const Vector6<double> kTwist = SomeMatrix(0.0, 6, 1, 1);

TEST(InertiaTest, TurnsTheTwistIntoTheMomentum) {
  Vector6<double> momentum = Vector6<double>::Zero();
  for (const auto& p : kPoints.colwise()) {
    const Vector3d position = p.head<3>();
    const Vector3d velocity = kTwist.head<3>() + kTwist.tail<3>().cross(position);
    momentum.head<3>() += p[3] * velocity;
    momentum.tail<3>() += position.cross(p[3] * velocity);
  }
  EXPECT_TRUE(IsNear(kInertia * kTwist, momentum, 1e-14));
  EXPECT_TRUE(IsNear(kInertia.Matrix() * kTwist, momentum, 1e-14));
}

TEST(InertiaTest, SumIsTheInertiaOfBothBodies) {
  const Points other = SomePoints(1);
  Points both(4, 2 * other.cols());
  both << kPoints, other;
  EXPECT_TRUE(IsNear((kInertia + InertiaOf(other)).Matrix(), InertiaOf(both).Matrix(), 1e-14));
}

TEST(InertiaTest, MapInertiaDescribesTheSameBodyInAnotherFrame) {
  Points mapped = kPoints;
  for (auto p : mapped.colwise()) p.head<3>() = kPose * Vector3d(p.head<3>());
  EXPECT_TRUE(IsNear(MapInertia(kPose, kInertia).Matrix(), InertiaOf(mapped).Matrix(), 1e-14));
}

TEST(InertiaTest, RefersToTheOriginUnlessItSaysOtherwise) {
  const double mass = kPoints.row(3).sum();
  const Vector3d center = kPoints.topRows<3>() * kPoints.row(3).transpose() / mass;
  EXPECT_NEAR(kInertia.mass(), mass, 1e-14);
  EXPECT_TRUE(IsNear(kInertia.CenterOfMass(), center, 1e-14));
  EXPECT_TRUE(IsNear(kInertia.first_moment(), mass * center, 1e-14));

  Points centered = kPoints;
  centered.topRows<3>().colwise() -= center;
  const Matrix3d about_center = InertiaOf(centered).rotational_inertia();
  EXPECT_TRUE(IsNear(kInertia.InertiaAboutCenterOfMass(), about_center, 1e-14));
  EXPECT_TRUE(IsNear(Inertia::FromCenterOfMass(mass, center, about_center).Matrix(),
                     kInertia.Matrix(), 1e-14));
  EXPECT_TRUE(IsNear(Inertia::FromOrigin(mass, center, kInertia.rotational_inertia()).Matrix(),
                     kInertia.Matrix(), 1e-14));
}

TEST(InertiaTest, NoticesInertiasAboutTheWrongPoint) {
  const Vector3d center(0.0, 0.0, 0.2);
  const Matrix3d about_center = Vector3d(0.02, 0.02, 0.01).asDiagonal();
  EXPECT_THROW((void)Inertia::FromOrigin(3.0, center, about_center), std::invalid_argument);
  // All mass on the line through the origin and the center, with rounded numbers
  const Matrix3d of_a_point = Vector3d(0.12, 0.12, 0.0).asDiagonal();
  EXPECT_NO_THROW((void)Inertia::FromOrigin(3.0, center, of_a_point));
  EXPECT_NO_THROW((void)Inertia::FromOrigin(3.0, center, 0.995 * of_a_point));
  EXPECT_NO_THROW((void)Inertia::FromOrigin(0.0, Vector3d::Zero(), Matrix3d::Zero()));
}

TEST(InertiaTest, WithoutMassThereIsNoCenterOfMass) {
  EXPECT_EQ(Inertia().Matrix(), Matrix6<double>::Zero());
  EXPECT_THROW((void)Inertia().CenterOfMass(), std::invalid_argument);
  EXPECT_THROW((void)Inertia().InertiaAboutCenterOfMass(), std::invalid_argument);
}

TEST(InertiaTest, PseudoInertiaIsTheSecondMomentInHomogeneousCoordinates) {
  Points homogeneous = kPoints;
  homogeneous.row(3).setOnes();
  const Eigen::Matrix4d expected =
      homogeneous * kPoints.row(3).asDiagonal() * homogeneous.transpose();
  EXPECT_TRUE(IsNear(kInertia.PseudoInertia(), expected, 1e-14));
  EXPECT_TRUE(IsNear(Inertia::FromPseudoInertia(expected).Matrix(), kInertia.Matrix(), 1e-14));
}

TEST(InertiaTest, ParametersHaveTheDocumentedOrder) {
  InertialParameters parameters;
  parameters << 1, 2, 3, 4, 5, 6, 7, 8, 9, 10;
  const Inertia inertia = Inertia::FromParameters(parameters);
  EXPECT_EQ(inertia.Parameters(), parameters);
  Matrix3d rotational;
  rotational << 5, 8, 9,  //
      8, 6, 10,           //
      9, 10, 7;
  EXPECT_EQ(inertia.mass(), 1);
  EXPECT_EQ(inertia.first_moment(), Vector3d(2, 3, 4));
  EXPECT_EQ(inertia.rotational_inertia(), rotational);
}

TEST(InertiaTest, FromMatrixRejectsOtherConventions) {
  const Matrix6<double> matrix = kInertia.Matrix();
  EXPECT_TRUE(IsNear(Inertia::FromMatrix(matrix).Matrix(), matrix, 1e-14));
  EXPECT_EQ(Inertia::FromMatrix(Matrix6<double>::Zero()).mass(), 0.0);
  Matrix6<double> angular_first;
  angular_first << matrix.bottomRows<3>().rowwise().reverse(),
      matrix.topRows<3>().rowwise().reverse();
  EXPECT_THROW((void)Inertia::FromMatrix(angular_first), std::invalid_argument);
}

TEST(InertiaTest, OnlyBodiesWithAVolumeArePhysicallyConsistent) {
  for (int seed = 0; seed < 100; ++seed) {
    const Points body = SomePoints(seed);
    EXPECT_TRUE(InertiaOf(body).IsPhysicallyConsistent());
    EXPECT_TRUE(InertiaOf(1e-3 * body).IsPhysicallyConsistent());  // the units do not matter

    // A flat body, a thin rod and a point, turned and shifted
    Points degenerate = body;
    for (Index axis = 0; axis < 3; ++axis) {
      degenerate.row(axis).setZero();
      const Inertia inertia = MapInertia(SomePose(0.0, seed), InertiaOf(degenerate));
      EXPECT_FALSE(inertia.IsPhysicallyConsistent()) << "seed " << seed << ", axis " << axis;
    }
  }
  EXPECT_FALSE(Inertia().IsPhysicallyConsistent());
}

TEST(InertiaTest, PrincipalMomentsMustSatisfyTheTriangleInequality) {
  const auto with_moments = [](double x, double y, double z) {
    return Inertia::FromCenterOfMass(1.0, {0.1, 0.2, 0.3}, Vector3d(x, y, z).asDiagonal());
  };
  EXPECT_TRUE(with_moments(1.0, 1.0, 1.9).IsPhysicallyConsistent());
  EXPECT_FALSE(with_moments(1.0, 1.0, 2.1).IsPhysicallyConsistent());
}

}  // namespace
}  // namespace axode
