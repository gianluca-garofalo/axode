#include "test_support/expect_message.h"
#include "test_support/is_near.h"
#include "test_support/samples.h"

#include <axode/robot/joint.h>
#include <axode/spatial/exponential.h>
#include <axode/spatial/pose.h>
#include <axode/spatial/types.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>

namespace axode {
namespace {

using Eigen::AngleAxisd;
using Eigen::Translation3d;
using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::VectorXd;
using test_support::IsNear;
using test_support::SomeMatrix;
using test_support::SomePose;

const Vector3d kPoint(0.1, -0.2, 0.3);
const Vector3d kAxis(1.0, 2.0, -2.0);  // with the length 3
const Vector3d kOtherAxis(-1.0, 0.5, 0.0);

const std::map<std::string, Joint> kJoints = {
    {"fixed", Joint::Fixed()},
    {"revolute", Joint::Revolute(kAxis, kPoint)},
    {"prismatic", Joint::Prismatic(kAxis)},
    {"helical", Joint::Helical(kAxis, 0.05, kPoint)},
    {"universal", Joint::Universal(kAxis, kOtherAxis, kPoint)},
    {"planar", Joint::Planar(kAxis)},
    {"screws", Joint::Screws(SomeMatrix(0.0, 6, 6))},
    {"spherical", Joint::Spherical(kPoint)},
    {"free", Joint::Free()},
};

VectorXd SomeVelocity(const Joint& joint, int seed) { return SomeMatrix(0.0, joint.nv(), 1, seed); }

VectorXd SomeConfiguration(const Joint& joint) {
  return joint.Integrate(joint.NeutralConfiguration(), SomeVelocity(joint, 1));
}

VectorXd Coordinate(double q) { return VectorXd::Constant(1, q); }

testing::AssertionResult IsNear(const Pose<double>& a, const Pose<double>& b, double tolerance) {
  return test_support::IsNear(a.matrix(), b.matrix(), tolerance);
}

// ---------------------------------------------------------------------------------------------
// Every type of joint
// ---------------------------------------------------------------------------------------------

TEST(JointTest, DoesNotMoveByDefault) {
  EXPECT_EQ(Joint().type(), Joint::Type::kFixed);
  EXPECT_EQ(Joint().nq(), 0);
  EXPECT_EQ(Joint().nv(), 0);
  EXPECT_EQ(Joint().Transform(VectorXd()).matrix(), Pose<double>::Identity().matrix());
}

TEST(JointTest, SizesOfTheConfigurationAndTheVelocity) {
  const auto expect_sizes = [](const std::string& name, int nq, int nv) {
    EXPECT_EQ(kJoints.at(name).nq(), nq) << name;
    EXPECT_EQ(kJoints.at(name).nv(), nv) << name;
  };
  expect_sizes("revolute", 1, 1);
  expect_sizes("universal", 2, 2);
  expect_sizes("planar", 3, 3);
  expect_sizes("screws", 6, 6);
  expect_sizes("spherical", 4, 3);
  expect_sizes("free", 7, 6);
}

TEST(JointTest, NothingMovesInTheNeutralConfiguration) {
  for (const auto& [name, joint] : kJoints) {
    const VectorXd q = joint.NeutralConfiguration();
    EXPECT_EQ(q.size(), joint.nq()) << name;
    EXPECT_TRUE(IsNear(joint.Transform(q), Pose<double>::Identity(), 1e-14)) << name;
  }
}

TEST(JointTest, TwistsDescribeTheVelocityInTheNeutralConfiguration) {
  constexpr double kStep = 1e-5;
  for (const auto& [name, joint] : kJoints) {
    const VectorXd neutral = joint.NeutralConfiguration();
    const VectorXd v = SomeVelocity(joint, 2);
    const Pose<double> before = joint.Transform(joint.Integrate(neutral, -kStep * v));
    const Pose<double> after = joint.Transform(joint.Integrate(neutral, kStep * v));
    const Vector6<double> twist = Log(before.inverse() * after) / (2.0 * kStep);
    EXPECT_TRUE(IsNear(joint.Twists() * v, twist, 1e-9)) << name;
  }
}

TEST(JointTest, DifferenceIsTheInverseOfIntegrate) {
  for (const auto& [name, joint] : kJoints) {
    const VectorXd q = SomeConfiguration(joint);
    const VectorXd v = SomeVelocity(joint, 2);
    EXPECT_TRUE(IsNear(joint.Difference(q, joint.Integrate(q, v)), v, 1e-14)) << name;
  }
}

// Users expected the velocity with which they had made the second quaternion:
// https://stackoverflow.com/questions/64772019
TEST(JointTest, DifferenceTurnsTheShorterWay) {
  const Joint ball = Joint::Spherical();
  const VectorXd q = SomeConfiguration(ball);
  const Vector3d axis = Vector3d(1.0, 2.0, 3.0).normalized();
  const VectorXd difference = ball.Difference(q, ball.Integrate(q, 4.0 * axis));
  EXPECT_TRUE(IsNear(difference, (4.0 - 2.0 * std::numbers::pi) * axis, 1e-14));
  const Joint hinge = Joint::Revolute(kAxis);  // counts its turns
  EXPECT_EQ(hinge.Difference(Coordinate(-5.0), Coordinate(5.0)), Coordinate(10.0));
}

TEST(JointTest, VectorsOfAWrongSizeAreRejected) {
  for (const auto& [name, joint] : kJoints) {
    const VectorXd q = joint.NeutralConfiguration();
    const VectorXd v = SomeVelocity(joint, 1);
    const VectorXd wrong = VectorXd::Ones(joint.nq() + 1);
    EXPECT_THROW((void)joint.Transform(wrong), std::invalid_argument) << name;
    EXPECT_THROW((void)joint.Integrate(wrong, v), std::invalid_argument) << name;
    EXPECT_THROW((void)joint.Integrate(q, wrong), std::invalid_argument) << name;
    EXPECT_THROW((void)joint.Difference(wrong, q), std::invalid_argument) << name;
    EXPECT_THROW((void)joint.Difference(q, wrong), std::invalid_argument) << name;
    EXPECT_THROW((void)joint.Normalize(wrong), std::invalid_argument) << name;
  }
}

// ---------------------------------------------------------------------------------------------
// Screws
// ---------------------------------------------------------------------------------------------

TEST(JointTest, RevoluteTurnsAboutAnAxisThroughAPoint) {
  const Pose<double> expected =
      Translation3d(kPoint) * AngleAxisd(1.2, kAxis.normalized()) * Translation3d(-kPoint);
  EXPECT_TRUE(IsNear(Joint::Revolute(kAxis, kPoint).Transform(Coordinate(1.2)), expected, 1e-14));
}

TEST(JointTest, PrismaticMovesByTheDistance) {
  const Pose<double> expected(Translation3d(1.2 * kAxis.normalized()));
  EXPECT_TRUE(IsNear(Joint::Prismatic(kAxis).Transform(Coordinate(1.2)), expected, 1e-14));
}

TEST(JointTest, HelicalAlsoMovesAlongItsAxis) {
  const Pose<double> expected = Translation3d(0.05 * 1.2 * kAxis.normalized()) *
                                Joint::Revolute(kAxis, kPoint).Transform(Coordinate(1.2));
  EXPECT_TRUE(
      IsNear(Joint::Helical(kAxis, 0.05, kPoint).Transform(Coordinate(1.2)), expected, 1e-14));
}

TEST(JointTest, FirstAxisOfAUniversalJointIsFixedToTheParent) {
  const Pose<double> expected = Translation3d(kPoint) * AngleAxisd(0.3, kAxis.normalized()) *
                                AngleAxisd(0.7, kOtherAxis.normalized()) * Translation3d(-kPoint);
  const Joint joint = Joint::Universal(kAxis, kOtherAxis, kPoint);
  EXPECT_TRUE(IsNear(joint.Transform(Vector2d(0.3, 0.7)), expected, 1e-14));
}

TEST(JointTest, PlanarStaysInThePlane) {
  const Vector3d normal = kAxis.normalized();
  const Pose<double> pose = Joint::Planar(kAxis).Transform(Vector3d(0.4, -0.3, 1.2));
  EXPECT_NEAR(normal.dot(pose.translation()), 0.0, 1e-14);
  EXPECT_NEAR(pose.translation().norm(), 0.5, 1e-14);
  EXPECT_TRUE(IsNear(pose.linear(), AngleAxisd(1.2, normal).toRotationMatrix(), 1e-14));
}

TEST(JointTest, PlanarFollowsTheOrderOfTheAxes) {
  const auto translation = [](const Vector3d& normal) -> Vector3d {
    return Joint::Planar(normal).Transform(Vector3d(1.0, 2.0, 0.0)).translation();
  };
  EXPECT_TRUE(IsNear(translation(Vector3d::UnitX()), Vector3d(0.0, 1.0, 2.0), 1e-14));
  EXPECT_TRUE(IsNear(translation(Vector3d::UnitY()), Vector3d(2.0, 0.0, 1.0), 1e-14));
  EXPECT_TRUE(IsNear(translation(Vector3d::UnitZ()), Vector3d(1.0, 2.0, 0.0), 1e-14));
}

TEST(JointTest, ScrewsFollowEachOther) {
  Matrix6X<double> twists(6, 2);
  twists << Joint::Helical(kAxis, 0.05, kPoint).Twists(),
      2.0 * Joint::Prismatic(kOtherAxis).Twists();  // the coordinate is half the distance
  const Pose<double> expected = Joint::Helical(kAxis, 0.05, kPoint).Transform(Coordinate(0.3)) *
                                Joint::Prismatic(kOtherAxis).Transform(Coordinate(1.4));
  EXPECT_TRUE(IsNear(Joint::Screws(twists).Transform(Vector2d(0.3, 0.7)), expected, 1e-14));
}

TEST(JointTest, ScrewsMayTurnByTinyAngles) {
  for (const double rate : {1.0, 1e-3, 1e-6, 1e-9, 1e-100, 1e-160, 0.0}) {
    Vector6<double> twist = SomeMatrix(0.0, 6, 1);
    twist.tail<3>() *= rate;
    const Pose<double> pose = Joint::Screws(twist).Transform(Coordinate(1.2));
    EXPECT_TRUE(IsNear(pose, Exp(1.2 * twist), 1e-14)) << rate;
  }
}

TEST(JointTest, ImpossibleScrewsAreRejected) {
  const Vector3d zero = Vector3d::Zero();
  EXPECT_THROW((void)Joint::Revolute(zero), std::invalid_argument);
  EXPECT_THROW((void)Joint::Prismatic(zero), std::invalid_argument);
  EXPECT_THROW((void)Joint::Planar(zero), std::invalid_argument);
  EXPECT_THROW((void)Joint::Screws(Matrix6X<double>(6, 0)), std::invalid_argument);
  EXPECT_THROW((void)Joint::Screws(Matrix6X<double>::Ones(6, 7)), std::invalid_argument);
  EXPECT_THROW((void)Joint::Screws(Matrix6X<double>::Zero(6, 1)), std::invalid_argument);
  EXPECT_THROW((void)Joint::Screws(Matrix6X<double>::Constant(6, 1, NAN)), std::invalid_argument);
}

// ---------------------------------------------------------------------------------------------
// Spherical and free joints
// ---------------------------------------------------------------------------------------------

TEST(JointTest, ScalarPartOfAQuaternionComesFirst) {
  const Eigen::Vector4d q(std::cos(0.6), std::sin(0.6), 0.0, 0.0);
  const Eigen::Matrix3d turn = AngleAxisd(1.2, Vector3d::UnitX()).toRotationMatrix();
  EXPECT_TRUE(IsNear(Joint::Spherical().Transform(q).linear(), turn, 1e-14));
  Eigen::Vector<double, 7> free;
  free.head<3>() = kPoint;
  free.tail<4>() = q;
  EXPECT_TRUE(
      IsNear(Joint::Free().Transform(free), Translation3d(kPoint) * Pose<double>(turn), 1e-14));
}

TEST(JointTest, SphericalKeepsItsCenterInPlace) {
  const Joint joint = Joint::Spherical(kPoint);
  EXPECT_TRUE(IsNear(joint.Transform(SomeConfiguration(joint)) * kPoint, kPoint, 1e-14));
}

TEST(JointTest, ConfigurationFromPoseIsTheInverseOfTransform) {
  for (int seed = 0; seed < 100; ++seed) {
    const Pose<double> pose = SomePose(0.0, seed);
    const VectorXd q = Joint::Free().ConfigurationFromPose(pose);
    EXPECT_NEAR(q.tail<4>().norm(), 1.0, 1e-14);
    EXPECT_TRUE(IsNear(Joint::Free().Transform(q), pose, 1e-14));
    const Joint spherical = Joint::Spherical(kPoint);
    EXPECT_TRUE(IsNear(spherical.Transform(spherical.ConfigurationFromPose(pose)).linear(),
                       pose.linear(), 1e-14));
  }
  EXPECT_THROW((void)Joint::Revolute(kAxis).ConfigurationFromPose(SomePose(0.0)),
               std::invalid_argument);
  Pose<double> mirrored = SomePose(0.0);
  mirrored.linear() *= -1.0;
  test_support::ExpectMessage("the pose is no rigid transformation",
                              [&] { (void)Joint::Free().ConfigurationFromPose(mirrored); });
}

TEST(JointTest, VelocityIsGivenAlongTheAxesOfTheChild) {
  const Joint joint = Joint::Free();
  const VectorXd q = SomeConfiguration(joint);
  const Vector6<double> v = SomeVelocity(joint, 2);
  EXPECT_TRUE(IsNear(joint.Transform(joint.Integrate(q, v)), joint.Transform(q) * Exp(v), 1e-14));
}

TEST(JointTest, QuaternionsDoNotJumpDuringTheIntegration) {
  const Joint joint = Joint::Spherical();
  const Vector3d v = 0.1 * kAxis;
  VectorXd q = joint.NeutralConfiguration();
  for (int i = 0; i < 100; ++i) {  // almost five turns
    const VectorXd next = joint.Integrate(q, v);
    EXPECT_NEAR((next - q).norm(), 2.0 * std::sin(0.25 * v.norm()), 1e-14);
    q = next;
  }
  EXPECT_NEAR(q.norm(), 1.0, 1e-14);
}

TEST(JointTest, QuaternionsNeedNotHaveUnitLength) {
  for (const std::string name : {"spherical", "free"}) {
    const Joint& joint = kJoints.at(name);
    const VectorXd q = SomeConfiguration(joint);
    VectorXd longer = q;
    longer.tail<4>() *= 1.5;
    const VectorXd v = SomeVelocity(joint, 2);
    EXPECT_TRUE(IsNear(joint.Normalize(longer), q, 1e-14));
    EXPECT_TRUE(IsNear(joint.Transform(longer), joint.Transform(q), 1e-14));
    EXPECT_TRUE(IsNear(joint.Integrate(longer, v), joint.Integrate(q, v), 1e-14));
    EXPECT_TRUE(IsNear(joint.Difference(longer, q), VectorXd::Zero(joint.nv()), 1e-14));
  }
}

TEST(JointTest, ZerosAreNotAConfigurationWithAQuaternion) {
  const VectorXd zeros = VectorXd::Zero(7);
  EXPECT_THROW((void)Joint::Free().Transform(zeros), std::invalid_argument);
  test_support::ExpectMessage("NeutralConfiguration()",
                              [&] { (void)Joint::Free().Normalize(zeros); });
}

}  // namespace
}  // namespace axode
