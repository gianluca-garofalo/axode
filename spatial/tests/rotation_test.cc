#include "test_support/is_near.h"

#include <axode/spatial/rotation.h>
#include <axode/spatial/twist.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <unsupported/Eigen/AutoDiff>

#include <array>
#include <cmath>
#include <stdexcept>

namespace axode {
namespace {

using Eigen::AngleAxisd;
using Eigen::Matrix3d;
using Eigen::Quaterniond;
using Eigen::Vector3d;
using test_support::IsNear;

using Number = Eigen::AutoDiffScalar<Eigen::Matrix<double, 1, 1>>;

/// Euler angles and their rates.
const Vector3d kAngles(0.3, 0.8, -0.5);
const Vector3d kRates(1.0, -0.7, 2.0);

/// Rotation about the axes `a`, with its rate of change as the derivative of the numbers.
template <typename Rotation>
Rotation Turn(const std::array<int, 3>& a) {
  const auto turn = [&](int i) {
    const Number angle(kAngles[i], Eigen::Matrix<double, 1, 1>(kRates[i]));
    const Eigen::Vector3<Number> axis = Vector3d::Unit(a.at(static_cast<std::size_t>(i)));
    return Eigen::AngleAxis<Number>(angle, axis);
  };
  return Rotation(turn(0) * turn(1) * turn(2));
}

double ValueOf(const Number& x) { return x.value(); }
double RateOf(const Number& x) { return x.derivatives()[0]; }

class RotationTest : public testing::TestWithParam<std::array<int, 3>> {
 protected:
  Eigen::Matrix3<Number> matrix_ = Turn<Eigen::Quaternion<Number>>(GetParam()).toRotationMatrix();
  Eigen::Quaternion<Number> quaternion_ = Turn<Eigen::Quaternion<Number>>(GetParam());
  Vector3d velocity_ = AngularVelocity(matrix_.unaryExpr(&ValueOf), matrix_.unaryExpr(&RateOf));
};

TEST_P(RotationTest, RateOfTheMatrix) {
  EXPECT_TRUE(
      IsNear(Skew(velocity_) * matrix_.unaryExpr(&ValueOf), matrix_.unaryExpr(&RateOf), 1e-14));
}

TEST_P(RotationTest, RateOfTheQuaternion) {
  const Quaterniond value(quaternion_.coeffs().unaryExpr(&ValueOf));
  const Quaterniond rate(quaternion_.coeffs().unaryExpr(&RateOf));
  EXPECT_TRUE(IsNear(AngularVelocity(value, rate), velocity_, 1e-14));
  EXPECT_TRUE(IsNear(QuaternionRate(value, velocity_).coeffs(), rate.coeffs(), 1e-14));
}

TEST_P(RotationTest, RatesOfEulerAngles) {
  const auto [a0, a1, a2] = GetParam();
  EXPECT_TRUE(IsNear(EulerRateMatrix(kAngles, a0, a1, a2) * kRates, velocity_, 1e-14));
}

INSTANTIATE_TEST_SUITE_P(AllSequences, RotationTest,
                         testing::Values(std::array{0, 1, 2}, std::array{0, 2, 1},
                                         std::array{1, 0, 2}, std::array{1, 2, 0},
                                         std::array{2, 0, 1}, std::array{2, 1, 0},
                                         std::array{0, 1, 0}, std::array{0, 2, 0},
                                         std::array{1, 0, 1}, std::array{1, 2, 1},
                                         std::array{2, 0, 2}, std::array{2, 1, 2}));

// The sequence z, y, x is often called 3-2-1
TEST(EulerRateMatrixTest, RejectsAxesThatDoNotExist) {
  EXPECT_THROW((void)EulerRateMatrix(kAngles, 3, 2, 1), std::invalid_argument);
  EXPECT_THROW((void)EulerRateMatrix(kAngles, 0, 1, -1), std::invalid_argument);
}

TEST(ModifiedRodriguesParametersTest, AreTheTangentOfAQuarterOfTheAngle) {
  const Vector3d axis = Vector3d(1.0, 2.0, 3.0).normalized();
  const Vector3d psi = MrpFromQuaternion(Quaterniond(AngleAxisd(0.8, axis)));
  EXPECT_TRUE(IsNear(psi, std::tan(0.2) * axis, 1e-14));
}

TEST(ModifiedRodriguesParametersTest, StandForTheSameRotation) {
  const Vector3d axis = Vector3d(-1.0, 0.5, 2.0).normalized();
  for (const double angle : Eigen::VectorXd(Eigen::VectorXd::LinSpaced(18, 0.0, 11.9))) {
    const Quaterniond q(AngleAxisd(angle, axis));
    const Vector3d psi = MrpFromQuaternion(q);
    EXPECT_LE(psi.norm(), 1.0 + 1e-14);
    EXPECT_NEAR(QuaternionFromMrp(psi).norm(), 1.0, 1e-14);
    EXPECT_TRUE(IsNear(QuaternionFromMrp(psi).toRotationMatrix(), q.toRotationMatrix(), 1e-14));
  }
}

}  // namespace
}  // namespace axode
