/// @file
/// The arm of the examples, and derivatives of its motion by differences.
#ifndef AXODE_TESTS_QUESTIONS_ARM_H_
#define AXODE_TESTS_QUESTIONS_ARM_H_

#include <axode/robot/robot_model.h>
#include <axode/urdf/urdf.h>

#include <Eigen/Core>

namespace questions {

/// An arm with seven joints in a state that is not special. Its file is in the folder in which the
/// tests run.
struct Arm {
  axode::RobotModel model = axode::LoadUrdf("arm.urdf");
  Eigen::VectorXd q{{0.1, 0.5, -0.3, 1.2, 0.4, 0.9, -0.2}};
  Eigen::VectorXd v{{0.3, -0.7, 0.4, 0.9, -1.1, 0.6, 0.8}};
  Eigen::VectorXd a{{1.0, -2.0, 0.5, 1.5, -1.0, 2.0, -0.5}};
};

/// The rate of a function of time at zero. Its error is about 1e-11.
template <typename F>
[[nodiscard]] Eigen::MatrixXd RateAtZero(const F& function) {
  constexpr double kStep = 1e-3;
  const Eigen::MatrixXd near = function(kStep) - function(-kStep);
  const Eigen::MatrixXd far = function(2.0 * kStep) - function(-2.0 * kStep);
  return (8.0 * near - far) / (12.0 * kStep);
}

}  // namespace questions

#endif  // AXODE_TESTS_QUESTIONS_ARM_H_
