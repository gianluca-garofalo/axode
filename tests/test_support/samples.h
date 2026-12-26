/// @file
/// Quantities that are not special in any way.
///
/// All of them are functions of time that accept any type of numbers, also complex ones. Different
/// seeds give different results.
#ifndef TEST_SUPPORT_SAMPLES_H_
#define TEST_SUPPORT_SAMPLES_H_

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>

namespace test_support {

/// A matrix with a condition number below 100 for small matrices, and below 1000 for 40 rows and
/// columns.
template <typename T>
[[nodiscard]] auto SomeMatrix(const T& t, Eigen::Index rows, Eigen::Index cols, int seed = 0) {
  using std::cos;
  using std::exp;
  using std::sin;
  Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> m(rows, cols);
  for (Eigen::Index i = 0; i < rows; ++i) {
    for (Eigen::Index j = 0; j < cols; ++j) {
      const double phase = 0.5 * static_cast<double>((i + 1) * (j + 1)) +
                           0.7 * static_cast<double>(i) + 1.3 * static_cast<double>(j) + 0.9 * seed;
      const double rate = 1.0 + 0.1 * static_cast<double>((3 * i + 5 * j + seed) % 7);
      m(i, j) = sin(rate * t + phase) + 0.3 * cos(2.0 * phase) * exp(-0.5 * rate * t);
    }
  }
  return m;
}

/// A symmetric positive definite matrix that changes over time.
template <typename T>
[[nodiscard]] auto SomeMassMatrix(const T& t, Eigen::Index size, int seed = 0) {
  using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  const Matrix root = SomeMatrix(t, size, size, seed);
  const Matrix identity = Matrix::Identity(size, size);
  return Matrix(root.transpose() * root + identity);
}

/// The pose of a moving frame, with an angle between about one and two.
template <typename T>
[[nodiscard]] Eigen::Transform<T, 3, Eigen::Isometry> SomePose(const T& t, int seed = 0) {
  using std::cos;
  using std::sin;
  const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> x = SomeMatrix(t, 3, 2, seed);
  Eigen::Matrix<T, 3, 3> rotation = Eigen::Matrix<T, 3, 3>::Identity();
  for (Eigen::Index axis = 0; axis < 3; ++axis) {
    Eigen::Matrix<T, 3, 3> turn = Eigen::Matrix<T, 3, 3>::Identity();
    const Eigen::Index i = (axis + 1) % 3;
    const Eigen::Index j = (axis + 2) % 3;
    turn(i, i) = turn(j, j) = cos(x(axis, 0));
    turn(j, i) = sin(x(axis, 0));
    turn(i, j) = -turn(j, i);
    rotation = (rotation * turn).eval();
  }
  Eigen::Transform<T, 3, Eigen::Isometry> pose;
  pose.setIdentity();
  pose.linear() = rotation;
  pose.translation() = x.col(1);
  return pose;
}

}  // namespace test_support

#endif  // TEST_SUPPORT_SAMPLES_H_
