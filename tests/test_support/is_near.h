/// @file
/// Comparison of matrices.
#ifndef TEST_SUPPORT_IS_NEAR_H_
#define TEST_SUPPORT_IS_NEAR_H_

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace test_support {

/// Whether two matrices agree up to rounding errors: `EXPECT_TRUE(IsNear(a, b, 1e-14))`. Processors
/// round differently, so the norm of the difference may be `tolerance * (1 + ‖b‖)`.
template <typename A, typename B>
[[nodiscard]] testing::AssertionResult IsNear(const Eigen::MatrixBase<A>& a,
                                              const Eigen::MatrixBase<B>& b, double tolerance) {
  if (a.rows() != b.rows() || a.cols() != b.cols()) {
    return testing::AssertionFailure() << a.rows() << " x " << a.cols() << " entries instead of "
                                       << b.rows() << " x " << b.cols();
  }
  const double distance = (a - b).norm();
  const double limit = tolerance * (1.0 + b.norm());
  if (distance <= limit) return testing::AssertionSuccess();
  return testing::AssertionFailure() << "\n"
                                     << a << "\nand\n"
                                     << b << "\ndiffer by " << distance << ", not " << limit;
}

}  // namespace test_support

#endif  // TEST_SUPPORT_IS_NEAR_H_
