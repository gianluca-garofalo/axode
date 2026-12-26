/// @file
/// Checks of arguments.
#ifndef AXODE_SPATIAL_INTERNAL_REQUIRE_H_
#define AXODE_SPATIAL_INTERNAL_REQUIRE_H_

#include <Eigen/Core>

#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

// A program can contain code that is compiled with and code that is compiled without exceptions.
// These functions have different names in both, so that the linker does not mix them up.
#ifdef __cpp_exceptions
namespace axode::internal::inline with_exceptions {
#else
namespace axode::internal::inline without_exceptions {
#endif

/// Throws an exception of the given type. Code that is compiled without exceptions writes the
/// message to `stderr` and calls `std::terminate`, where an exception that nobody catches ends as
/// well.
template <typename Error>
[[noreturn]] void Throw(const char* message) {
#ifdef __cpp_exceptions
  throw Error(message);
#else
  (void)std::fputs(message, stderr);
  (void)std::fputs("\n", stderr);
  std::terminate();
#endif
}
template <typename Error>
[[noreturn]] void Throw(const std::string& message) {
  Throw<Error>(message.c_str());
}

/// Throws `std::invalid_argument` with the given message if the condition is not satisfied.
inline void Require(bool condition, const char* message) {
  if (!condition) [[unlikely]] {
    Throw<std::invalid_argument>(message);
  }
}

[[noreturn]] inline void ThrowWrongSize(const char* what, Eigen::Index size,
                                        Eigen::Index expected) {
  Throw<std::invalid_argument>(std::string(what) + " has size " + std::to_string(size) +
                               " instead of " + std::to_string(expected));
}
[[noreturn]] inline void ThrowWrongSize(const char* what, Eigen::Index rows, Eigen::Index cols,
                                        Eigen::Index expected_rows, Eigen::Index expected_cols) {
  Throw<std::invalid_argument>(
      std::string(what) + " has size " + std::to_string(rows) + " x " + std::to_string(cols) +
      " instead of " + std::to_string(expected_rows) + " x " + std::to_string(expected_cols));
}

/// Throws `std::invalid_argument` if a vector does not have the expected size: "Update: the
/// configuration has size 12 instead of 13" for `what = "Update: the configuration"`.
template <typename Derived>
void RequireSize(const Eigen::EigenBase<Derived>& x, Eigen::Index size, const char* what) {
  if (x.size() != size) ThrowWrongSize(what, x.size(), size);
}
/// The same for a matrix: "PdPlus: the stiffness has size 6 x 1 instead of 6 x 6".
template <typename Derived>
void RequireSize(const Eigen::EigenBase<Derived>& x, Eigen::Index rows, Eigen::Index cols,
                 const char* what) {
  if (x.rows() != rows || x.cols() != cols) ThrowWrongSize(what, x.rows(), x.cols(), rows, cols);
}

}  // namespace axode::internal

#endif  // AXODE_SPATIAL_INTERNAL_REQUIRE_H_
