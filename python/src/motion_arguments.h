/// @file
/// The motion of a robot as arguments of functions for Python.
#ifndef AXODE_PYTHON_SRC_MOTION_ARGUMENTS_H_
#define AXODE_PYTHON_SRC_MOTION_ARGUMENTS_H_

#include "python/src/arguments.h"

#include <Eigen/Core>
#include <nanobind/nanobind.h>

#include <optional>

namespace axode::python {

/// Calls `object.Update(...)` with a motion for which `kOrder` time derivatives of the configuration
/// have to be known.
///
/// There are several ways to describe it, which C++ distinguishes by the types of the arguments.
/// Raises errors that explain what is missing.
template <int kOrder, typename T>
void UpdateWithMotion(T& object, const AnyArray& q, const std::optional<AnyArray>& v,
                      const std::optional<AnyArray>& a) {
  using Eigen::VectorXd;
  const auto require = [](bool condition, const char* message) {
    if (!condition) throw nb::type_error(message);
  };
  if (!v) {
    require(!a, "the acceleration is given, but not the velocity");
    require(kOrder == 0 || q.has_derivatives(),
            "a plain configuration does not tell how it changes: use update(q, v) or update(q, v, "
            "a), or update(overdot.constant(q)) if the robot does not move");
    object.Update(FromPython<VectorXd, kOrder>(q, "q"));
    return;
  }
  if constexpr (kOrder == 0) {
    throw nb::type_error("the velocity is not needed for the order 0: use update(q)");
  } else {
    require(!q.has_derivatives(),
            "the velocity already tells how the configuration changes, which therefore has to be a "
            "plain array: use update(q) or update(overdot.value(q), v)");
    const auto position = FromPython<VectorXd, 0>(q, "q");
    if (!a) {
      require(kOrder == 1 || v->has_derivatives(),
              kOrder == 2
                  ? "a plain velocity does not tell how it changes: use update(q, v, a), or "
                    "update(q, overdot.with_derivatives(v, a, ...))"
                  : "a plain velocity does not tell how it changes: use update(q, "
                    "overdot.with_derivatives(v, a, ...))");
      object.Update(position, FromPython<VectorXd, kOrder - 1>(*v, "v"));
      return;
    }
    require(kOrder != 1, "the acceleration is not needed for the order 1: use update(q, v)");
    require(kOrder <= 2,
            "a plain acceleration does not tell how it changes: use update(q, "
            "overdot.with_derivatives(v, a, ...))");
    if constexpr (kOrder == 2) {
      require(!v->has_derivatives() && !a->has_derivatives(), "update(q, v, a) needs plain arrays");
      object.Update(position, FromPython<VectorXd, 0>(*v, "v"), FromPython<VectorXd, 0>(*a, "a"));
    }
  }
}

}  // namespace axode::python

#endif  // AXODE_PYTHON_SRC_MOTION_ARGUMENTS_H_
