/// @file
/// Arguments and results of the functions for Python.
#ifndef AXODE_PYTHON_SRC_ARGUMENTS_H_
#define AXODE_PYTHON_SRC_ARGUMENTS_H_

#include <axode/mechanics/status.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/is_rigid.h>
#include <axode/spatial/pose.h>
#include <overdot/order.h>
#include <overdot/python/arguments.h>
#include <overdot/python/array.h>
#include <overdot/python/numpy.h>
#include <overdot/transform.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <nanobind/nanobind.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace axode::python {

namespace nb = nanobind;

using overdot::python::AnyArray;
using overdot::python::AnyResult;
using overdot::python::Array;
using overdot::python::ToPython;

/// The type `T`, which is given for `double`, with numbers that know `kOrder` derivatives: `T`
/// itself if there are none.
template <typename T, int kOrder>
using With = typename overdot::python::Rebind<T, NumberWith<kOrder>>::type;

/// Raises an error if an argument knows too few derivatives. In C++, this does not compile.
inline void RequireOrder(int order, int needed, const char* name) {
  if (order >= needed) return;
  const std::string message = "the order of " + std::string(name) + " has to be at least " +
                              std::to_string(needed) + ", but it is " + std::to_string(order);
  throw nb::value_error(message.c_str());
}

/// The number of derivatives that an array knows, which is none for a plain array.
[[nodiscard]] inline int OrderOf(const AnyArray& x) {
  if (x.has_derivatives()) return nb::inst_ptr<Array>(x.object)->order();
  return overdot::python::IsPlainNumber(x.object) ? overdot::kConstant : 0;
}

/// An argument that has to know at least `kOrder` derivatives. A plain array is fine if none are
/// needed.
///
/// @param name  of the argument, for errors
template <typename T, int kOrder>
[[nodiscard]] With<T, kOrder> FromPython(const AnyArray& x, const char* name) {
  if (x.has_derivatives()) {
    const Array& array = *nb::inst_ptr<Array>(x.object);
    RequireOrder(array.order(), kOrder, name);
    if constexpr (kOrder == 0) {
      return overdot::python::ValueFromArray<T>(array);
    } else {
      return overdot::python::FromArray<T, kOrder>(array);
    }
  }
  if constexpr (kOrder == 0) {
    return overdot::python::FromPlain<T>(x.object);
  } else {
    if constexpr (std::is_same_v<T, double>) {
      if (overdot::python::IsPlainNumber(x.object)) return overdot::python::FromPlain<T>(x.object);
    }
    overdot::python::ThrowPlainArray(name);
  }
}

/// Raises an error if a matrix is no pose, for example because its rotation matrix is transposed
/// and scaled.
inline void RequireRigid(const Eigen::Isometry3d& pose, const char* name) {
  if (internal::IsRigid(pose)) return;
  const std::string message = std::string(name) +
                              " is no rigid transformation: the columns of its rotation matrix "
                              "have to be orthogonal unit vectors that form a right-handed frame";
  throw nb::value_error(message.c_str());
}
template <int kOrder>
void RequireRigid(const Pose<overdot::Number<kOrder>>& pose, const char* name) {
  RequireRigid(Value(pose), name);
}

/// A pose from an argument that has to know at least `kOrder` derivatives.
template <int kOrder>
[[nodiscard]] PoseWith<kOrder> PoseFromPython(const AnyArray& x, const char* name) {
  const PoseWith<kOrder> pose = FromPython<Eigen::Isometry3d, kOrder>(x, name);
  RequireRigid(pose, name);
  return pose;
}

/// An argument without derivatives: one number for all rows of something, or an array.
struct NumberOrArray {
  nb::handle object;

  [[nodiscard]] bool is_number() const { return overdot::python::IsPlainNumber(object); }
};
/// Calls `f` with the number, or with the array as an object of the type `T`.
template <typename T, typename F>
decltype(auto) VisitNumberOrArray(const NumberOrArray& x, const F& f) {
  if (x.is_number()) return f(overdot::python::FromPlain<double>(x.object));
  return f(overdot::python::FromPlain<T>(x.object));
}

/// A result that is a number: a plain one, or one with derivatives.
struct AnyNumber {
  nb::object object;
};

/// A calculation was not possible in the present configuration. The functions that return a
/// `Status` in C++ raise this error instead, because it would be easy to forget the check.
class SingularityError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};
inline void CheckStatus(const Status& status) {
  if (!status.ok()) throw SingularityError(status.message());
}

/// A result that is computed for the caller, who may change it.
template <typename T>
[[nodiscard]] AnyResult Result(const T& x) {
  return {ToPython(x)};
}

/// A result that belongs to an object. It is a copy, too, so it stays the same if the object
/// changes. Its entries cannot be changed, because this would have no influence on the object.
template <typename T>
[[nodiscard]] AnyResult ReadOnly(const T& x) {
  nb::object result = ToPython(x);
  if (!nb::isinstance<Array>(result)) result.attr("setflags")(nb::arg("write") = false);
  return {std::move(result)};
}

/// The same for a number.
template <typename T>
[[nodiscard]] AnyNumber NumberResult(const T& x) {
  return {ToPython(x)};
}

}  // namespace axode::python

// The names below are those of nanobind
namespace nanobind::detail {

/// Plain poses are 4 x 4 matrices in Python.
template <>
struct type_caster<Eigen::Isometry3d> {
  NB_TYPE_CASTER(Eigen::Isometry3d,
                 io_name("numpy.typing.ArrayLike", "numpy.typing.NDArray[numpy.float64]"))

  bool from_python(handle src, std::uint32_t /*flags*/, cleanup_list* /*cleanup*/) {
    value = overdot::python::FromPlain<Eigen::Isometry3d>(src);
    axode::python::RequireRigid(value, "the pose");
    return true;
  }
  static handle from_cpp(const Eigen::Isometry3d& src, rv_policy /*policy*/,
                         cleanup_list* /*cleanup*/) {
    return overdot::python::ToNumpy(src.matrix()).release();
  }
};

template <>
struct type_caster<axode::python::NumberOrArray> {
  NB_TYPE_CASTER(axode::python::NumberOrArray, const_name("numpy.typing.ArrayLike"))

  bool from_python(handle src, std::uint32_t /*flags*/, cleanup_list* /*cleanup*/) {
    value.object = src;
    return true;
  }
};

template <>
struct type_caster<axode::python::AnyNumber> {
  NB_TYPE_CASTER(axode::python::AnyNumber, const_name("float | overdot.Array"))

  static handle from_cpp(const axode::python::AnyNumber& src, rv_policy /*policy*/,
                         cleanup_list* /*cleanup*/) {
    return object(src.object).release();
  }
};

}  // namespace nanobind::detail

#endif  // AXODE_PYTHON_SRC_ARGUMENTS_H_
