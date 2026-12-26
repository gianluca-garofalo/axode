/// @file
/// Results that are written into an argument.
#ifndef AXODE_MECHANICS_INTERNAL_ORDER_OF_RESULT_H_
#define AXODE_MECHANICS_INTERNAL_ORDER_OF_RESULT_H_

#include <overdot/order.h>

#include <type_traits>

namespace axode::internal {

/// How many time derivatives a function has to compute for a matrix that it writes into. There is
/// no place for any in a plain matrix.
template <typename Result>
inline constexpr int kOrderOfResult = [] {
  using Scalar = typename std::remove_cvref_t<Result>::Scalar;
  if constexpr (std::is_same_v<Scalar, double>) {
    return 0;
  } else {
    return overdot::kOrderOf<Scalar>;
  }
}();

}  // namespace axode::internal

#endif  // AXODE_MECHANICS_INTERNAL_ORDER_OF_RESULT_H_
