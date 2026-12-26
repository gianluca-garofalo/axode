/// @file
/// Classes with an order that is known at compile time in C++, but only at run time in Python.
#ifndef AXODE_PYTHON_SRC_ORDERS_H_
#define AXODE_PYTHON_SRC_ORDERS_H_

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace axode::python {

/// Calls `f(std::integral_constant<int, k>())` for the order `k`, which turns an order that is known
/// at run time into one that is known at compile time. It can be `kMaxOrder` at most.
template <int kMaxOrder, int kOrder = 0, typename F>
auto WithOrder(int order, const F& f) -> decltype(f(std::integral_constant<int, 0>())) {
  if (order == kOrder) return f(std::integral_constant<int, kOrder>());
  if constexpr (kOrder < kMaxOrder) {
    if (order > kOrder) return WithOrder<kMaxOrder, kOrder + 1>(order, f);
  }
  throw std::invalid_argument("the order has to be between 0 and " + std::to_string(kMaxOrder) +
                              ", but it is " + std::to_string(order));
}

template <template <int> typename T, typename Orders>
struct VariantOf;
template <template <int> typename T, int... k>
struct VariantOf<T, std::integer_sequence<int, k...>> {
  using type = std::variant<T<k>...>;
};

/// An object of one of the types `T<0>`, `T<1>` and so on up to `T<kMaxOrder>`.
template <template <int> typename T, int kMaxOrder>
class AnyOrder {
 public:
  /// A copy of an object.
  template <int k>
  explicit AnyOrder(const T<k>& object) : variant_(std::in_place_index<k>, object) {}
  /// Creates an object of the type `T<order>` from the other arguments.
  template <typename... Arguments>
  explicit AnyOrder(int order, const Arguments&... arguments)
      : variant_(WithOrder<kMaxOrder>(
            order, [&](auto k) { return Variant(std::in_place_index<k>, arguments...); })) {}

  [[nodiscard]] int order() const { return static_cast<int>(variant_.index()); }

  /// Calls `f(object, std::integral_constant<int, k>())` for the object, which is of the type
  /// `T<k>`.
  template <typename F>
  decltype(auto) Visit(const F& f) {
    return std::visit([&](auto& object) -> decltype(auto) { return f(object, OrderOf(object)); },
                      variant_);
  }
  template <typename F>
  decltype(auto) Visit(const F& f) const {
    return std::visit(
        [&](const auto& object) -> decltype(auto) { return f(object, OrderOf(object)); }, variant_);
  }

 private:
  using Variant = typename VariantOf<T, std::make_integer_sequence<int, kMaxOrder + 1>>::type;

  template <int k>
  [[nodiscard]] static std::integral_constant<int, k> OrderOf(const T<k>& /*object*/) {
    return {};
  }

  Variant variant_;
};

}  // namespace axode::python

#endif  // AXODE_PYTHON_SRC_ORDERS_H_
