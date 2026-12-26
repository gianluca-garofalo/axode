/// @file
/// Arrays for the inside of algorithms.
#ifndef AXODE_ROBOT_INTERNAL_ARRAYS_H_
#define AXODE_ROBOT_INTERNAL_ARRAYS_H_

#include <axode/mechanics/internal/taylor.h>
#include <axode/robot/robot_model.h>

#include <Eigen/Core>

#include <cstddef>
#include <vector>

namespace axode::internal {

/// The parts of a twist `[v; ω]` or of a wrench `[f; n]`.
///
/// The algorithms calculate with them rather than with complete vectors, which takes less time: a
/// processor that has written two parts to the memory has to wait before it can read parts of both
/// of them at once, and that is what the vector instructions for six entries do.
template <typename Vector>
[[nodiscard]] auto Linear(Vector&& x) {
  return x.template head<3>();
}
template <typename Vector>
[[nodiscard]] auto Angular(Vector&& x) {
  return x.template tail<3>();
}

/// One element per body, including the world.
template <typename T>
class BodyArray {
 public:
  BodyArray() = default;
  explicit BodyArray(const RobotModel& model) : elements_(model.bodies().size()) {}
  BodyArray(const RobotModel& model, const T& value) : elements_(model.bodies().size(), value) {}

  [[nodiscard]] T& operator[](BodyId body) {
    return elements_[static_cast<std::size_t>(body.number())];
  }
  [[nodiscard]] const T& operator[](BodyId body) const {
    return elements_[static_cast<std::size_t>(body.number())];
  }

 private:
  std::vector<T> elements_;
};

}  // namespace axode::internal

#endif  // AXODE_ROBOT_INTERNAL_ARRAYS_H_
