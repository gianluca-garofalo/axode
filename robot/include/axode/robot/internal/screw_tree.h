/// @file
/// How the screws of a robot depend on each other, and which of them share a degree of freedom.
#ifndef AXODE_ROBOT_INTERNAL_SCREW_TREE_H_
#define AXODE_ROBOT_INTERNAL_SCREW_TREE_H_

#include <axode/robot/joint.h>
#include <axode/robot/robot_model.h>

#include <cstddef>

namespace axode::internal {

/// The screws of a robot; `Screw` explains what they are. The model has to exist as long as this
/// object.
///
/// An algorithm computes the results screw by screw. If several of them share a degree of freedom,
/// what they contribute to its entries has to be added up:
///
/// @code
/// tree.Prepare(matrix);
/// for (int j = tree.size() - 1; j >= 0; --j) {
///   for (int i = j; i >= 0; i = tree[i].parent) tree.Add(..., matrix(tree[i].dof, tree[j].dof));
/// }
/// @endcode
class ScrewTree {
 public:
  explicit ScrewTree(const RobotModel& model)
      : data_(*model.data_),
        size_(static_cast<int>(data_.screws.size())),
        has_shared_dofs_(size_ > data_.nv) {}

  /// Number of screws.
  [[nodiscard]] int size() const { return size_; }
  [[nodiscard]] const Screw& operator[](int screw) const {
    return data_.screws[static_cast<std::size_t>(screw)];
  }

  /// The first screw of the joint of a body, if it has any.
  [[nodiscard]] int First(const Body& body) const { return Last(body.id) - body.joint.nv() + 1; }
  /// The last screw that moves a body, or -1 if it cannot move.
  [[nodiscard]] int Last(BodyId body) const {
    return data_.last_screws[static_cast<std::size_t>(body.number())];
  }

  /// Whether some of the screws share a degree of freedom.
  [[nodiscard]] bool has_shared_dofs() const { return has_shared_dofs_; }
  /// Makes a matrix ready for `Add`. The entries for screws on different branches have to be zero.
  template <typename Matrix>
  void Prepare(Matrix& matrix) const {
    if (has_shared_dofs_) matrix.setZero();
  }
  /// Adds what one or two screws contribute to the entry of their degrees of freedom. If no screws
  /// share one, this is all, so `Prepare` does not have to do anything.
  template <typename T, typename Entry>
  void Add(const T& contribution, Entry&& entry) const {
    if (has_shared_dofs_) {
      entry += contribution;
    } else {
      entry = contribution;
    }
  }
  /// The largest number of screws that share a degree of freedom, or more.
  [[nodiscard]] int MaxNumSharing() const { return size_ - data_.nv + 1; }

  /// Whether the screw `other` moves together with the bodies that are moved by `screw`. Both have
  /// to be on the way from the world to the same body.
  [[nodiscard]] bool Moves(int screw, int other) const {
    if (screw < other) return true;
    // The axes of a spherical or a free joint are fixed to its body, so all of them move
    const BodyId body = (*this)[screw].body;
    return body == (*this)[other].body &&
           data_.bodies[static_cast<std::size_t>(body.number())].joint.type() !=
               Joint::Type::kScrews;
  }

 private:
  const RobotData& data_;
  int size_;
  bool has_shared_dofs_;
};

}  // namespace axode::internal

#endif  // AXODE_ROBOT_INTERNAL_SCREW_TREE_H_
