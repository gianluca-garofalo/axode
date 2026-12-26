/// @file
/// The classes for Python, whose order is only known at run time.
///
/// In C++, the order of `Kinematics<2>` is a part of its type. Python has a single class
/// `Kinematics`, and an object of it contains one of these types.
#ifndef AXODE_PYTHON_SRC_TYPES_H_
#define AXODE_PYTHON_SRC_TYPES_H_

#include "python/src/arguments.h"
#include "python/src/orders.h"

#include <axode/control/linear_constraints.h>
#include <axode/control/tracking_task.h>
#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/moving_frame.h>
#include <axode/mechanics/task_dynamics.h>
#include <axode/robot/frame_motion.h>
#include <axode/robot/kinematics.h>

#include <memory>
#include <type_traits>
#include <utility>
#include <variant>

namespace axode::python {

/// Highest order of kinematic quantities, and of everything that contains forces.
inline constexpr int kMaxMotionOrder = 4;
inline constexpr int kMaxForceOrder = 3;

using AnyEquationOfMotion = AnyOrder<EquationOfMotion, kMaxForceOrder>;
using AnyTaskDynamics = AnyOrder<TaskDynamics, kMaxForceOrder>;
using AnyKinematics = AnyOrder<Kinematics, kMaxMotionOrder>;
using AnyTrackingTask = AnyOrder<TrackingTask, kMaxMotionOrder>;
using AnyLinearConstraints = AnyOrder<LinearConstraints, kMaxMotionOrder>;

/// A `MovingFrame` of any order, which can be a `FrameMotion`.
class AnyMovingFrame {
 public:
  template <int k>
  explicit AnyMovingFrame(std::shared_ptr<MovingFrame<k>> frame) : frame_(std::move(frame)) {}

  [[nodiscard]] int order() const { return static_cast<int>(frame_.index()); }

  /// Calls `f(frame, std::integral_constant<int, k>())` for the frame of the type `MovingFrame<k>`.
  template <typename F>
  decltype(auto) Visit(const F& f) const {
    return std::visit(
        [&]<int k>(const std::shared_ptr<MovingFrame<k>>& frame) -> decltype(auto) {
          return f(*frame, std::integral_constant<int, k>());
        },
        frame_);
  }

 private:
  std::variant<std::shared_ptr<MovingFrame<0>>, std::shared_ptr<MovingFrame<1>>,
               std::shared_ptr<MovingFrame<2>>, std::shared_ptr<MovingFrame<3>>,
               std::shared_ptr<MovingFrame<4>>>
      frame_;
};

/// A `FrameMotion` of any order.
class AnyFrameMotion : public AnyMovingFrame {
 public:
  template <int k>
  explicit AnyFrameMotion(std::shared_ptr<FrameMotion<k>> motion)
      : AnyMovingFrame(std::shared_ptr<MovingFrame<k>>(std::move(motion))) {}

  /// The same as `Visit` for the frame of the type `FrameMotion<k>`.
  template <typename F>
  decltype(auto) VisitMotion(const F& f) const {
    return Visit([&]<int k>(MovingFrame<k>& frame, auto order) -> decltype(auto) {
      return f(static_cast<FrameMotion<k>&>(frame), order);
    });
  }
};

/// Calls `f(object)` for an object that has to know at least `kNeeded` derivatives, and raises an
/// error if it does not.
///
/// @param name  of the argument, for errors
template <int kNeeded, typename Any, typename F>
void VisitKnowing(const Any& any, const char* name, const F& f) {
  RequireOrder(any.order(), kNeeded, name);
  any.Visit([&](const auto& object, auto order) {
    if constexpr (order >= kNeeded) f(object);
  });
}

/// Calls `f(object)` for an object with exactly `k` derivatives. This is a copy if the given one
/// knows more. If a function has several arguments whose order is only known at run time, this
/// avoids that the compiler has to create it for all their combinations.
template <int k, typename F>
void VisitTruncated(const AnyMovingFrame& any_frame, const char* name, const F& f) {
  VisitKnowing<k>(any_frame, name, [&]<int kMore>(const MovingFrame<kMore>& frame) {
    if constexpr (kMore == k) {
      f(frame);
    } else {
      f(MovingFrame<k>(internal::WithOrder<k>(frame.pose), internal::WithOrder<k>(frame.jacobian)));
    }
  });
}
template <int k, typename F>
void VisitTruncated(const AnyEquationOfMotion& any_equation, const char* name, const F& f) {
  VisitKnowing<k>(any_equation, name, [&]<int kMore>(const EquationOfMotion<kMore>& equation) {
    if constexpr (kMore == k) {
      f(equation);
    } else {
      f(EquationOfMotion<k>(internal::WithOrder<k>(equation.mass_matrix),
                            internal::WithOrder<k>(equation.coriolis_matrix),
                            internal::WithOrder<k>(equation.gravity_torques)));
    }
  });
}

/// Calls `f(dynamics, task)` for the arguments of a control law, which have to know at least
/// `kDynamics` and `kTask` derivatives.
template <int kDynamics, int kTask, typename F>
void VisitDynamicsAndTask(const AnyTaskDynamics& any_dynamics, const AnyTrackingTask& any_task,
                          const F& f) {
  VisitKnowing<kDynamics>(any_dynamics, "dynamics", [&](const auto& dynamics) {
    // The message of the control laws tells to look at the Status, which does not exist in Python
    if (!dynamics.status().ok()) {
      throw nb::value_error(
          "the dynamics are not up to date, because update has not been called or has raised an "
          "error");
    }
    VisitKnowing<kTask>(any_task, "task", [&](const auto& task) { f(dynamics, task); });
  });
}

}  // namespace axode::python

#endif  // AXODE_PYTHON_SRC_TYPES_H_
