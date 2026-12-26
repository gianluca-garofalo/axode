/// @file
/// How calculations report that they are not possible at the moment.
#ifndef AXODE_MECHANICS_STATUS_H_
#define AXODE_MECHANICS_STATUS_H_

namespace axode {

/// Whether a calculation succeeded.
///
/// Some calculations are not possible in every configuration. For example, the hand of an arm that
/// is stretched out cannot move in all directions. Their functions return a `Status`, and their
/// results stay the same as before if they fail. A controller has to decide what to do then, for
/// example to hold the joints instead of the hand:
///
/// @code
/// const axode::Status status = task_dynamics.Update(equation, task.jacobian());
/// if (!status.ok()) return equation.gravity_torques - joint_damping.cwiseProduct(v);
/// @endcode
///
/// Where this does not happen, or does not matter, `Check(task_dynamics.Update(...))` is enough. It
/// throws an exception.
///
/// Mistakes in a program, such as matrices of a wrong size, are not reported this way. They always
/// throw `std::invalid_argument`.
class [[nodiscard]] Status {
 public:
  /// Success.
  constexpr Status() = default;
  /// Failure. The message has to exist as long as the program, like a string literal.
  constexpr explicit Status(const char* message) : message_(message) {}

  [[nodiscard]] constexpr bool ok() const { return message_ == nullptr; }
  /// Explains the failure. It is empty after a success.
  [[nodiscard]] constexpr const char* message() const { return ok() ? "" : message_; }

 private:
  const char* message_ = nullptr;
};

/// Throws `std::runtime_error` with the message if the calculation failed.
void Check(const Status& status);

}  // namespace axode

#endif  // AXODE_MECHANICS_STATUS_H_
