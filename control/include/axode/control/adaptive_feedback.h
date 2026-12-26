/// @file
/// Feedback that adapts its working range to the size of the error.
#ifndef AXODE_CONTROL_ADAPTIVE_FEEDBACK_H_
#define AXODE_CONTROL_ADAPTIVE_FEEDBACK_H_

#include <axode/mechanics/internal/binary_compatibility.h>
#include <axode/mechanics/internal/with_order.h>
#include <axode/mechanics/types.h>
#include <axode/spatial/internal/require.h>

#include <Eigen/Core>

namespace axode {

/// Gains of an `AdaptiveFeedback`, one per coordinate.
struct AdaptiveFeedbackGains {
  Eigen::VectorXd linear = {};      ///< `a`: gain for errors within the working range
  Eigen::VectorXd saturation = {};  ///< `b`: limit of the feedback for errors far outside of it
  Eigen::VectorXd growth = {};      ///< `α`: rate at which the range grows if the error is outside
  Eigen::VectorXd shrinkage = {};  ///< `β`: larger than `α`; the range shrinks at the rate `β - α`
  double min_deviation = 0.0;      ///< `σ₀`: lower limit of the working range
  double excitation = 5e-7;  ///< `ε`: small rate that lets the range grow after it has vanished
};

/// Feedback `φ(e)` that is linear for small errors and limited for large ones, with `kOrder` time
/// derivatives. This is known as the adaptive variance algorithm.
///
/// For every coordinate, a Gaussian function of the error `e` with the deviation `σ` distinguishes
/// both cases:
///
///     w = exp(-½ e² / (σ² + σ₀²))
///     φ = w a e + (1 - w) b tanh(e)
///     σ̇ = (α - β w) σ + ε
///
/// The deviation is a state of the controller. It follows the size of the error, so that large
/// disturbances are answered with a limited reaction at first. The steps of the integration below
/// keep it positive if they are shorter than `1 / (β - α)`.
///
/// Two of them give a cascade in which `x` follows `x_d`. The derivatives of the outer feedback,
/// which contain those of the deviation, are the feedforward for the inner one:
///
/// @code
/// axode::AdaptiveFeedback<1> outer(size);
/// axode::AdaptiveFeedback<> inner(size);
/// // In every cycle
/// outer.Update(position_gains, x - x_d, sigma);
/// v_d = overdot::views::Dt(x_d) - outer.value();
/// inner.Update(velocity_gains, overdot::views::Dt(x) - v_d, rho);
/// acceleration = overdot::views::Derivative<1>(v_d) - inner.value();
/// sigma += time_step * outer.deviation_rate();
/// rho += time_step * inner.deviation_rate();
/// @endcode
///
/// All memory is allocated by the constructor, so `Update` can be used in a real-time loop.
template <int kOrder = 0>
class AdaptiveFeedback {
  static_assert(0 <= kOrder && kOrder <= 3,
                "AdaptiveFeedback is available with up to three time derivatives");

 public:
  /// For the given number of coordinates.
  EIGEN_ALWAYS_INLINE explicit AdaptiveFeedback(Eigen::Index size)
      : error_(size),
        value_(VectorWith<kOrder>::Zero(size)),
        deviation_rate_(Eigen::VectorXd::Zero(size)) {
    internal::CheckBinaryCompatibility();
  }

  /// The deviation must not be negative.
  template <typename Derived>
  void Update(const AdaptiveFeedbackGains& gains, const Eigen::MatrixBase<Derived>& error,
              const Eigen::Ref<const Eigen::VectorXd>& deviation) {
    internal::RequireSize(error, size(), "AdaptiveFeedback: the error");
    error_.noalias() = internal::WithOrder<kOrder>(error);
    Compute(gains, deviation);
  }

  /// Number of coordinates.
  [[nodiscard]] Eigen::Index size() const { return error_.size(); }
  /// `φ`
  [[nodiscard]] const VectorWith<kOrder>& value() const { return value_; }
  /// `σ̇`, to be integrated by the controller.
  [[nodiscard]] const Eigen::VectorXd& deviation_rate() const { return deviation_rate_; }

 private:
  void Compute(const AdaptiveFeedbackGains& gains,
               const Eigen::Ref<const Eigen::VectorXd>& deviation);

  VectorWith<kOrder> error_;
  VectorWith<kOrder> value_;
  Eigen::VectorXd deviation_rate_;
};

extern template class AdaptiveFeedback<0>;
extern template class AdaptiveFeedback<1>;
extern template class AdaptiveFeedback<2>;
extern template class AdaptiveFeedback<3>;

}  // namespace axode

#endif  // AXODE_CONTROL_ADAPTIVE_FEEDBACK_H_
