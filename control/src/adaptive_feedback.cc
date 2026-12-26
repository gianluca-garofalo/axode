#include <axode/control/adaptive_feedback.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/spatial/internal/require.h>
#include <overdot/functions.h>
#include <overdot/number.h>

#include <Eigen/Core>

#include <algorithm>

namespace axode {

using Eigen::Index;
using Eigen::VectorXd;
using overdot::Number;

template <int kOrder>
void AdaptiveFeedback<kOrder>::Compute(const AdaptiveFeedbackGains& gains,
                                       const Eigen::Ref<const VectorXd>& deviation) {
  internal::RequireSize(gains.linear, size(), "AdaptiveFeedbackGains: `linear`");
  internal::RequireSize(gains.saturation, size(), "AdaptiveFeedbackGains: `saturation`");
  internal::RequireSize(gains.growth, size(), "AdaptiveFeedbackGains: `growth`");
  internal::RequireSize(gains.shrinkage, size(), "AdaptiveFeedbackGains: `shrinkage`");
  internal::RequireSize(deviation, size(), "AdaptiveFeedback: the deviation");
  internal::Require((deviation.array() >= 0.0).all() && gains.min_deviation >= 0.0,
                    "AdaptiveFeedback: the deviation or its lower limit is negative or NaN");
  // A tiny range instead of none keeps everything finite after the deviation has vanished
  const double min_variance = std::max(gains.min_deviation * gains.min_deviation, 1e-200);
  for (Index i = 0; i < size(); ++i) {
    const Number<kOrder> e = error_[i];
    const auto weight_for = [&](const Number<kOrder>& sigma) {
      return exp(-0.5 * e * e / (sigma * sigma + min_variance));
    };
    const auto rate_for = [&](const Number<kOrder>& sigma) {
      return (gains.growth[i] - gains.shrinkage[i] * weight_for(sigma)) * sigma + gains.excitation;
    };
    // The differential equation determines one derivative of the deviation after the other
    Number<kOrder> sigma(deviation[i]);
    for (int k = 0; k < kOrder; ++k) {
      sigma.set_coefficient(k + 1, rate_for(sigma).coefficient(k) / (k + 1));
    }
    const Number<kOrder> w = weight_for(sigma);
    const Number<kOrder> value =
        gains.linear[i] * w * e + gains.saturation[i] * (1.0 - w) * tanh(e);
    for (int k = 0; k <= kOrder; ++k) internal::SetCoefficient(value_[i], k, value.coefficient(k));
    deviation_rate_[i] = rate_for(sigma).value();
  }
}

template class AdaptiveFeedback<0>;
template class AdaptiveFeedback<1>;
template class AdaptiveFeedback<2>;
template class AdaptiveFeedback<3>;

}  // namespace axode
