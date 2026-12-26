/// @file
/// Equations of motion as algorithms need them.
#ifndef AXODE_MECHANICS_INTERNAL_EQUATION_COEFFICIENTS_H_
#define AXODE_MECHANICS_INTERNAL_EQUATION_COEFFICIENTS_H_

#include <axode/mechanics/equation_of_motion.h>
#include <axode/mechanics/internal/taylor.h>
#include <axode/spatial/internal/require.h>
#include <overdot/matrix.h>

#include <Eigen/Core>

namespace axode::internal {

/// The Taylor coefficients of the matrices of an equation of motion.
template <int kOrder>
struct EquationCoefficients {
  explicit EquationCoefficients(Eigen::Index nv)
      : m(Eigen::MatrixXd::Zero(nv, nv)),
        c(Eigen::MatrixXd::Zero(nv, nv)),
        g(Eigen::VectorXd::Zero(nv)) {}

  /// Copies an equation, which may know more time derivatives. Throws `std::invalid_argument` if
  /// its matrices have wrong sizes, if the mass matrix is not symmetric, or if its derivative does
  /// not fit to the Coriolis matrix, because anyone can fill them in.
  template <int kMore>
  void Set(const EquationOfMotion<kMore>& equation) {
    static_assert(kMore >= kOrder, "the equation of motion knows too few time derivatives");
    const Eigen::Index nv = m[0].rows();
    RequireSize(equation.mass_matrix, nv, nv, "EquationOfMotion: the mass matrix");
    RequireSize(equation.coriolis_matrix, nv, nv, "EquationOfMotion: the Coriolis matrix");
    RequireSize(equation.gravity_torques, nv, "EquationOfMotion: the vector of gravity torques");
    CopyCoefficients(equation.mass_matrix, m);
    CopyCoefficients(equation.coriolis_matrix, c);
    CopyCoefficients(equation.gravity_torques, g);
    Require(overdot::IsSymmetric(m[0]),
            "EquationOfMotion: the mass matrix is not symmetric or contains NaN; if only its upper "
            "triangle is filled, use m.selfadjointView<Eigen::Upper>()");
    if constexpr (kOrder > 0) {
      // Allows for the errors of a numerical differentiation
      const double tolerance = 1e-3 * (m[1].norm() + c[0].norm()) + 1e-6 * m[0].norm();
      Require((m[1] - c[0] - c[0].transpose()).norm() <= tolerance,
              "EquationOfMotion: dM/dt - 2 C is not skew-symmetric, so the Coriolis matrix and the "
              "derivative of the mass matrix contradict each other");
    }
  }

  Taylor<Eigen::MatrixXd, kOrder> m;
  Taylor<Eigen::MatrixXd, kOrder> c;
  Taylor<Eigen::VectorXd, kOrder> g;
};

/// An equation of motion that is the result of an algorithm: its Taylor coefficients for the
/// algorithm, and the equation for the user.
template <int kOrder>
class EquationResult {
 public:
  explicit EquationResult(Eigen::Index nv) : coefficients_(nv), equation_(nv) {}

  [[nodiscard]] Eigen::MatrixXd& m(int k) { return coefficients_.m[k]; }
  [[nodiscard]] Eigen::MatrixXd& c(int k) { return coefficients_.c[k]; }
  [[nodiscard]] Eigen::VectorXd& g(int k) { return coefficients_.g[k]; }
  /// Makes the coefficients visible to the user.
  void Publish() {
    for (int k = 0; k <= kOrder; ++k) {
      SetCoefficients(equation_.mass_matrix, k, coefficients_.m[k]);
      SetCoefficients(equation_.coriolis_matrix, k, coefficients_.c[k]);
      SetCoefficients(equation_.gravity_torques, k, coefficients_.g[k]);
    }
  }
  [[nodiscard]] const EquationOfMotion<kOrder>& equation() const { return equation_; }

 private:
  EquationCoefficients<kOrder> coefficients_;
  EquationOfMotion<kOrder> equation_;
};

/// Without derivatives, both are the same.
template <>
class EquationResult<0> {
 public:
  explicit EquationResult(Eigen::Index nv) : equation_(nv) {}

  [[nodiscard]] Eigen::MatrixXd& m(int /*k*/) { return equation_.mass_matrix; }
  [[nodiscard]] Eigen::MatrixXd& c(int /*k*/) { return equation_.coriolis_matrix; }
  [[nodiscard]] Eigen::VectorXd& g(int /*k*/) { return equation_.gravity_torques; }
  void Publish() {}
  [[nodiscard]] const EquationOfMotion<0>& equation() const { return equation_; }

 private:
  EquationOfMotion<0> equation_;
};

/// Reports that an equation of motion has no unique solution.
inline constexpr const char* kSingularMassMatrix =
    "EquationOfMotion: the mass matrix is not positive definite, for example because a joint moves "
    "no mass, or because an unstable simulation has moved one far away";

}  // namespace axode::internal

#endif  // AXODE_MECHANICS_INTERNAL_EQUATION_COEFFICIENTS_H_
