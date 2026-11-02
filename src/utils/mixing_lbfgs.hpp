#ifndef AUTOQC_UTILS_MIXING_LBFGS_HPP
#define AUTOQC_UTILS_MIXING_LBFGS_HPP

#include <LBFGS.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <lbfgs.hpp>
#include <limits>
#include <span>
#include <stdexcept>

#include <Eigen/src/Core/Matrix.h>
#include <Eigen/src/Core/util/Meta.h>
#include <LBFGSpp/Param.h>

#include "utils/allocator.hpp"
#include "utils/mixing.hpp"
#include "utils/ndarray.hpp"
#include "utils/solver.hpp"

namespace autoqc {

enum class WeightLBFGSBackend : std::uint8_t { kLite, kPlusPlus };

// Explicit optional dependency boundary. Eigen and the solvers allocate
// external storage; only scratch_ uses the caller allocator. Not an orbital
// optimizer.
class WeightLBFGS {
 public:
  WeightLBFGS(WeightLBFGSBackend backend, std::size_t capacity,
              Allocator allocator)
      : backend_(backend), capacity_(capacity) {
    ArrayRequire(
        capacity > 0 && capacity <= static_cast<std::size_t>(
                                        std::numeric_limits<int>::max()),
        ArrayErrorCode::kShape);
    ArrayRequire(backend == WeightLBFGSBackend::kLite ||
                     backend == WeightLBFGSBackend::kPlusPlus,
                 ArrayErrorCode::kLayout);
    scratch_ =
        AllocateSolverBuffer<double>(allocator, ArrayMultiply(2, capacity));
  }
  std::size_t Evaluations() const {
    return evaluations_;
  }
  int BackendStatus() const {
    return status_;
  }
  std::size_t ControlledBytes() const {
    return scratch_.Span().size_bytes();
  }

  // Return only a candidate. EnergyDIISInto independently validates its KKT
  // conditions and invokes NativeSimplexInto on failure. Exceptions publish no
  // c.
  bool operator()(NDArray<const double, 1> linear,
                  NDArray<const double, 2> quadratic,
                  NDArray<double, 1> coefficients, SimplexOptions options) {
    options.Validate();
    const auto n = linear.Size();
    ArrayRequire(n > 0 && n <= capacity_ && coefficients.Size() == n &&
                     quadratic.shape()[0] == n && quadratic.shape()[1] == n,
                 ArrayErrorCode::kShape);
    ArrayRequire(!linear.IsDistributed() && !quadratic.IsDistributed() &&
                     !coefficients.IsDistributed(),
                 ArrayErrorCode::kLayout);
    ArrayRequire(options.max_iterations <=
                     static_cast<std::size_t>(std::numeric_limits<int>::max()),
                 ArrayErrorCode::kNumeric);
    ArrayCheckOutput(coefficients, linear, quadratic);
    ArrayCheckScratch(scratch_.Span(), linear, quadratic, coefficients);
    for (std::size_t i = 0; i < n; ++i) {
      ArrayRequire(std::isfinite(linear.At({i})), ArrayErrorCode::kNumeric);
      for (std::size_t j = 0; j < n; ++j) {
        const double a = quadratic.At({i, j}), b = quadratic.At({j, i});
        ArrayRequire(std::isfinite(a) && std::isfinite(b) &&
                         std::abs(a - b) <=
                             1e-12 * std::max({1., std::abs(a), std::abs(b)}),
                     ArrayErrorCode::kNumeric);
      }
    }
    evaluations_ = 0;
    status_ = 0;
    Model model{linear, quadratic, scratch_.Span().first(n),
                scratch_.Span().subspan(n, n), evaluations_};
    Eigen::VectorXd x = Eigen::VectorXd::Ones(static_cast<Eigen::Index>(n));
    double value = 0;
    try {
      if (backend_ == WeightLBFGSBackend::kLite) {
        lbfgs::lbfgs_parameter_t parameters;
        parameters.g_epsilon = options.gradient_tolerance * .1;
        parameters.past = 0;
        parameters.max_iterations = static_cast<int>(options.max_iterations);
        status_ = lbfgs::lbfgs_optimize(x, value, Model::Evaluate, nullptr,
                                        nullptr, &model, parameters);

      } else {
        LBFGSpp::LBFGSParam<double> parameters;
        parameters.epsilon = options.gradient_tolerance * .1;
        parameters.epsilon_rel = 0;
        parameters.past = 0;
        parameters.max_iterations = static_cast<int>(options.max_iterations);
        LBFGSpp::LBFGSSolver<double> solver(parameters);
        status_ = solver.minimize(model, x, value);
      }
    } catch (const std::runtime_error&) {
      status_ = -1;
    }
    const double norm = x.squaredNorm();
    if (!x.allFinite() || !std::isfinite(norm) || norm <= 0) {
      return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
      coefficients.At({i}) = x[static_cast<Eigen::Index>(i)] *
                             x[static_cast<Eigen::Index>(i)] / norm;
    }
    // Minimize the quadratic along the segment to the dominant vertex.
    // Publish that endpoint only if it minimizes the whole segment; no weight
    // cutoff is used. EnergyDIISInto still checks the full simplex KKT system.
    std::size_t vertex = 0;
    for (std::size_t i = 1; i < n; ++i) {
      if (coefficients.At({i}) > coefficients.At({vertex})) {
        vertex = i;
      }
    }
    const auto direction = scratch_.Span().first(n);
    long double tail = 0;
    for (std::size_t i = 0; i < n; ++i) {
      direction[i] = i == vertex ? 0 : -coefficients.At({i});
      tail -= direction[i];
    }
    long double slope = 0, curvature = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const long double di = i == vertex ? tail : direction[i];
      // Subtract the vertex gradient to avoid common energy offsets.
      slope += di * (static_cast<long double>(linear.At({i})) -
                     linear.At({vertex}) + .5L * quadratic.At({i, vertex}) +
                     .5L * quadratic.At({vertex, i}) -
                     quadratic.At({vertex, vertex}));
      for (std::size_t j = 0; j < n; ++j) {
        const long double dj = j == vertex ? tail : direction[j];
        curvature +=
            di * (.5L * quadratic.At({i, j}) + .5L * quadratic.At({j, i})) * dj;
      }
    }
    // slope is the derivative at the vertex toward it. The objective change
    // from the current point is slope - curvature/2.
    if (std::isfinite(slope) && std::isfinite(curvature) && slope <= 0 &&
        slope - .5L * curvature <= 0) {
      for (std::size_t i = 0; i < n; ++i) {
        coefficients.At({i}) = i == vertex ? 1 : 0;
      }
    }
    return true;
  }

 private:
  struct Model {
    NDArray<const double, 1> linear;
    NDArray<const double, 2> quadratic;
    std::span<double> weights, gradient;
    std::size_t& evaluations;
    double operator()(const Eigen::VectorXd& x, Eigen::VectorXd& derivative) {
      ++evaluations;
      const double norm = x.squaredNorm();
      if (!x.allFinite() || !std::isfinite(norm) || norm <= 0) {
        throw std::runtime_error("Invalid weight coordinates");
      }
      for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto v = x[static_cast<Eigen::Index>(i)];
        weights[i] = v * v / norm;
      }
      long double value = 0, average = 0;
      for (std::size_t i = 0; i < weights.size(); ++i) {
        const long double b =
            static_cast<long double>(linear.At({i})) - linear.At({0});
        long double g = b;
        for (std::size_t j = 0; j < weights.size(); ++j) {
          g += (.5L * quadratic.At({i, j}) + .5L * quadratic.At({j, i})) *
               weights[j];
        }
        gradient[i] = static_cast<double>(g);
        average += weights[i] * g;
        value += .5L * weights[i] * (g + b);
      }
      for (std::size_t i = 0; i < weights.size(); ++i) {
        derivative[static_cast<Eigen::Index>(i)] =
            2 * x[static_cast<Eigen::Index>(i)] *
            (gradient[i] - static_cast<double>(average)) / norm;
      }
      if (!std::isfinite(static_cast<double>(value)) ||
          !derivative.allFinite()) {
        throw std::runtime_error("Nonfinite weight objective");
      }
      return static_cast<double>(value);
    }
    static double Evaluate(void* context, const Eigen::VectorXd& x,
                           Eigen::VectorXd& derivative) {
      return (*static_cast<Model*>(context))(x, derivative);
    }
  };
  WeightLBFGSBackend backend_;
  std::size_t capacity_;
  Buffer<double> scratch_;
  std::size_t evaluations_ = 0;
  int status_ = 0;
};

}  // namespace autoqc
#endif  // AUTOQC_UTILS_MIXING_LBFGS_HPP
