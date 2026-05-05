#include "orim/precompute_bounds.hpp"

#include <stdexcept>

namespace orim {

double compute_chi_bound(PenaltyType penalty_type, NodeCount n, double eta) {
    if (n == 0) {
        throw std::invalid_argument("compute_chi_bound: n must be > 0");
    }
    if (eta < 0.0) {
        throw std::invalid_argument("compute_chi_bound: eta must be >= 0");
    }

    switch (penalty_type) {
        case PenaltyType::Pol: {
            const double n_d = static_cast<double>(n);
            return (1.0 - 1.0 / n_d) * (4.0 * eta + n_d * eta * eta);
        }
        case PenaltyType::Dis:
            return 2.0 * eta + static_cast<double>(n) * eta * eta;
        case PenaltyType::Int:
            return 4.0 * eta + static_cast<double>(n) * eta * eta;
        default:
            throw std::runtime_error("Unknown penalty_type");
    }
}

}  // namespace orim
