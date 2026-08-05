#include "orim/certification.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "orim/config.hpp"
#include "orim/objective_estimator.hpp"

namespace orim {

namespace {

double radius_sigma(
    double variance,
    std::size_t sample_count,
    NodeCount n,
    double log_term) {
    if (sample_count == 0) {
        throw std::invalid_argument("radius_sigma: sample_count must be > 0");
    }
    const double N = static_cast<double>(sample_count);
    const double var = std::max(0.0, variance);
    return std::sqrt(2.0 * var * log_term / N) + (6.0 * static_cast<double>(n) * log_term / N);
}

double radius_phi(
    double variance,
    std::size_t sample_count,
    NodeCount n,
    double chi_pol,
    double eta,
    PenaltyType penalty_type,
    double log_term) {
    if (sample_count == 0) {
        throw std::invalid_argument("radius_phi: sample_count must be > 0");
    }
    const double N = static_cast<double>(sample_count);
    const double var = std::max(0.0, variance);
    const double leading = std::sqrt(2.0 * var * log_term / N);

    // Tightened certification radius for pol:
    // r_t^phi(a) = sqrt(2 \hat{V} log / N) +
    //              6 (n-1) (2 eta + n eta^2) log / N
    if (penalty_type == PenaltyType::Pol) {
        const double n_d = static_cast<double>(n);
        const double linear_quad = (2.0 * eta) + (n_d * eta * eta);
        const double bias = (6.0 * static_cast<double>(n - 1U) * linear_quad * log_term) / N;
        return leading + bias;
    }

    // Tightened generic form for non-pol penalties.
    return leading + (3.0 * static_cast<double>(n) * chi_pol * log_term / N);
}

double radius_phi_linear(
    double variance,
    std::size_t sample_count,
    NodeCount n,
    double max_abs_node_weight,
    double log_term) {
    if (sample_count == 0) {
        throw std::invalid_argument("radius_phi_linear: sample_count must be > 0");
    }
    const double N = static_cast<double>(sample_count);
    const double var = std::max(0.0, variance);
    const double sample_bound = static_cast<double>(n) * max_abs_node_weight;
    return std::sqrt(2.0 * var * log_term / N) +
        (6.0 * sample_bound * log_term / N);
}

}  // namespace

CertificationResult run_certification_phase(
    const Graph& graph,
    const RILSConfig& cfg,
    const std::vector<uint8_t>& in_seed,
    const std::vector<RRSet>& rr_sigma_cert,
    const std::vector<PairRRSet>& prr_phi_cert,
    double chi_pol,
    RoundId /*t*/,
    RoundId T_max,
    const std::vector<SwapAction>* priority_actions,
    bool has_prev_violating_action,
    SwapAction prev_violating_action) {
    const NodeCount n = graph.num_nodes();
    if (in_seed.size() != static_cast<std::size_t>(n)) {
        throw std::invalid_argument("in_seed size mismatch in certification");
    }
    if (rr_sigma_cert.empty()) {
        throw std::invalid_argument("rr_sigma_cert must be non-empty in certification");
    }
    if (cfg.lam > 0.0 && prr_phi_cert.empty()) {
        throw std::invalid_argument("prr_phi_cert must be non-empty when lam > 0");
    }

    const double d_t = delta_t(cfg, n, T_max);
    if (!(d_t > 0.0 && d_t < 1.0)) {
        throw std::invalid_argument("delta_t must be in (0,1)");
    }
    const double log_term = std::log(3.0 / d_t);

    std::vector<NodeId> seeds;
    std::vector<NodeId> non_seeds;
    seeds.reserve(static_cast<std::size_t>(cfg.k));
    non_seeds.reserve(static_cast<std::size_t>(n - cfg.k));
    for (NodeId u = 0; u < n; ++u) {
        if (in_seed[u]) {
            seeds.push_back(u);
        } else {
            non_seeds.push_back(u);
        }
    }

    CertificationResult result{};
    result.certified = true;
    result.max_ucb = -std::numeric_limits<double>::infinity();
    result.max_radius = 0.0;
    result.delta_t_used = d_t;
    SigmaActionIndex sigma_index(rr_sigma_cert, n, in_seed);
    std::optional<PairActionIndex> phi_index;
    if (cfg.lam > 0.0) {
        phi_index.emplace(cfg.penalty_type, prr_phi_cert, n, in_seed);
    }

    auto eval_action_or_fail = [&](NodeId u_out, NodeId v_in) -> bool {
        const MeanVariance sigma_stats = sigma_index.gain_mean_variance(u_out, v_in);
        const double r_sigma = radius_sigma(
            sigma_stats.variance, rr_sigma_cert.size(), n, log_term);

        double gain_phi = 0.0;
        double r_phi = 0.0;
        if (cfg.lam > 0.0) {
            const MeanVariance phi_stats = phi_index->gain_mean_variance(u_out, v_in);
            gain_phi = phi_stats.mean;
            r_phi = radius_phi(
                phi_stats.variance,
                prr_phi_cert.size(),
                n,
                chi_pol,
                cfg.eta,
                cfg.penalty_type,
                log_term);
        }

        const double gain_rho = sigma_stats.mean - cfg.lam * gain_phi;
        const double radius_total = r_sigma + cfg.lam * r_phi;
        const double ucb = gain_rho + radius_total;
        result.max_ucb = std::max(result.max_ucb, ucb);
        result.max_radius = std::max(result.max_radius, radius_total);
        ++result.checked_actions;

        if (ucb > cfg.eps) {
            result.certified = false;
            result.has_violating_action = true;
            result.violating_action = SwapAction{u_out, v_in};
            result.violating_gain_est = gain_rho;
            result.violating_radius = radius_total;
            return true;
        }
        return false;
    };

    auto valid_action = [&](NodeId u_out, NodeId v_in) -> bool {
        return (u_out < n) && (v_in < n) && (in_seed[u_out] != 0U) && (in_seed[v_in] == 0U);
    };

    auto action_key = [](NodeId u_out, NodeId v_in) -> uint64_t {
        return (static_cast<uint64_t>(u_out) << 32U) | static_cast<uint64_t>(v_in);
    };

    std::unordered_set<uint64_t> prioritized_seen;
    prioritized_seen.reserve(static_cast<std::size_t>(2U * n + 128U));

    auto try_prioritized_eval_or_fail = [&](NodeId u_out, NodeId v_in) -> bool {
        if (!valid_action(u_out, v_in)) {
            return false;
        }
        const uint64_t key = action_key(u_out, v_in);
        if (!prioritized_seen.insert(key).second) {
            return false;
        }
        return eval_action_or_fail(u_out, v_in);
    };

    if (has_prev_violating_action) {
        if (try_prioritized_eval_or_fail(
                prev_violating_action.first, prev_violating_action.second)) {
            return result;
        }
        if (valid_action(prev_violating_action.first, prev_violating_action.second)) {
            const NodeId u_prev = prev_violating_action.first;
            const NodeId v_prev = prev_violating_action.second;
            for (NodeId v_in : non_seeds) {
                if (try_prioritized_eval_or_fail(u_prev, v_in)) {
                    return result;
                }
            }
            for (NodeId u_out : seeds) {
                if (try_prioritized_eval_or_fail(u_out, v_prev)) {
                    return result;
                }
            }
        }
    }

    if (priority_actions != nullptr) {
        for (const SwapAction& a : *priority_actions) {
            if (try_prioritized_eval_or_fail(a.first, a.second)) {
                return result;
            }
        }
    }

    const bool has_prioritized_prefix = !prioritized_seen.empty();
    for (NodeId u_out : seeds) {
        for (NodeId v_in : non_seeds) {
            if (has_prioritized_prefix) {
                const uint64_t key = action_key(u_out, v_in);
                if (prioritized_seen.find(key) != prioritized_seen.end()) {
                    continue;
                }
            }
            if (eval_action_or_fail(u_out, v_in)) {
                return result;
            }
        }
    }

    if (result.checked_actions == 0) {
        result.max_ucb = 0.0;
        result.max_radius = 0.0;
    }
    return result;
}

CertificationResult run_linear_certification_phase(
    const Graph& graph,
    const RILSConfig& cfg,
    const std::vector<uint8_t>& in_seed,
    const std::vector<RRSet>& rr_sigma_cert,
    const std::vector<WeightedRRSet>& weighted_rr_phi_cert,
    double max_abs_node_weight,
    RoundId /*t*/,
    RoundId T_max,
    const std::vector<SwapAction>* priority_actions,
    bool has_prev_violating_action,
    SwapAction prev_violating_action) {
    const NodeCount n = graph.num_nodes();
    if (in_seed.size() != static_cast<std::size_t>(n)) {
        throw std::invalid_argument("in_seed size mismatch in linear certification");
    }
    if (rr_sigma_cert.empty()) {
        throw std::invalid_argument("rr_sigma_cert must be non-empty in linear certification");
    }
    if (!std::isfinite(max_abs_node_weight) || max_abs_node_weight < 0.0) {
        throw std::invalid_argument(
            "max_abs_node_weight must be finite and >= 0 in linear certification");
    }
    const bool needs_phi_pool = cfg.lam > 0.0 && max_abs_node_weight > 0.0;
    if (needs_phi_pool && weighted_rr_phi_cert.empty()) {
        throw std::invalid_argument(
            "weighted_rr_phi_cert must be non-empty for a nonzero linear penalty");
    }

    const double d_t = delta_t(cfg, n, T_max);
    if (!(d_t > 0.0 && d_t < 1.0)) {
        throw std::invalid_argument("delta_t must be in (0,1)");
    }
    const double log_term = std::log(3.0 / d_t);

    std::vector<NodeId> seeds;
    std::vector<NodeId> non_seeds;
    seeds.reserve(static_cast<std::size_t>(cfg.k));
    non_seeds.reserve(static_cast<std::size_t>(n - cfg.k));
    for (NodeId u = 0; u < n; ++u) {
        if (in_seed[u]) {
            seeds.push_back(u);
        } else {
            non_seeds.push_back(u);
        }
    }

    CertificationResult result{};
    result.certified = true;
    result.max_ucb = -std::numeric_limits<double>::infinity();
    result.max_radius = 0.0;
    result.delta_t_used = d_t;
    SigmaActionIndex sigma_index(rr_sigma_cert, n, in_seed);
    std::optional<WeightedRRActionIndex> phi_index;
    if (needs_phi_pool) {
        phi_index.emplace(weighted_rr_phi_cert, n, in_seed);
    }

    auto eval_action_or_fail = [&](NodeId u_out, NodeId v_in) -> bool {
        const MeanVariance sigma_stats = sigma_index.gain_mean_variance(u_out, v_in);
        const double r_sigma = radius_sigma(
            sigma_stats.variance, rr_sigma_cert.size(), n, log_term);

        double gain_phi = 0.0;
        double r_phi = 0.0;
        if (phi_index.has_value()) {
            const MeanVariance phi_stats = phi_index->gain_mean_variance(u_out, v_in);
            gain_phi = phi_stats.mean;
            r_phi = radius_phi_linear(
                phi_stats.variance,
                weighted_rr_phi_cert.size(),
                n,
                max_abs_node_weight,
                log_term);
        }

        const double gain_rho = sigma_stats.mean - cfg.lam * gain_phi;
        const double radius_total = r_sigma + cfg.lam * r_phi;
        const double ucb = gain_rho + radius_total;
        result.max_ucb = std::max(result.max_ucb, ucb);
        result.max_radius = std::max(result.max_radius, radius_total);
        ++result.checked_actions;

        if (ucb > cfg.eps) {
            result.certified = false;
            result.has_violating_action = true;
            result.violating_action = SwapAction{u_out, v_in};
            result.violating_gain_est = gain_rho;
            result.violating_radius = radius_total;
            return true;
        }
        return false;
    };

    auto valid_action = [&](NodeId u_out, NodeId v_in) -> bool {
        return (u_out < n) && (v_in < n) && (in_seed[u_out] != 0U) &&
            (in_seed[v_in] == 0U);
    };
    auto action_key = [](NodeId u_out, NodeId v_in) -> uint64_t {
        return (static_cast<uint64_t>(u_out) << 32U) | static_cast<uint64_t>(v_in);
    };

    std::unordered_set<uint64_t> prioritized_seen;
    prioritized_seen.reserve(static_cast<std::size_t>(2U * n + 128U));
    auto try_prioritized_eval_or_fail = [&](NodeId u_out, NodeId v_in) -> bool {
        if (!valid_action(u_out, v_in)) {
            return false;
        }
        const uint64_t key = action_key(u_out, v_in);
        if (!prioritized_seen.insert(key).second) {
            return false;
        }
        return eval_action_or_fail(u_out, v_in);
    };

    if (has_prev_violating_action) {
        if (try_prioritized_eval_or_fail(
                prev_violating_action.first, prev_violating_action.second)) {
            return result;
        }
        if (valid_action(prev_violating_action.first, prev_violating_action.second)) {
            const NodeId u_prev = prev_violating_action.first;
            const NodeId v_prev = prev_violating_action.second;
            for (NodeId v_in : non_seeds) {
                if (try_prioritized_eval_or_fail(u_prev, v_in)) {
                    return result;
                }
            }
            for (NodeId u_out : seeds) {
                if (try_prioritized_eval_or_fail(u_out, v_prev)) {
                    return result;
                }
            }
        }
    }

    if (priority_actions != nullptr) {
        for (const SwapAction& action : *priority_actions) {
            if (try_prioritized_eval_or_fail(action.first, action.second)) {
                return result;
            }
        }
    }

    const bool has_prioritized_prefix = !prioritized_seen.empty();
    for (NodeId u_out : seeds) {
        for (NodeId v_in : non_seeds) {
            if (has_prioritized_prefix &&
                prioritized_seen.find(action_key(u_out, v_in)) != prioritized_seen.end()) {
                continue;
            }
            if (eval_action_or_fail(u_out, v_in)) {
                return result;
            }
        }
    }

    if (result.checked_actions == 0) {
        result.max_ucb = 0.0;
        result.max_radius = 0.0;
    }
    return result;
}

}  // namespace orim
