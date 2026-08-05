#pragma once

#include <cstdint>
#include <vector>

#include "orim/graph.hpp"
#include "orim/types.hpp"

namespace orim {

struct CertificationResult {
    bool certified = false;
    double max_ucb = 0.0;
    double max_radius = 0.0;
    double delta_t_used = 0.0;
    uint64_t checked_actions = 0;
    bool has_violating_action = false;
    SwapAction violating_action{0, 0};
    double violating_gain_est = 0.0;
    double violating_radius = 0.0;
};

CertificationResult run_certification_phase(
    const Graph& graph,
    const RILSConfig& cfg,
    const std::vector<uint8_t>& in_seed,
    const std::vector<RRSet>& rr_sigma_cert,
    const std::vector<PairRRSet>& prr_phi_cert,
    double chi_pol,
    RoundId t,
    RoundId T_max,
    const std::vector<SwapAction>* priority_actions,
    bool has_prev_violating_action,
    SwapAction prev_violating_action);

CertificationResult run_linear_certification_phase(
    const Graph& graph,
    const RILSConfig& cfg,
    const std::vector<uint8_t>& in_seed,
    const std::vector<RRSet>& rr_sigma_cert,
    const std::vector<WeightedRRSet>& weighted_rr_phi_cert,
    double max_abs_node_weight,
    RoundId t,
    RoundId T_max,
    const std::vector<SwapAction>* priority_actions,
    bool has_prev_violating_action,
    SwapAction prev_violating_action);

}  // namespace orim
