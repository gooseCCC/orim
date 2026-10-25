#pragma once

#include <functional>
#include <string>
#include <vector>

#include "orim/baseline_registry.hpp"
#include "orim/graph.hpp"
#include "orim/types.hpp"

namespace orim {

struct RILSRoundTrace {
    bool linear_surrogate = false;
    RoundId round_id = 0;
    SampleCount n_sigma_t = 0;
    SampleCount n_phi_t = 0;
    SampleCount rr_sigma_search_size = 0;
    SampleCount prr_phi_search_size = 0;
    SampleCount weighted_rr_phi_search_size = 0;
    SampleCount rr_sigma_cert_size = 0;
    SampleCount prr_phi_cert_size = 0;
    SampleCount weighted_rr_phi_cert_size = 0;

    uint64_t search_num_swaps = 0;
    uint64_t cumulative_num_swaps = 0;
    double search_ms = 0.0;
    double cert_ms = 0.0;
    double round_total_ms = 0.0;
    double delta_t = 0.0;

    bool reached_max_samples = false;
    bool cert_ran = false;
    bool cert_certified = false;
    uint64_t cert_checked_actions = 0;
    double cert_max_ucb = 0.0;
    double cert_radius_max = 0.0;
    bool cert_has_violating_action = false;
    SwapAction cert_violating_action{0, 0};
    double violating_action_gain_est = 0.0;
    double violating_action_radius = 0.0;

    bool returned_this_round = false;
    std::string return_reason;
    bool is_fallback_return = false;

    bool est_has_sigma = false;
    bool est_has_phi = false;
    bool est_has_rho = false;
    double est_sigma = 0.0;
    double est_phi = 0.0;
    double est_rho = 0.0;

    std::vector<NodeId> seed_set_after_search;
};

struct RILSRunTrace {
    std::vector<NodeId> initial_seed_set;
    std::vector<RILSRoundTrace> rounds;
};

struct ORIMRunTrace {
    bool has_rils_trace = false;
    RILSRunTrace rils_trace;
    BaselineRunTrace baseline_trace;
};

using RoundTraceCallback = std::function<void(const RILSRoundTrace&)>;

std::vector<NodeId> run_rils_pol(const RILSConfig& cfg, const Graph& graph);
std::vector<NodeId> run_rils_pol(const RILSConfig& cfg, const Graph& graph, RILSRunTrace* trace_out);
std::vector<NodeId> run_rils_pol(
    const RILSConfig& cfg,
    const Graph& graph,
    RILSRunTrace* trace_out,
    const RoundTraceCallback& on_round_complete);
std::vector<NodeId> run_rils_linear(const RILSConfig& cfg, const Graph& graph);
std::vector<NodeId> run_rils_linear(
    const RILSConfig& cfg,
    const Graph& graph,
    RILSRunTrace* trace_out);
std::vector<NodeId> run_rils_linear(
    const RILSConfig& cfg,
    const Graph& graph,
    RILSRunTrace* trace_out,
    const RoundTraceCallback& on_round_complete);
std::vector<NodeId> run_orim(const AppConfig& app_cfg, const Graph& graph);
std::vector<NodeId> run_orim(const AppConfig& app_cfg, const Graph& graph, ORIMRunTrace* trace_out);
std::vector<NodeId> run_orim(
    const AppConfig& app_cfg,
    const Graph& graph,
    ORIMRunTrace* trace_out,
    const RoundTraceCallback& on_round_complete);

}  // namespace orim
