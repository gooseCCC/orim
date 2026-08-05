#pragma once

#include <cstdint>
#include <vector>

#include "orim/graph.hpp"
#include "orim/types.hpp"

namespace orim {

struct SearchResult {
    std::vector<NodeId> seed_set;
    std::vector<uint8_t> in_seed;
    uint64_t num_swaps = 0;
    std::vector<SwapAction> cert_priority_actions;
};

SearchResult run_search_phase_best_improving(
    const Graph& graph,
    const RILSConfig& cfg,
    const std::vector<NodeId>& start_seed_set,
    const std::vector<RRSet>& rr_sigma_search,
    const std::vector<PairRRSet>& prr_phi_search);

SearchResult run_search_phase_linear_best_improving(
    const Graph& graph,
    const RILSConfig& cfg,
    const std::vector<NodeId>& start_seed_set,
    const std::vector<RRSet>& rr_sigma_search,
    const std::vector<WeightedRRSet>& weighted_rr_phi_search);

}  // namespace orim
