#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "orim/types.hpp"

namespace orim {

struct BaselineRunTrace {
    bool has_search_trace = false;
    uint64_t max_swaps = 0;
    uint64_t num_swaps = 0;
    bool max_swaps_reached = false;
    std::string stop_reason;
    std::vector<NodeId> initial_seed_set;
};

void validate_baseline_config(const BaselineConfig& cfg);

std::vector<NodeId> run_baseline(
    const BaselineConfig& baseline_cfg,
    const RILSConfig& shared_cfg,
    const class Graph& graph,
    BaselineRunTrace* trace_out = nullptr);

}  // namespace orim
