#pragma once

#include <vector>

#include "orim/types.hpp"

namespace orim {

void validate_baseline_config(const BaselineConfig& cfg);

std::vector<NodeId> run_baseline(
    const BaselineConfig& baseline_cfg,
    const RILSConfig& shared_cfg,
    const class Graph& graph);

}  // namespace orim
