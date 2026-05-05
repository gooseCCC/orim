#pragma once

#include <vector>

#include "orim/graph.hpp"
#include "orim/types.hpp"

namespace orim {

std::vector<NodeId> init_seed_top_outdegree(const Graph& graph, SeedSize k);

}  // namespace orim
