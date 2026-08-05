#pragma once

#include <vector>

#include "orim/graph.hpp"
#include "orim/types.hpp"

namespace orim {

std::vector<NodeId> init_seed_top_outdegree(const Graph& graph, SeedSize k);
std::vector<NodeId> init_seed_random(const Graph& graph, SeedSize k, uint64_t rng_seed);
std::vector<NodeId> init_seed_set(const Graph& graph, const RILSConfig& cfg);

}  // namespace orim
