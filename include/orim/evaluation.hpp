#pragma once

#include <cstdint>
#include <vector>

#include "orim/graph.hpp"
#include "orim/types.hpp"

namespace orim {

class PolEstimatorContext;

struct ObjectiveMetrics {
    double sigma = 0.0;
    double phi = 0.0;
    double rho = 0.0;
};

ObjectiveMetrics estimate_objective_forward_mc(
    const Graph& graph,
    const RILSConfig& cfg,
    const std::vector<NodeId>& seed_set,
    uint64_t mc,
    uint64_t rng_seed,
    const PolEstimatorContext* pol_ctx);

}  // namespace orim
