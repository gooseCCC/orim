#pragma once

#include <random>
#include <vector>

#include "orim/graph.hpp"
#include "orim/types.hpp"

namespace orim {

class PolEstimatorContext;

RRSet sample_rr_set(const Graph& graph, CascadeModel cascade_model, std::mt19937_64& rng);

WeightedRRSet sample_weighted_rr_set(
    const Graph& graph,
    PenaltyType penalty_type,
    CascadeModel cascade_model,
    const PolEstimatorContext& pol_ctx,
    std::mt19937_64& rng);

// Both RR sets share a possible world; weights are left at zero for the caller.
PairRRSet sample_pair_rr_structure(
    const Graph& graph,
    CascadeModel cascade_model,
    std::mt19937_64& rng);

PairRRSet sample_pair_rr_set(
    const Graph& graph,
    PenaltyType penalty_type,
    CascadeModel cascade_model,
    PolEstimatorContext* pol_ctx,
    std::mt19937_64& rng);

void augment_rr_pool(
    std::vector<RRSet>& pool,
    SampleCount target_size,
    const Graph& graph,
    CascadeModel cascade_model,
    std::mt19937_64& rng);

void augment_pair_rr_pool(
    std::vector<PairRRSet>& pool,
    SampleCount target_size,
    const Graph& graph,
    PenaltyType penalty_type,
    CascadeModel cascade_model,
    PolEstimatorContext* pol_ctx,
    std::mt19937_64& rng);

void augment_weighted_rr_pool(
    std::vector<WeightedRRSet>& pool,
    SampleCount target_size,
    const Graph& graph,
    PenaltyType penalty_type,
    CascadeModel cascade_model,
    const PolEstimatorContext& pol_ctx,
    std::mt19937_64& rng);

}  // namespace orim
