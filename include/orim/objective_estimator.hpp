#pragma once

#include <cstdint>
#include <vector>

#include "orim/types.hpp"

namespace orim {

struct MeanVariance {
    double mean = 0.0;
    double variance = 0.0;
};

class SigmaActionIndex {
public:
    SigmaActionIndex(
        const std::vector<RRSet>& rr_pool,
        NodeCount n,
        const std::vector<uint8_t>& in_seed);

    double gain_mean(NodeId u_out, NodeId v_in) const;
    MeanVariance gain_mean_variance(NodeId u_out, NodeId v_in) const;

    void apply_swap(NodeId u_out, NodeId v_in);

private:
    MeanVariance gain_impl(NodeId u_out, NodeId v_in, bool need_variance) const;

    const std::vector<RRSet>& rr_pool_;
    NodeCount n_ = 0;
    std::vector<std::vector<Index>> node_to_rr_;
    std::vector<uint32_t> hit_count_;

    mutable std::vector<uint8_t> mark_;
    mutable std::vector<Index> touched_;
};

class PairActionIndex {
public:
    PairActionIndex(
        PenaltyType penalty_type,
        const std::vector<PairRRSet>& pair_rr_pool,
        NodeCount n,
        const std::vector<uint8_t>& in_seed);

    double gain_mean(NodeId u_out, NodeId v_in) const;
    MeanVariance gain_mean_variance(NodeId u_out, NodeId v_in) const;

    void apply_swap(NodeId u_out, NodeId v_in);

private:
    MeanVariance gain_impl(NodeId u_out, NodeId v_in, bool need_variance) const;

    PenaltyType penalty_type_ = PenaltyType::Pol;
    const std::vector<PairRRSet>& pair_rr_pool_;
    NodeCount n_ = 0;
    std::vector<std::vector<Index>> node_to_pair_u_;
    std::vector<std::vector<Index>> node_to_pair_v_;
    std::vector<uint32_t> hit_u_;
    std::vector<uint32_t> hit_v_;

    mutable std::vector<uint8_t> mask_;
    mutable std::vector<Index> touched_;
};

class WeightedRRActionIndex {
public:
    WeightedRRActionIndex(
        const std::vector<WeightedRRSet>& weighted_rr_pool,
        NodeCount n,
        const std::vector<uint8_t>& in_seed);

    double gain_mean(NodeId u_out, NodeId v_in) const;
    MeanVariance gain_mean_variance(NodeId u_out, NodeId v_in) const;

    void apply_swap(NodeId u_out, NodeId v_in);

private:
    MeanVariance gain_impl(NodeId u_out, NodeId v_in, bool need_variance) const;

    const std::vector<WeightedRRSet>& weighted_rr_pool_;
    NodeCount n_ = 0;
    std::vector<std::vector<Index>> node_to_rr_;
    std::vector<uint32_t> hit_count_;

    mutable std::vector<uint8_t> mark_;
    mutable std::vector<Index> touched_;
};

double estimate_gain_sigma(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<RRSet>& rr_pool,
    NodeCount n);

MeanVariance estimate_gain_sigma_mean_variance(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<RRSet>& rr_pool,
    NodeCount n);

double estimate_gain_phi(
    PenaltyType penalty_type,
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<PairRRSet>& pair_rr_pool,
    NodeCount n);

MeanVariance estimate_gain_phi_mean_variance(
    PenaltyType penalty_type,
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<PairRRSet>& pair_rr_pool,
    NodeCount n);

double estimate_gain_phi_linear(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<WeightedRRSet>& weighted_rr_pool,
    NodeCount n);

MeanVariance estimate_gain_phi_linear_mean_variance(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<WeightedRRSet>& weighted_rr_pool,
    NodeCount n);

}  // namespace orim
