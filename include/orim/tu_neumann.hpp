#pragma once

#include <cstdint>
#include <vector>

#include "orim/graph.hpp"
#include "orim/types.hpp"

namespace orim {

bool tu_neumann_dense_available() noexcept;

enum class TuNeumannWeightBackend {
    DenseDirect,
    Pcg
};

class TuNeumannDenseWeights {
public:
    static TuNeumannDenseWeights from_graph(
        const Graph& graph,
        PenaltyType penalty_type,
        const std::vector<double>& opinions,
        const std::vector<double>& opinion_changes);

    NodeCount num_nodes() const { return n_; }
    double penalty_constant() const { return penalty_constant_; }
    double pair_weight_times_n(NodeId u, NodeId v) const;

private:
    NodeCount n_ = 0;
    double penalty_constant_ = 0.0;
    std::vector<double> weights_;  // column-major table of n * m_uv
};

// Exact incremental addition gains for the combined ORIM pair-RR objective.
class TuNeumannAddIndex {
public:
    TuNeumannAddIndex(const std::vector<PairRRSet>& pool, NodeCount n, double lam);

    bool selected(NodeId node) const;
    double gain_add(NodeId node) const;
    void apply_add(NodeId node);
    double sigma_estimate() const;
    double penalty_change_estimate() const;
    double objective_without_constant() const;

private:
    struct Membership {
        Index sample = 0;
        uint8_t components = 0;
    };

    void gather_nodes(const PairRRSet& sample);
    void clear_node_masks();
    long double sample_gain(
        const PairRRSet& sample, uint8_t covered, uint8_t membership) const;

    const std::vector<PairRRSet>& pool_;
    NodeCount n_ = 0;
    double lam_ = 0.0;
    long double scale_ = 0.0L;
    std::vector<uint8_t> selected_;
    std::vector<uint8_t> covered_;
    std::vector<std::vector<Membership>> node_to_samples_;
    std::vector<long double> gains_;
    std::vector<uint8_t> node_masks_;
    std::vector<NodeId> touched_nodes_;
    SampleCount covered_u_count_ = 0;
    long double penalty_sum_ = 0.0L;
};

std::vector<NodeId> run_tu_neumann_greedy_baseline(
    const RILSConfig& cfg, const Graph& graph, SampleCount num_samples,
    TuNeumannWeightBackend weight_backend = TuNeumannWeightBackend::DenseDirect);

}  // namespace orim
