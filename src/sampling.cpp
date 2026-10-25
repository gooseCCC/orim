#include "orim/sampling.hpp"

#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "orim/pol_estimator.hpp"

namespace orim {

namespace {

constexpr int64_t kLtUnassigned = -2;
constexpr int64_t kLtNoParent = -1;

double rand01(std::mt19937_64& rng) {
    static std::uniform_real_distribution<double> dist(0.0, 1.0);
    return dist(rng);
}

NodeId sample_root(NodeCount n, std::mt19937_64& rng) {
    if (n == 0) {
        throw std::invalid_argument("Cannot sample root from empty graph");
    }
    std::uniform_int_distribution<NodeId> dist(static_cast<NodeId>(0), static_cast<NodeId>(n - 1));
    return dist(rng);
}

uint64_t edge_key(NodeId src, NodeId dst) {
    return (static_cast<uint64_t>(src) << 32U) | static_cast<uint64_t>(dst);
}

bool decide_ic_edge_live(
    NodeId src,
    NodeId dst,
    double prob,
    std::unordered_map<uint64_t, bool>* edge_live_cache,
    std::mt19937_64& rng) {
    if (prob <= 0.0) {
        return false;
    }
    if (prob >= 1.0) {
        return true;
    }

    if (edge_live_cache == nullptr) {
        return rand01(rng) < prob;
    }

    const uint64_t key = edge_key(src, dst);
    auto it = edge_live_cache->find(key);
    if (it != edge_live_cache->end()) {
        return it->second;
    }
    const bool live = rand01(rng) < prob;
    edge_live_cache->emplace(key, live);
    return live;
}

int64_t sample_lt_parent_once(NodeId v, const Graph& graph, std::mt19937_64& rng) {
    const auto& in_edges = graph.in_neighbors(v);
    if (in_edges.empty()) {
        return kLtNoParent;
    }

    const double r = rand01(rng);
    double cumulative = 0.0;
    for (const Edge& e : in_edges) {
        cumulative += e.prob;
        if (r < cumulative) {
            return static_cast<int64_t>(e.to);
        }
    }
    return kLtNoParent;
}

int64_t get_lt_parent(
    NodeId v,
    const Graph& graph,
    std::vector<int64_t>* lt_parent_cache,
    std::mt19937_64& rng) {
    if (lt_parent_cache == nullptr) {
        return sample_lt_parent_once(v, graph, rng);
    }

    int64_t& cached = (*lt_parent_cache)[v];
    if (cached != kLtUnassigned) {
        return cached;
    }
    cached = sample_lt_parent_once(v, graph, rng);
    return cached;
}

RRSet sample_rr_ic_with_world(
    const Graph& graph,
    NodeId root,
    std::unordered_map<uint64_t, bool>* edge_live_cache,
    std::mt19937_64& rng) {
    const NodeCount n = graph.num_nodes();
    std::vector<uint8_t> visited(static_cast<std::size_t>(n), 0);
    std::queue<NodeId> q;
    RRSet rr;
    rr.reserve(64);

    visited[root] = 1;
    q.push(root);
    rr.push_back(root);

    while (!q.empty()) {
        const NodeId v = q.front();
        q.pop();
        for (const Edge& in_e : graph.in_neighbors(v)) {
            const NodeId u = in_e.to;
            if (visited[u]) {
                continue;
            }
            if (!decide_ic_edge_live(u, v, in_e.prob, edge_live_cache, rng)) {
                continue;
            }
            visited[u] = 1;
            q.push(u);
            rr.push_back(u);
        }
    }
    return rr;
}

RRSet sample_rr_lt_with_world(
    const Graph& graph,
    NodeId root,
    std::vector<int64_t>* lt_parent_cache,
    std::mt19937_64& rng) {
    const NodeCount n = graph.num_nodes();
    std::vector<uint8_t> visited(static_cast<std::size_t>(n), 0);
    std::queue<NodeId> q;
    RRSet rr;
    rr.reserve(64);

    visited[root] = 1;
    q.push(root);
    rr.push_back(root);

    while (!q.empty()) {
        const NodeId v = q.front();
        q.pop();
        const int64_t parent = get_lt_parent(v, graph, lt_parent_cache, rng);
        if (parent < 0) {
            continue;
        }
        const NodeId u = static_cast<NodeId>(parent);
        if (visited[u]) {
            continue;
        }
        visited[u] = 1;
        q.push(u);
        rr.push_back(u);
    }
    return rr;
}

}  // namespace

RRSet sample_rr_set(const Graph& graph, CascadeModel cascade_model, std::mt19937_64& rng) {
    const NodeId root = sample_root(graph.num_nodes(), rng);
    switch (cascade_model) {
        case CascadeModel::Ic:
            return sample_rr_ic_with_world(graph, root, nullptr, rng);
        case CascadeModel::Lt:
            return sample_rr_lt_with_world(graph, root, nullptr, rng);
        default:
            throw std::runtime_error("Unsupported cascade model in sample_rr_set");
    }
}

WeightedRRSet sample_weighted_rr_set(
    const Graph& graph,
    PenaltyType penalty_type,
    CascadeModel cascade_model,
    const PolEstimatorContext& pol_ctx,
    std::mt19937_64& rng) {
    if (pol_ctx.num_nodes() != graph.num_nodes()) {
        throw std::invalid_argument("sample_weighted_rr_set: estimator/graph size mismatch");
    }

    WeightedRRSet sample{};
    sample.root = sample_root(graph.num_nodes(), rng);
    sample.weight = pol_ctx.node_weight(penalty_type, sample.root);
    switch (cascade_model) {
        case CascadeModel::Ic:
            sample.rr = sample_rr_ic_with_world(graph, sample.root, nullptr, rng);
            break;
        case CascadeModel::Lt:
            sample.rr = sample_rr_lt_with_world(graph, sample.root, nullptr, rng);
            break;
        default:
            throw std::runtime_error("Unsupported cascade model in sample_weighted_rr_set");
    }
    return sample;
}

PairRRSet sample_pair_rr_structure(
    const Graph& graph,
    CascadeModel cascade_model,
    std::mt19937_64& rng) {
    const NodeId root_a = sample_root(graph.num_nodes(), rng);
    const NodeId root_b = sample_root(graph.num_nodes(), rng);

    PairRRSet sample{};
    sample.root_u = root_a;
    sample.root_v = root_b;

    switch (cascade_model) {
        case CascadeModel::Ic: {
            std::unordered_map<uint64_t, bool> edge_live_cache;
            sample.rr_u = sample_rr_ic_with_world(graph, root_a, &edge_live_cache, rng);
            sample.rr_v = sample_rr_ic_with_world(graph, root_b, &edge_live_cache, rng);
            break;
        }
        case CascadeModel::Lt: {
            std::vector<int64_t> lt_parent_cache(static_cast<std::size_t>(graph.num_nodes()), kLtUnassigned);
            sample.rr_u = sample_rr_lt_with_world(graph, root_a, &lt_parent_cache, rng);
            sample.rr_v = sample_rr_lt_with_world(graph, root_b, &lt_parent_cache, rng);
            break;
        }
        default:
            throw std::runtime_error("Unsupported cascade model in sample_pair_rr_structure");
    }
    return sample;
}

PairRRSet sample_pair_rr_set(
    const Graph& graph,
    PenaltyType penalty_type,
    CascadeModel cascade_model,
    PolEstimatorContext* pol_ctx,
    std::mt19937_64& rng) {
    PairRRSet sample = sample_pair_rr_structure(graph, cascade_model, rng);
    if (pol_ctx != nullptr) {
        sample.w_u = pol_ctx->node_weight(penalty_type, sample.root_u);
        sample.n_m_uv = pol_ctx->pair_weight_times_n(penalty_type, sample.root_u, sample.root_v);
    }
    return sample;
}

void augment_rr_pool(
    std::vector<RRSet>& pool,
    SampleCount target_size,
    const Graph& graph,
    CascadeModel cascade_model,
    std::mt19937_64& rng) {
    if (target_size > static_cast<SampleCount>(std::numeric_limits<std::size_t>::max())) {
        throw std::overflow_error("target_size too large for local memory");
    }
    const std::size_t target = static_cast<std::size_t>(target_size);
    if (pool.size() >= target) {
        return;
    }
    pool.reserve(target);
    while (pool.size() < target) {
        pool.push_back(sample_rr_set(graph, cascade_model, rng));
    }
}

void augment_pair_rr_pool(
    std::vector<PairRRSet>& pool,
    SampleCount target_size,
    const Graph& graph,
    PenaltyType penalty_type,
    CascadeModel cascade_model,
    PolEstimatorContext* pol_ctx,
    std::mt19937_64& rng) {
    if (target_size > static_cast<SampleCount>(std::numeric_limits<std::size_t>::max())) {
        throw std::overflow_error("target_size too large for local memory");
    }
    const std::size_t target = static_cast<std::size_t>(target_size);
    if (pool.size() >= target) {
        return;
    }
    pool.reserve(target);
    while (pool.size() < target) {
        pool.push_back(sample_pair_rr_set(graph, penalty_type, cascade_model, pol_ctx, rng));
    }
}

void augment_weighted_rr_pool(
    std::vector<WeightedRRSet>& pool,
    SampleCount target_size,
    const Graph& graph,
    PenaltyType penalty_type,
    CascadeModel cascade_model,
    const PolEstimatorContext& pol_ctx,
    std::mt19937_64& rng) {
    if (target_size > static_cast<SampleCount>(std::numeric_limits<std::size_t>::max())) {
        throw std::overflow_error("target_size too large for local memory");
    }
    const std::size_t target = static_cast<std::size_t>(target_size);
    if (pool.size() >= target) {
        return;
    }
    pool.reserve(target);
    while (pool.size() < target) {
        pool.push_back(sample_weighted_rr_set(
            graph, penalty_type, cascade_model, pol_ctx, rng));
    }
}

}  // namespace orim
