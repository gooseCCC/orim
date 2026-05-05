#include "orim/evaluation.hpp"

#include <cmath>
#include <queue>
#include <random>
#include <stdexcept>
#include <vector>

#include "orim/pol_estimator.hpp"

namespace orim {

namespace {

std::vector<uint8_t> build_seed_indicator(NodeCount n, const std::vector<NodeId>& seed_set) {
    std::vector<uint8_t> in_seed(static_cast<std::size_t>(n), 0);
    for (NodeId u : seed_set) {
        if (u >= n) {
            throw std::out_of_range("seed node out of range in evaluation");
        }
        in_seed[u] = 1;
    }
    return in_seed;
}

std::vector<uint8_t> simulate_ic_once(
    const Graph& graph,
    const std::vector<uint8_t>& seed_indicator,
    std::mt19937_64& rng) {
    const NodeCount n = graph.num_nodes();
    std::vector<uint8_t> active = seed_indicator;
    std::queue<NodeId> q;
    for (NodeId u = 0; u < n; ++u) {
        if (active[u]) {
            q.push(u);
        }
    }

    std::uniform_real_distribution<double> unif(0.0, 1.0);
    while (!q.empty()) {
        const NodeId u = q.front();
        q.pop();
        for (const Edge& e : graph.out_neighbors(u)) {
            const NodeId v = e.to;
            if (active[v]) {
                continue;
            }
            if (e.prob >= 1.0 || (e.prob > 0.0 && unif(rng) < e.prob)) {
                active[v] = 1;
                q.push(v);
            }
        }
    }
    return active;
}

std::vector<uint8_t> simulate_lt_once(
    const Graph& graph,
    const std::vector<uint8_t>& seed_indicator,
    std::mt19937_64& rng) {
    const NodeCount n = graph.num_nodes();
    std::vector<uint8_t> active = seed_indicator;
    std::vector<double> threshold(static_cast<std::size_t>(n), 0.0);
    std::vector<double> acc(static_cast<std::size_t>(n), 0.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    for (NodeId u = 0; u < n; ++u) {
        threshold[u] = unif(rng);
    }

    std::queue<NodeId> q;
    for (NodeId u = 0; u < n; ++u) {
        if (active[u]) {
            q.push(u);
        }
    }

    constexpr double kTol = 1e-12;
    while (!q.empty()) {
        const NodeId u = q.front();
        q.pop();
        for (const Edge& e : graph.out_neighbors(u)) {
            const NodeId v = e.to;
            if (active[v]) {
                continue;
            }
            acc[v] += e.prob;
            if (acc[v] + kTol >= threshold[v]) {
                active[v] = 1;
                q.push(v);
            }
        }
    }
    return active;
}

uint64_t count_active(const std::vector<uint8_t>& active) {
    uint64_t c = 0;
    for (uint8_t x : active) {
        c += static_cast<uint64_t>(x != 0);
    }
    return c;
}

}  // namespace

ObjectiveMetrics estimate_objective_forward_mc(
    const Graph& graph,
    const RILSConfig& cfg,
    const std::vector<NodeId>& seed_set,
    uint64_t mc,
    uint64_t rng_seed,
    const PolEstimatorContext* pol_ctx) {
    if (mc == 0) {
        throw std::invalid_argument("estimate_objective_forward_mc: mc must be > 0");
    }
    if (seed_set.size() != static_cast<std::size_t>(cfg.k)) {
        throw std::invalid_argument("estimate_objective_forward_mc: seed_set size must equal k");
    }

    const NodeCount n = graph.num_nodes();
    const std::vector<uint8_t> seed_indicator = build_seed_indicator(n, seed_set);

    if (pol_ctx == nullptr) {
        throw std::invalid_argument(
            "estimate_objective_forward_mc requires estimator context for penalty evaluation");
    }

    std::mt19937_64 rng(rng_seed);
    long double sum_sigma = 0.0L;
    long double sum_phi = 0.0L;
    long double sum_rho = 0.0L;

    for (uint64_t i = 0; i < mc; ++i) {
        std::vector<uint8_t> active;
        switch (cfg.cascade_model) {
            case CascadeModel::Ic:
                active = simulate_ic_once(graph, seed_indicator, rng);
                break;
            case CascadeModel::Lt:
                active = simulate_lt_once(graph, seed_indicator, rng);
                break;
            default:
                throw std::runtime_error("Unsupported cascade model in forward evaluation");
        }

        const double sigma_i = static_cast<double>(count_active(active));
        const std::vector<double> adjusted = pol_ctx->build_adjusted_innate(active);
        const double phi_i = pol_ctx->penalty_from_adjusted(cfg.penalty_type, adjusted);

        const double rho_i = sigma_i - cfg.lam * phi_i;
        sum_sigma += sigma_i;
        sum_phi += phi_i;
        sum_rho += rho_i;
    }

    const long double inv = 1.0L / static_cast<long double>(mc);
    ObjectiveMetrics out{};
    out.sigma = static_cast<double>(sum_sigma * inv);
    out.phi = static_cast<double>(sum_phi * inv);
    out.rho = static_cast<double>(sum_rho * inv);
    return out;
}

}  // namespace orim
