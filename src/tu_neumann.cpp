#include "orim/tu_neumann.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "orim/pol_estimator.hpp"
#include "orim/sampling.hpp"

#ifdef ORIM_HAS_LAPACKE
#include <lapacke.h>
#if __has_include(<cblas.h>)
#include <cblas.h>
#else
#include <cblas-netlib.h>
#endif
#endif

namespace orim {

namespace {

constexpr const char* kPrefix = "[BASELINE][tu_neumann_greedy]";
constexpr double kTieTol = 1e-12;

std::string fixed(double value, int precision = 4) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << value;
    return out.str();
}

const char* kDependencyError =
    "tu_neumann_greedy requires LAPACKE and BLAS for dense direct inversion. "
    "Install liblapacke-dev and libblas-dev (or equivalent libraries), then rerun make. "
    "Alternatively, select --baseline_arg weight_backend=pcg explicitly. "
    "No automatic fallback is used.";

}  // namespace

bool tu_neumann_dense_available() noexcept {
#ifdef ORIM_HAS_LAPACKE
    return true;
#else
    return false;
#endif
}

TuNeumannDenseWeights TuNeumannDenseWeights::from_graph(
    const Graph& graph,
    PenaltyType penalty_type,
    const std::vector<double>& opinions,
    const std::vector<double>& opinion_changes) {
#ifndef ORIM_HAS_LAPACKE
    (void)graph;
    (void)penalty_type;
    (void)opinions;
    (void)opinion_changes;
    throw std::runtime_error(kDependencyError);
#else
    const NodeCount n = graph.num_nodes();
    const std::size_t size = static_cast<std::size_t>(n);
    if (n == 0 || opinions.size() != size || opinion_changes.size() != size) {
        throw std::invalid_argument("TuNeumannDenseWeights: invalid opinion/graph size");
    }
    if (penalty_type != PenaltyType::Pol && penalty_type != PenaltyType::Dis &&
        penalty_type != PenaltyType::Int) {
        throw std::invalid_argument("TuNeumannDenseWeights: unsupported penalty type");
    }
    if (size > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        size > static_cast<std::size_t>(std::numeric_limits<lapack_int>::max()) ||
        size > std::vector<double>().max_size() / size) {
        throw std::overflow_error("TuNeumannDenseWeights: dense matrix size overflow");
    }
    for (NodeId u = 0; u < n; ++u) {
        if (!std::isfinite(opinions[u]) || opinions[u] < 0.0 || opinions[u] > 1.0 ||
            !std::isfinite(opinion_changes[u])) {
            throw std::invalid_argument("TuNeumannDenseWeights: invalid opinion value");
        }
    }

    TuNeumannDenseWeights result;
    result.n_ = n;
    std::vector<double> inverse;
    try {
        inverse.assign(size * size, 0.0);
        result.weights_.assign(size * size, 0.0);
    } catch (const std::bad_alloc&) {
        throw std::runtime_error(
            "TuNeumannDenseWeights: insufficient memory for two dense n-by-n matrices (n=" +
            std::to_string(n) + ")");
    }
    for (NodeId u = 0; u < n; ++u) {
        inverse[u + size * u] = 1.0;
    }
    // Match PolEstimatorContext: every raw directed edge adds an undirected unit edge.
    for (const auto& edge : graph.raw_edges()) {
        const NodeId u = edge.first;
        const NodeId v = edge.second;
        if (u == v) {
            continue;
        }
        inverse[u + size * u] += 1.0;
        inverse[v + size * v] += 1.0;
        inverse[u + size * v] -= 1.0;
        inverse[v + size * u] -= 1.0;
    }

    const lapack_int dim = static_cast<lapack_int>(n);
    lapack_int info = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', dim, inverse.data(), dim);
    if (info != 0) {
        throw std::runtime_error(
            "TuNeumannDenseWeights: dense Cholesky factorization failed (info=" +
            std::to_string(info) + ")");
    }
    info = LAPACKE_dpotri(LAPACK_COL_MAJOR, 'L', dim, inverse.data(), dim);
    if (info != 0) {
        throw std::runtime_error(
            "TuNeumannDenseWeights: full inverse computation failed (info=" +
            std::to_string(info) + ")");
    }
    for (NodeId v = 0; v < n; ++v) {
        for (NodeId u = v + 1; u < n; ++u) {
            inverse[v + size * u] = inverse[u + size * v];
        }
    }

    // B is symmetric, so SYRK computes the lower triangle of B^2 without a third matrix.
    cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans,
        static_cast<int>(n), static_cast<int>(n), 1.0, inverse.data(),
        static_cast<int>(n), 0.0, result.weights_.data(), static_cast<int>(n));
    long double constant = 0.0L;
    for (NodeId v = 0; v < n; ++v) {
        for (NodeId u = v; u < n; ++u) {
            const std::size_t pos = u + size * v;
            const double b2 = result.weights_[pos];
            double m = 0.0;
            switch (penalty_type) {
                case PenaltyType::Pol:
                    m = b2 - 1.0 / static_cast<double>(n);
                    break;
                case PenaltyType::Dis:
                    m = inverse[pos] - b2;
                    break;
                case PenaltyType::Int:
                    m = (u == v ? 1.0 : 0.0) - 2.0 * inverse[pos] + b2;
                    break;
            }
            constant += (u == v ? 1.0L : 2.0L) * static_cast<long double>(m) *
                opinions[u] * opinions[v];
            const double weight = static_cast<double>(n) * opinion_changes[u] * m *
                opinion_changes[v];
            if (!std::isfinite(weight)) {
                throw std::runtime_error("TuNeumannDenseWeights: non-finite dense weight");
            }
            result.weights_[pos] = weight;
            result.weights_[v + size * u] = weight;
        }
    }
    result.penalty_constant_ = static_cast<double>(constant);
    if (!std::isfinite(result.penalty_constant_)) {
        throw std::runtime_error("TuNeumannDenseWeights: non-finite penalty constant");
    }
    return result;
#endif
}

double TuNeumannDenseWeights::pair_weight_times_n(NodeId u, NodeId v) const {
    if (u >= n_ || v >= n_) {
        throw std::out_of_range("TuNeumannDenseWeights: node out of range");
    }
    return weights_[static_cast<std::size_t>(u) + static_cast<std::size_t>(n_) * v];
}

TuNeumannAddIndex::TuNeumannAddIndex(
    const std::vector<PairRRSet>& pool, NodeCount n, double lam)
    : pool_(pool), n_(n), lam_(lam) {
    if (n == 0 || pool.empty() || !std::isfinite(lam) || lam < 0.0) {
        throw std::invalid_argument("TuNeumannAddIndex: invalid graph, pool or lambda");
    }
    scale_ = static_cast<long double>(n) / static_cast<long double>(pool.size());
    selected_.assign(n, 0);
    covered_.assign(pool.size(), 0);
    node_to_samples_.resize(n);
    gains_.assign(n, 0.0L);
    node_masks_.assign(n, 0);
    for (Index pid = 0; pid < pool.size(); ++pid) {
        const PairRRSet& sample = pool[pid];
        if (sample.root_u >= n || sample.root_v >= n || sample.rr_u.empty() ||
            sample.rr_v.empty() || !std::isfinite(sample.w_u) ||
            !std::isfinite(sample.n_m_uv)) {
            throw std::invalid_argument("TuNeumannAddIndex: invalid pair-RR sample");
        }
        gather_nodes(sample);
        for (NodeId node : touched_nodes_) {
            const uint8_t mask = node_masks_[node];
            node_to_samples_[node].push_back(Membership{pid, mask});
            gains_[node] += sample_gain(sample, 0, mask);
        }
        clear_node_masks();
    }
}

void TuNeumannAddIndex::gather_nodes(const PairRRSet& sample) {
    auto add = [this](const RRSet& rr, uint8_t bit) {
        for (NodeId node : rr) {
            if (node >= n_) {
                throw std::out_of_range("TuNeumannAddIndex: RR node out of range");
            }
            if (node_masks_[node] == 0) {
                touched_nodes_.push_back(node);
            }
            node_masks_[node] = static_cast<uint8_t>(node_masks_[node] | bit);
        }
    };
    add(sample.rr_u, 1);
    add(sample.rr_v, 2);
}

void TuNeumannAddIndex::clear_node_masks() {
    for (NodeId node : touched_nodes_) {
        node_masks_[node] = 0;
    }
    touched_nodes_.clear();
}

long double TuNeumannAddIndex::sample_gain(
    const PairRRSet& sample, uint8_t covered, uint8_t membership) const {
    const uint8_t after = static_cast<uint8_t>(covered | membership);
    const int du = static_cast<int>((after & 1) != 0) -
        static_cast<int>((covered & 1) != 0);
    const int duv = static_cast<int>(after == 3) - static_cast<int>(covered == 3);
    return static_cast<long double>(du) * (1.0L - static_cast<long double>(lam_) * sample.w_u) -
        static_cast<long double>(duv) * lam_ * sample.n_m_uv;
}

bool TuNeumannAddIndex::selected(NodeId node) const {
    if (node >= n_) {
        throw std::out_of_range("TuNeumannAddIndex: node out of range");
    }
    return selected_[node] != 0;
}

double TuNeumannAddIndex::gain_add(NodeId node) const {
    if (selected(node)) {
        return 0.0;
    }
    return static_cast<double>(scale_ * gains_[node]);
}

void TuNeumannAddIndex::apply_add(NodeId node) {
    if (selected(node)) {
        throw std::invalid_argument("TuNeumannAddIndex: node already selected");
    }
    selected_[node] = 1;
    for (const Membership& entry : node_to_samples_[node]) {
        const Index pid = entry.sample;
        const uint8_t before = covered_[pid];
        const uint8_t after = static_cast<uint8_t>(before | entry.components);
        if (after == before) {
            continue;
        }
        const PairRRSet& sample = pool_[pid];
        const int du = static_cast<int>((after & 1) != 0) -
            static_cast<int>((before & 1) != 0);
        const int duv = static_cast<int>(after == 3) - static_cast<int>(before == 3);
        covered_u_count_ += static_cast<SampleCount>(du);
        penalty_sum_ += static_cast<long double>(du) * sample.w_u +
            static_cast<long double>(duv) * sample.n_m_uv;

        gather_nodes(sample);
        for (NodeId other : touched_nodes_) {
            if (!selected_[other]) {
                const uint8_t mask = node_masks_[other];
                gains_[other] += sample_gain(sample, after, mask) -
                    sample_gain(sample, before, mask);
            }
        }
        clear_node_masks();
        covered_[pid] = after;
    }
    gains_[node] = 0.0L;
}

double TuNeumannAddIndex::sigma_estimate() const {
    return static_cast<double>(scale_ * static_cast<long double>(covered_u_count_));
}

double TuNeumannAddIndex::penalty_change_estimate() const {
    return static_cast<double>(scale_ * penalty_sum_);
}

double TuNeumannAddIndex::objective_without_constant() const {
    return static_cast<double>(scale_ *
        (static_cast<long double>(covered_u_count_) - static_cast<long double>(lam_) * penalty_sum_));
}

std::vector<NodeId> run_tu_neumann_greedy_baseline(
    const RILSConfig& cfg, const Graph& graph, SampleCount num_samples,
    TuNeumannWeightBackend weight_backend) {
    const NodeCount n = graph.num_nodes();
    if (cfg.k > n || n == 0 || num_samples == 0 ||
        num_samples > static_cast<SampleCount>(std::vector<PairRRSet>().max_size())) {
        throw std::invalid_argument("tu_neumann_greedy: invalid k, graph or num_samples");
    }
    if (!std::isfinite(cfg.lam) || cfg.lam < 0.0) {
        throw std::invalid_argument("tu_neumann_greedy: lambda must be finite and >= 0");
    }
    if (weight_backend != TuNeumannWeightBackend::DenseDirect &&
        weight_backend != TuNeumannWeightBackend::Pcg) {
        throw std::invalid_argument("tu_neumann_greedy: invalid weight backend");
    }
    const auto t_begin = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_begin).count();
    };
    std::cout << kPrefix << " start: n=" << n << ", k=" << cfg.k
              << ", pair_rr=" << num_samples << ", lam=" << fixed(cfg.lam)
              << ", quadratic_weights=" << (cfg.lam <= 0.0 ? "unused" :
                  (weight_backend == TuNeumannWeightBackend::Pcg ? "pcg" : "dense_direct"))
              << ".\n" << std::flush;

    std::optional<PolEstimatorContext> pol_ctx;
    std::optional<TuNeumannDenseWeights> dense;
    double phi_const = 0.0;
    if (cfg.lam > 0.0) {
        if (weight_backend == TuNeumannWeightBackend::DenseDirect && !tu_neumann_dense_available()) {
            throw std::runtime_error(kDependencyError);
        }
        if (!cfg.has_opinion_file) {
            throw std::invalid_argument("tu_neumann_greedy requires opinion_file when lam > 0");
        }
        pol_ctx.emplace(PolEstimatorContext::from_graph_and_opinion_file(
            graph, cfg.opinion_file, cfg.tau, cfg.eta, cfg.linear_solver_backend));
        if (weight_backend == TuNeumannWeightBackend::DenseDirect) {
            std::cout << kPrefix << " linear weights ready; computing full dense inverse"
                      << " and quadratic weights.\n" << std::flush;
            dense.emplace(TuNeumannDenseWeights::from_graph(
                graph, cfg.penalty_type, pol_ctx->initial_opinions(), pol_ctx->opinion_changes()));
            phi_const = dense->penalty_constant();
        } else {
            phi_const = pol_ctx->penalty_from_adjusted(
                cfg.penalty_type, pol_ctx->initial_opinions());
            std::cout << kPrefix << " linear weights ready; sampled quadratic weights will use"
                      << " grouped PCG column solves (no full dense inverse).\n" << std::flush;
        }
    }
    std::cout << kPrefix << " precompute finished: elapsed_s=" << fixed(elapsed(), 3)
              << ".\n" << std::flush;

    std::mt19937_64 rng(cfg.rng_seed);
    std::vector<PairRRSet> pool;
    pool.reserve(static_cast<std::size_t>(num_samples));
    const SampleCount log_interval = std::max<SampleCount>(1, num_samples / 10);
    for (SampleCount i = 0; i < num_samples; ++i) {
        PairRRSet sample = sample_pair_rr_structure(graph, cfg.cascade_model, rng);
        if (pol_ctx) {
            sample.w_u = pol_ctx->node_weight(cfg.penalty_type, sample.root_u);
        }
        if (dense) {
            sample.n_m_uv = dense->pair_weight_times_n(sample.root_u, sample.root_v);
        }
        pool.push_back(std::move(sample));
        if ((i + 1) % log_interval == 0 || i + 1 == num_samples) {
            std::cout << kPrefix << " sampling=" << (i + 1) << '/' << num_samples
                      << ", elapsed_s=" << fixed(elapsed(), 3) << ".\n" << std::flush;
        }
    }
    if (pol_ctx && weight_backend == TuNeumannWeightBackend::Pcg) {
        // Group column requests without reordering the sampled pool or consuming RNG.
        std::vector<Index> order(pool.size());
        std::iota(order.begin(), order.end(), static_cast<Index>(0));
        std::sort(order.begin(), order.end(), [&](Index a, Index b) {
            return pool[a].root_v < pool[b].root_v;
        });
        SampleCount columns = 0;
        auto last_weight_log = std::chrono::steady_clock::now();
        std::cout << kPrefix << " computing sampled quadratic weights: pairs=" << num_samples
                  << ".\n" << std::flush;
        for (Index i = 0; i < order.size(); ++i) {
            PairRRSet& sample = pool[order[i]];
            if (i == 0 || sample.root_v != pool[order[i - 1]].root_v) {
                ++columns;
            }
            sample.n_m_uv = pol_ctx->pair_weight_times_n(
                cfg.penalty_type, sample.root_u, sample.root_v);
            const auto now = std::chrono::steady_clock::now();
            if ((i + 1) % log_interval == 0 || i + 1 == order.size() ||
                now - last_weight_log >= std::chrono::seconds(5)) {
                std::cout << kPrefix << " weights=" << (i + 1) << '/' << num_samples
                          << ", columns=" << columns
                          << ", elapsed_s=" << fixed(elapsed(), 3) << ".\n" << std::flush;
                last_weight_log = now;
            }
        }
    }
    // All coefficients are in the pool; release the dense table or PCG cache before search.
    dense.reset();
    pol_ctx.reset();
    TuNeumannAddIndex index(pool, n, cfg.lam);
    std::cout << kPrefix << " index ready: elapsed_s=" << fixed(elapsed(), 3)
              << ".\n" << std::flush;
    std::vector<NodeId> seeds;
    seeds.reserve(cfg.k);
    for (SeedSize step = 0; step < cfg.k; ++step) {
        bool found = false;
        NodeId best = 0;
        double best_gain = 0.0;
        for (NodeId node = 0; node < n; ++node) {
            if (index.selected(node)) {
                continue;
            }
            const double gain = index.gain_add(node);
            if (!std::isfinite(gain)) {
                throw std::runtime_error("tu_neumann_greedy: non-finite marginal gain");
            }
            if (!found || gain > best_gain + kTieTol) {
                found = true;
                best = node;
                best_gain = gain;
            }
        }
        if (!found) {
            throw std::logic_error("tu_neumann_greedy: no unselected candidate");
        }
        index.apply_add(best);
        seeds.push_back(best);
        const double rho = index.objective_without_constant() - cfg.lam * phi_const;
        std::cout << kPrefix << " step=" << (step + 1) << '/' << cfg.k
                  << ", pick=" << best << ", gain=" << fixed(best_gain)
                  << ", est_rho=" << fixed(rho)
                  << ", elapsed_s=" << fixed(elapsed(), 3) << ".\n" << std::flush;
    }
    std::cout << kPrefix << " done: picked=" << seeds.size()
              << ", est_sigma=" << fixed(index.sigma_estimate());
    if (cfg.lam > 0.0) {
        std::cout << ", est_phi=" << fixed(phi_const + index.penalty_change_estimate());
    }
    std::cout << ", est_rho=" << fixed(index.objective_without_constant() - cfg.lam * phi_const)
              << ", total_s=" << fixed(elapsed(), 3) << ".\n" << std::flush;
    return seeds;
}

}  // namespace orim
