#include "orim/runner.hpp"

#include <chrono>
#include <optional>
#include <random>
#include <stdexcept>

#include "orim/baseline_registry.hpp"
#include "orim/certification.hpp"
#include "orim/config.hpp"
#include "orim/pol_estimator.hpp"
#include "orim/precompute_bounds.hpp"
#include "orim/sampling.hpp"
#include "orim/search.hpp"
#include "orim/seed_init.hpp"

namespace orim {

namespace {

struct SearchPoolObjectiveEstimate {
    bool has_sigma = false;
    bool has_phi = false;
    bool has_rho = false;
    double sigma = 0.0;
    double phi = 0.0;
    double rho = 0.0;
};

bool rr_hit_by_seed(const RRSet& rr, const std::vector<uint8_t>& in_seed) {
    for (NodeId x : rr) {
        if (in_seed[x]) {
            return true;
        }
    }
    return false;
}

SearchPoolObjectiveEstimate estimate_objective_from_search_pools(
    const std::vector<uint8_t>& in_seed,
    NodeCount n,
    const std::vector<RRSet>& rr_sigma_search,
    const std::vector<PairRRSet>& prr_phi_search,
    double lam,
    const std::optional<double>& phi_const_term) {
    SearchPoolObjectiveEstimate out{};
    if (rr_sigma_search.empty()) {
        return out;
    }

    uint64_t sigma_hit_count = 0;
    for (const RRSet& rr : rr_sigma_search) {
        if (rr_hit_by_seed(rr, in_seed)) {
            ++sigma_hit_count;
        }
    }
    out.sigma = static_cast<double>(n) *
        (static_cast<double>(sigma_hit_count) / static_cast<double>(rr_sigma_search.size()));
    out.has_sigma = true;

    if (lam <= 0.0) {
        out.rho = out.sigma;
        out.has_rho = true;
        return out;
    }

    if (!phi_const_term.has_value() || prr_phi_search.empty()) {
        return out;
    }

    long double sum_omega = 0.0L;
    for (const PairRRSet& prr : prr_phi_search) {
        const bool hit_u = rr_hit_by_seed(prr.rr_u, in_seed);
        if (!hit_u) {
            continue;
        }

        long double omega = static_cast<long double>(prr.w_u);
        if (rr_hit_by_seed(prr.rr_v, in_seed)) {
            omega += static_cast<long double>(prr.n_m_uv);
        }
        sum_omega += omega;
    }

    const long double phi_delta = static_cast<long double>(n) *
        (sum_omega / static_cast<long double>(prr_phi_search.size()));
    out.phi = static_cast<double>(static_cast<long double>(*phi_const_term) + phi_delta);
    out.rho = out.sigma - lam * out.phi;
    out.has_phi = true;
    out.has_rho = true;
    return out;
}

SearchPoolObjectiveEstimate estimate_linear_objective_from_search_pools(
    const std::vector<uint8_t>& in_seed,
    NodeCount n,
    const std::vector<RRSet>& rr_sigma_search,
    const std::vector<WeightedRRSet>& weighted_rr_phi_search,
    double lam) {
    SearchPoolObjectiveEstimate out{};
    if (rr_sigma_search.empty()) {
        return out;
    }

    uint64_t sigma_hit_count = 0;
    for (const RRSet& rr : rr_sigma_search) {
        if (rr_hit_by_seed(rr, in_seed)) {
            ++sigma_hit_count;
        }
    }
    out.sigma = static_cast<double>(n) *
        (static_cast<double>(sigma_hit_count) / static_cast<double>(rr_sigma_search.size()));
    out.has_sigma = true;

    if (lam <= 0.0 || weighted_rr_phi_search.empty()) {
        out.phi = 0.0;
        out.rho = out.sigma;
        out.has_phi = true;
        out.has_rho = true;
        return out;
    }

    long double weighted_hit_sum = 0.0L;
    for (const WeightedRRSet& sample : weighted_rr_phi_search) {
        if (rr_hit_by_seed(sample.rr, in_seed)) {
            weighted_hit_sum += static_cast<long double>(sample.weight);
        }
    }
    out.phi = static_cast<double>(
        static_cast<long double>(n) * weighted_hit_sum /
        static_cast<long double>(weighted_rr_phi_search.size()));
    out.rho = out.sigma - lam * out.phi;
    out.has_phi = true;
    out.has_rho = true;
    return out;
}

}  // namespace

std::vector<NodeId> run_rils_pol(const RILSConfig& cfg, const Graph& graph) {
    return run_rils_pol(cfg, graph, nullptr, RoundTraceCallback{});
}

std::vector<NodeId> run_rils_pol(
    const RILSConfig& cfg,
    const Graph& graph,
    RILSRunTrace* trace_out) {
    return run_rils_pol(cfg, graph, trace_out, RoundTraceCallback{});
}

std::vector<NodeId> run_rils_pol(
    const RILSConfig& cfg,
    const Graph& graph,
    RILSRunTrace* trace_out,
    const RoundTraceCallback& on_round_complete) {
    if (trace_out != nullptr) {
        trace_out->initial_seed_set.clear();
        trace_out->rounds.clear();
    }

    if (cfg.k > graph.num_nodes()) {
        throw std::invalid_argument("k cannot exceed number of nodes");
    }
    if (cfg.k == 0) {
        return {};
    }
    std::vector<NodeId> current_seed_set = init_seed_set(graph, cfg);
    if (trace_out != nullptr) {
        trace_out->initial_seed_set = current_seed_set;
    }
    if (cfg.k == graph.num_nodes()) {
        return current_seed_set;
    }

    const NodeCount n = graph.num_nodes();
    const double chi_bound = compute_chi_bound(cfg.penalty_type, n, cfg.eta);
    const SamplePlan plan = build_sample_plan(n, cfg, chi_bound);

    std::optional<PolEstimatorContext> pol_ctx;
    std::optional<double> phi_const_term;
    if (cfg.lam > 0.0) {
        if (!cfg.has_opinion_file) {
            throw std::invalid_argument(
                "run_rils_pol requires opinion_file when lam > 0 for penalty estimator");
        }
        pol_ctx.emplace(PolEstimatorContext::from_graph_and_opinion_file(
            graph,
            cfg.opinion_file,
            cfg.tau,
            cfg.eta,
            cfg.linear_solver_backend));
        const std::vector<uint8_t> no_influenced(static_cast<std::size_t>(n), 0);
        const std::vector<double> adjusted0 = pol_ctx->build_adjusted_innate(no_influenced);
        phi_const_term = pol_ctx->penalty_from_adjusted(cfg.penalty_type, adjusted0);
    }

    std::mt19937_64 rng(cfg.rng_seed);
    uint64_t cumulative_swaps = 0;
    bool has_prev_violating_action = false;
    SwapAction prev_violating_action{0, 0};

    std::vector<RRSet> rr_sigma_search;
    std::vector<PairRRSet> prr_phi_search;
    for (RoundId t = 0; t <= plan.T_max; ++t) {
        const auto t_round_start = std::chrono::steady_clock::now();
        const SampleCount N_sigma_t = n_sigma_t(plan, t);
        const SampleCount N_phi_t = n_phi_t(plan, t);
        RILSRoundTrace trace{};
        trace.round_id = t;
        trace.n_sigma_t = N_sigma_t;
        trace.n_phi_t = N_phi_t;

        augment_rr_pool(rr_sigma_search, N_sigma_t, graph, cfg.cascade_model, rng);
        if (cfg.lam > 0.0) {
            augment_pair_rr_pool(
                prr_phi_search,
                N_phi_t,
                graph,
                cfg.penalty_type,
                cfg.cascade_model,
                pol_ctx ? &(*pol_ctx) : nullptr,
                rng);
        }
        trace.rr_sigma_search_size = static_cast<SampleCount>(rr_sigma_search.size());
        trace.prr_phi_search_size = static_cast<SampleCount>(prr_phi_search.size());

        const auto t_search_start = std::chrono::steady_clock::now();
        const SearchResult search_res = run_search_phase_best_improving(
            graph,
            cfg,
            current_seed_set,
            rr_sigma_search,
            prr_phi_search);
        const auto t_search_end = std::chrono::steady_clock::now();
        trace.search_ms = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>(t_search_end - t_search_start)
                .count()) /
            1000.0;
        current_seed_set = search_res.seed_set;
        trace.search_num_swaps = search_res.num_swaps;
        cumulative_swaps += search_res.num_swaps;
        trace.cumulative_num_swaps = cumulative_swaps;
        trace.seed_set_after_search = search_res.seed_set;

        const SearchPoolObjectiveEstimate est = estimate_objective_from_search_pools(
            search_res.in_seed,
            n,
            rr_sigma_search,
            prr_phi_search,
            cfg.lam,
            phi_const_term);
        trace.est_has_sigma = est.has_sigma;
        trace.est_has_phi = est.has_phi;
        trace.est_has_rho = est.has_rho;
        trace.est_sigma = est.sigma;
        trace.est_phi = est.phi;
        trace.est_rho = est.rho;

        const bool reached_max =
            (N_sigma_t == plan.N_sigma_max) && (N_phi_t == plan.N_phi_max);
        if (reached_max) {
            trace.reached_max_samples = true;
            trace.returned_this_round = true;
            trace.return_reason = "max_samples_reached";
            trace.is_fallback_return = true;
            const auto t_round_end = std::chrono::steady_clock::now();
            trace.round_total_ms = static_cast<double>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_round_end - t_round_start)
                    .count()) /
                1000.0;
            if (on_round_complete) {
                on_round_complete(trace);
            }
            if (trace_out != nullptr) {
                trace_out->rounds.push_back(std::move(trace));
            }
            return current_seed_set;
        }

        std::vector<RRSet> rr_sigma_cert;
        std::vector<PairRRSet> prr_phi_cert;
        augment_rr_pool(rr_sigma_cert, N_sigma_t, graph, cfg.cascade_model, rng);
        if (cfg.lam > 0.0) {
            augment_pair_rr_pool(
                prr_phi_cert,
                N_phi_t,
                graph,
                cfg.penalty_type,
                cfg.cascade_model,
                pol_ctx ? &(*pol_ctx) : nullptr,
                rng);
        }
        trace.rr_sigma_cert_size = static_cast<SampleCount>(rr_sigma_cert.size());
        trace.prr_phi_cert_size = static_cast<SampleCount>(prr_phi_cert.size());

        trace.cert_ran = true;
        const auto t_cert_start = std::chrono::steady_clock::now();
        const CertificationResult cert_res = run_certification_phase(
            graph,
            cfg,
            search_res.in_seed,
            rr_sigma_cert,
            prr_phi_cert,
            chi_bound,
            t,
            plan.T_max,
            &(search_res.cert_priority_actions),
            has_prev_violating_action,
            prev_violating_action);
        const auto t_cert_end = std::chrono::steady_clock::now();
        trace.cert_ms = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>(t_cert_end - t_cert_start)
                .count()) /
            1000.0;
        trace.delta_t = cert_res.delta_t_used;
        trace.cert_certified = cert_res.certified;
        trace.cert_checked_actions = cert_res.checked_actions;
        trace.cert_max_ucb = cert_res.max_ucb;
        trace.cert_radius_max = cert_res.max_radius;
        trace.cert_has_violating_action = cert_res.has_violating_action;
        trace.cert_violating_action = cert_res.violating_action;
        trace.violating_action_gain_est = cert_res.violating_gain_est;
        trace.violating_action_radius = cert_res.violating_radius;
        if (cert_res.certified) {
            trace.returned_this_round = true;
            trace.return_reason = "certified";
            trace.is_fallback_return = false;
            const auto t_round_end = std::chrono::steady_clock::now();
            trace.round_total_ms = static_cast<double>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_round_end - t_round_start)
                    .count()) /
                1000.0;
            if (on_round_complete) {
                on_round_complete(trace);
            }
            if (trace_out != nullptr) {
                trace_out->rounds.push_back(std::move(trace));
            }
            return current_seed_set;
        }
        has_prev_violating_action = cert_res.has_violating_action;
        if (cert_res.has_violating_action) {
            prev_violating_action = cert_res.violating_action;
        }
        const auto t_round_end = std::chrono::steady_clock::now();
        trace.round_total_ms = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>(t_round_end - t_round_start)
                .count()) /
            1000.0;
        if (on_round_complete) {
            on_round_complete(trace);
        }
        if (trace_out != nullptr) {
            trace_out->rounds.push_back(std::move(trace));
        }
    }
    return current_seed_set;
}

std::vector<NodeId> run_rils_linear(const RILSConfig& cfg, const Graph& graph) {
    return run_rils_linear(cfg, graph, nullptr, RoundTraceCallback{});
}

std::vector<NodeId> run_rils_linear(
    const RILSConfig& cfg,
    const Graph& graph,
    RILSRunTrace* trace_out) {
    return run_rils_linear(cfg, graph, trace_out, RoundTraceCallback{});
}

std::vector<NodeId> run_rils_linear(
    const RILSConfig& cfg,
    const Graph& graph,
    RILSRunTrace* trace_out,
    const RoundTraceCallback& on_round_complete) {
    if (trace_out != nullptr) {
        trace_out->initial_seed_set.clear();
        trace_out->rounds.clear();
    }
    if (cfg.k > graph.num_nodes()) {
        throw std::invalid_argument("k cannot exceed number of nodes");
    }
    if (cfg.k == 0) {
        return {};
    }

    std::vector<NodeId> current_seed_set = init_seed_set(graph, cfg);
    if (trace_out != nullptr) {
        trace_out->initial_seed_set = current_seed_set;
    }
    if (cfg.k == graph.num_nodes()) {
        return current_seed_set;
    }

    const NodeCount n = graph.num_nodes();
    std::optional<PolEstimatorContext> pol_ctx;
    double max_abs_node_weight = 0.0;
    if (cfg.lam > 0.0) {
        if (!cfg.has_opinion_file) {
            throw std::invalid_argument(
                "run_rils_linear requires opinion_file when lam > 0");
        }
        pol_ctx.emplace(PolEstimatorContext::from_graph_and_opinion_file(
            graph,
            cfg.opinion_file,
            cfg.tau,
            cfg.eta,
            cfg.linear_solver_backend));
        max_abs_node_weight = pol_ctx->max_abs_node_weight(cfg.penalty_type);
    }
    const SamplePlan plan = build_linear_sample_plan(n, cfg, max_abs_node_weight);

    std::mt19937_64 rng(cfg.rng_seed);
    uint64_t cumulative_swaps = 0;
    bool has_prev_violating_action = false;
    SwapAction prev_violating_action{0, 0};

    std::vector<RRSet> rr_sigma_search;
    std::vector<WeightedRRSet> weighted_rr_phi_search;
    for (RoundId t = 0; t <= plan.T_max; ++t) {
        const auto t_round_start = std::chrono::steady_clock::now();
        const SampleCount N_sigma_t = n_sigma_t(plan, t);
        const SampleCount N_phi_t = n_phi_t(plan, t);
        RILSRoundTrace trace{};
        trace.linear_surrogate = true;
        trace.round_id = t;
        trace.n_sigma_t = N_sigma_t;
        trace.n_phi_t = N_phi_t;

        augment_rr_pool(rr_sigma_search, N_sigma_t, graph, cfg.cascade_model, rng);
        if (N_phi_t > 0) {
            augment_weighted_rr_pool(
                weighted_rr_phi_search,
                N_phi_t,
                graph,
                cfg.penalty_type,
                cfg.cascade_model,
                *pol_ctx,
                rng);
        }
        trace.rr_sigma_search_size = static_cast<SampleCount>(rr_sigma_search.size());
        trace.weighted_rr_phi_search_size =
            static_cast<SampleCount>(weighted_rr_phi_search.size());

        const auto t_search_start = std::chrono::steady_clock::now();
        const SearchResult search_res = run_search_phase_linear_best_improving(
            graph,
            cfg,
            current_seed_set,
            rr_sigma_search,
            weighted_rr_phi_search);
        const auto t_search_end = std::chrono::steady_clock::now();
        trace.search_ms = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>(t_search_end - t_search_start)
                .count()) /
            1000.0;
        current_seed_set = search_res.seed_set;
        trace.search_num_swaps = search_res.num_swaps;
        cumulative_swaps += search_res.num_swaps;
        trace.cumulative_num_swaps = cumulative_swaps;
        trace.seed_set_after_search = search_res.seed_set;

        const SearchPoolObjectiveEstimate est = estimate_linear_objective_from_search_pools(
            search_res.in_seed,
            n,
            rr_sigma_search,
            weighted_rr_phi_search,
            cfg.lam);
        trace.est_has_sigma = est.has_sigma;
        trace.est_has_phi = est.has_phi;
        trace.est_has_rho = est.has_rho;
        trace.est_sigma = est.sigma;
        trace.est_phi = est.phi;
        trace.est_rho = est.rho;

        const bool reached_max =
            (N_sigma_t == plan.N_sigma_max) && (N_phi_t == plan.N_phi_max);
        if (reached_max) {
            trace.reached_max_samples = true;
            trace.returned_this_round = true;
            trace.return_reason = "max_samples_reached";
            trace.is_fallback_return = true;
            const auto t_round_end = std::chrono::steady_clock::now();
            trace.round_total_ms = static_cast<double>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_round_end - t_round_start)
                    .count()) /
                1000.0;
            if (on_round_complete) {
                on_round_complete(trace);
            }
            if (trace_out != nullptr) {
                trace_out->rounds.push_back(std::move(trace));
            }
            return current_seed_set;
        }

        std::vector<RRSet> rr_sigma_cert;
        std::vector<WeightedRRSet> weighted_rr_phi_cert;
        augment_rr_pool(rr_sigma_cert, N_sigma_t, graph, cfg.cascade_model, rng);
        if (N_phi_t > 0) {
            augment_weighted_rr_pool(
                weighted_rr_phi_cert,
                N_phi_t,
                graph,
                cfg.penalty_type,
                cfg.cascade_model,
                *pol_ctx,
                rng);
        }
        trace.rr_sigma_cert_size = static_cast<SampleCount>(rr_sigma_cert.size());
        trace.weighted_rr_phi_cert_size =
            static_cast<SampleCount>(weighted_rr_phi_cert.size());

        trace.cert_ran = true;
        const auto t_cert_start = std::chrono::steady_clock::now();
        const CertificationResult cert_res = run_linear_certification_phase(
            graph,
            cfg,
            search_res.in_seed,
            rr_sigma_cert,
            weighted_rr_phi_cert,
            max_abs_node_weight,
            t,
            plan.T_max,
            &(search_res.cert_priority_actions),
            has_prev_violating_action,
            prev_violating_action);
        const auto t_cert_end = std::chrono::steady_clock::now();
        trace.cert_ms = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>(t_cert_end - t_cert_start)
                .count()) /
            1000.0;
        trace.delta_t = cert_res.delta_t_used;
        trace.cert_certified = cert_res.certified;
        trace.cert_checked_actions = cert_res.checked_actions;
        trace.cert_max_ucb = cert_res.max_ucb;
        trace.cert_radius_max = cert_res.max_radius;
        trace.cert_has_violating_action = cert_res.has_violating_action;
        trace.cert_violating_action = cert_res.violating_action;
        trace.violating_action_gain_est = cert_res.violating_gain_est;
        trace.violating_action_radius = cert_res.violating_radius;
        if (cert_res.certified) {
            trace.returned_this_round = true;
            trace.return_reason = "certified_linear_surrogate";
            trace.is_fallback_return = false;
            const auto t_round_end = std::chrono::steady_clock::now();
            trace.round_total_ms = static_cast<double>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_round_end - t_round_start)
                    .count()) /
                1000.0;
            if (on_round_complete) {
                on_round_complete(trace);
            }
            if (trace_out != nullptr) {
                trace_out->rounds.push_back(std::move(trace));
            }
            return current_seed_set;
        }
        has_prev_violating_action = cert_res.has_violating_action;
        if (cert_res.has_violating_action) {
            prev_violating_action = cert_res.violating_action;
        }

        const auto t_round_end = std::chrono::steady_clock::now();
        trace.round_total_ms = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>(t_round_end - t_round_start)
                .count()) /
            1000.0;
        if (on_round_complete) {
            on_round_complete(trace);
        }
        if (trace_out != nullptr) {
            trace_out->rounds.push_back(std::move(trace));
        }
    }
    return current_seed_set;
}

std::vector<NodeId> run_orim(const AppConfig& app_cfg, const Graph& graph) {
    return run_orim(app_cfg, graph, nullptr, RoundTraceCallback{});
}

std::vector<NodeId> run_orim(
    const AppConfig& app_cfg,
    const Graph& graph,
    ORIMRunTrace* trace_out) {
    return run_orim(app_cfg, graph, trace_out, RoundTraceCallback{});
}

std::vector<NodeId> run_orim(
    const AppConfig& app_cfg,
    const Graph& graph,
    ORIMRunTrace* trace_out,
    const RoundTraceCallback& on_round_complete) {
    if (trace_out != nullptr) {
        trace_out->has_rils_trace = false;
        trace_out->rils_trace.initial_seed_set.clear();
        trace_out->rils_trace.rounds.clear();
        trace_out->baseline_trace = BaselineRunTrace{};
    }

    switch (app_cfg.algorithm) {
        case AlgorithmType::Rils: {
            if (trace_out != nullptr) {
                trace_out->has_rils_trace = true;
                return run_rils_pol(app_cfg.rils, graph, &(trace_out->rils_trace), on_round_complete);
            }
            return run_rils_pol(app_cfg.rils, graph, nullptr, on_round_complete);
        }
        case AlgorithmType::RilsLinear: {
            if (trace_out != nullptr) {
                trace_out->has_rils_trace = true;
                return run_rils_linear(
                    app_cfg.rils,
                    graph,
                    &(trace_out->rils_trace),
                    on_round_complete);
            }
            return run_rils_linear(app_cfg.rils, graph, nullptr, on_round_complete);
        }
        case AlgorithmType::Baseline:
            return run_baseline(
                app_cfg.baseline,
                app_cfg.rils,
                graph,
                trace_out != nullptr ? &trace_out->baseline_trace : nullptr);
        default:
            throw std::runtime_error("Unknown algorithm type");
    }
}

}  // namespace orim
