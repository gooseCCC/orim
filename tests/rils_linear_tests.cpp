#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "orim/algorithm_registry.hpp"
#include "orim/certification.hpp"
#include "orim/config.hpp"
#include "orim/graph.hpp"
#include "orim/objective_estimator.hpp"
#include "orim/search.hpp"
#include "orim/types.hpp"

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_near(double actual, double expected, double tolerance, const std::string& message) {
    const double scale = std::max({1.0, std::fabs(actual), std::fabs(expected)});
    if (std::fabs(actual - expected) > tolerance * scale) {
        throw std::runtime_error(
            message + ": actual=" + std::to_string(actual) +
            ", expected=" + std::to_string(expected));
    }
}

std::vector<orim::WeightedRRSet> make_weighted_pool() {
    return {
        orim::WeightedRRSet{0, {0, 2}, 1.25},
        orim::WeightedRRSet{1, {1, 3, 4}, -2.0},
        orim::WeightedRRSet{2, {0, 1, 5}, 0.0},
        orim::WeightedRRSet{3, {2, 3}, 0.5},
        orim::WeightedRRSet{4, {4}, -0.75},
        orim::WeightedRRSet{5, {0, 3, 5}, 3.0},
    };
}

std::vector<orim::RRSet> make_sigma_pool() {
    return {
        {0, 2},
        {1, 3, 4},
        {0, 1, 5},
        {2, 3},
        {4},
        {0, 3, 5},
    };
}

void check_all_weighted_actions(
    const orim::WeightedRRActionIndex& index,
    const std::vector<uint8_t>& in_seed,
    const std::vector<orim::WeightedRRSet>& pool,
    orim::NodeCount n) {
    for (orim::NodeId u_out = 0; u_out < n; ++u_out) {
        if (!in_seed[u_out]) {
            continue;
        }
        for (orim::NodeId v_in = 0; v_in < n; ++v_in) {
            if (in_seed[v_in]) {
                continue;
            }
            const orim::MeanVariance indexed =
                index.gain_mean_variance(u_out, v_in);
            const orim::MeanVariance scanned =
                orim::estimate_gain_phi_linear_mean_variance(
                    in_seed, u_out, v_in, pool, n);
            require_near(indexed.mean, scanned.mean, 1e-12, "weighted gain mean mismatch");
            require_near(
                indexed.variance,
                scanned.variance,
                1e-12,
                "weighted gain variance mismatch");
        }
    }
}

void test_weighted_index() {
    constexpr orim::NodeCount n = 6;
    const std::vector<orim::WeightedRRSet> pool = make_weighted_pool();
    std::vector<uint8_t> in_seed{1, 0, 0, 1, 0, 0};
    orim::WeightedRRActionIndex index(pool, n, in_seed);
    check_all_weighted_actions(index, in_seed, pool, n);

    index.apply_swap(0, 2);
    in_seed[0] = 0;
    in_seed[2] = 1;
    check_all_weighted_actions(index, in_seed, pool, n);

    index.apply_swap(3, 4);
    in_seed[3] = 0;
    in_seed[4] = 1;
    check_all_weighted_actions(index, in_seed, pool, n);
}

void test_linear_search_and_certificate() {
    constexpr orim::NodeCount n = 6;
    const orim::Graph graph(n, {});
    const std::vector<orim::RRSet> sigma_pool = make_sigma_pool();
    const std::vector<orim::WeightedRRSet> weighted_pool = make_weighted_pool();

    orim::RILSConfig cfg{};
    cfg.k = 2;
    cfg.eps = 1e9;
    cfg.delta = 0.1;
    cfg.lam = 0.4;
    const orim::SearchResult result = orim::run_search_phase_linear_best_improving(
        graph, cfg, {0, 3}, sigma_pool, weighted_pool);
    require(result.seed_set.size() == 2, "linear search returned wrong seed count");

    for (orim::NodeId u_out : result.seed_set) {
        for (orim::NodeId v_in = 0; v_in < n; ++v_in) {
            if (result.in_seed[v_in]) {
                continue;
            }
            const double gain = orim::estimate_gain_sigma(
                                    result.in_seed, u_out, v_in, sigma_pool, n) -
                cfg.lam * orim::estimate_gain_phi_linear(
                              result.in_seed, u_out, v_in, weighted_pool, n);
            require(gain <= 1e-10, "linear search stopped before a positive sampled swap");
        }
    }

    const orim::CertificationResult cert = orim::run_linear_certification_phase(
        graph,
        cfg,
        result.in_seed,
        sigma_pool,
        weighted_pool,
        3.0,
        0,
        2,
        &result.cert_priority_actions,
        false,
        {0, 0});
    require(cert.certified, "large-eps linear certificate should pass");
    require(cert.checked_actions == 8, "linear certificate should inspect all 2*(6-2) actions");
}

void test_config_protocol() {
    const orim::AlgorithmType algorithm = orim::parse_algorithm_type("rils_linear");
    require(algorithm == orim::AlgorithmType::RilsLinear, "rils_linear parse failed");
    require(std::string(orim::to_string(algorithm)) == "rils_linear", "rils_linear string failed");

    orim::RILSConfig cfg{};
    cfg.k = 2;
    cfg.eps = 1.0;
    cfg.delta = 0.1;
    cfg.lam = 1.0;
    cfg.rr_sigma_cap = 11;
    cfg.linear_rr_cap = 13;
    const orim::SamplePlan plan = orim::build_linear_sample_plan(6, cfg, 2.0);
    require(plan.N_sigma_max == 11, "linear sample plan ignored rr_sigma_cap");
    require(plan.N_phi_max == 13, "linear sample plan ignored linear_rr_cap");
    require(plan.sigma_cap_applied, "linear sample plan did not flag sigma cap");
    require(plan.phi_cap_applied, "linear sample plan did not flag weighted RR cap");

    const orim::SamplePlan zero_weight_plan =
        orim::build_linear_sample_plan(6, cfg, 0.0);
    require(zero_weight_plan.N_phi_max == 0, "zero linear weights should need no phi pool");
    require(zero_weight_plan.N_phi_0 == 0, "zero linear weights should have zero initial phi pool");
}

}  // namespace

int main() {
    try {
        test_weighted_index();
        test_linear_search_and_certificate();
        test_config_protocol();
        std::cout << "rils_linear tests passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "rils_linear tests failed: " << ex.what() << '\n';
        return 1;
    }
}
