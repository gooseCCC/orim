#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace orim {

using NodeId = uint32_t;
using NodeCount = uint32_t;
using SeedSize = uint32_t;
using EdgeCount = uint64_t;
using SampleCount = uint64_t;
using RoundId = uint32_t;
using Index = std::size_t;

using SwapAction = std::pair<NodeId, NodeId>;
using RRSet = std::vector<NodeId>;

struct WeightedRRSet {
    NodeId root = 0;
    RRSet rr;
    double weight = 0.0;  // w_root^X for the selected linear penalty surrogate
};

struct PairRRSet {
    NodeId root_u = 0;
    NodeId root_v = 0;
    RRSet rr_u;
    RRSet rr_v;
    double w_u = 0.0;      // paper: w_u^X
    double n_m_uv = 0.0;   // paper: n * m_{u,v}^X
};

enum class PenaltyType {
    Pol,
    Dis,
    Int
};

enum class AlgorithmType {
    Rils,
    RilsLinear,
    Baseline
};

enum class RunMode {
    Optimize,
    CalibrateLambda
};

enum class CascadeModel {
    Ic,
    Lt
};

enum class EdgeProbMode {
    Wc,
    UniformP
};

enum class LinearSolverBackend {
    JacobiPcg,
    RcholPcg
};

enum class InitSeedMode {
    TopOutdegree,
    Random,
    Specified
};

struct RILSConfig {
    SeedSize k = 0;
    InitSeedMode init_seed_mode = InitSeedMode::TopOutdegree;
    std::vector<NodeId> init_seed_nodes;
    std::string init_seed_file;
    double eps = 0.0;
    double delta = 0.0;
    double eta = 0.1;
    double lam = 0.0;
    PenaltyType penalty_type = PenaltyType::Pol;
    uint64_t rng_seed = 1;
    double tau = 0.5;
    std::string opinion_file;
    bool has_opinion_file = false;

    CascadeModel cascade_model = CascadeModel::Ic;
    EdgeProbMode edge_prob_mode = EdgeProbMode::Wc;
    LinearSolverBackend linear_solver_backend = LinearSolverBackend::JacobiPcg;
    double uniform_p = 0.0;
    bool has_uniform_p = false;

    uint32_t num_runs = 1;  // fixed internal run count (CLI does not expose this)
    uint64_t eval_mc = 10000;
    uint64_t greedy_num_samples = 1000000;
    // Optional manual caps for RILS sampling pools.
    // 0 means "no manual cap" (use theory-derived maxima).
    uint64_t rr_sigma_cap = 0;
    uint64_t pair_rr_cap = 0;
    uint64_t linear_rr_cap = 0;
};

struct BaselineConfig {
    std::string baseline_name;
    std::vector<std::string> baseline_cli_args;
};

struct AppConfig {
    std::string dataset_root = "dataset";
    std::string dataset_name;
    std::string excel_output_dir = "results";
    std::string excel_run_file;
    std::string excel_round_file;
    RunMode mode = RunMode::Optimize;
    double lambda_target_ratio = 0.5;
    std::string lambda_output_file;
    AlgorithmType algorithm = AlgorithmType::Rils;
    RILSConfig rils;
    BaselineConfig baseline;
};

struct SamplePlan {
    SampleCount N_sigma_max_theory = 0;
    SampleCount N_phi_max_theory = 0;
    SampleCount N_sigma_max = 0;
    SampleCount N_phi_max = 0;
    SampleCount N_sigma_0 = 0;
    SampleCount N_phi_0 = 0;
    bool sigma_cap_applied = false;
    bool phi_cap_applied = false;
    RoundId T_max = 0;
};

}  // namespace orim
