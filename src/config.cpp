#include "orim/config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>

#include "orim/algorithm_registry.hpp"
#include "orim/baseline_registry.hpp"

namespace orim {

namespace {

struct ParsedOption {
    std::string key;
    std::string value;
};

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.rfind(prefix, 0) == 0;
}

ParsedOption read_option(const std::vector<std::string>& args, std::size_t& idx) {
    const std::string token = args[idx];
    if (!starts_with(token, "--")) {
        throw std::invalid_argument("Invalid token: " + token + " (expected --key value)");
    }
    const std::size_t eq_pos = token.find('=');
    if (eq_pos != std::string::npos) {
        return ParsedOption{token.substr(2, eq_pos - 2), token.substr(eq_pos + 1)};
    }

    if (idx + 1 >= args.size()) {
        throw std::invalid_argument("Missing value for option: " + token);
    }
    ++idx;
    return ParsedOption{token.substr(2), args[idx]};
}

uint32_t parse_u32_or_throw(const std::string& name, const std::string& value) {
    std::size_t used = 0;
    const unsigned long long parsed = std::stoull(value, &used, 10);
    if (used != value.size()) {
        throw std::invalid_argument("Invalid " + name + ": " + value);
    }
    if (parsed > std::numeric_limits<uint32_t>::max()) {
        throw std::out_of_range(name + " out of uint32 range: " + value);
    }
    return static_cast<uint32_t>(parsed);
}

uint64_t parse_u64_or_throw(const std::string& name, const std::string& value) {
    std::size_t used = 0;
    const unsigned long long parsed = std::stoull(value, &used, 10);
    if (used != value.size()) {
        throw std::invalid_argument("Invalid " + name + ": " + value);
    }
    return static_cast<uint64_t>(parsed);
}

std::string trim_ascii_whitespace(const std::string& value) {
    const std::size_t first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return {};
    }
    const std::size_t last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::vector<NodeId> parse_init_seed_nodes_or_throw(const std::string& value) {
    std::vector<NodeId> nodes;
    std::size_t begin = 0;
    while (begin <= value.size()) {
        const std::size_t end = value.find(',', begin);
        const std::string token = trim_ascii_whitespace(
            value.substr(begin, end == std::string::npos ? std::string::npos : end - begin));
        if (token.empty()) {
            throw std::invalid_argument(
                "Invalid --init_seed_nodes: expected a non-empty comma-separated node list");
        }
        nodes.push_back(parse_u32_or_throw("init_seed_nodes entry", token));
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1;
    }
    return nodes;
}

double parse_double_or_throw(const std::string& name, const std::string& value) {
    std::size_t used = 0;
    const double parsed = std::stod(value, &used);
    if (used != value.size()) {
        throw std::invalid_argument("Invalid " + name + ": " + value);
    }
    if (!std::isfinite(parsed)) {
        throw std::invalid_argument(name + " must be finite: " + value);
    }
    return parsed;
}

SampleCount saturating_ceil_to_u64(long double x) {
    if (x <= 1.0L) {
        return static_cast<SampleCount>(1);
    }
    const long double cap = static_cast<long double>(std::numeric_limits<SampleCount>::max());
    if (x >= cap) {
        return std::numeric_limits<SampleCount>::max();
    }
    return static_cast<SampleCount>(std::ceil(x));
}

RoundId doubling_rounds(SampleCount initial, SampleCount target) {
    if (initial == 0 || target == 0 || initial >= target) {
        return static_cast<RoundId>(0);
    }
    uint64_t rounds = 0;
    SampleCount current = initial;
    while (current < target) {
        if (current > std::numeric_limits<SampleCount>::max() / 2) {
            current = target;
        } else {
            current *= 2;
            current = std::min(current, target);
        }
        ++rounds;
    }
    if (rounds > std::numeric_limits<RoundId>::max()) {
        return std::numeric_limits<RoundId>::max();
    }
    return static_cast<RoundId>(rounds);
}

SampleCount log_based_initial(long double log_term) {
    if (!(log_term > 1.0L)) {
        return static_cast<SampleCount>(1);
    }
    const long double floored = std::floor(log_term);
    const long double cap = static_cast<long double>(std::numeric_limits<SampleCount>::max());
    if (floored >= cap) {
        return std::numeric_limits<SampleCount>::max();
    }
    return static_cast<SampleCount>(floored);
}

}  // namespace

SamplePlan build_sample_plan(NodeCount n, const RILSConfig& cfg, double chi_pol) {
    if (n == 0) {
        throw std::invalid_argument("build_sample_plan: n must be > 0");
    }
    if (cfg.eps <= 0.0) {
        throw std::invalid_argument("build_sample_plan: eps must be > 0");
    }
    if (cfg.delta <= 0.0 || cfg.delta >= 1.0) {
        throw std::invalid_argument("build_sample_plan: delta must be in (0,1)");
    }
    if (cfg.k == 0 || cfg.k >= n) {
        throw std::invalid_argument("build_sample_plan: k must satisfy 0 < k < n");
    }
    if (cfg.lam > 0.0 && chi_pol <= 0.0) {
        throw std::invalid_argument("build_sample_plan: chi_pol must be > 0");
    }

    const long double n_ld = static_cast<long double>(n);
    const long double n_sq = n_ld * n_ld;
    const double eps_sq = cfg.eps * cfg.eps;
    const long double k_ld = static_cast<long double>(cfg.k);
    const long double n_minus_k_ld = static_cast<long double>(n - cfg.k);
    const long double log_choose =
        std::lgammal(n_ld + 1.0L) - std::lgammal(k_ld + 1.0L) - std::lgammal(n_minus_k_ld + 1.0L);
    const long double log_term = std::log(8.0L / static_cast<long double>(cfg.delta)) + log_choose +
                                 std::log(k_ld) + std::log(n_minus_k_ld);

    SamplePlan plan{};
    plan.N_sigma_max_theory = saturating_ceil_to_u64((8.0L * n_sq * log_term) / eps_sq);
    plan.N_sigma_max = plan.N_sigma_max_theory;
    if (cfg.rr_sigma_cap > 0 && cfg.rr_sigma_cap < plan.N_sigma_max) {
        plan.N_sigma_max = cfg.rr_sigma_cap;
        plan.sigma_cap_applied = true;
    }
    plan.N_sigma_0 = std::min<SampleCount>(plan.N_sigma_max, log_based_initial(log_term));

    if (cfg.lam > 0.0) {
        const long double chi_sq = static_cast<long double>(chi_pol) * static_cast<long double>(chi_pol);
        const long double lam_sq = static_cast<long double>(cfg.lam) * static_cast<long double>(cfg.lam);
        plan.N_phi_max_theory =
            saturating_ceil_to_u64((32.0L * lam_sq * n_sq * chi_sq * log_term) / eps_sq);
        plan.N_phi_max = plan.N_phi_max_theory;
        if (cfg.pair_rr_cap > 0 && cfg.pair_rr_cap < plan.N_phi_max) {
            plan.N_phi_max = cfg.pair_rr_cap;
            plan.phi_cap_applied = true;
        }
        plan.N_phi_0 = std::min<SampleCount>(plan.N_phi_max, log_based_initial(log_term));
    } else {
        plan.N_phi_max_theory = 0;
        plan.N_phi_max = 0;
        plan.N_phi_0 = 0;
    }

    const RoundId t_sigma = doubling_rounds(plan.N_sigma_0, plan.N_sigma_max);
    const RoundId t_phi = doubling_rounds(plan.N_phi_0, plan.N_phi_max);
    plan.T_max = std::max(t_sigma, t_phi);
    return plan;
}

SamplePlan build_linear_sample_plan(
    NodeCount n,
    const RILSConfig& cfg,
    double max_abs_node_weight) {
    if (n == 0) {
        throw std::invalid_argument("build_linear_sample_plan: n must be > 0");
    }
    if (cfg.eps <= 0.0) {
        throw std::invalid_argument("build_linear_sample_plan: eps must be > 0");
    }
    if (cfg.delta <= 0.0 || cfg.delta >= 1.0) {
        throw std::invalid_argument("build_linear_sample_plan: delta must be in (0,1)");
    }
    if (cfg.k == 0 || cfg.k >= n) {
        throw std::invalid_argument("build_linear_sample_plan: k must satisfy 0 < k < n");
    }
    if (!std::isfinite(max_abs_node_weight) || max_abs_node_weight < 0.0) {
        throw std::invalid_argument(
            "build_linear_sample_plan: max_abs_node_weight must be finite and >= 0");
    }

    const long double n_ld = static_cast<long double>(n);
    const long double n_sq = n_ld * n_ld;
    const long double eps_sq =
        static_cast<long double>(cfg.eps) * static_cast<long double>(cfg.eps);
    const long double k_ld = static_cast<long double>(cfg.k);
    const long double n_minus_k_ld = static_cast<long double>(n - cfg.k);
    const long double log_choose =
        std::lgammal(n_ld + 1.0L) - std::lgammal(k_ld + 1.0L) -
        std::lgammal(n_minus_k_ld + 1.0L);
    const long double log_term =
        std::log(8.0L / static_cast<long double>(cfg.delta)) + log_choose +
        std::log(k_ld) + std::log(n_minus_k_ld);

    SamplePlan plan{};
    plan.N_sigma_max_theory = saturating_ceil_to_u64((8.0L * n_sq * log_term) / eps_sq);
    plan.N_sigma_max = plan.N_sigma_max_theory;
    if (cfg.rr_sigma_cap > 0 && cfg.rr_sigma_cap < plan.N_sigma_max) {
        plan.N_sigma_max = cfg.rr_sigma_cap;
        plan.sigma_cap_applied = true;
    }
    plan.N_sigma_0 = std::min<SampleCount>(plan.N_sigma_max, log_based_initial(log_term));

    if (cfg.lam > 0.0 && max_abs_node_weight > 0.0) {
        const long double weight_sq =
            static_cast<long double>(max_abs_node_weight) *
            static_cast<long double>(max_abs_node_weight);
        const long double lam_sq =
            static_cast<long double>(cfg.lam) * static_cast<long double>(cfg.lam);
        plan.N_phi_max_theory =
            saturating_ceil_to_u64((32.0L * lam_sq * n_sq * weight_sq * log_term) / eps_sq);
        plan.N_phi_max = plan.N_phi_max_theory;
        if (cfg.linear_rr_cap > 0 && cfg.linear_rr_cap < plan.N_phi_max) {
            plan.N_phi_max = cfg.linear_rr_cap;
            plan.phi_cap_applied = true;
        }
        plan.N_phi_0 = std::min<SampleCount>(plan.N_phi_max, log_based_initial(log_term));
    }

    const RoundId t_sigma = doubling_rounds(plan.N_sigma_0, plan.N_sigma_max);
    const RoundId t_phi = doubling_rounds(plan.N_phi_0, plan.N_phi_max);
    plan.T_max = std::max(t_sigma, t_phi);
    return plan;
}

SampleCount n_sigma_t(const SamplePlan& plan, RoundId t) {
    if (plan.N_sigma_0 == 0 || plan.N_sigma_max == 0) {
        return 0;
    }
    SampleCount value = plan.N_sigma_0;
    for (RoundId i = 0; i < t && value < plan.N_sigma_max; ++i) {
        if (value > std::numeric_limits<SampleCount>::max() / 2) {
            value = plan.N_sigma_max;
        } else {
            value = std::min<SampleCount>(value * 2, plan.N_sigma_max);
        }
    }
    return value;
}

SampleCount n_phi_t(const SamplePlan& plan, RoundId t) {
    if (plan.N_phi_0 == 0 || plan.N_phi_max == 0) {
        return 0;
    }
    SampleCount value = plan.N_phi_0;
    for (RoundId i = 0; i < t && value < plan.N_phi_max; ++i) {
        if (value > std::numeric_limits<SampleCount>::max() / 2) {
            value = plan.N_phi_max;
        } else {
            value = std::min<SampleCount>(value * 2, plan.N_phi_max);
        }
    }
    return value;
}

double delta_t(const RILSConfig& cfg, NodeCount n, RoundId T_max) {
    if (cfg.delta <= 0.0 || cfg.delta >= 1.0) {
        throw std::invalid_argument("delta_t: delta must be in (0,1)");
    }
    if (n == 0) {
        throw std::invalid_argument("delta_t: n must be > 0");
    }
    if (cfg.k == 0 || cfg.k >= n) {
        throw std::invalid_argument("delta_t: k must satisfy 0 < k < n");
    }
    if (T_max == 0) {
        return cfg.delta;
    }
    const long double denom = 4.0L * static_cast<long double>(cfg.k) *
                              static_cast<long double>(n - cfg.k) *
                              static_cast<long double>(T_max);
    return static_cast<double>(static_cast<long double>(cfg.delta) / denom);
}

AppConfig parse_app_config_or_throw(const std::vector<std::string>& args) {
    AppConfig cfg{};
    bool has_dataset_name = false;
    bool has_cascade_model = false;
    bool has_k = false;
    bool has_eps = false;
    bool has_delta = false;
    bool has_eta = false;
    bool has_lam = false;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const ParsedOption opt = read_option(args, i);
        if (opt.key == "dataset_root") {
            cfg.dataset_root = opt.value;
        } else if (opt.key == "dataset_name") {
            cfg.dataset_name = opt.value;
            has_dataset_name = true;
        } else if (opt.key == "excel_output_dir") {
            cfg.excel_output_dir = opt.value;
        } else if (opt.key == "excel_run_file") {
            cfg.excel_run_file = opt.value;
        } else if (opt.key == "excel_round_file") {
            cfg.excel_round_file = opt.value;
        } else if (opt.key == "mode") {
            cfg.mode = parse_run_mode(opt.value);
        } else if (opt.key == "lambda_target_ratio") {
            cfg.lambda_target_ratio = parse_double_or_throw("lambda_target_ratio", opt.value);
        } else if (opt.key == "lambda_output") {
            cfg.lambda_output_file = opt.value;
        } else if (opt.key == "algorithm") {
            cfg.algorithm = parse_algorithm_type(opt.value);
        } else if (opt.key == "cascade_model") {
            cfg.rils.cascade_model = parse_cascade_model(opt.value);
            has_cascade_model = true;
        } else if (opt.key == "edge_prob_mode") {
            cfg.rils.edge_prob_mode = parse_edge_prob_mode(opt.value);
        } else if (opt.key == "linear_solver_backend") {
            cfg.rils.linear_solver_backend = parse_linear_solver_backend(opt.value);
        } else if (opt.key == "uniform_p") {
            cfg.rils.uniform_p = parse_double_or_throw("uniform_p", opt.value);
            cfg.rils.has_uniform_p = true;
        } else if (opt.key == "k") {
            cfg.rils.k = parse_u32_or_throw("k", opt.value);
            has_k = true;
        } else if (opt.key == "init_seed_mode") {
            cfg.rils.init_seed_mode = parse_init_seed_mode(opt.value);
        } else if (opt.key == "init_seed_nodes") {
            cfg.rils.init_seed_nodes = parse_init_seed_nodes_or_throw(opt.value);
        } else if (opt.key == "init_seed_file") {
            cfg.rils.init_seed_file = trim_ascii_whitespace(opt.value);
        } else if (opt.key == "eps") {
            cfg.rils.eps = parse_double_or_throw("eps", opt.value);
            has_eps = true;
        } else if (opt.key == "delta") {
            cfg.rils.delta = parse_double_or_throw("delta", opt.value);
            has_delta = true;
        } else if (opt.key == "eta") {
            cfg.rils.eta = parse_double_or_throw("eta", opt.value);
            has_eta = true;
        } else if (opt.key == "lam") {
            cfg.rils.lam = parse_double_or_throw("lam", opt.value);
            has_lam = true;
        } else if (opt.key == "tau") {
            cfg.rils.tau = parse_double_or_throw("tau", opt.value);
        } else if (opt.key == "opinion_file") {
            cfg.rils.opinion_file = opt.value;
            cfg.rils.has_opinion_file = true;
        } else if (opt.key == "penalty_type") {
            cfg.rils.penalty_type = parse_penalty_type(opt.value);
        } else if (opt.key == "baseline_name") {
            cfg.baseline.baseline_name = opt.value;
        } else if (opt.key == "baseline_arg") {
            cfg.baseline.baseline_cli_args.push_back(opt.value);
        } else if (opt.key == "greedy_num_samples") {
            cfg.rils.greedy_num_samples = parse_u64_or_throw("greedy_num_samples", opt.value);
        } else if (opt.key == "rr_sigma_cap") {
            cfg.rils.rr_sigma_cap = parse_u64_or_throw("rr_sigma_cap", opt.value);
        } else if (opt.key == "pair_rr_cap") {
            cfg.rils.pair_rr_cap = parse_u64_or_throw("pair_rr_cap", opt.value);
        } else if (opt.key == "linear_rr_cap") {
            cfg.rils.linear_rr_cap = parse_u64_or_throw("linear_rr_cap", opt.value);
        } else if (opt.key == "eval_mc") {
            cfg.rils.eval_mc = parse_u64_or_throw("eval_mc", opt.value);
        } else if (opt.key == "seed") {
            cfg.rils.rng_seed = parse_u64_or_throw("seed", opt.value);
        } else {
            throw std::invalid_argument("Unknown option: --" + opt.key);
        }
    }

    if (!has_dataset_name) {
        throw std::invalid_argument("Missing required option: --dataset_name");
    }
    if (!has_cascade_model) {
        throw std::invalid_argument("Missing required option: --cascade_model");
    }
    if (!has_k) {
        throw std::invalid_argument("Missing required option: --k");
    }
    if (!has_eta) {
        throw std::invalid_argument("Missing required option: --eta");
    }
    if (cfg.mode == RunMode::Optimize) {
        if (!has_eps) {
            throw std::invalid_argument("Missing required option: --eps");
        }
        if (!has_delta) {
            throw std::invalid_argument("Missing required option: --delta");
        }
        if (!has_lam) {
            throw std::invalid_argument("Missing required option: --lam");
        }
    }

    validate_app_config_or_throw(cfg);
    return cfg;
}

void validate_app_config_or_throw(const AppConfig& cfg) {
    if (cfg.dataset_root.empty()) {
        throw std::invalid_argument("--dataset_root must be non-empty");
    }
    if (cfg.dataset_name.empty()) {
        throw std::invalid_argument("--dataset_name must be non-empty");
    }
    if (cfg.excel_output_dir.empty()) {
        throw std::invalid_argument("--excel_output_dir must be non-empty");
    }
    if (!cfg.excel_run_file.empty() && cfg.excel_run_file.find_first_not_of(" \t\r\n") == std::string::npos) {
        throw std::invalid_argument("--excel_run_file must be non-empty when provided");
    }
    if (!cfg.excel_round_file.empty() &&
        cfg.excel_round_file.find_first_not_of(" \t\r\n") == std::string::npos) {
        throw std::invalid_argument("--excel_round_file must be non-empty when provided");
    }
    if (cfg.rils.k == 0) {
        throw std::invalid_argument("--k must be > 0");
    }
    const bool has_init_seed_nodes = !cfg.rils.init_seed_nodes.empty();
    const bool has_init_seed_file = !cfg.rils.init_seed_file.empty();
    if (cfg.rils.init_seed_mode == InitSeedMode::Specified) {
        if (has_init_seed_nodes == has_init_seed_file) {
            throw std::invalid_argument(
                "--init_seed_mode=specified requires exactly one of "
                "--init_seed_nodes or --init_seed_file");
        }
        if (has_init_seed_nodes) {
            if (cfg.rils.init_seed_nodes.size() != static_cast<std::size_t>(cfg.rils.k)) {
                throw std::invalid_argument(
                    "--init_seed_nodes must contain exactly k=" +
                    std::to_string(cfg.rils.k) + " node IDs");
            }
            std::vector<NodeId> sorted_nodes = cfg.rils.init_seed_nodes;
            std::sort(sorted_nodes.begin(), sorted_nodes.end());
            if (std::adjacent_find(sorted_nodes.begin(), sorted_nodes.end()) != sorted_nodes.end()) {
                throw std::invalid_argument("--init_seed_nodes must not contain duplicate node IDs");
            }
        }
    } else if (has_init_seed_nodes || has_init_seed_file) {
        throw std::invalid_argument(
            "--init_seed_nodes/--init_seed_file may only be used with "
            "--init_seed_mode=specified");
    }
    if (cfg.mode == RunMode::CalibrateLambda &&
        cfg.rils.init_seed_mode != InitSeedMode::TopOutdegree) {
        throw std::invalid_argument(
            "Lambda calibration uses the fixed top_outdegree seed strategy; "
            "--init_seed_mode must be top_outdegree");
    }
    if (cfg.mode == RunMode::Optimize &&
        cfg.algorithm == AlgorithmType::Baseline &&
        cfg.rils.init_seed_mode != InitSeedMode::TopOutdegree) {
        throw std::invalid_argument(
            "--init_seed_mode only controls RILS and must be top_outdegree for baselines");
    }
    if (cfg.rils.eta < 0.0) {
        throw std::invalid_argument("--eta must be >= 0");
    }
    if (cfg.rils.lam < 0.0) {
        throw std::invalid_argument("--lam must be >= 0");
    }
    if (cfg.rils.tau < 0.0 || cfg.rils.tau > 1.0) {
        throw std::invalid_argument("--tau must be in [0,1]");
    }
    if (cfg.rils.eval_mc == 0) {
        throw std::invalid_argument("--eval_mc must be > 0");
    }
    if (cfg.mode == RunMode::Optimize) {
        if (cfg.rils.eps <= 0.0) {
            throw std::invalid_argument("--eps must be > 0");
        }
        if (cfg.rils.delta <= 0.0 || cfg.rils.delta >= 1.0) {
            throw std::invalid_argument("--delta must be in (0,1)");
        }
    } else {
        if (cfg.lambda_target_ratio <= 0.0) {
            throw std::invalid_argument("--lambda_target_ratio must be > 0");
        }
        if (!cfg.lambda_output_file.empty() &&
            cfg.lambda_output_file.find_first_not_of(" \t\r\n") == std::string::npos) {
            throw std::invalid_argument("--lambda_output must be non-empty when provided");
        }
    }

    if (cfg.rils.edge_prob_mode == EdgeProbMode::UniformP) {
        if (!cfg.rils.has_uniform_p) {
            throw std::invalid_argument("--uniform_p is required when --edge_prob_mode=uniform_p");
        }
        if (cfg.rils.uniform_p <= 0.0 || cfg.rils.uniform_p > 1.0) {
            throw std::invalid_argument("--uniform_p must be in (0,1]");
        }
    }
    if (cfg.rils.has_opinion_file && cfg.rils.opinion_file.empty()) {
        throw std::invalid_argument("--opinion_file must be non-empty");
    }

    if (cfg.mode == RunMode::Optimize && cfg.algorithm == AlgorithmType::Baseline) {
        validate_baseline_config(cfg.baseline);
    }
}

std::string build_dataset_bin_path(const std::string& dataset_root, const std::string& dataset_name) {
    std::filesystem::path p(dataset_root);
    p /= dataset_name;
    p /= dataset_name + ".bin";
    return p.string();
}

std::string build_dataset_opinion_path(const std::string& dataset_root, const std::string& dataset_name) {
    std::filesystem::path p(dataset_root);
    p /= dataset_name;
    p /= dataset_name + ".opinion.txt";
    return p.string();
}

}  // namespace orim
