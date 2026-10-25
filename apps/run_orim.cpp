#include <algorithm>
#include <chrono>
#include <cctype>
#include <exception>
#include <filesystem>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "orim/algorithm_registry.hpp"
#include "orim/config.hpp"
#include "orim/evaluation.hpp"
#include "orim/graph_io.hpp"
#include "orim/pol_estimator.hpp"
#include "orim/precompute_bounds.hpp"
#include "orim/runner.hpp"
#include "orim/seed_init.hpp"

namespace {

void print_usage() {
    std::cout << "Usage:\n"
              << "  orim [--mode optimize] --dataset_name <name> --cascade_model <ic|lt> --k <uint32>\n"
              << "           --eps <double> --delta <double> --eta <double> --lam <double>\n"
              << "           [--dataset_root <path>] [--algorithm <rils|rils_linear|baseline>]\n"
              << "           [--penalty_type <pol|dis|int>] [--edge_prob_mode <wc|uniform_p>]\n"
              << "           [--linear_solver_backend <jacobi_pcg|rchol_pcg>]\n"
              << "           [--init_seed_mode <top_outdegree|random|specified>]\n"
              << "           [--init_seed_nodes <u1,u2,...> | --init_seed_file <path>]\n"
              << "           [--uniform_p <double>] [--tau <double>] [--opinion_file <path>] [--baseline_name <name>]\n"
              << "           [--baseline_arg <key=value>]... [--greedy_num_samples <uint64>]\n"
              << "           [--rr_sigma_cap <uint64>] [--pair_rr_cap <uint64>]\n"
              << "           [--linear_rr_cap <uint64>]\n"
              << "           [--excel_output_dir <path>] [--excel_run_file <path>]\n"
              << "           [--excel_round_file <path>]\n"
              << "           [--eval_mc <uint64>] [--seed <uint64>]\n"
              << "\n"
              << "  orim --mode calibrate_lambda --dataset_name <name> --cascade_model <ic|lt>\n"
              << "           --k <uint32> --eta <double> [--lambda_target_ratio <double>]\n"
              << "           [--dataset_root <path>] [--penalty_type <pol|dis|int>]\n"
              << "           [--edge_prob_mode <wc|uniform_p>] [--uniform_p <double>]\n"
              << "           [--linear_solver_backend <jacobi_pcg|rchol_pcg>]\n"
              << "           [--tau <double>] [--opinion_file <path>] [--eval_mc <uint64>]\n"
              << "           [--lambda_output <path>] [--excel_output_dir <path>] [--seed <uint64>]\n"
              << "\n"
              << "  Baseline tu_neumann_greedy: --baseline_arg num_samples=N sets N fixed pair-RR samples.\n"
              << "  Its full quadratic weights require LAPACKE/BLAS; final evaluation uses --eval_mc.\n"
              << "  Baseline rils_search_nocert: max_swaps defaults to 10*k; "
                 "--baseline_arg max_swaps=0 disables the limit.\n";
}

std::vector<std::string> collect_args(int argc, char** argv) {
    std::vector<std::string> args;
    args.reserve(static_cast<std::size_t>(argc > 0 ? argc - 1 : 0));
    for (int i = 1; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }
    return args;
}

void validate_lt_uniform_config_or_throw(const orim::AppConfig& cfg, const orim::Graph& graph) {
    if (cfg.rils.cascade_model != orim::CascadeModel::Lt) {
        return;
    }
    if (cfg.rils.edge_prob_mode != orim::EdgeProbMode::UniformP) {
        return;
    }
    orim::NodeId bad_node = 0;
    double incoming_sum = 0.0;
    if (!graph.validate_lt_uniform_p_constraint(cfg.rils.uniform_p, &bad_node, &incoming_sum)) {
        throw std::invalid_argument(
            "Invalid config: cascade_model=lt and edge_prob_mode=uniform_p violates incoming weight sum <= 1 "
            "at node " +
            std::to_string(bad_node) + " (sum=" + std::to_string(incoming_sum) + ")");
    }
}

std::string seed_set_to_csv(const std::vector<orim::NodeId>& seeds) {
    std::ostringstream oss;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        if (i > 0) {
            oss << ',';
        }
        oss << seeds[i];
    }
    return oss.str();
}

std::string baseline_name_or_na(const orim::AppConfig& cfg) {
    if (cfg.algorithm != orim::AlgorithmType::Baseline) {
        return "NA";
    }
    if (cfg.baseline.baseline_name.empty()) {
        return "NA";
    }
    return cfg.baseline.baseline_name;
}

std::string init_seed_mode_or_na(const orim::AppConfig& cfg) {
    if (cfg.algorithm != orim::AlgorithmType::Rils &&
        cfg.algorithm != orim::AlgorithmType::RilsLinear) {
        return "NA";
    }
    return orim::to_string(cfg.rils.init_seed_mode);
}

std::string certificate_objective(const orim::AppConfig& cfg) {
    switch (cfg.algorithm) {
        case orim::AlgorithmType::Rils:
            return "full_rho";
        case orim::AlgorithmType::RilsLinear:
            return "linear_surrogate";
        default:
            return "NA";
    }
}

std::string cap_or_na(uint64_t cap) {
    return cap > 0 ? std::to_string(cap) : "NA";
}

std::string uniform_p_or_na(const orim::RILSConfig& cfg) {
    if (cfg.edge_prob_mode != orim::EdgeProbMode::UniformP) {
        return "NA";
    }
    std::ostringstream oss;
    oss << std::setprecision(17) << cfg.uniform_p;
    return oss.str();
}

std::string current_local_time_string() {
    const std::time_t now = std::time(nullptr);
    std::tm tm_now = *std::localtime(&now);
    std::ostringstream oss;
    oss << std::put_time(&tm_now, "%Y-%m-%d %H:%M:%S");
    return oss.str();
}

std::string csv_escape(const std::string& cell) {
    bool need_quote = false;
    for (char c : cell) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            need_quote = true;
            break;
        }
    }
    if (!need_quote) {
        return cell;
    }
    std::string out;
    out.reserve(cell.size() + 2);
    out.push_back('"');
    for (char c : cell) {
        if (c == '"') {
            out.push_back('"');
        }
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

class CsvAppender {
public:
    CsvAppender(std::string path, std::vector<std::string> header)
        : path_(std::move(path)), header_(std::move(header)) {
        std::filesystem::path p(path_);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path());
        }
        bool write_header = true;
        std::error_code ec;
        if (std::filesystem::exists(path_, ec) && !ec) {
            const auto sz = std::filesystem::file_size(path_, ec);
            if (!ec && sz > 0U) {
                write_header = false;
                std::ifstream in(path_);
                std::string first_line;
                if (!in.is_open() || !std::getline(in, first_line)) {
                    throw std::runtime_error("Cannot read existing CSV header from: " + path_);
                }
                const std::string expected_header = compose_csv_line(header_);
                if (first_line != expected_header) {
                    throw std::runtime_error(
                        "Existing CSV header mismatch in " + path_ +
                        ". Expected: " + expected_header +
                        ". Found: " + first_line +
                        ". Use a new output path or remove the old file.");
                }
            }
        }
        out_.open(path_, std::ios::app);
        if (!out_.is_open()) {
            throw std::runtime_error("Cannot open CSV output file: " + path_);
        }
        if (write_header) {
            write_row_internal(header_);
        }
    }

    const std::string& path() const {
        return path_;
    }

    void write_row(const std::vector<std::string>& row) {
        if (row.size() != header_.size()) {
            throw std::invalid_argument(
                "CSV row width mismatch for " + path_ + ": expected " +
                std::to_string(header_.size()) + ", got " + std::to_string(row.size()));
        }
        write_row_internal(row);
    }

private:
    std::string compose_csv_line(const std::vector<std::string>& row) const {
        std::ostringstream oss;
        for (std::size_t i = 0; i < row.size(); ++i) {
            if (i > 0) {
                oss << ',';
            }
            oss << csv_escape(row[i]);
        }
        return oss.str();
    }

    void write_row_internal(const std::vector<std::string>& row) {
        out_ << compose_csv_line(row) << '\n';
        if (!out_.good()) {
            throw std::runtime_error("Failed writing CSV row to: " + path_);
        }
    }

    std::string path_;
    std::vector<std::string> header_;
    std::ofstream out_;
};

std::string default_csv_path(
    const std::string& explicit_path,
    const std::string& output_dir,
    const std::string& filename) {
    if (!explicit_path.empty()) {
        return explicit_path;
    }
    std::filesystem::path p(output_dir);
    p /= filename;
    return p.string();
}

std::string bool_to_01(bool v) {
    return v ? "1" : "0";
}

std::string format_double(double v) {
    std::ostringstream oss;
    oss << std::setprecision(17) << v;
    return oss.str();
}

std::string format_fixed(double v, int digits) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(digits) << v;
    return oss.str();
}

std::string format_double_or_na(bool has_value, double v) {
    if (!has_value) {
        return "NA";
    }
    return format_double(v);
}

std::string format_fixed_or_na(bool has_value, double v, int digits) {
    if (!has_value) {
        return "NA";
    }
    return format_fixed(v, digits);
}

struct ProcMemorySnapshot {
    bool available = false;
    uint64_t vm_rss_bytes = 0;
    uint64_t vm_hwm_bytes = 0;
};

struct RunExecutionResult {
    uint32_t run_id = 0;
    uint64_t run_seed = 0;
    uint64_t eval_seed = 0;
    orim::ObjectiveMetrics metrics{};
    double algo_total_ms = 0.0;
    double forward_eval_ms = 0.0;
    ProcMemorySnapshot mem_before_algo{};
    ProcMemorySnapshot mem_after_algo{};
    ProcMemorySnapshot mem_after_eval{};
    std::vector<orim::NodeId> seeds;
    orim::ORIMRunTrace run_trace{};
};

bool parse_proc_status_kib_line(
    const std::string& line,
    const std::string& prefix,
    uint64_t* out_bytes) {
    if (line.rfind(prefix, 0) != 0) {
        return false;
    }
    std::size_t pos = prefix.size();
    while (pos < line.size() && std::isspace(static_cast<unsigned char>(line[pos])) != 0) {
        ++pos;
    }
    std::size_t end = pos;
    while (end < line.size() && std::isdigit(static_cast<unsigned char>(line[end])) != 0) {
        ++end;
    }
    if (end == pos) {
        return false;
    }
    const unsigned long long kib = std::stoull(line.substr(pos, end - pos), nullptr, 10);
    constexpr uint64_t kKiB = 1024ULL;
    if (kib > std::numeric_limits<uint64_t>::max() / kKiB) {
        *out_bytes = std::numeric_limits<uint64_t>::max();
    } else {
        *out_bytes = static_cast<uint64_t>(kib) * kKiB;
    }
    return true;
}

ProcMemorySnapshot sample_process_memory() {
    std::ifstream in("/proc/self/status");
    if (!in.is_open()) {
        return {};
    }
    ProcMemorySnapshot snap{};
    std::string line;
    while (std::getline(in, line)) {
        uint64_t value = 0;
        if (parse_proc_status_kib_line(line, "VmRSS:", &value)) {
            snap.vm_rss_bytes = value;
            snap.available = true;
        } else if (parse_proc_status_kib_line(line, "VmHWM:", &value)) {
            snap.vm_hwm_bytes = value;
            snap.available = true;
        }
    }
    return snap;
}

double bytes_to_mb(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

double bytes_to_gb(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

std::vector<std::string> build_run_csv_header() {
    return {
        "timestamp",
        "dataset",
        "algorithm",
        "baseline_name",
        "penalty_type",
        "cascade_model",
        "edge_prob_mode",
        "linear_solver_backend",
        "init_seed_mode",
        "uniform_p",
        "n",
        "m",
        "k",
        "eps",
        "delta",
        "eta",
        "lam",
        "tau",
        "rr_sigma_cap",
        "pair_rr_cap",
        "linear_rr_cap",
        "certificate_objective",
        "num_runs",
        "eval_mc",
        "global_seed",
        "run_id",
        "run_seed",
        "eval_seed",
        "sigma",
        "phi",
        "rho",
        "algo_total_s",
        "forward_eval_s",
        "mem_rss_before_algo_bytes",
        "mem_rss_before_algo_mb",
        "mem_rss_before_algo_gb",
        "mem_rss_after_algo_bytes",
        "mem_rss_after_algo_mb",
        "mem_rss_after_algo_gb",
        "mem_rss_after_eval_bytes",
        "mem_rss_after_eval_mb",
        "mem_rss_after_eval_gb",
        "mem_peak_hwm_bytes",
        "mem_peak_hwm_mb",
        "mem_peak_hwm_gb",
        "final_stop_reason",
        "final_is_fallback",
        "final_round_id",
        "final_total_swaps",
        "final_round_swaps",
        "baseline_max_swaps",
        "baseline_max_swaps_reached",
        "initial_seed_set",
        "seed_set"};
}

std::vector<std::string> build_run_kv_csv_header() {
    return {"label", "value"};
}

void write_run_kv_rows(
    CsvAppender& run_csv,
    const std::vector<std::string>& labels,
    const std::vector<std::string>& values,
    uint32_t run_id,
    uint32_t num_runs) {
    if (labels.size() != values.size()) {
        throw std::invalid_argument(
            "run_results key-value write: labels/values size mismatch: " +
            std::to_string(labels.size()) + " vs " + std::to_string(values.size()));
    }
    std::string prefix;
    if (num_runs > 1U) {
        prefix = "run_" + std::to_string(run_id) + ".";
    }
    for (std::size_t i = 0; i < labels.size(); ++i) {
        run_csv.write_row({prefix + labels[i], values[i]});
    }
}

std::vector<std::string> build_round_csv_header() {
    return {
        "timestamp",
        "dataset",
        "algorithm",
        "baseline_name",
        "penalty_type",
        "cascade_model",
        "edge_prob_mode",
        "linear_solver_backend",
        "init_seed_mode",
        "uniform_p",
        "n",
        "m",
        "k",
        "eps",
        "delta",
        "eta",
        "lam",
        "tau",
        "rr_sigma_cap",
        "pair_rr_cap",
        "linear_rr_cap",
        "certificate_objective",
        "num_runs",
        "eval_mc",
        "global_seed",
        "run_id",
        "run_seed",
        "round_id",
        "n_sigma_t",
        "n_phi_t",
        "rr_sigma_search_size",
        "prr_phi_search_size",
        "weighted_rr_phi_search_size",
        "search_est_sigma",
        "search_est_phi",
        "search_est_rho",
        "rr_sigma_cert_size",
        "prr_phi_cert_size",
        "weighted_rr_phi_cert_size",
        "search_num_swaps",
        "cumulative_num_swaps",
        "search_s",
        "cert_s",
        "round_total_s",
        "delta_t",
        "reached_max_samples",
        "cert_ran",
        "cert_certified",
        "cert_checked_actions",
        "cert_max_ucb",
        "cert_radius_max",
        "cert_has_violating_action",
        "cert_violating_u_out",
        "cert_violating_v_in",
        "violating_action_gain_est",
        "violating_action_radius",
        "returned_this_round",
        "return_reason",
        "is_fallback_return",
        "seed_set_after_search"};
}

std::vector<std::string> build_lambda_calibration_csv_header() {
    return {
        "timestamp",
        "dataset",
        "penalty_type",
        "cascade_model",
        "edge_prob_mode",
        "linear_solver_backend",
        "uniform_p",
        "n",
        "m",
        "k",
        "eta",
        "tau",
        "opinion_file",
        "eval_mc",
        "eval_seed",
        "target_ratio",
        "sigma",
        "phi",
        "calibrated_lambda",
        "rho_at_calibrated_lambda",
        "achieved_ratio",
        "forward_eval_s",
        "seed_strategy",
        "seed_set"};
}

std::vector<std::string> make_common_prefix_row(
    const std::string& timestamp,
    const orim::AppConfig& cfg,
    orim::NodeCount n,
    orim::EdgeCount m) {
    return {
        timestamp,
        cfg.dataset_name,
        orim::to_string(cfg.algorithm),
        baseline_name_or_na(cfg),
        orim::to_string(cfg.rils.penalty_type),
        orim::to_string(cfg.rils.cascade_model),
        orim::to_string(cfg.rils.edge_prob_mode),
        orim::to_string(cfg.rils.linear_solver_backend),
        init_seed_mode_or_na(cfg),
        uniform_p_or_na(cfg.rils),
        std::to_string(n),
        std::to_string(m),
        std::to_string(cfg.rils.k),
        format_double(cfg.rils.eps),
        format_double(cfg.rils.delta),
        format_double(cfg.rils.eta),
        format_double(cfg.rils.lam),
        format_double(cfg.rils.tau),
        cap_or_na(cfg.rils.rr_sigma_cap),
        cap_or_na(cfg.rils.pair_rr_cap),
        cap_or_na(cfg.rils.linear_rr_cap),
        certificate_objective(cfg),
        std::to_string(cfg.rils.num_runs),
        std::to_string(cfg.rils.eval_mc),
        std::to_string(cfg.rils.rng_seed)};
}

void print_config_line(const orim::AppConfig& cfg, orim::NodeCount n, orim::EdgeCount m) {
    std::cout << "[CONFIG] dataset=" << cfg.dataset_name
              << ", algorithm=" << orim::to_string(cfg.algorithm)
              << ", baseline=" << baseline_name_or_na(cfg)
              << ", penalty=" << orim::to_string(cfg.rils.penalty_type)
              << ", cascade=" << orim::to_string(cfg.rils.cascade_model)
              << ", edge_prob=" << orim::to_string(cfg.rils.edge_prob_mode)
              << ", linear_solver=" << orim::to_string(cfg.rils.linear_solver_backend)
              << ", init_seed_mode=" << init_seed_mode_or_na(cfg)
              << ", uniform_p=" << uniform_p_or_na(cfg.rils)
              << ", n=" << n
              << ", m=" << m
              << ", k=" << cfg.rils.k
              << ", eps=" << format_fixed(cfg.rils.eps, 6)
              << ", delta=" << format_fixed(cfg.rils.delta, 6)
              << ", eta=" << format_fixed(cfg.rils.eta, 6)
              << ", lam=" << format_fixed(cfg.rils.lam, 6)
              << ", tau=" << format_fixed(cfg.rils.tau, 6)
              << ", rr_sigma_cap="
              << (cfg.rils.rr_sigma_cap > 0 ? std::to_string(cfg.rils.rr_sigma_cap) : std::string("NA"))
              << ", pair_rr_cap="
              << cap_or_na(cfg.rils.pair_rr_cap)
              << ", linear_rr_cap=" << cap_or_na(cfg.rils.linear_rr_cap)
              << ", certificate_objective=" << certificate_objective(cfg)
              << ", eval_mc=" << cfg.rils.eval_mc
              << ", seed=" << cfg.rils.rng_seed
              << ".\n"
              << std::flush;
}

void run_lambda_calibration(const orim::AppConfig& cfg, const orim::Graph& graph) {
    if (cfg.rils.k > graph.num_nodes()) {
        throw std::invalid_argument("--k cannot exceed the number of graph nodes");
    }

    std::cout << "[LAMBDA_CALIBRATION] dataset=" << cfg.dataset_name
              << ", seed_strategy=top_outdegree"
              << ", penalty=" << orim::to_string(cfg.rils.penalty_type)
              << ", cascade=" << orim::to_string(cfg.rils.cascade_model)
              << ", edge_prob=" << orim::to_string(cfg.rils.edge_prob_mode)
              << ", linear_solver=" << orim::to_string(cfg.rils.linear_solver_backend)
              << ", uniform_p=" << uniform_p_or_na(cfg.rils)
              << ", n=" << graph.num_nodes()
              << ", m=" << graph.num_edges()
              << ", k=" << cfg.rils.k
              << ", eta=" << format_fixed(cfg.rils.eta, 6)
              << ", tau=" << format_fixed(cfg.rils.tau, 6)
              << ", target_ratio=" << format_fixed(cfg.lambda_target_ratio, 6)
              << ", eval_mc=" << cfg.rils.eval_mc
              << ", eval_seed=" << cfg.rils.rng_seed
              << ".\n"
              << std::flush;

    const std::vector<orim::NodeId> seeds =
        orim::init_seed_top_outdegree(graph, cfg.rils.k);
    const orim::PolEstimatorContext pol_ctx =
        orim::PolEstimatorContext::from_graph_and_opinion_file(
            graph,
            cfg.rils.opinion_file,
            cfg.rils.tau,
            cfg.rils.eta,
            cfg.rils.linear_solver_backend);

    orim::RILSConfig eval_cfg = cfg.rils;
    eval_cfg.lam = 0.0;
    const auto eval_start = std::chrono::steady_clock::now();
    const orim::ObjectiveMetrics metrics = orim::estimate_objective_forward_mc(
        graph,
        eval_cfg,
        seeds,
        cfg.rils.eval_mc,
        cfg.rils.rng_seed,
        &pol_ctx);
    const auto eval_end = std::chrono::steady_clock::now();
    const double forward_eval_s = static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(eval_end - eval_start).count()) /
        1000000.0;

    constexpr double kMinCalibratablePhi = 1e-12;
    if (!std::isfinite(metrics.sigma) || metrics.sigma <= 0.0) {
        throw std::runtime_error(
            "Lambda calibration failed: estimated sigma must be finite and > 0");
    }
    if (!std::isfinite(metrics.phi) || metrics.phi <= kMinCalibratablePhi) {
        throw std::runtime_error(
            "Lambda calibration failed: estimated phi is non-finite or too close to zero");
    }

    const double calibrated_lambda =
        cfg.lambda_target_ratio * metrics.sigma / metrics.phi;
    if (!std::isfinite(calibrated_lambda)) {
        throw std::runtime_error("Lambda calibration failed: calibrated lambda is non-finite");
    }
    const double rho = metrics.sigma - calibrated_lambda * metrics.phi;
    const double achieved_ratio = calibrated_lambda * metrics.phi / metrics.sigma;

    const std::string output_path = default_csv_path(
        cfg.lambda_output_file,
        cfg.excel_output_dir,
        "lambda_calibration.csv");
    CsvAppender output(output_path, build_lambda_calibration_csv_header());
    output.write_row({
        current_local_time_string(),
        cfg.dataset_name,
        orim::to_string(cfg.rils.penalty_type),
        orim::to_string(cfg.rils.cascade_model),
        orim::to_string(cfg.rils.edge_prob_mode),
        orim::to_string(cfg.rils.linear_solver_backend),
        uniform_p_or_na(cfg.rils),
        std::to_string(graph.num_nodes()),
        std::to_string(graph.num_edges()),
        std::to_string(cfg.rils.k),
        format_double(cfg.rils.eta),
        format_double(cfg.rils.tau),
        cfg.rils.opinion_file,
        std::to_string(cfg.rils.eval_mc),
        std::to_string(cfg.rils.rng_seed),
        format_double(cfg.lambda_target_ratio),
        format_double(metrics.sigma),
        format_double(metrics.phi),
        format_double(calibrated_lambda),
        format_double(rho),
        format_double(achieved_ratio),
        format_double(forward_eval_s),
        "top_outdegree",
        seed_set_to_csv(seeds)});

    std::cout << "[LAMBDA_CALIBRATION] sigma=" << format_double(metrics.sigma)
              << ", phi=" << format_double(metrics.phi)
              << ", lambda=" << format_double(calibrated_lambda)
              << ", lambda_phi_over_sigma=" << format_double(achieved_ratio)
              << ", rho=" << format_double(rho)
              << ", forward_eval_s=" << format_fixed(forward_eval_s, 3)
              << ".\n"
              << "# LAMBDA_CALIBRATION_FILE\t" << output.path() << '\n'
              << std::flush;
}

std::string violating_action_or_na(const orim::RILSRoundTrace& rt) {
    if (!rt.cert_has_violating_action) {
        return "NA";
    }
    return std::to_string(rt.cert_violating_action.first) + "->" +
           std::to_string(rt.cert_violating_action.second);
}

std::string round_status(const orim::RILSRoundTrace& rt) {
    if (!rt.returned_this_round) {
        return "continue";
    }
    if (rt.return_reason.empty()) {
        return "stopped";
    }
    return "stopped:" + rt.return_reason;
}

void print_round_progress_human(const orim::RILSRoundTrace& rt) {
    const std::string est_sigma = format_fixed_or_na(rt.est_has_sigma, rt.est_sigma, 2);
    const std::string est_phi = format_fixed_or_na(rt.est_has_phi, rt.est_phi, 2);
    const std::string est_rho = format_fixed_or_na(rt.est_has_rho, rt.est_rho, 2);
    const std::string ucb_str = rt.cert_ran ? format_fixed(rt.cert_max_ucb, 2) : "NA";
    const std::string viol_str = violating_action_or_na(rt);
    const std::string gain_str = rt.cert_has_violating_action
        ? format_fixed(rt.violating_action_gain_est, 2)
        : "NA";
    const double round_total_s = rt.round_total_ms / 1000.0;

    const char* prefix = rt.linear_surrogate ? "[RILS-LIN]" : "[RILS]";
    const char* phi_name = rt.linear_surrogate ? "n_phi_linear" : "n_phi";
    const char* est_name = rt.linear_surrogate
        ? "est(sigma/phi_linear/rho_linear)"
        : "est(sigma/phi/rho)";
    std::cout << prefix << " round=" << rt.round_id
              << ": n_sigma=" << rt.n_sigma_t
              << ", " << phi_name << '=' << rt.n_phi_t
              << ", swaps=" << rt.search_num_swaps
              << " (cum=" << rt.cumulative_num_swaps << ")"
              << ", time_s(total)="
              << format_fixed(round_total_s, 3)
              << ", " << est_name << '='
              << est_sigma << '/' << est_phi << '/' << est_rho
              << ", ucb=" << ucb_str
              << ", viol=" << viol_str
              << ", gain=" << gain_str;
    if (rt.returned_this_round) {
        std::cout << ", status=" << round_status(rt);
    }
    std::cout << ".\n" << std::flush;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::vector<std::string> args = collect_args(argc, argv);
        for (const std::string& token : args) {
            if (token == "--help" || token == "-h") {
                print_usage();
                return 0;
            }
        }

        orim::AppConfig cfg = orim::parse_app_config_or_throw(args);
        const bool needs_opinion = (cfg.rils.eval_mc > 0 || cfg.rils.lam > 0.0);
        if (needs_opinion && !cfg.rils.has_opinion_file) {
            const std::string default_opinion_path =
                orim::build_dataset_opinion_path(cfg.dataset_root, cfg.dataset_name);
            if (std::filesystem::exists(default_opinion_path)) {
                cfg.rils.opinion_file = default_opinion_path;
                cfg.rils.has_opinion_file = true;
            } else {
                throw std::invalid_argument(
                    "Missing opinion file for penalty estimator. "
                    "Provide --opinion_file <path> or place default file at: " +
                    default_opinion_path +
                    ". You can generate one via: generate_opinion --dataset_name " + cfg.dataset_name +
                    " --dist exp --output_opinion " +
                    default_opinion_path);
            }
        }
        const std::string bin_path = orim::build_dataset_bin_path(cfg.dataset_root, cfg.dataset_name);
        if (!std::filesystem::exists(bin_path)) {
            throw std::runtime_error(
                "Binary graph not found: " + bin_path +
                ". Please run convert_graph_bin first: "
                "convert_graph_bin --input_txt <dataset_root>/<name>/<name>.txt --output_bin " +
                bin_path);
        }

        orim::Graph graph = orim::load_graph_from_binary(bin_path);
        const double uniform_p = cfg.rils.has_uniform_p ? cfg.rils.uniform_p : 0.0;
        graph.assign_edge_probabilities(cfg.rils.edge_prob_mode, uniform_p);
        validate_lt_uniform_config_or_throw(cfg, graph);

        std::cout << std::setprecision(17);
        if (cfg.mode == orim::RunMode::CalibrateLambda) {
            run_lambda_calibration(cfg, graph);
            return 0;
        }
        print_config_line(cfg, graph.num_nodes(), graph.num_edges());

        std::optional<orim::PolEstimatorContext> pol_ctx;
        if (cfg.rils.eval_mc > 0) {
            pol_ctx.emplace(orim::PolEstimatorContext::from_graph_and_opinion_file(
                graph,
                cfg.rils.opinion_file,
                cfg.rils.tau,
                cfg.rils.eta,
                cfg.rils.linear_solver_backend));
        }

        if ((cfg.algorithm == orim::AlgorithmType::Rils ||
             cfg.algorithm == orim::AlgorithmType::RilsLinear) &&
            cfg.rils.k > 0 &&
            cfg.rils.k < graph.num_nodes()) {
            orim::SamplePlan plan{};
            const bool is_linear = cfg.algorithm == orim::AlgorithmType::RilsLinear;
            if (is_linear) {
                const double max_abs_weight = cfg.rils.lam > 0.0
                    ? pol_ctx->max_abs_node_weight(cfg.rils.penalty_type)
                    : 0.0;
                plan = orim::build_linear_sample_plan(
                    graph.num_nodes(), cfg.rils, max_abs_weight);
            } else {
                const double chi_bound = orim::compute_chi_bound(
                    cfg.rils.penalty_type, graph.num_nodes(), cfg.rils.eta);
                plan = orim::build_sample_plan(graph.num_nodes(), cfg.rils, chi_bound);
            }
            const char* prefix = is_linear ? "[RILS-LIN]" : "[RILS]";
            std::cout << prefix << " plan: T_max=" << plan.T_max
                      << ", certificate_objective=" << certificate_objective(cfg)
                      << ".\n" << std::flush;
            if (plan.sigma_cap_applied || plan.phi_cap_applied) {
                std::cout << prefix
                          << "[WARN] manual sample cap is active; certification guarantee may be invalid."
                          << " N_sigma_max(theory->used)=" << plan.N_sigma_max_theory << "->"
                          << plan.N_sigma_max
                          << (is_linear
                                  ? ", N_phi_linear_max(theory->used)="
                                  : ", N_phi_max(theory->used)=")
                          << plan.N_phi_max_theory << "->"
                          << plan.N_phi_max << ".\n"
                          << std::flush;
            }
        }

        const std::string run_csv_path = default_csv_path(
            cfg.excel_run_file, cfg.excel_output_dir, "run_results.csv");
        const std::string round_csv_path = default_csv_path(
            cfg.excel_round_file, cfg.excel_output_dir, "rils_round_logs.csv");
        const std::vector<std::string> run_field_labels = build_run_csv_header();
        CsvAppender run_csv(run_csv_path, build_run_kv_csv_header());
        CsvAppender round_csv(round_csv_path, build_round_csv_header());
        const std::string timestamp = current_local_time_string();

        auto run_single = [&](uint32_t run_id) -> RunExecutionResult {
            RunExecutionResult out{};
            out.run_id = run_id + 1U;

            orim::AppConfig run_cfg = cfg;
            run_cfg.rils.rng_seed = cfg.rils.rng_seed + static_cast<uint64_t>(run_id);
            out.run_seed = run_cfg.rils.rng_seed;

            out.mem_before_algo = sample_process_memory();
            const auto t_algo_start = std::chrono::steady_clock::now();
            const auto on_round_complete = [&](const orim::RILSRoundTrace& rt) {
                print_round_progress_human(rt);
            };
            out.seeds = orim::run_orim(run_cfg, graph, &(out.run_trace), on_round_complete);
            const auto t_algo_end = std::chrono::steady_clock::now();
            out.algo_total_ms = static_cast<double>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_algo_end - t_algo_start)
                    .count()) /
                1000.0;
            out.mem_after_algo = sample_process_memory();

            out.eval_seed = cfg.rils.rng_seed + 1000003ULL * (static_cast<uint64_t>(run_id) + 1ULL);
            const auto t_eval_start = std::chrono::steady_clock::now();
            out.metrics = orim::estimate_objective_forward_mc(
                graph,
                cfg.rils,
                out.seeds,
                cfg.rils.eval_mc,
                out.eval_seed,
                pol_ctx ? &(*pol_ctx) : nullptr);
            const auto t_eval_end = std::chrono::steady_clock::now();
            out.forward_eval_ms = static_cast<double>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_eval_end - t_eval_start)
                    .count()) /
                1000.0;
            out.mem_after_eval = sample_process_memory();
            return out;
        };

        for (uint32_t run_id = 0; run_id < cfg.rils.num_runs; ++run_id) {
            const RunExecutionResult run_res = run_single(run_id);

            std::string mem_rss_before_algo_bytes = "NA";
            std::string mem_rss_before_algo_mb = "NA";
            std::string mem_rss_before_algo_gb = "NA";
            std::string mem_rss_after_algo_bytes = "NA";
            std::string mem_rss_after_algo_mb = "NA";
            std::string mem_rss_after_algo_gb = "NA";
            std::string mem_rss_after_eval_bytes = "NA";
            std::string mem_rss_after_eval_mb = "NA";
            std::string mem_rss_after_eval_gb = "NA";
            std::string mem_peak_hwm_bytes = "NA";
            std::string mem_peak_hwm_mb = "NA";
            std::string mem_peak_hwm_gb = "NA";
            if (run_res.mem_before_algo.available &&
                run_res.mem_after_algo.available &&
                run_res.mem_after_eval.available) {
                const uint64_t peak_hwm_bytes = std::max(
                    run_res.mem_before_algo.vm_hwm_bytes,
                    std::max(run_res.mem_after_algo.vm_hwm_bytes, run_res.mem_after_eval.vm_hwm_bytes));
                mem_rss_before_algo_bytes = std::to_string(run_res.mem_before_algo.vm_rss_bytes);
                mem_rss_before_algo_mb = format_double(bytes_to_mb(run_res.mem_before_algo.vm_rss_bytes));
                mem_rss_before_algo_gb = format_double(bytes_to_gb(run_res.mem_before_algo.vm_rss_bytes));
                mem_rss_after_algo_bytes = std::to_string(run_res.mem_after_algo.vm_rss_bytes);
                mem_rss_after_algo_mb = format_double(bytes_to_mb(run_res.mem_after_algo.vm_rss_bytes));
                mem_rss_after_algo_gb = format_double(bytes_to_gb(run_res.mem_after_algo.vm_rss_bytes));
                mem_rss_after_eval_bytes = std::to_string(run_res.mem_after_eval.vm_rss_bytes);
                mem_rss_after_eval_mb = format_double(bytes_to_mb(run_res.mem_after_eval.vm_rss_bytes));
                mem_rss_after_eval_gb = format_double(bytes_to_gb(run_res.mem_after_eval.vm_rss_bytes));
                mem_peak_hwm_bytes = std::to_string(peak_hwm_bytes);
                mem_peak_hwm_mb = format_double(bytes_to_mb(peak_hwm_bytes));
                mem_peak_hwm_gb = format_double(bytes_to_gb(peak_hwm_bytes));
            }

            std::string final_stop_reason = "NA";
            std::string final_is_fallback = "NA";
            std::string final_round_id = "NA";
            std::string final_total_swaps = "NA";
            std::string final_round_swaps = "NA";
            std::string baseline_max_swaps = "NA";
            std::string baseline_max_swaps_reached = "NA";
            std::string initial_seed_set = "NA";
            if (run_res.run_trace.has_rils_trace) {
                initial_seed_set = seed_set_to_csv(
                    run_res.run_trace.rils_trace.initial_seed_set);
                const orim::RILSRoundTrace* final_round_trace = nullptr;
                for (const orim::RILSRoundTrace& rt : run_res.run_trace.rils_trace.rounds) {
                    if (rt.returned_this_round) {
                        final_round_trace = &rt;
                        break;
                    }
                }
                if (final_round_trace == nullptr && !run_res.run_trace.rils_trace.rounds.empty()) {
                    final_round_trace = &run_res.run_trace.rils_trace.rounds.back();
                }
                if (final_round_trace != nullptr) {
                    final_stop_reason = final_round_trace->return_reason.empty()
                        ? "NA"
                        : final_round_trace->return_reason;
                    final_is_fallback = bool_to_01(final_round_trace->is_fallback_return);
                    final_round_id = std::to_string(final_round_trace->round_id);
                    final_total_swaps = std::to_string(final_round_trace->cumulative_num_swaps);
                    final_round_swaps = std::to_string(final_round_trace->search_num_swaps);
                }
            }

            if (run_res.run_trace.baseline_trace.has_search_trace) {
                const auto& trace = run_res.run_trace.baseline_trace;
                initial_seed_set = seed_set_to_csv(trace.initial_seed_set);
                final_stop_reason = trace.stop_reason;
                final_total_swaps = std::to_string(trace.num_swaps);
                baseline_max_swaps = std::to_string(trace.max_swaps);
                baseline_max_swaps_reached = bool_to_01(trace.max_swaps_reached);
            }

            std::vector<std::string> run_row = make_common_prefix_row(
                timestamp, cfg, graph.num_nodes(), graph.num_edges());
            run_row.push_back(std::to_string(run_res.run_id));
            run_row.push_back(std::to_string(run_res.run_seed));
            run_row.push_back(std::to_string(run_res.eval_seed));
            run_row.push_back(format_double(run_res.metrics.sigma));
            run_row.push_back(format_double(run_res.metrics.phi));
            run_row.push_back(format_double(run_res.metrics.rho));
            run_row.push_back(format_double(run_res.algo_total_ms / 1000.0));
            run_row.push_back(format_double(run_res.forward_eval_ms / 1000.0));
            run_row.push_back(mem_rss_before_algo_bytes);
            run_row.push_back(mem_rss_before_algo_mb);
            run_row.push_back(mem_rss_before_algo_gb);
            run_row.push_back(mem_rss_after_algo_bytes);
            run_row.push_back(mem_rss_after_algo_mb);
            run_row.push_back(mem_rss_after_algo_gb);
            run_row.push_back(mem_rss_after_eval_bytes);
            run_row.push_back(mem_rss_after_eval_mb);
            run_row.push_back(mem_rss_after_eval_gb);
            run_row.push_back(mem_peak_hwm_bytes);
            run_row.push_back(mem_peak_hwm_mb);
            run_row.push_back(mem_peak_hwm_gb);
            run_row.push_back(final_stop_reason);
            run_row.push_back(final_is_fallback);
            run_row.push_back(final_round_id);
            run_row.push_back(final_total_swaps);
            run_row.push_back(final_round_swaps);
            run_row.push_back(baseline_max_swaps);
            run_row.push_back(baseline_max_swaps_reached);
            run_row.push_back(initial_seed_set);
            run_row.push_back(seed_set_to_csv(run_res.seeds));
            write_run_kv_rows(run_csv, run_field_labels, run_row, run_res.run_id, cfg.rils.num_runs);

            if (run_res.run_trace.has_rils_trace) {
                for (const orim::RILSRoundTrace& rt : run_res.run_trace.rils_trace.rounds) {
                    std::vector<std::string> round_row = make_common_prefix_row(
                        timestamp, cfg, graph.num_nodes(), graph.num_edges());
                    round_row.push_back(std::to_string(run_res.run_id));
                    round_row.push_back(std::to_string(run_res.run_seed));
                    round_row.push_back(std::to_string(rt.round_id));
                    round_row.push_back(std::to_string(rt.n_sigma_t));
                    round_row.push_back(std::to_string(rt.n_phi_t));
                    round_row.push_back(std::to_string(rt.rr_sigma_search_size));
                    round_row.push_back(std::to_string(rt.prr_phi_search_size));
                    round_row.push_back(std::to_string(rt.weighted_rr_phi_search_size));
                    round_row.push_back(format_double_or_na(rt.est_has_sigma, rt.est_sigma));
                    round_row.push_back(format_double_or_na(rt.est_has_phi, rt.est_phi));
                    round_row.push_back(format_double_or_na(rt.est_has_rho, rt.est_rho));
                    round_row.push_back(std::to_string(rt.rr_sigma_cert_size));
                    round_row.push_back(std::to_string(rt.prr_phi_cert_size));
                    round_row.push_back(std::to_string(rt.weighted_rr_phi_cert_size));
                    round_row.push_back(std::to_string(rt.search_num_swaps));
                    round_row.push_back(std::to_string(rt.cumulative_num_swaps));
                    round_row.push_back(format_double(rt.search_ms / 1000.0));
                    round_row.push_back(format_double(rt.cert_ms / 1000.0));
                    round_row.push_back(format_double(rt.round_total_ms / 1000.0));
                    round_row.push_back(format_double(rt.delta_t));
                    round_row.push_back(bool_to_01(rt.reached_max_samples));
                    round_row.push_back(bool_to_01(rt.cert_ran));
                    round_row.push_back(bool_to_01(rt.cert_certified));
                    round_row.push_back(std::to_string(rt.cert_checked_actions));
                    round_row.push_back(format_double(rt.cert_max_ucb));
                    round_row.push_back(format_double(rt.cert_radius_max));
                    round_row.push_back(bool_to_01(rt.cert_has_violating_action));
                    round_row.push_back(std::to_string(rt.cert_violating_action.first));
                    round_row.push_back(std::to_string(rt.cert_violating_action.second));
                    round_row.push_back(format_double(rt.violating_action_gain_est));
                    round_row.push_back(format_double(rt.violating_action_radius));
                    round_row.push_back(bool_to_01(rt.returned_this_round));
                    round_row.push_back(rt.return_reason);
                    round_row.push_back(bool_to_01(rt.is_fallback_return));
                    round_row.push_back(seed_set_to_csv(rt.seed_set_after_search));
                    round_csv.write_row(round_row);
                }
            }
        }

        std::cout << "# CSV_RUN_FILE\t" << run_csv.path() << '\n';
        std::cout << "# CSV_RILS_ROUND_FILE\t" << round_csv.path() << '\n';
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }
}
