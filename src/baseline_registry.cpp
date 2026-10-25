#include "orim/baseline_registry.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "orim/objective_estimator.hpp"
#include "orim/pol_estimator.hpp"
#include "orim/sampling.hpp"
#include "orim/seed_init.hpp"
#include "orim/tu_neumann.hpp"

namespace orim {

namespace {

constexpr double kTieTol = 1e-12;
constexpr uint64_t kLocalSearchMaxSwaps = 1000000ULL;

enum class BaselineKind {
    ImOpimc,
    GreedyRho,
    LocalSearchRhoNoCert,
    RilsSearchNoCert,
    SaRho,
    TuStyleUpper,
    TuStyleLower,
    TuNeumannGreedy,
    SampleEnumRho,
    Random,
    TopOutdegree
};

enum class PairSurrogateMode {
    ExactPhi,
    TuPhiLower,  // linear term only
    TuPhiUpper   // linear + diagonalized row-upper surrogate
};

enum class CandidateMode {
    Marginal,
    Outdegree,
    Random
};

struct BaselineRuntimeConfig {
    BaselineKind kind = BaselineKind::Random;
    SampleCount num_samples = 1000000;
    SampleCount rr_sigma_samples = 0;
    SampleCount pair_rr_samples = 0;
    uint64_t max_swaps = 0;
    double sa_t0 = 5.0;
    double sa_t_min = 0.01;
    double sa_alpha = 0.95;
    uint64_t sa_max_iters = 200000;
    uint64_t sa_restarts = 1;
    NodeCount candidate_size = 20;
    SampleCount max_combinations = 5000000;
    CandidateMode candidate_mode = CandidateMode::Marginal;
    TuNeumannWeightBackend tu_neumann_weight_backend = TuNeumannWeightBackend::DenseDirect;

    double opimc_eps = std::numeric_limits<double>::quiet_NaN();
    double opimc_delta = std::numeric_limits<double>::quiet_NaN();
    SampleCount opimc_max_rr = 0;    // 0 means no extra cap
};

struct OpimcGreedyRoundResult {
    std::vector<NodeId> seeds;
    double inf_self = 0.0;
    double bound_last = 0.0;
    double bound_min = 0.0;
};

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

TuNeumannWeightBackend parse_tu_neumann_weight_backend_or_throw(const std::string& value) {
    const std::string v = to_lower_ascii(value);
    if (v == "dense_direct") {
        return TuNeumannWeightBackend::DenseDirect;
    }
    if (v == "pcg") {
        return TuNeumannWeightBackend::Pcg;
    }
    throw std::invalid_argument(
        "Invalid baseline_arg weight_backend: " + value + " (expected dense_direct|pcg)");
}

const char* baseline_kind_name(BaselineKind kind) {
    switch (kind) {
        case BaselineKind::ImOpimc:
            return "im_opimc";
        case BaselineKind::GreedyRho:
            return "greedy_rho";
        case BaselineKind::LocalSearchRhoNoCert:
            return "localsearch_rho_nocert";
        case BaselineKind::RilsSearchNoCert:
            return "rils_search_nocert";
        case BaselineKind::SaRho:
            return "sa_rho";
        case BaselineKind::TuStyleUpper:
            return "tu_style_upper";
        case BaselineKind::TuStyleLower:
            return "tu_style_lower";
        case BaselineKind::TuNeumannGreedy:
            return "tu_neumann_greedy";
        case BaselineKind::SampleEnumRho:
            return "sample_enum_rho";
        case BaselineKind::Random:
            return "random";
        case BaselineKind::TopOutdegree:
            return "top_outdegree";
        default:
            return "unknown";
    }
}

std::string format_double_short(double x, int prec = 4) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << x;
    return oss.str();
}

BaselineKind parse_baseline_kind_or_throw(const std::string& baseline_name) {
    const std::string v = to_lower_ascii(baseline_name);
    if (v == "im_opimc") {
        return BaselineKind::ImOpimc;
    }
    if (v == "greedy_rho") {
        return BaselineKind::GreedyRho;
    }
    if (v == "localsearch_rho_nocert") {
        return BaselineKind::LocalSearchRhoNoCert;
    }
    if (v == "rils_search_nocert") {
        return BaselineKind::RilsSearchNoCert;
    }
    if (v == "sa_rho") {
        return BaselineKind::SaRho;
    }
    if (v == "tu_style_upper") {
        return BaselineKind::TuStyleUpper;
    }
    if (v == "tu_style_lower") {
        return BaselineKind::TuStyleLower;
    }
    if (v == "tu_neumann_greedy") {
        return BaselineKind::TuNeumannGreedy;
    }
    if (v == "sample_enum_rho") {
        return BaselineKind::SampleEnumRho;
    }
    if (v == "random") {
        return BaselineKind::Random;
    }
    if (v == "top_outdegree") {
        return BaselineKind::TopOutdegree;
    }
    throw std::invalid_argument(
        "Unsupported --baseline_name: " + baseline_name +
        " (expected one of: im_opimc|greedy_rho|localsearch_rho_nocert|rils_search_nocert|"
        "sa_rho|tu_style_upper|"
        "tu_style_lower|tu_neumann_greedy|sample_enum_rho|random|top_outdegree)");
}

uint64_t parse_u64_or_throw(const std::string& name, const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("Invalid " + name + ": " + value);
    }
    std::size_t used = 0;
    const unsigned long long parsed = std::stoull(value, &used, 10);
    if (used != value.size()) {
        throw std::invalid_argument("Invalid " + name + ": " + value);
    }
    return static_cast<uint64_t>(parsed);
}

NodeCount parse_node_count_or_throw(const std::string& name, const std::string& value) {
    const uint64_t parsed = parse_u64_or_throw(name, value);
    if (parsed > static_cast<uint64_t>(std::numeric_limits<NodeCount>::max())) {
        throw std::invalid_argument(name + " is out of range for NodeCount");
    }
    return static_cast<NodeCount>(parsed);
}

double parse_double_or_throw(const std::string& name, const std::string& value) {
    std::size_t used = 0;
    const double parsed = std::stod(value, &used);
    if (used != value.size()) {
        throw std::invalid_argument("Invalid " + name + ": " + value);
    }
    if (!std::isfinite(parsed)) {
        throw std::invalid_argument(name + " must be finite");
    }
    return parsed;
}

CandidateMode parse_candidate_mode_or_throw(const std::string& value) {
    const std::string v = to_lower_ascii(value);
    if (v == "marginal") {
        return CandidateMode::Marginal;
    }
    if (v == "outdegree") {
        return CandidateMode::Outdegree;
    }
    if (v == "random") {
        return CandidateMode::Random;
    }
    throw std::invalid_argument(
        "Unsupported baseline_arg candidate_mode: " + value +
        " (expected one of: marginal|outdegree|random)");
}

std::unordered_map<std::string, std::string> parse_baseline_arg_map_or_throw(
    const BaselineConfig& cfg) {
    std::unordered_map<std::string, std::string> kv;
    kv.reserve(cfg.baseline_cli_args.size());
    for (const std::string& arg : cfg.baseline_cli_args) {
        const std::size_t eq_pos = arg.find('=');
        if (eq_pos == std::string::npos || eq_pos == 0 || eq_pos + 1 >= arg.size()) {
            throw std::invalid_argument(
                "Invalid --baseline_arg format: " + arg + " (expected key=value)");
        }
        const std::string key = to_lower_ascii(arg.substr(0, eq_pos));
        const std::string value = arg.substr(eq_pos + 1);
        if (kv.find(key) != kv.end()) {
            throw std::invalid_argument("Duplicate --baseline_arg key: " + key);
        }
        kv.emplace(key, value);
    }
    return kv;
}

SampleCount parse_sample_alias_or_default(
    const std::unordered_map<std::string, std::string>& kv,
    SampleCount default_value) {
    auto it = kv.find("num_samples");
    if (it == kv.end()) {
        it = kv.find("rr_samples");
    }
    if (it == kv.end()) {
        it = kv.find("greedy_num_samples");
    }
    if (it == kv.end()) {
        return default_value;
    }
    const uint64_t value = parse_u64_or_throw("baseline sample count", it->second);
    if (value == 0) {
        throw std::invalid_argument("baseline sample count must be > 0");
    }
    return value;
}

void validate_unique_sample_alias_or_throw(const std::unordered_map<std::string, std::string>& kv) {
    const bool has_num = kv.find("num_samples") != kv.end();
    const bool has_rr = kv.find("rr_samples") != kv.end();
    const bool has_greedy = kv.find("greedy_num_samples") != kv.end();
    const int specified =
        static_cast<int>(has_num) + static_cast<int>(has_rr) + static_cast<int>(has_greedy);
    if (specified > 1) {
        throw std::invalid_argument(
            "Use only one of --baseline_arg num_samples|rr_samples|greedy_num_samples");
    }
    if (has_num && parse_u64_or_throw("baseline_arg num_samples", kv.at("num_samples")) == 0) {
        throw std::invalid_argument("baseline_arg num_samples must be > 0");
    }
    if (has_rr && parse_u64_or_throw("baseline_arg rr_samples", kv.at("rr_samples")) == 0) {
        throw std::invalid_argument("baseline_arg rr_samples must be > 0");
    }
    if (has_greedy &&
        parse_u64_or_throw("baseline_arg greedy_num_samples", kv.at("greedy_num_samples")) == 0) {
        throw std::invalid_argument("baseline_arg greedy_num_samples must be > 0");
    }
}

void validate_baseline_args_for_kind_or_throw(
    BaselineKind kind,
    const std::unordered_map<std::string, std::string>& kv) {
    if (kind == BaselineKind::Random || kind == BaselineKind::TopOutdegree) {
        if (!kv.empty()) {
            throw std::invalid_argument(
                "This baseline does not accept --baseline_arg (received " +
                std::to_string(kv.size()) + " args)");
        }
        return;
    }

    if (kind == BaselineKind::SampleEnumRho) {
        static const std::unordered_set<std::string> kAllowed = {
            "num_samples", "rr_samples", "greedy_num_samples",
            "candidate_size", "max_combinations", "candidate_mode"};
        for (const auto& it : kv) {
            if (kAllowed.find(it.first) == kAllowed.end()) {
                throw std::invalid_argument(
                    "Unsupported --baseline_arg key for sample_enum_rho: " + it.first +
                    " (allowed: num_samples|rr_samples|greedy_num_samples|"
                    "candidate_size|max_combinations|candidate_mode)");
            }
        }
        validate_unique_sample_alias_or_throw(kv);
        if (kv.find("candidate_size") != kv.end()) {
            const NodeCount candidate_size =
                parse_node_count_or_throw("baseline_arg candidate_size", kv.at("candidate_size"));
            if (candidate_size == 0) {
                throw std::invalid_argument("baseline_arg candidate_size must be > 0");
            }
        }
        if (kv.find("max_combinations") != kv.end()) {
            const uint64_t max_combinations =
                parse_u64_or_throw("baseline_arg max_combinations", kv.at("max_combinations"));
            if (max_combinations == 0) {
                throw std::invalid_argument("baseline_arg max_combinations must be > 0");
            }
        }
        if (kv.find("candidate_mode") != kv.end()) {
            (void)parse_candidate_mode_or_throw(kv.at("candidate_mode"));
        }
        return;
    }

    if (kind == BaselineKind::RilsSearchNoCert) {
        static const std::unordered_set<std::string> kAllowed = {
            "num_samples", "rr_samples", "greedy_num_samples",
            "rr_sigma_samples", "pair_rr_samples", "max_swaps"};
        for (const auto& it : kv) {
            if (kAllowed.find(it.first) == kAllowed.end()) {
                throw std::invalid_argument(
                    "Unsupported --baseline_arg key for rils_search_nocert: " + it.first +
                    " (allowed: num_samples|rr_samples|greedy_num_samples|"
                    "rr_sigma_samples|pair_rr_samples|max_swaps)");
            }
        }
        validate_unique_sample_alias_or_throw(kv);
        if (kv.find("rr_sigma_samples") != kv.end()) {
            const uint64_t n_sigma = parse_u64_or_throw(
                "baseline_arg rr_sigma_samples", kv.at("rr_sigma_samples"));
            if (n_sigma == 0) {
                throw std::invalid_argument("baseline_arg rr_sigma_samples must be > 0");
            }
        }
        if (kv.find("pair_rr_samples") != kv.end()) {
            const uint64_t n_phi = parse_u64_or_throw(
                "baseline_arg pair_rr_samples", kv.at("pair_rr_samples"));
            if (n_phi == 0) {
                throw std::invalid_argument("baseline_arg pair_rr_samples must be > 0");
            }
        }
        if (kv.find("max_swaps") != kv.end()) {
            (void)parse_u64_or_throw("baseline_arg max_swaps", kv.at("max_swaps"));
        }
        return;
    }

    if (kind == BaselineKind::ImOpimc) {
        static const std::unordered_set<std::string> kAllowed = {
            "opimc_eps", "opimc_delta", "opimc_max_rr",
            "num_samples", "rr_samples", "greedy_num_samples"};
        for (const auto& it : kv) {
            if (kAllowed.find(it.first) == kAllowed.end()) {
                throw std::invalid_argument(
                    "Unsupported --baseline_arg key for im_opimc: " + it.first +
                    " (allowed: opimc_eps|opimc_delta|opimc_max_rr|"
                    "num_samples|rr_samples|greedy_num_samples)");
            }
        }
        validate_unique_sample_alias_or_throw(kv);

        if (kv.find("opimc_eps") != kv.end()) {
            const double eps = parse_double_or_throw("baseline_arg opimc_eps", kv.at("opimc_eps"));
            if (!(eps > 0.0)) {
                throw std::invalid_argument("baseline_arg opimc_eps must be > 0");
            }
        }
        if (kv.find("opimc_delta") != kv.end()) {
            const double delta = parse_double_or_throw("baseline_arg opimc_delta", kv.at("opimc_delta"));
            if (!(delta > 0.0 && delta < 1.0)) {
                throw std::invalid_argument("baseline_arg opimc_delta must be in (0,1)");
            }
        }
        if (kv.find("opimc_max_rr") != kv.end()) {
            const uint64_t max_rr =
                parse_u64_or_throw("baseline_arg opimc_max_rr", kv.at("opimc_max_rr"));
            if (max_rr == 0) {
                throw std::invalid_argument("baseline_arg opimc_max_rr must be > 0");
            }
        }
        return;
    }

    if (kind == BaselineKind::SaRho) {
        static const std::unordered_set<std::string> kAllowed = {
            "num_samples", "rr_samples", "greedy_num_samples",
            "t0", "t_min", "alpha", "max_iters", "restarts"};
        for (const auto& it : kv) {
            if (kAllowed.find(it.first) == kAllowed.end()) {
                throw std::invalid_argument(
                    "Unsupported --baseline_arg key for sa_rho: " + it.first +
                    " (allowed: num_samples|rr_samples|greedy_num_samples|"
                    "t0|t_min|alpha|max_iters|restarts)");
            }
        }
        validate_unique_sample_alias_or_throw(kv);
        if (kv.find("t0") != kv.end()) {
            const double t0 = parse_double_or_throw("baseline_arg t0", kv.at("t0"));
            if (!(t0 > 0.0)) {
                throw std::invalid_argument("baseline_arg t0 must be > 0");
            }
        }
        if (kv.find("t_min") != kv.end()) {
            const double t_min = parse_double_or_throw("baseline_arg t_min", kv.at("t_min"));
            if (!(t_min > 0.0)) {
                throw std::invalid_argument("baseline_arg t_min must be > 0");
            }
        }
        if (kv.find("alpha") != kv.end()) {
            const double alpha = parse_double_or_throw("baseline_arg alpha", kv.at("alpha"));
            if (!(alpha > 0.0 && alpha < 1.0)) {
                throw std::invalid_argument("baseline_arg alpha must be in (0,1)");
            }
        }
        if (kv.find("max_iters") != kv.end()) {
            const uint64_t max_iters =
                parse_u64_or_throw("baseline_arg max_iters", kv.at("max_iters"));
            if (max_iters == 0) {
                throw std::invalid_argument("baseline_arg max_iters must be > 0");
            }
        }
        if (kv.find("restarts") != kv.end()) {
            const uint64_t restarts =
                parse_u64_or_throw("baseline_arg restarts", kv.at("restarts"));
            if (restarts == 0) {
                throw std::invalid_argument("baseline_arg restarts must be > 0");
            }
        }
        if (kv.find("t0") != kv.end() && kv.find("t_min") != kv.end()) {
            const double t0 = parse_double_or_throw("baseline_arg t0", kv.at("t0"));
            const double t_min = parse_double_or_throw("baseline_arg t_min", kv.at("t_min"));
            if (t_min > t0) {
                throw std::invalid_argument("baseline_arg t_min must be <= t0");
            }
        }
        return;
    }

    if (kind == BaselineKind::TuNeumannGreedy) {
        static const std::unordered_set<std::string> kAllowed = {
            "num_samples", "rr_samples", "greedy_num_samples", "weight_backend"};
        for (const auto& it : kv) {
            if (kAllowed.find(it.first) == kAllowed.end()) {
                throw std::invalid_argument(
                    "Unsupported --baseline_arg key for tu_neumann_greedy: " + it.first +
                    " (allowed: num_samples|rr_samples|greedy_num_samples|weight_backend)");
            }
        }
        validate_unique_sample_alias_or_throw(kv);
        if (kv.find("weight_backend") != kv.end()) {
            (void)parse_tu_neumann_weight_backend_or_throw(kv.at("weight_backend"));
        }
        return;
    }

    static const std::unordered_set<std::string> kAllowedSamples = {
        "num_samples", "rr_samples", "greedy_num_samples"};
    for (const auto& it : kv) {
        if (kAllowedSamples.find(it.first) == kAllowedSamples.end()) {
            throw std::invalid_argument(
                "Unsupported --baseline_arg key for this baseline: " + it.first +
                " (allowed: num_samples|rr_samples|greedy_num_samples)");
        }
    }
    validate_unique_sample_alias_or_throw(kv);
}

BaselineRuntimeConfig build_runtime_config_or_throw(
    const BaselineConfig& baseline_cfg,
    const RILSConfig& shared_cfg) {
    BaselineRuntimeConfig out{};
    out.kind = parse_baseline_kind_or_throw(baseline_cfg.baseline_name);

    const std::unordered_map<std::string, std::string> kv =
        parse_baseline_arg_map_or_throw(baseline_cfg);
    validate_baseline_args_for_kind_or_throw(out.kind, kv);

    if (out.kind == BaselineKind::GreedyRho || out.kind == BaselineKind::LocalSearchRhoNoCert ||
        out.kind == BaselineKind::TuStyleUpper || out.kind == BaselineKind::TuStyleLower ||
        out.kind == BaselineKind::TuNeumannGreedy) {
        out.num_samples = parse_sample_alias_or_default(kv, shared_cfg.greedy_num_samples);
        if (out.kind == BaselineKind::TuNeumannGreedy && kv.find("weight_backend") != kv.end()) {
            out.tu_neumann_weight_backend =
                parse_tu_neumann_weight_backend_or_throw(kv.at("weight_backend"));
        }
        return out;
    }

    if (out.kind == BaselineKind::RilsSearchNoCert) {
        out.max_swaps = 10ULL * static_cast<uint64_t>(shared_cfg.k);
        if (kv.find("max_swaps") != kv.end()) {
            out.max_swaps = parse_u64_or_throw("baseline_arg max_swaps", kv.at("max_swaps"));
        }
        const SampleCount base_samples =
            parse_sample_alias_or_default(kv, shared_cfg.greedy_num_samples);
        out.num_samples = base_samples;
        out.rr_sigma_samples = base_samples;
        out.pair_rr_samples = base_samples;
        if (kv.find("rr_sigma_samples") != kv.end()) {
            out.rr_sigma_samples = parse_u64_or_throw(
                "baseline_arg rr_sigma_samples", kv.at("rr_sigma_samples"));
        }
        if (kv.find("pair_rr_samples") != kv.end()) {
            out.pair_rr_samples = parse_u64_or_throw(
                "baseline_arg pair_rr_samples", kv.at("pair_rr_samples"));
        }
        return out;
    }

    if (out.kind == BaselineKind::SaRho) {
        out.num_samples = parse_sample_alias_or_default(kv, shared_cfg.greedy_num_samples);
        if (kv.find("t0") != kv.end()) {
            out.sa_t0 = parse_double_or_throw("baseline_arg t0", kv.at("t0"));
        }
        if (kv.find("t_min") != kv.end()) {
            out.sa_t_min = parse_double_or_throw("baseline_arg t_min", kv.at("t_min"));
        }
        if (kv.find("alpha") != kv.end()) {
            out.sa_alpha = parse_double_or_throw("baseline_arg alpha", kv.at("alpha"));
        }
        if (kv.find("max_iters") != kv.end()) {
            out.sa_max_iters = parse_u64_or_throw("baseline_arg max_iters", kv.at("max_iters"));
        }
        if (kv.find("restarts") != kv.end()) {
            out.sa_restarts = parse_u64_or_throw("baseline_arg restarts", kv.at("restarts"));
        }
        return out;
    }

    if (out.kind == BaselineKind::SampleEnumRho) {
        out.num_samples = parse_sample_alias_or_default(kv, shared_cfg.greedy_num_samples);
        out.candidate_size = static_cast<NodeCount>(std::max<uint64_t>(
            static_cast<uint64_t>(shared_cfg.k), 20ULL));
        out.max_combinations = 5000000ULL;
        out.candidate_mode = CandidateMode::Marginal;
        if (kv.find("candidate_size") != kv.end()) {
            out.candidate_size =
                parse_node_count_or_throw("baseline_arg candidate_size", kv.at("candidate_size"));
        }
        if (kv.find("max_combinations") != kv.end()) {
            out.max_combinations =
                parse_u64_or_throw("baseline_arg max_combinations", kv.at("max_combinations"));
        }
        if (kv.find("candidate_mode") != kv.end()) {
            out.candidate_mode = parse_candidate_mode_or_throw(kv.at("candidate_mode"));
        }
        return out;
    }

    if (out.kind != BaselineKind::ImOpimc) {
        return out;
    }

    if (kv.find("opimc_eps") != kv.end()) {
        out.opimc_eps = parse_double_or_throw("baseline_arg opimc_eps", kv.at("opimc_eps"));
    }
    if (kv.find("opimc_delta") != kv.end()) {
        out.opimc_delta = parse_double_or_throw("baseline_arg opimc_delta", kv.at("opimc_delta"));
    }
    if (kv.find("opimc_max_rr") != kv.end()) {
        out.opimc_max_rr = parse_u64_or_throw("baseline_arg opimc_max_rr", kv.at("opimc_max_rr"));
    } else {
        out.opimc_max_rr = parse_sample_alias_or_default(kv, static_cast<SampleCount>(0));
    }
    return out;
}

std::vector<uint8_t> build_in_seed_from_seed_set_or_throw(
    NodeCount n,
    const std::vector<NodeId>& seed_set) {
    std::vector<uint8_t> in_seed(static_cast<std::size_t>(n), 0);
    for (NodeId u : seed_set) {
        if (u >= n) {
            throw std::out_of_range("seed node out of range");
        }
        if (in_seed[u]) {
            throw std::invalid_argument("duplicate seed node");
        }
        in_seed[u] = 1;
    }
    return in_seed;
}

double logcnk(NodeCount n, SeedSize k) {
    const NodeCount n_minus_k = n - k;
    const SeedSize kk = static_cast<SeedSize>(std::min<NodeCount>(k, n_minus_k));
    long double res = 0.0L;
    for (SeedSize i = 1; i <= kk; ++i) {
        const long double num = static_cast<long double>(n - kk + i);
        const long double den = static_cast<long double>(i);
        res += std::log(num / den);
    }
    return static_cast<double>(res);
}

uint64_t ceil_to_u64(long double v) {
    if (!(v > 0.0L)) {
        return 0ULL;
    }
    const long double cap = static_cast<long double>(std::numeric_limits<uint64_t>::max());
    if (v >= cap) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(std::ceil(v));
}

enum class ForwardObjectiveKind {
    TrueRho,
    TuStyleUpper,
    TuStyleLower
};

std::vector<uint8_t> build_seed_indicator_or_throw(
    NodeCount n,
    const std::vector<NodeId>& seed_set) {
    std::vector<uint8_t> in_seed(static_cast<std::size_t>(n), 0);
    for (NodeId u : seed_set) {
        if (u >= n) {
            throw std::out_of_range("seed node out of range");
        }
        if (in_seed[u]) {
            throw std::invalid_argument("duplicate seed node");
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
    uint64_t c = 0ULL;
    for (uint8_t x : active) {
        c += static_cast<uint64_t>(x != 0);
    }
    return c;
}

std::vector<double> build_tu_penalty_coeff_or_throw(
    ForwardObjectiveKind kind,
    const RILSConfig& shared_cfg,
    const Graph& graph,
    SampleCount num_samples,
    PolEstimatorContext* pol_ctx,
    std::mt19937_64& rng) {
    if (kind == ForwardObjectiveKind::TrueRho) {
        return {};
    }
    if (pol_ctx == nullptr) {
        throw std::invalid_argument(
            "Tu-style forward objective requires opinion context when lam > 0");
    }
    const NodeCount n = graph.num_nodes();
    std::vector<double> coeff(static_cast<std::size_t>(n), 0.0);
    for (NodeId u = 0; u < n; ++u) {
        coeff[u] = pol_ctx->node_weight(shared_cfg.penalty_type, u);
    }
    if (kind == ForwardObjectiveKind::TuStyleUpper || n == 0 || num_samples == 0) {
        return coeff;
    }

    std::vector<long double> row_sum(static_cast<std::size_t>(n), 0.0L);
    std::vector<uint32_t> row_cnt(static_cast<std::size_t>(n), 0U);
    std::uniform_int_distribution<NodeId> node_dist(0, static_cast<NodeId>(n - 1));
    for (SampleCount i = 0; i < num_samples; ++i) {
        const NodeId u = node_dist(rng);
        const NodeId v = node_dist(rng);
        const double n_m_uv = pol_ctx->pair_weight_times_n(shared_cfg.penalty_type, u, v);
        row_sum[u] += static_cast<long double>(n_m_uv);
        row_cnt[u] += 1U;
    }
    for (NodeId u = 0; u < n; ++u) {
        if (row_cnt[u] == 0U) {
            continue;
        }
        const double row_upper = static_cast<double>(
            row_sum[u] / static_cast<long double>(row_cnt[u]));
        coeff[u] += std::max(0.0, row_upper);
    }
    return coeff;
}

double estimate_forward_objective_mc(
    const Graph& graph,
    const RILSConfig& shared_cfg,
    const std::vector<NodeId>& seed_set,
    uint64_t mc,
    uint64_t rng_seed,
    ForwardObjectiveKind kind,
    const PolEstimatorContext* pol_ctx,
    const std::vector<double>* tu_penalty_coeff) {
    if (mc == 0) {
        throw std::invalid_argument("estimate_forward_objective_mc: mc must be > 0");
    }
    const NodeCount n = graph.num_nodes();
    const std::vector<uint8_t> seed_indicator = build_seed_indicator_or_throw(n, seed_set);
    const bool need_phi = shared_cfg.lam > 0.0;
    if (need_phi && kind == ForwardObjectiveKind::TrueRho && pol_ctx == nullptr) {
        throw std::invalid_argument("estimate_forward_objective_mc: missing opinion context");
    }
    if (need_phi && kind != ForwardObjectiveKind::TrueRho) {
        if (tu_penalty_coeff == nullptr ||
            tu_penalty_coeff->size() != static_cast<std::size_t>(n)) {
            throw std::invalid_argument("estimate_forward_objective_mc: invalid Tu coeff");
        }
    }

    std::mt19937_64 rng(rng_seed);
    long double sum_obj = 0.0L;
    for (uint64_t i = 0; i < mc; ++i) {
        std::vector<uint8_t> active;
        switch (shared_cfg.cascade_model) {
            case CascadeModel::Ic:
                active = simulate_ic_once(graph, seed_indicator, rng);
                break;
            case CascadeModel::Lt:
                active = simulate_lt_once(graph, seed_indicator, rng);
                break;
            default:
                throw std::runtime_error("Unsupported cascade model in forward baseline evaluation");
        }

        const double sigma = static_cast<double>(count_active(active));
        if (!need_phi) {
            sum_obj += static_cast<long double>(sigma);
            continue;
        }

        double phi = 0.0;
        if (kind == ForwardObjectiveKind::TrueRho) {
            const std::vector<double> adjusted = pol_ctx->build_adjusted_innate(active);
            phi = pol_ctx->penalty_from_adjusted(shared_cfg.penalty_type, adjusted);
        } else {
            const std::vector<double>& coeff = *tu_penalty_coeff;
            long double phi_est = 0.0L;
            for (NodeId u = 0; u < n; ++u) {
                if (active[u]) {
                    phi_est += static_cast<long double>(coeff[u]);
                }
            }
            phi = static_cast<double>(phi_est);
        }
        sum_obj += static_cast<long double>(sigma - shared_cfg.lam * phi);
    }
    return static_cast<double>(sum_obj / static_cast<long double>(mc));
}

class SigmaAddIndex {
public:
    SigmaAddIndex(
        const std::vector<RRSet>& rr_pool,
        NodeCount n,
        const std::vector<uint8_t>& in_seed)
        : rr_pool_(rr_pool), n_(n), in_seed_(in_seed) {
        if (in_seed.size() != static_cast<std::size_t>(n_)) {
            throw std::invalid_argument("SigmaAddIndex: in_seed size mismatch");
        }
        node_to_rr_.assign(static_cast<std::size_t>(n_), {});
        hit_count_.assign(rr_pool_.size(), 0);
        covered_rr_count_ = 0;

        for (Index rid = 0; rid < rr_pool_.size(); ++rid) {
            for (NodeId x : rr_pool_[rid]) {
                if (x >= n_) {
                    throw std::out_of_range("SigmaAddIndex: RR node out of range");
                }
                node_to_rr_[x].push_back(rid);
                if (in_seed_[x]) {
                    ++hit_count_[rid];
                }
            }
            if (hit_count_[rid] > 0U) {
                ++covered_rr_count_;
            }
        }
    }

    bool selected(NodeId u) const {
        return in_seed_[u] != 0;
    }

    std::size_t rr_pool_size() const {
        return rr_pool_.size();
    }

    NodeCount num_nodes() const {
        return n_;
    }

    uint64_t covered_rr_count() const {
        return covered_rr_count_;
    }

    uint64_t gain_add_rr_count(NodeId v_in) const {
        if (v_in >= n_) {
            throw std::out_of_range("SigmaAddIndex::gain_add_rr_count: node out of range");
        }
        if (in_seed_[v_in]) {
            return 0ULL;
        }
        uint64_t newly_covered = 0;
        for (Index rid : node_to_rr_[v_in]) {
            if (hit_count_[rid] == 0U) {
                ++newly_covered;
            }
        }
        return newly_covered;
    }

    double gain_add(NodeId v_in) const {
        if (rr_pool_.empty()) {
            return 0.0;
        }
        return static_cast<double>(n_) *
               static_cast<double>(gain_add_rr_count(v_in)) /
               static_cast<double>(rr_pool_.size());
    }

    double current_spread_estimate() const {
        if (rr_pool_.empty()) {
            return 0.0;
        }
        return static_cast<double>(n_) *
               static_cast<double>(covered_rr_count_) /
               static_cast<double>(rr_pool_.size());
    }

    void apply_add(NodeId v_in) {
        if (v_in >= n_) {
            throw std::out_of_range("SigmaAddIndex::apply_add: node out of range");
        }
        if (in_seed_[v_in]) {
            return;
        }
        in_seed_[v_in] = 1;
        for (Index rid : node_to_rr_[v_in]) {
            if (hit_count_[rid] == 0U) {
                ++covered_rr_count_;
            }
            ++hit_count_[rid];
        }
    }

private:
    const std::vector<RRSet>& rr_pool_;
    NodeCount n_ = 0;
    std::vector<uint8_t> in_seed_;
    std::vector<std::vector<Index>> node_to_rr_;
    std::vector<uint32_t> hit_count_;
    uint64_t covered_rr_count_ = 0;
};

class PairAddIndex {
public:
    PairAddIndex(
        PairSurrogateMode mode,
        const std::vector<PairRRSet>& pair_rr_pool,
        NodeCount n,
        const std::vector<uint8_t>& in_seed)
        : mode_(mode), pair_rr_pool_(pair_rr_pool), n_(n), in_seed_(in_seed) {
        if (in_seed.size() != static_cast<std::size_t>(n_)) {
            throw std::invalid_argument("PairAddIndex: in_seed size mismatch");
        }
        node_to_pair_u_.assign(static_cast<std::size_t>(n_), {});
        node_to_pair_v_.assign(static_cast<std::size_t>(n_), {});
        hit_u_.assign(pair_rr_pool_.size(), 0);
        hit_v_.assign(pair_rr_pool_.size(), 0);

        std::vector<long double> row_sum(static_cast<std::size_t>(n_), 0.0L);
        std::vector<uint32_t> row_cnt(static_cast<std::size_t>(n_), 0U);
        for (Index pid = 0; pid < pair_rr_pool_.size(); ++pid) {
            const PairRRSet& prr = pair_rr_pool_[pid];
            for (NodeId x : prr.rr_u) {
                if (x >= n_) {
                    throw std::out_of_range("PairAddIndex: rr_u node out of range");
                }
                node_to_pair_u_[x].push_back(pid);
                if (in_seed_[x]) {
                    ++hit_u_[pid];
                }
            }
            for (NodeId x : prr.rr_v) {
                if (x >= n_) {
                    throw std::out_of_range("PairAddIndex: rr_v node out of range");
                }
                node_to_pair_v_[x].push_back(pid);
                if (in_seed_[x]) {
                    ++hit_v_[pid];
                }
            }
            row_sum[prr.root_u] += prr.n_m_uv;
            row_cnt[prr.root_u] += 1U;
        }

        row_upper_est_.assign(static_cast<std::size_t>(n_), 0.0);
        for (NodeId u = 0; u < n_; ++u) {
            if (row_cnt[u] > 0U) {
                const double mean = static_cast<double>(
                    row_sum[u] / static_cast<long double>(row_cnt[u]));
                row_upper_est_[u] = std::max(0.0, mean);
            }
        }

        mask_.assign(pair_rr_pool_.size(), 0);
        touched_.reserve(pair_rr_pool_.size());
    }

    double gain_add(NodeId v_in) const {
        if (v_in >= n_) {
            throw std::out_of_range("PairAddIndex::gain_add: node out of range");
        }
        if (in_seed_[v_in] || pair_rr_pool_.empty()) {
            return 0.0;
        }

        touched_.clear();
        for (Index pid : node_to_pair_u_[v_in]) {
            if (mask_[pid] == 0U) {
                touched_.push_back(pid);
            }
            mask_[pid] = static_cast<uint8_t>(mask_[pid] | 0x1U);
        }
        for (Index pid : node_to_pair_v_[v_in]) {
            if (mask_[pid] == 0U) {
                touched_.push_back(pid);
            }
            mask_[pid] = static_cast<uint8_t>(mask_[pid] | 0x2U);
        }

        long double sum = 0.0L;
        for (Index pid : touched_) {
            const uint8_t bits = mask_[pid];
            mask_[pid] = 0U;

            const uint32_t hu = hit_u_[pid];
            const uint32_t hv = hit_v_[pid];
            const bool before_u = hu > 0U;
            const bool before_v = hv > 0U;
            const bool before_uv = before_u && before_v;
            const bool after_u = before_u || ((bits & 0x1U) != 0U);
            const bool after_v = before_v || ((bits & 0x2U) != 0U);
            const bool after_uv = after_u && after_v;

            const PairRRSet& prr = pair_rr_pool_[pid];
            double delta_omega = 0.0;
            if (mode_ == PairSurrogateMode::ExactPhi) {
                delta_omega =
                    static_cast<double>(static_cast<int>(after_u) - static_cast<int>(before_u)) * prr.w_u +
                    static_cast<double>(static_cast<int>(after_uv) - static_cast<int>(before_uv)) * prr.n_m_uv;
            } else if (mode_ == PairSurrogateMode::TuPhiLower) {
                delta_omega =
                    static_cast<double>(static_cast<int>(after_u) - static_cast<int>(before_u)) * prr.w_u;
            } else {
                const double diag_coeff = prr.w_u + row_upper_est_[prr.root_u];
                delta_omega =
                    static_cast<double>(static_cast<int>(after_u) - static_cast<int>(before_u)) * diag_coeff;
            }
            sum += static_cast<long double>(n_) * static_cast<long double>(delta_omega);
        }
        return static_cast<double>(sum / static_cast<long double>(pair_rr_pool_.size()));
    }

    void apply_add(NodeId v_in) {
        if (v_in >= n_) {
            throw std::out_of_range("PairAddIndex::apply_add: node out of range");
        }
        if (in_seed_[v_in]) {
            return;
        }
        in_seed_[v_in] = 1;
        for (Index pid : node_to_pair_u_[v_in]) {
            ++hit_u_[pid];
        }
        for (Index pid : node_to_pair_v_[v_in]) {
            ++hit_v_[pid];
        }
    }

private:
    PairSurrogateMode mode_ = PairSurrogateMode::ExactPhi;
    const std::vector<PairRRSet>& pair_rr_pool_;
    NodeCount n_ = 0;
    std::vector<uint8_t> in_seed_;
    std::vector<std::vector<Index>> node_to_pair_u_;
    std::vector<std::vector<Index>> node_to_pair_v_;
    std::vector<uint32_t> hit_u_;
    std::vector<uint32_t> hit_v_;
    std::vector<double> row_upper_est_;

    mutable std::vector<uint8_t> mask_;
    mutable std::vector<Index> touched_;
};

double estimate_sigma_from_rr_pool(
    const std::vector<uint8_t>& in_seed,
    const std::vector<RRSet>& rr_pool,
    NodeCount n) {
    if (rr_pool.empty()) {
        return 0.0;
    }
    uint64_t covered = 0ULL;
    for (const RRSet& rr : rr_pool) {
        bool hit = false;
        for (NodeId x : rr) {
            if (in_seed[x]) {
                hit = true;
                break;
            }
        }
        if (hit) {
            ++covered;
        }
    }
    return static_cast<double>(n) * static_cast<double>(covered) /
           static_cast<double>(rr_pool.size());
}

double estimate_phi_from_pair_rr_pool(
    const std::vector<uint8_t>& in_seed,
    const std::vector<PairRRSet>& pair_pool,
    NodeCount n,
    double phi_const) {
    if (pair_pool.empty()) {
        return phi_const;
    }
    long double sum_omega = 0.0L;
    for (const PairRRSet& prr : pair_pool) {
        bool hit_u = false;
        for (NodeId x : prr.rr_u) {
            if (in_seed[x]) {
                hit_u = true;
                break;
            }
        }
        if (!hit_u) {
            continue;
        }

        long double omega = static_cast<long double>(prr.w_u);
        bool hit_v = false;
        for (NodeId x : prr.rr_v) {
            if (in_seed[x]) {
                hit_v = true;
                break;
            }
        }
        if (hit_v) {
            omega += static_cast<long double>(prr.n_m_uv);
        }
        sum_omega += omega;
    }

    const long double phi_delta = static_cast<long double>(n) *
        (sum_omega / static_cast<long double>(pair_pool.size()));
    return static_cast<double>(static_cast<long double>(phi_const) + phi_delta);
}

uint64_t combination_count_capped(NodeCount n, SeedSize k, uint64_t cap) {
    if (k > n) {
        return 0ULL;
    }
    SeedSize kk = static_cast<SeedSize>(std::min<NodeCount>(k, n - k));
    long double c = 1.0L;
    for (SeedSize i = 1; i <= kk; ++i) {
        const long double num = static_cast<long double>(n - kk + i);
        const long double den = static_cast<long double>(i);
        c *= (num / den);
        if (c > static_cast<long double>(cap) + 0.5L) {
            return (cap == std::numeric_limits<uint64_t>::max()) ? cap : (cap + 1ULL);
        }
    }
    if (c > static_cast<long double>(cap) + 0.5L) {
        return (cap == std::numeric_limits<uint64_t>::max()) ? cap : (cap + 1ULL);
    }
    return static_cast<uint64_t>(c + 0.5L);
}

bool next_combination_indices(std::vector<NodeCount>* comb, NodeCount n) {
    std::vector<NodeCount>& c = *comb;
    const std::size_t k = c.size();
    if (k == 0) {
        return false;
    }
    for (std::size_t i = k; i-- > 0;) {
        const NodeCount max_val = static_cast<NodeCount>(n - static_cast<NodeCount>(k - i));
        if (c[i] < max_val) {
            ++c[i];
            for (std::size_t j = i + 1; j < k; ++j) {
                c[j] = static_cast<NodeCount>(c[j - 1] + 1U);
            }
            return true;
        }
    }
    return false;
}

void combination_diff(
    const std::vector<NodeCount>& prev,
    const std::vector<NodeCount>& next,
    std::vector<NodeCount>* removed,
    std::vector<NodeCount>* added) {
    removed->clear();
    added->clear();

    std::size_t i = 0;
    std::size_t j = 0;
    while (i < prev.size() && j < next.size()) {
        if (prev[i] == next[j]) {
            ++i;
            ++j;
        } else if (prev[i] < next[j]) {
            removed->push_back(prev[i]);
            ++i;
        } else {
            added->push_back(next[j]);
            ++j;
        }
    }
    while (i < prev.size()) {
        removed->push_back(prev[i]);
        ++i;
    }
    while (j < next.size()) {
        added->push_back(next[j]);
        ++j;
    }
}

std::vector<NodeId> combination_to_seed_set(
    const std::vector<NodeId>& candidate_nodes,
    const std::vector<NodeCount>& comb) {
    std::vector<NodeId> seeds;
    seeds.reserve(comb.size());
    for (NodeCount idx : comb) {
        if (idx >= candidate_nodes.size()) {
            throw std::out_of_range("combination_to_seed_set: index out of range");
        }
        seeds.push_back(candidate_nodes[idx]);
    }
    return seeds;
}

std::vector<NodeId> select_candidate_nodes_for_sample_enum(
    const RILSConfig& shared_cfg,
    const Graph& graph,
    const BaselineRuntimeConfig& runtime,
    const std::vector<RRSet>& rr_pool,
    const std::vector<PairRRSet>& pair_pool) {
    const NodeCount n = graph.num_nodes();
    const NodeCount candidate_size = std::min<NodeCount>(runtime.candidate_size, n);
    if (candidate_size < shared_cfg.k) {
        throw std::invalid_argument(
            "sample_enum_rho: candidate_size must be >= k (effective candidate_size=" +
            std::to_string(candidate_size) + ", k=" + std::to_string(shared_cfg.k) + ")");
    }

    std::vector<NodeId> nodes(static_cast<std::size_t>(n));
    std::iota(nodes.begin(), nodes.end(), static_cast<NodeId>(0));

    switch (runtime.candidate_mode) {
        case CandidateMode::Outdegree: {
            std::sort(nodes.begin(), nodes.end(), [&graph](NodeId a, NodeId b) {
                const std::size_t da = graph.out_neighbors(a).size();
                const std::size_t db = graph.out_neighbors(b).size();
                if (da != db) {
                    return da > db;
                }
                return a < b;
            });
            nodes.resize(static_cast<std::size_t>(candidate_size));
            return nodes;
        }
        case CandidateMode::Random: {
            std::mt19937_64 rng(shared_cfg.rng_seed ^ 0x9E3779B97F4A7C15ULL);
            std::shuffle(nodes.begin(), nodes.end(), rng);
            nodes.resize(static_cast<std::size_t>(candidate_size));
            return nodes;
        }
        case CandidateMode::Marginal: {
            if (rr_pool.empty()) {
                throw std::invalid_argument("sample_enum_rho: rr_pool must be non-empty");
            }
            const std::vector<uint8_t> empty_seed(static_cast<std::size_t>(n), 0);
            SigmaAddIndex sigma_idx(rr_pool, n, empty_seed);
            std::optional<PairAddIndex> pair_idx;
            if (shared_cfg.lam > 0.0) {
                if (pair_pool.empty()) {
                    throw std::invalid_argument("sample_enum_rho: pair_rr_pool must be non-empty when lam > 0");
                }
                pair_idx.emplace(PairSurrogateMode::ExactPhi, pair_pool, n, empty_seed);
            }

            struct NodeScore {
                double score = 0.0;
                NodeId node = 0;
            };
            std::vector<NodeScore> scores;
            scores.reserve(static_cast<std::size_t>(n));
            for (NodeId v = 0; v < n; ++v) {
                const double gain_sigma = sigma_idx.gain_add(v);
                const double gain_phi = pair_idx.has_value() ? pair_idx->gain_add(v) : 0.0;
                scores.push_back(NodeScore{gain_sigma - shared_cfg.lam * gain_phi, v});
            }
            std::sort(scores.begin(), scores.end(), [](const NodeScore& a, const NodeScore& b) {
                if (std::fabs(a.score - b.score) > kTieTol) {
                    return a.score > b.score;
                }
                return a.node < b.node;
            });

            std::vector<NodeId> out;
            out.reserve(static_cast<std::size_t>(candidate_size));
            for (NodeCount i = 0; i < candidate_size; ++i) {
                out.push_back(scores[i].node);
            }
            return out;
        }
        default:
            throw std::runtime_error("sample_enum_rho: unknown candidate_mode");
    }
}

double compute_opimc_upper_bound(
    const SigmaAddIndex& sigma_idx,
    SeedSize remaining_budget) {
    const std::size_t rr_size = sigma_idx.rr_pool_size();
    if (rr_size == 0) {
        return 0.0;
    }
    if (remaining_budget == 0) {
        return sigma_idx.current_spread_estimate();
    }

    std::vector<uint64_t> gains;
    gains.reserve(static_cast<std::size_t>(sigma_idx.num_nodes()));
    for (NodeId v = 0; v < sigma_idx.num_nodes(); ++v) {
        if (sigma_idx.selected(v)) {
            continue;
        }
        gains.push_back(sigma_idx.gain_add_rr_count(v));
    }
    if (gains.empty()) {
        return sigma_idx.current_spread_estimate();
    }

    const std::size_t topk = std::min<std::size_t>(remaining_budget, gains.size());
    const std::size_t split = gains.size() - topk;
    std::nth_element(gains.begin(), gains.begin() + split, gains.end());

    uint64_t top_sum = 0ULL;
    for (std::size_t i = split; i < gains.size(); ++i) {
        top_sum += gains[i];
    }
    const uint64_t upper_covered = sigma_idx.covered_rr_count() + top_sum;
    return static_cast<double>(sigma_idx.num_nodes()) *
           static_cast<double>(upper_covered) /
           static_cast<double>(rr_size);
}

OpimcGreedyRoundResult run_opimc_greedy_round(
    const std::vector<RRSet>& rr_pool,
    NodeCount n,
    SeedSize k) {
    const std::vector<uint8_t> empty_seed(static_cast<std::size_t>(n), 0);
    SigmaAddIndex sigma_idx(rr_pool, n, empty_seed);

    struct CelfNode {
        double gain = 0.0;
        NodeId node = 0;
        SeedSize last_round = 0;
    };
    auto cmp = [](const CelfNode& a, const CelfNode& b) {
        if (std::fabs(a.gain - b.gain) > kTieTol) {
            return a.gain < b.gain;
        }
        return a.node > b.node;
    };
    std::priority_queue<CelfNode, std::vector<CelfNode>, decltype(cmp)> pq(cmp);
    for (NodeId v = 0; v < n; ++v) {
        pq.push(CelfNode{sigma_idx.gain_add(v), v, 0});
    }

    OpimcGreedyRoundResult out{};
    out.seeds.reserve(static_cast<std::size_t>(k));
    out.bound_last = std::numeric_limits<double>::infinity();
    out.bound_min = std::numeric_limits<double>::infinity();

    for (SeedSize i = 0; i < k; ++i) {
        bool picked = false;
        while (!pq.empty()) {
            CelfNode top = pq.top();
            pq.pop();
            if (sigma_idx.selected(top.node)) {
                continue;
            }
            if (top.last_round == i) {
                sigma_idx.apply_add(top.node);
                out.seeds.push_back(top.node);
                picked = true;
                break;
            }
            top.gain = sigma_idx.gain_add(top.node);
            top.last_round = i;
            pq.push(top);
        }
        if (!picked) {
            break;
        }

        const SeedSize rem = static_cast<SeedSize>(k - static_cast<SeedSize>(out.seeds.size()));
        const double ub = compute_opimc_upper_bound(sigma_idx, rem);
        out.bound_last = ub;
        out.bound_min = std::min(out.bound_min, ub);
    }

    out.inf_self = sigma_idx.current_spread_estimate();
    if (!std::isfinite(out.bound_last)) {
        out.bound_last = out.inf_self;
    }
    if (!std::isfinite(out.bound_min)) {
        out.bound_min = out.bound_last;
    }
    return out;
}

std::optional<PolEstimatorContext> maybe_build_pol_context_for_baseline(
    const BaselineKind kind,
    const RILSConfig& shared_cfg,
    const Graph& graph) {
    const bool needs_phi =
        (kind == BaselineKind::GreedyRho || kind == BaselineKind::LocalSearchRhoNoCert ||
         kind == BaselineKind::RilsSearchNoCert || kind == BaselineKind::SaRho ||
         kind == BaselineKind::TuStyleUpper ||
         kind == BaselineKind::TuStyleLower ||
         kind == BaselineKind::SampleEnumRho) &&
        (shared_cfg.lam > 0.0);
    if (!needs_phi) {
        return std::nullopt;
    }
    if (!shared_cfg.has_opinion_file) {
        throw std::invalid_argument(
            "Selected baseline requires opinion_file when lam > 0");
    }
    return PolEstimatorContext::from_graph_and_opinion_file(
        graph,
        shared_cfg.opinion_file,
        shared_cfg.tau,
        shared_cfg.eta,
        shared_cfg.linear_solver_backend);
}

std::vector<NodeId> run_random_baseline(const RILSConfig& shared_cfg, const Graph& graph) {
    std::vector<NodeId> nodes(static_cast<std::size_t>(graph.num_nodes()));
    std::iota(nodes.begin(), nodes.end(), static_cast<NodeId>(0));
    std::mt19937_64 rng(shared_cfg.rng_seed);
    std::shuffle(nodes.begin(), nodes.end(), rng);
    nodes.resize(static_cast<std::size_t>(shared_cfg.k));
    return nodes;
}

std::vector<NodeId> run_im_opimc_baseline(
    const RILSConfig& shared_cfg,
    const Graph& graph,
    const BaselineRuntimeConfig& runtime) {
    const NodeCount n = graph.num_nodes();
    const SeedSize k = shared_cfg.k;
    if (n == 0 || k == 0) {
        return {};
    }

    const double approx = 1.0 - 1.0 / std::exp(1.0);
    const double eps = std::isfinite(runtime.opimc_eps) ? runtime.opimc_eps : shared_cfg.eps;
    const double delta = std::isfinite(runtime.opimc_delta) ? runtime.opimc_delta : shared_cfg.delta;
    if (!(eps > 0.0)) {
        throw std::invalid_argument("im_opimc: epsilon must be > 0");
    }
    if (!(delta > 0.0 && delta < 1.0)) {
        throw std::invalid_argument("im_opimc: delta must be in (0,1)");
    }

    const double alpha = std::sqrt(std::log(6.0 / delta));
    const double beta = std::sqrt(approx * (logcnk(n, k) + std::log(6.0 / delta)));
    const long double term =
        static_cast<long double>(approx) * static_cast<long double>(alpha) +
        static_cast<long double>(beta);

    uint64_t num_r_base = ceil_to_u64(2.0L * term * term);
    num_r_base = std::max<uint64_t>(1ULL, num_r_base);

    uint64_t max_num_r = ceil_to_u64(
        2.0L * static_cast<long double>(n) * term * term /
        static_cast<long double>(k) /
        static_cast<long double>(eps * eps));
    if (max_num_r < std::numeric_limits<uint64_t>::max()) {
        ++max_num_r;
    }
    max_num_r = std::max<uint64_t>(num_r_base, max_num_r);
    if (runtime.opimc_max_rr > 0) {
        max_num_r = std::min<uint64_t>(max_num_r, runtime.opimc_max_rr);
        max_num_r = std::max<uint64_t>(max_num_r, 1ULL);
    }
    num_r_base = std::min<uint64_t>(num_r_base, max_num_r);

    uint64_t num_iter = 1ULL;
    uint64_t curr = num_r_base;
    while (curr < max_num_r) {
        if (curr > std::numeric_limits<uint64_t>::max() / 2ULL) {
            curr = max_num_r;
        } else {
            curr = std::min<uint64_t>(curr * 2ULL, max_num_r);
        }
        ++num_iter;
    }
    const double a1 = std::log(static_cast<double>(num_iter) * 3.0 / delta);
    const double a2 = std::log(static_cast<double>(num_iter) * 3.0 / delta);

    std::mt19937_64 rng(shared_cfg.rng_seed);
    std::vector<RRSet> rr_pool_search;
    std::vector<RRSet> rr_pool_valid;

    std::vector<NodeId> best_seeds = init_seed_top_outdegree(graph, k);
    double best_cert = -std::numeric_limits<double>::infinity();
    uint64_t num_r = num_r_base;
    for (uint64_t iter = 0; iter < num_iter; ++iter) {
        augment_rr_pool(
            rr_pool_search,
            static_cast<SampleCount>(num_r),
            graph,
            shared_cfg.cascade_model,
            rng);
        augment_rr_pool(
            rr_pool_valid,
            static_cast<SampleCount>(num_r),
            graph,
            shared_cfg.cascade_model,
            rng);

        const OpimcGreedyRoundResult round =
            run_opimc_greedy_round(rr_pool_search, n, k);

        const std::vector<uint8_t> in_seed = build_in_seed_from_seed_set_or_throw(n, round.seeds);
        const double inf_vldt = estimate_sigma_from_rr_pool(in_seed, rr_pool_valid, n);

        const double deg_vldt = inf_vldt * static_cast<double>(num_r) / static_cast<double>(n);
        double upper_bound = round.bound_min;
        upper_bound = std::max(upper_bound, round.inf_self);

        const double upper_deg_opt = upper_bound * static_cast<double>(num_r) / static_cast<double>(n);
        const double lower_term =
            std::sqrt(std::max(0.0, deg_vldt + (2.0 * a1 / 9.0))) -
            std::sqrt(std::max(0.0, a1 / 2.0));
        double lower_select = lower_term * lower_term - a1 / 18.0;
        lower_select = std::max(0.0, lower_select);
        const double upper_opt = std::pow(
            std::sqrt(std::max(0.0, upper_deg_opt + a2 / 2.0)) +
            std::sqrt(std::max(0.0, a2 / 2.0)),
            2.0);
        const double approx_opimc = (upper_opt > 0.0) ? (lower_select / upper_opt) : 0.0;

        if (approx_opimc > best_cert) {
            best_cert = approx_opimc;
            best_seeds = round.seeds;
        }
        if (approx_opimc >= approx - eps) {
            return round.seeds;
        }

        if (num_r >= max_num_r) {
            break;
        }
        if (num_r > std::numeric_limits<uint64_t>::max() / 2ULL) {
            num_r = max_num_r;
        } else {
            num_r = std::min<uint64_t>(num_r * 2ULL, max_num_r);
        }
    }
    return best_seeds;
}

std::vector<NodeId> run_sample_enum_rho_baseline(
    const RILSConfig& shared_cfg,
    const Graph& graph,
    const BaselineRuntimeConfig& runtime,
    PolEstimatorContext* pol_ctx) {
    const NodeCount n = graph.num_nodes();
    const SeedSize k = shared_cfg.k;
    if (runtime.num_samples == 0) {
        throw std::invalid_argument("sample_enum_rho: num_samples must be > 0");
    }

    std::mt19937_64 rng(shared_cfg.rng_seed);
    std::vector<RRSet> rr_pool;
    augment_rr_pool(rr_pool, runtime.num_samples, graph, shared_cfg.cascade_model, rng);

    std::vector<PairRRSet> pair_pool;
    double phi_const = 0.0;
    if (shared_cfg.lam > 0.0) {
        if (pol_ctx == nullptr) {
            throw std::invalid_argument("sample_enum_rho requires opinion context when lam > 0");
        }
        augment_pair_rr_pool(
            pair_pool,
            runtime.num_samples,
            graph,
            shared_cfg.penalty_type,
            shared_cfg.cascade_model,
            pol_ctx,
            rng);
        const std::vector<uint8_t> no_influenced(static_cast<std::size_t>(n), 0);
        const std::vector<double> adjusted0 = pol_ctx->build_adjusted_innate(no_influenced);
        phi_const = pol_ctx->penalty_from_adjusted(shared_cfg.penalty_type, adjusted0);
    }

    const std::vector<NodeId> candidate_nodes = select_candidate_nodes_for_sample_enum(
        shared_cfg, graph, runtime, rr_pool, pair_pool);
    const NodeCount c = static_cast<NodeCount>(candidate_nodes.size());
    if (c < k) {
        throw std::invalid_argument(
            "sample_enum_rho: effective candidate size must be >= k");
    }

    const uint64_t comb_count = combination_count_capped(c, k, runtime.max_combinations);
    if (comb_count == 0) {
        throw std::runtime_error("sample_enum_rho: failed to enumerate combinations");
    }
    if (comb_count > runtime.max_combinations) {
        throw std::invalid_argument(
            "sample_enum_rho: C(candidate_size,k) exceeds max_combinations (candidate_size=" +
            std::to_string(c) + ", k=" + std::to_string(k) +
            ", max_combinations=" + std::to_string(runtime.max_combinations) + ")");
    }

    std::vector<NodeCount> curr_comb(static_cast<std::size_t>(k), 0);
    std::iota(curr_comb.begin(), curr_comb.end(), static_cast<NodeCount>(0));
    std::vector<NodeId> curr_seed = combination_to_seed_set(candidate_nodes, curr_comb);
    std::vector<uint8_t> in_seed = build_in_seed_from_seed_set_or_throw(n, curr_seed);
    SigmaActionIndex sigma_idx(rr_pool, n, in_seed);
    std::optional<PairActionIndex> phi_idx;
    if (shared_cfg.lam > 0.0) {
        phi_idx.emplace(shared_cfg.penalty_type, pair_pool, n, in_seed);
    }

    double sigma_curr = estimate_sigma_from_rr_pool(in_seed, rr_pool, n);
    double phi_curr = 0.0;
    if (shared_cfg.lam > 0.0) {
        phi_curr = estimate_phi_from_pair_rr_pool(in_seed, pair_pool, n, phi_const);
    }
    double rho_curr = sigma_curr - shared_cfg.lam * phi_curr;

    std::vector<NodeCount> best_comb = curr_comb;
    double best_rho = rho_curr;

    std::vector<NodeCount> next_comb;
    std::vector<NodeCount> removed;
    std::vector<NodeCount> added;
    while (true) {
        next_comb = curr_comb;
        if (!next_combination_indices(&next_comb, c)) {
            break;
        }

        combination_diff(curr_comb, next_comb, &removed, &added);
        if (removed.size() != added.size()) {
            throw std::logic_error("sample_enum_rho: invalid combination transition");
        }
        for (std::size_t i = 0; i < removed.size(); ++i) {
            const NodeId u_out = candidate_nodes[removed[i]];
            const NodeId v_in = candidate_nodes[added[i]];
            const double delta_sigma = sigma_idx.gain_mean(u_out, v_in);
            sigma_curr += delta_sigma;
            if (phi_idx.has_value()) {
                const double delta_phi = phi_idx->gain_mean(u_out, v_in);
                phi_curr += delta_phi;
                phi_idx->apply_swap(u_out, v_in);
            }
            sigma_idx.apply_swap(u_out, v_in);
            rho_curr = sigma_curr - shared_cfg.lam * phi_curr;
        }
        curr_comb = std::move(next_comb);
        if (rho_curr > best_rho + kTieTol) {
            best_rho = rho_curr;
            best_comb = curr_comb;
        }
    }

    return combination_to_seed_set(candidate_nodes, best_comb);
}

std::vector<NodeId> run_greedy_based_baseline(
    const BaselineKind kind,
    const RILSConfig& shared_cfg,
    const Graph& graph,
    SampleCount num_samples,
    PolEstimatorContext* pol_ctx) {
    if (num_samples == 0) {
        throw std::invalid_argument("forward greedy-style baseline: num_samples must be > 0");
    }
    const NodeCount n = graph.num_nodes();
    if (n == 0 || shared_cfg.k == 0) {
        return {};
    }

    ForwardObjectiveKind objective_kind = ForwardObjectiveKind::TrueRho;
    if (kind == BaselineKind::TuStyleUpper) {
        objective_kind = ForwardObjectiveKind::TuStyleUpper;
    } else if (kind == BaselineKind::TuStyleLower) {
        objective_kind = ForwardObjectiveKind::TuStyleLower;
    }

    std::mt19937_64 eval_seed_rng(shared_cfg.rng_seed ^ 0xA511E9B3ULL);
    std::vector<double> tu_penalty_coeff;
    if (shared_cfg.lam > 0.0 && objective_kind != ForwardObjectiveKind::TrueRho) {
        std::mt19937_64 tu_rng(shared_cfg.rng_seed ^ 0x7F4A7C159E3779B9ULL);
        tu_penalty_coeff = build_tu_penalty_coeff_or_throw(
            objective_kind,
            shared_cfg,
            graph,
            num_samples,
            pol_ctx,
            tu_rng);
    }
    const std::vector<double>* coeff_ptr =
        tu_penalty_coeff.empty() ? nullptr : &tu_penalty_coeff;

    const auto t_begin = std::chrono::steady_clock::now();
    std::cout << "[BASELINE][" << baseline_kind_name(kind)
              << "] start: n=" << n
              << ", k=" << shared_cfg.k
              << ", mc=" << num_samples
              << ", lam=" << format_double_short(shared_cfg.lam, 4)
              << ".\n" << std::flush;

    std::vector<NodeId> seeds;
    seeds.reserve(static_cast<std::size_t>(shared_cfg.k));
    std::vector<uint8_t> in_seed(static_cast<std::size_t>(n), 0);

    // Forward-MC objective estimate for current seed set S.
    double curr_obj = estimate_forward_objective_mc(
        graph,
        shared_cfg,
        seeds,
        num_samples,
        eval_seed_rng(),
        objective_kind,
        pol_ctx,
        coeff_ptr);

    if (kind == BaselineKind::GreedyRho) {
        // rho is non-submodular; do exact full scan each round instead of CELF.
        for (SeedSize i = 0; i < shared_cfg.k; ++i) {
            NodeId best_v = n;
            double best_obj = -std::numeric_limits<double>::infinity();
            for (NodeId v = 0; v < n; ++v) {
                if (in_seed[v]) {
                    continue;
                }
                seeds.push_back(v);
                const double cand_obj = estimate_forward_objective_mc(
                    graph,
                    shared_cfg,
                    seeds,
                    num_samples,
                    eval_seed_rng(),
                    objective_kind,
                    pol_ctx,
                    coeff_ptr);
                seeds.pop_back();
                if (cand_obj > best_obj + kTieTol ||
                    (std::fabs(cand_obj - best_obj) <= kTieTol && (best_v == n || v < best_v))) {
                    best_obj = cand_obj;
                    best_v = v;
                }
            }
            if (best_v == n) {
                break;
            }
            const double gain = best_obj - curr_obj;
            in_seed[best_v] = 1;
            seeds.push_back(best_v);
            curr_obj = best_obj;

            const auto t_now = std::chrono::steady_clock::now();
            const double elapsed_s = static_cast<double>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_now - t_begin).count()) /
                1e6;
            std::cout << "[BASELINE][" << baseline_kind_name(kind)
                      << "] step=" << (i + 1)
                      << "/" << shared_cfg.k
                      << ", pick=" << best_v
                      << ", gain=" << format_double_short(gain, 4)
                      << ", obj=" << format_double_short(curr_obj, 4)
                      << ", elapsed_s=" << format_double_short(elapsed_s, 3)
                      << ".\n" << std::flush;
        }
    } else {
        struct CelfNode {
            double gain = 0.0;
            double cand_obj = 0.0;
            NodeId node = 0;
            SeedSize last_round = 0;
        };
        auto cmp = [](const CelfNode& a, const CelfNode& b) {
            if (std::fabs(a.gain - b.gain) > kTieTol) {
                return a.gain < b.gain;
            }
            return a.node > b.node;
        };
        std::priority_queue<CelfNode, std::vector<CelfNode>, decltype(cmp)> pq(cmp);
        for (NodeId v = 0; v < n; ++v) {
            seeds.push_back(v);
            const double cand_obj = estimate_forward_objective_mc(
                graph,
                shared_cfg,
                seeds,
                num_samples,
                eval_seed_rng(),
                objective_kind,
                pol_ctx,
                coeff_ptr);
            seeds.pop_back();
            pq.push(CelfNode{cand_obj - curr_obj, cand_obj, v, 0});
        }

        for (SeedSize i = 0; i < shared_cfg.k; ++i) {
            bool picked = false;
            while (!pq.empty()) {
                CelfNode top = pq.top();
                pq.pop();
                if (in_seed[top.node]) {
                    continue;
                }
                if (top.last_round == i) {
                    in_seed[top.node] = 1;
                    seeds.push_back(top.node);
                    curr_obj = top.cand_obj;
                    const auto t_now = std::chrono::steady_clock::now();
                    const double elapsed_s = static_cast<double>(
                        std::chrono::duration_cast<std::chrono::microseconds>(t_now - t_begin).count()) /
                        1e6;
                    std::cout << "[BASELINE][" << baseline_kind_name(kind)
                              << "] step=" << (i + 1)
                              << "/" << shared_cfg.k
                              << ", pick=" << top.node
                              << ", gain=" << format_double_short(top.gain, 4)
                              << ", obj=" << format_double_short(curr_obj, 4)
                              << ", elapsed_s=" << format_double_short(elapsed_s, 3)
                              << ".\n" << std::flush;
                    picked = true;
                    break;
                }
                seeds.push_back(top.node);
                top.cand_obj = estimate_forward_objective_mc(
                    graph,
                    shared_cfg,
                    seeds,
                    num_samples,
                    eval_seed_rng(),
                    objective_kind,
                    pol_ctx,
                    coeff_ptr);
                seeds.pop_back();
                top.gain = top.cand_obj - curr_obj;
                top.last_round = i;
                pq.push(top);
            }
            if (!picked) {
                break;
            }
        }
    }
    const auto t_end = std::chrono::steady_clock::now();
    const double total_s = static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_begin).count()) /
        1e6;
    std::cout << "[BASELINE][" << baseline_kind_name(kind)
              << "] done: picked=" << seeds.size()
              << ", obj=" << format_double_short(curr_obj, 4)
              << ", total_s=" << format_double_short(total_s, 3)
              << ".\n" << std::flush;
    return seeds;
}

std::vector<NodeId> run_localsearch_rho_nocert_baseline(
    const RILSConfig& shared_cfg,
    const Graph& graph,
    SampleCount num_samples,
    PolEstimatorContext* pol_ctx) {
    if (num_samples == 0) {
        throw std::invalid_argument("localsearch_rho_nocert: num_samples must be > 0");
    }
    if (shared_cfg.lam > 0.0 && pol_ctx == nullptr) {
        throw std::invalid_argument("localsearch_rho_nocert requires opinion context when lam > 0");
    }

    const NodeCount n = graph.num_nodes();
    const auto t_begin = std::chrono::steady_clock::now();
    std::cout << "[BASELINE][localsearch_rho_nocert] start: n=" << n
              << ", k=" << shared_cfg.k
              << ", mc=" << num_samples
              << ", eps=" << format_double_short(shared_cfg.eps, 4)
              << ", lam=" << format_double_short(shared_cfg.lam, 4)
              << ".\n" << std::flush;

    std::vector<NodeId> seed_set = init_seed_top_outdegree(graph, shared_cfg.k);
    std::vector<uint8_t> in_seed = build_seed_indicator_or_throw(n, seed_set);
    std::mt19937_64 rng(shared_cfg.rng_seed);
    std::mt19937_64 eval_seed_rng(shared_cfg.rng_seed ^ 0xD1B54A32D192ED03ULL);

    double curr_obj = estimate_forward_objective_mc(
        graph,
        shared_cfg,
        seed_set,
        num_samples,
        eval_seed_rng(),
        ForwardObjectiveKind::TrueRho,
        pol_ctx,
        nullptr);

    uint64_t swap_count = 0ULL;
    while (true) {
        const double tol = shared_cfg.eps;
        double best_gain = tol;
        double best_obj = curr_obj;
        bool found = false;
        SwapAction chosen{0, 0};
        uint64_t tie_count = 0ULL;
        std::uniform_int_distribution<uint64_t> tie_pick;

        for (std::size_t i = 0; i < seed_set.size(); ++i) {
            const NodeId u_out = seed_set[i];
            for (NodeId v_in = 0; v_in < n; ++v_in) {
                if (in_seed[v_in]) {
                    continue;
                }

                seed_set[i] = v_in;
                in_seed[u_out] = 0;
                in_seed[v_in] = 1;
                const double cand_obj = estimate_forward_objective_mc(
                    graph,
                    shared_cfg,
                    seed_set,
                    num_samples,
                    eval_seed_rng(),
                    ForwardObjectiveKind::TrueRho,
                    pol_ctx,
                    nullptr);
                seed_set[i] = u_out;
                in_seed[v_in] = 0;
                in_seed[u_out] = 1;

                const double gain = cand_obj - curr_obj;
                if (gain > best_gain + kTieTol) {
                    best_gain = gain;
                    best_obj = cand_obj;
                    found = true;
                    chosen = SwapAction{u_out, v_in};
                    tie_count = 1ULL;
                } else if (gain > tol + kTieTol &&
                           std::fabs(gain - best_gain) <= kTieTol) {
                    ++tie_count;
                    tie_pick = std::uniform_int_distribution<uint64_t>(1ULL, tie_count);
                    if (tie_pick(rng) == 1ULL) {
                        best_obj = cand_obj;
                        chosen = SwapAction{u_out, v_in};
                    }
                }
            }
        }

        if (!found) {
            break;
        }
        const NodeId u_out = chosen.first;
        const NodeId v_in = chosen.second;

        bool replaced = false;
        for (std::size_t i = 0; i < seed_set.size(); ++i) {
            if (seed_set[i] == u_out) {
                seed_set[i] = v_in;
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            throw std::logic_error("localsearch_rho_nocert: failed to locate swap-out seed");
        }
        in_seed[u_out] = 0;
        in_seed[v_in] = 1;
        curr_obj = best_obj;

        ++swap_count;
        const auto t_now = std::chrono::steady_clock::now();
        const double elapsed_s = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>(t_now - t_begin).count()) /
            1e6;
        std::cout << "[BASELINE][localsearch_rho_nocert] swap=" << swap_count
                  << ", action=" << u_out << "->" << v_in
                  << ", gain=" << format_double_short(best_gain, 4)
                  << ", obj=" << format_double_short(curr_obj, 4)
                  << ", elapsed_s=" << format_double_short(elapsed_s, 3)
                  << ".\n" << std::flush;
        if (swap_count > kLocalSearchMaxSwaps) {
            throw std::runtime_error("localsearch_rho_nocert exceeded max swap iterations");
        }
    }
    const auto t_end = std::chrono::steady_clock::now();
    const double total_s = static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_begin).count()) /
        1e6;
    std::cout << "[BASELINE][localsearch_rho_nocert] done: swaps=" << swap_count
              << ", obj=" << format_double_short(curr_obj, 4)
              << ", total_s=" << format_double_short(total_s, 3)
              << ".\n" << std::flush;
    return seed_set;
}

std::vector<NodeId> run_rils_search_nocert_baseline(
    const RILSConfig& shared_cfg,
    const Graph& graph,
    const BaselineRuntimeConfig& runtime,
    PolEstimatorContext* pol_ctx,
    BaselineRunTrace* trace_out) {
    const SampleCount rr_sigma_samples =
        runtime.rr_sigma_samples > 0 ? runtime.rr_sigma_samples : runtime.num_samples;
    const SampleCount pair_rr_samples =
        runtime.pair_rr_samples > 0 ? runtime.pair_rr_samples : rr_sigma_samples;
    if (rr_sigma_samples == 0) {
        throw std::invalid_argument("rils_search_nocert: rr_sigma_samples must be > 0");
    }
    if (shared_cfg.lam > 0.0 && pol_ctx == nullptr) {
        throw std::invalid_argument("rils_search_nocert requires opinion context when lam > 0");
    }
    if (shared_cfg.lam > 0.0 && pair_rr_samples == 0) {
        throw std::invalid_argument("rils_search_nocert: pair_rr_samples must be > 0 when lam > 0");
    }

    const NodeCount n = graph.num_nodes();
    const auto t_begin = std::chrono::steady_clock::now();
    std::cout << "[BASELINE][rils_search_nocert] start: n=" << n
              << ", k=" << shared_cfg.k
              << ", rr_sigma=" << rr_sigma_samples
              << ", pair_rr=" << (shared_cfg.lam > 0.0 ? std::to_string(pair_rr_samples) : "NA")
              << ", improve_tol=" << kTieTol
              << ", max_swaps=" << runtime.max_swaps
              << ", lam=" << format_double_short(shared_cfg.lam, 4)
              << ".\n" << std::flush;

    std::mt19937_64 rng(shared_cfg.rng_seed);
    std::vector<RRSet> rr_pool;
    augment_rr_pool(rr_pool, rr_sigma_samples, graph, shared_cfg.cascade_model, rng);

    std::vector<PairRRSet> pair_pool;
    double phi_const = 0.0;
    if (shared_cfg.lam > 0.0) {
        augment_pair_rr_pool(
            pair_pool,
            pair_rr_samples,
            graph,
            shared_cfg.penalty_type,
            shared_cfg.cascade_model,
            pol_ctx,
            rng);
        const std::vector<uint8_t> no_influenced(static_cast<std::size_t>(n), 0);
        const std::vector<double> adjusted0 = pol_ctx->build_adjusted_innate(no_influenced);
        phi_const = pol_ctx->penalty_from_adjusted(shared_cfg.penalty_type, adjusted0);
    }

    std::vector<NodeId> seed_set = init_seed_top_outdegree(graph, shared_cfg.k);
    if (trace_out != nullptr) {
        trace_out->initial_seed_set = seed_set;
    }
    std::vector<uint8_t> in_seed = build_seed_indicator_or_throw(n, seed_set);
    SigmaActionIndex sigma_idx(rr_pool, n, in_seed);
    std::optional<PairActionIndex> phi_idx;
    if (shared_cfg.lam > 0.0) {
        phi_idx.emplace(shared_cfg.penalty_type, pair_pool, n, in_seed);
    }

    double sigma_curr = estimate_sigma_from_rr_pool(in_seed, rr_pool, n);
    double phi_curr = 0.0;
    if (shared_cfg.lam > 0.0) {
        phi_curr = estimate_phi_from_pair_rr_pool(in_seed, pair_pool, n, phi_const);
    }
    double rho_curr = sigma_curr - shared_cfg.lam * phi_curr;

    uint64_t swap_count = 0ULL;
    bool max_swaps_reached = false;
    while (true) {
        if (runtime.max_swaps > 0 && swap_count >= runtime.max_swaps) {
            max_swaps_reached = true;
            break;
        }
        // Match RILS search: eps controls certification, not sampled improvements.
        double best_gain = 0.0;
        bool found = false;
        SwapAction chosen{0, 0};
        double chosen_gain_sigma = 0.0;
        double chosen_gain_phi = 0.0;

        uint64_t tie_count = 0ULL;
        std::uniform_int_distribution<uint64_t> tie_pick;

        for (const NodeId u_out : seed_set) {
            for (NodeId v_in = 0; v_in < n; ++v_in) {
                if (in_seed[v_in]) {
                    continue;
                }
                const double gain_sigma = sigma_idx.gain_mean(u_out, v_in);
                double gain_phi = 0.0;
                if (phi_idx.has_value()) {
                    gain_phi = phi_idx->gain_mean(u_out, v_in);
                }
                const double gain_rho = gain_sigma - shared_cfg.lam * gain_phi;

                if (gain_rho > best_gain + kTieTol) {
                    best_gain = gain_rho;
                    chosen = SwapAction{u_out, v_in};
                    chosen_gain_sigma = gain_sigma;
                    chosen_gain_phi = gain_phi;
                    found = true;
                    tie_count = 1ULL;
                } else if (found && gain_rho > kTieTol &&
                           std::fabs(gain_rho - best_gain) <= kTieTol) {
                    ++tie_count;
                    tie_pick = std::uniform_int_distribution<uint64_t>(1ULL, tie_count);
                    if (tie_pick(rng) == 1ULL) {
                        chosen = SwapAction{u_out, v_in};
                        chosen_gain_sigma = gain_sigma;
                        chosen_gain_phi = gain_phi;
                    }
                }
            }
        }

        if (!found) {
            break;
        }

        bool replaced = false;
        for (std::size_t i = 0; i < seed_set.size(); ++i) {
            if (seed_set[i] == chosen.first) {
                seed_set[i] = chosen.second;
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            throw std::logic_error("rils_search_nocert: failed to locate swap-out seed");
        }

        in_seed[chosen.first] = 0;
        in_seed[chosen.second] = 1;
        sigma_idx.apply_swap(chosen.first, chosen.second);
        if (phi_idx.has_value()) {
            phi_idx->apply_swap(chosen.first, chosen.second);
        }
        sigma_curr += chosen_gain_sigma;
        phi_curr += chosen_gain_phi;
        rho_curr = sigma_curr - shared_cfg.lam * phi_curr;

        ++swap_count;
        const auto t_now = std::chrono::steady_clock::now();
        const double elapsed_s = static_cast<double>(
            std::chrono::duration_cast<std::chrono::microseconds>(t_now - t_begin).count()) /
            1e6;
        std::cout << "[BASELINE][rils_search_nocert] swap=" << swap_count
                  << ", action=" << chosen.first << "->" << chosen.second
                  << ", gain=" << format_double_short(best_gain, 4)
                  << ", est_obj=" << format_double_short(rho_curr, 4)
                  << ", elapsed_s=" << format_double_short(elapsed_s, 3)
                  << ".\n" << std::flush;
    }

    const std::string stop_reason = max_swaps_reached ? "max_swaps" : "no_improving_swap";
    if (trace_out != nullptr) {
        trace_out->num_swaps = swap_count;
        trace_out->max_swaps_reached = max_swaps_reached;
        trace_out->stop_reason = stop_reason;
    }
    if (max_swaps_reached) {
        std::cout << "[WARNING][rils_search_nocert] max_swaps reached; returning a truncated "
                     "search result without claiming local optimality.\n" << std::flush;
    }
    const auto t_end = std::chrono::steady_clock::now();
    const double total_s = static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_begin).count()) /
        1e6;
    std::cout << "[BASELINE][rils_search_nocert] done: swaps=" << swap_count
              << ", max_swaps=" << runtime.max_swaps
              << ", status=stopped:" << stop_reason
              << ", est_obj=" << format_double_short(rho_curr, 4)
              << ", total_s=" << format_double_short(total_s, 3)
              << ".\n" << std::flush;
    return seed_set;
}

std::vector<NodeId> build_sa_greedy_init_forward(
    const RILSConfig& shared_cfg,
    const Graph& graph,
    SampleCount num_samples,
    PolEstimatorContext* pol_ctx,
    std::mt19937_64& eval_seed_rng) {
    const NodeCount n = graph.num_nodes();
    std::vector<NodeId> seeds;
    seeds.reserve(static_cast<std::size_t>(shared_cfg.k));
    std::vector<uint8_t> in_seed(static_cast<std::size_t>(n), 0);

    for (SeedSize i = 0; i < shared_cfg.k; ++i) {
        NodeId best_v = n;
        double best_obj = -std::numeric_limits<double>::infinity();
        for (NodeId v = 0; v < n; ++v) {
            if (in_seed[v]) {
                continue;
            }
            seeds.push_back(v);
            const double obj = estimate_forward_objective_mc(
                graph,
                shared_cfg,
                seeds,
                num_samples,
                eval_seed_rng(),
                ForwardObjectiveKind::TrueRho,
                pol_ctx,
                nullptr);
            seeds.pop_back();
            if (obj > best_obj + kTieTol ||
                (std::fabs(obj - best_obj) <= kTieTol && (best_v == n || v < best_v))) {
                best_obj = obj;
                best_v = v;
            }
        }
        if (best_v == n) {
            break;
        }
        seeds.push_back(best_v);
        in_seed[best_v] = 1;
    }
    return seeds;
}

std::vector<NodeId> run_sa_rho_baseline(
    const RILSConfig& shared_cfg,
    const Graph& graph,
    const BaselineRuntimeConfig& runtime,
    PolEstimatorContext* pol_ctx) {
    if (runtime.num_samples == 0) {
        throw std::invalid_argument("sa_rho: num_samples must be > 0");
    }
    if (!(runtime.sa_t0 > 0.0)) {
        throw std::invalid_argument("sa_rho: t0 must be > 0");
    }
    if (!(runtime.sa_t_min > 0.0)) {
        throw std::invalid_argument("sa_rho: t_min must be > 0");
    }
    if (!(runtime.sa_alpha > 0.0 && runtime.sa_alpha < 1.0)) {
        throw std::invalid_argument("sa_rho: alpha must be in (0,1)");
    }
    if (runtime.sa_t_min > runtime.sa_t0) {
        throw std::invalid_argument("sa_rho: t_min must be <= t0");
    }
    if (runtime.sa_max_iters == 0) {
        throw std::invalid_argument("sa_rho: max_iters must be > 0");
    }
    if (runtime.sa_restarts == 0) {
        throw std::invalid_argument("sa_rho: restarts must be > 0");
    }

    const NodeCount n = graph.num_nodes();
    const SeedSize k = shared_cfg.k;
    if (k == 0 || n == 0) {
        return {};
    }

    if (shared_cfg.lam > 0.0 && pol_ctx == nullptr) {
        throw std::invalid_argument("sa_rho requires opinion context when lam > 0");
    }

    std::mt19937_64 rng(shared_cfg.rng_seed);
    std::mt19937_64 eval_seed_rng(shared_cfg.rng_seed ^ 0x94D049BB133111EBULL);
    const auto t_begin = std::chrono::steady_clock::now();
    std::cout << "[BASELINE][sa_rho] start: n=" << n
              << ", k=" << k
              << ", mc=" << runtime.num_samples
              << ", t0=" << format_double_short(runtime.sa_t0, 4)
              << ", t_min=" << format_double_short(runtime.sa_t_min, 4)
              << ", alpha=" << format_double_short(runtime.sa_alpha, 4)
              << ", max_iters=" << runtime.sa_max_iters
              << ", restarts=" << runtime.sa_restarts
              << ".\n" << std::flush;

    const std::vector<NodeId> init_seed =
        build_sa_greedy_init_forward(shared_cfg, graph, runtime.num_samples, pol_ctx, eval_seed_rng);

    std::vector<NodeId> best_global_seed = init_seed;
    double best_global_rho = estimate_forward_objective_mc(
        graph,
        shared_cfg,
        best_global_seed,
        runtime.num_samples,
        eval_seed_rng(),
        ForwardObjectiveKind::TrueRho,
        pol_ctx,
        nullptr);

    std::uniform_real_distribution<double> unit_dist(0.0, 1.0);
    std::uniform_int_distribution<uint64_t> out_idx_dist(0ULL, static_cast<uint64_t>(k - 1));
    std::uniform_int_distribution<NodeId> node_dist(0, static_cast<NodeId>(n - 1));
    const uint64_t log_interval =
        std::max<uint64_t>(1ULL, runtime.sa_max_iters / 20ULL);

    for (uint64_t restart = 0; restart < runtime.sa_restarts; ++restart) {
        std::vector<NodeId> seed_set = init_seed;
        std::vector<uint8_t> in_seed = build_seed_indicator_or_throw(n, seed_set);
        double rho_curr = estimate_forward_objective_mc(
            graph,
            shared_cfg,
            seed_set,
            runtime.num_samples,
            eval_seed_rng(),
            ForwardObjectiveKind::TrueRho,
            pol_ctx,
            nullptr);

        std::vector<NodeId> best_restart_seed = seed_set;
        double best_restart_rho = rho_curr;
        std::cout << "[BASELINE][sa_rho] restart=" << (restart + 1)
                  << "/" << runtime.sa_restarts
                  << ", init_obj=" << format_double_short(rho_curr, 4)
                  << ".\n" << std::flush;

        double temp = runtime.sa_t0;
        uint64_t accepted_moves = 0ULL;
        for (uint64_t iter = 0; iter < runtime.sa_max_iters && temp >= runtime.sa_t_min; ++iter) {
            const uint64_t out_idx_u64 = out_idx_dist(rng);
            const std::size_t out_idx = static_cast<std::size_t>(out_idx_u64);
            const NodeId u_out = seed_set[out_idx];

            NodeId v_in = node_dist(rng);
            while (in_seed[v_in]) {
                v_in = node_dist(rng);
            }

            seed_set[out_idx] = v_in;
            in_seed[u_out] = 0;
            in_seed[v_in] = 1;
            const double rho_cand = estimate_forward_objective_mc(
                graph,
                shared_cfg,
                seed_set,
                runtime.num_samples,
                eval_seed_rng(),
                ForwardObjectiveKind::TrueRho,
                pol_ctx,
                nullptr);
            const double delta_rho = rho_cand - rho_curr;

            bool accept = false;
            if (delta_rho >= 0.0) {
                accept = true;
            } else {
                const double prob = std::exp(std::min(0.0, delta_rho / temp));
                if (unit_dist(rng) < prob) {
                    accept = true;
                }
            }

            if (accept) {
                rho_curr = rho_cand;
                ++accepted_moves;

                if (rho_curr > best_restart_rho + kTieTol) {
                    best_restart_rho = rho_curr;
                    best_restart_seed = seed_set;
                }
            } else {
                seed_set[out_idx] = u_out;
                in_seed[v_in] = 0;
                in_seed[u_out] = 1;
            }

            if ((iter + 1ULL) % log_interval == 0ULL) {
                const auto t_now = std::chrono::steady_clock::now();
                const double elapsed_s = static_cast<double>(
                    std::chrono::duration_cast<std::chrono::microseconds>(t_now - t_begin).count()) /
                    1e6;
                std::cout << "[BASELINE][sa_rho] restart=" << (restart + 1)
                          << ", iter=" << (iter + 1ULL)
                          << ", temp=" << format_double_short(temp, 4)
                          << ", curr_obj=" << format_double_short(rho_curr, 4)
                          << ", best_obj=" << format_double_short(best_restart_rho, 4)
                          << ", accepted=" << accepted_moves
                          << ", elapsed_s=" << format_double_short(elapsed_s, 3)
                          << ".\n" << std::flush;
            }
            temp *= runtime.sa_alpha;
        }

        if (best_restart_rho > best_global_rho + kTieTol) {
            best_global_rho = best_restart_rho;
            best_global_seed = best_restart_seed;
        }
        std::cout << "[BASELINE][sa_rho] restart_done=" << (restart + 1)
                  << ", restart_best=" << format_double_short(best_restart_rho, 4)
                  << ", global_best=" << format_double_short(best_global_rho, 4)
                  << ".\n" << std::flush;
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double total_s = static_cast<double>(
        std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_begin).count()) /
        1e6;
    std::cout << "[BASELINE][sa_rho] done: obj=" << format_double_short(best_global_rho, 4)
              << ", total_s=" << format_double_short(total_s, 3)
              << ".\n" << std::flush;
    return best_global_seed;
}

}  // namespace

void validate_baseline_config(const BaselineConfig& cfg) {
    if (cfg.baseline_name.empty()) {
        throw std::invalid_argument("--baseline_name is required when --algorithm=baseline");
    }
    const BaselineKind kind = parse_baseline_kind_or_throw(cfg.baseline_name);
    const std::unordered_map<std::string, std::string> kv =
        parse_baseline_arg_map_or_throw(cfg);
    validate_baseline_args_for_kind_or_throw(kind, kv);
}

std::vector<NodeId> run_baseline(
    const BaselineConfig& baseline_cfg,
    const RILSConfig& shared_cfg,
    const Graph& graph,
    BaselineRunTrace* trace_out) {
    if (trace_out != nullptr) {
        *trace_out = BaselineRunTrace{};
    }
    validate_baseline_config(baseline_cfg);
    if (shared_cfg.k > graph.num_nodes()) {
        throw std::invalid_argument("k cannot exceed number of nodes");
    }
    const BaselineRuntimeConfig runtime =
        build_runtime_config_or_throw(baseline_cfg, shared_cfg);
    if (runtime.kind == BaselineKind::RilsSearchNoCert && trace_out != nullptr) {
        trace_out->has_search_trace = true;
        trace_out->max_swaps = runtime.max_swaps;
        trace_out->stop_reason = "no_improving_swap";
    }
    if (shared_cfg.k == 0) {
        return {};
    }
    if (shared_cfg.k == graph.num_nodes()) {
        std::vector<NodeId> all_nodes(static_cast<std::size_t>(graph.num_nodes()));
        std::iota(all_nodes.begin(), all_nodes.end(), static_cast<NodeId>(0));
        if (runtime.kind == BaselineKind::RilsSearchNoCert && trace_out != nullptr) {
            trace_out->initial_seed_set = all_nodes;
        }
        return all_nodes;
    }

    if (runtime.kind == BaselineKind::TuNeumannGreedy) {
        return run_tu_neumann_greedy_baseline(
            shared_cfg, graph, runtime.num_samples, runtime.tu_neumann_weight_backend);
    }
    std::optional<PolEstimatorContext> pol_ctx =
        maybe_build_pol_context_for_baseline(runtime.kind, shared_cfg, graph);
    PolEstimatorContext* pol_ctx_ptr = pol_ctx.has_value() ? &(*pol_ctx) : nullptr;

    switch (runtime.kind) {
        case BaselineKind::TopOutdegree:
            return init_seed_top_outdegree(graph, shared_cfg.k);
        case BaselineKind::Random:
            return run_random_baseline(shared_cfg, graph);
        case BaselineKind::ImOpimc:
            return run_im_opimc_baseline(shared_cfg, graph, runtime);
        case BaselineKind::GreedyRho:
            return run_greedy_based_baseline(
                runtime.kind, shared_cfg, graph, runtime.num_samples, pol_ctx_ptr);
        case BaselineKind::SaRho:
            return run_sa_rho_baseline(shared_cfg, graph, runtime, pol_ctx_ptr);
        case BaselineKind::TuStyleUpper:
            return run_greedy_based_baseline(
                runtime.kind, shared_cfg, graph, runtime.num_samples, pol_ctx_ptr);
        case BaselineKind::TuStyleLower:
            return run_greedy_based_baseline(
                runtime.kind, shared_cfg, graph, runtime.num_samples, pol_ctx_ptr);
        case BaselineKind::SampleEnumRho:
            return run_sample_enum_rho_baseline(shared_cfg, graph, runtime, pol_ctx_ptr);
        case BaselineKind::LocalSearchRhoNoCert:
            return run_localsearch_rho_nocert_baseline(
                shared_cfg, graph, runtime.num_samples, pol_ctx_ptr);
        case BaselineKind::RilsSearchNoCert:
            return run_rils_search_nocert_baseline(
                shared_cfg, graph, runtime, pol_ctx_ptr, trace_out);
        default:
            throw std::runtime_error("Unknown baseline kind");
    }
}

}  // namespace orim
