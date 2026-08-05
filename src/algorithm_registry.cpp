#include "orim/algorithm_registry.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace orim {

namespace {

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

}  // namespace

AlgorithmType parse_algorithm_type(const std::string& s) {
    const std::string v = to_lower_ascii(s);
    if (v == "rils") {
        return AlgorithmType::Rils;
    }
    if (v == "rils_linear") {
        return AlgorithmType::RilsLinear;
    }
    if (v == "baseline") {
        return AlgorithmType::Baseline;
    }
    throw std::invalid_argument(
        "Invalid --algorithm: " + s + " (expected rils|rils_linear|baseline)");
}

RunMode parse_run_mode(const std::string& s) {
    const std::string v = to_lower_ascii(s);
    if (v == "optimize") {
        return RunMode::Optimize;
    }
    if (v == "calibrate_lambda") {
        return RunMode::CalibrateLambda;
    }
    throw std::invalid_argument(
        "Invalid --mode: " + s + " (expected optimize|calibrate_lambda)");
}

PenaltyType parse_penalty_type(const std::string& s) {
    const std::string v = to_lower_ascii(s);
    if (v == "pol") {
        return PenaltyType::Pol;
    }
    if (v == "dis") {
        return PenaltyType::Dis;
    }
    if (v == "int") {
        return PenaltyType::Int;
    }
    throw std::invalid_argument("Invalid --penalty_type: " + s + " (expected pol|dis|int)");
}

CascadeModel parse_cascade_model(const std::string& s) {
    const std::string v = to_lower_ascii(s);
    if (v == "ic") {
        return CascadeModel::Ic;
    }
    if (v == "lt") {
        return CascadeModel::Lt;
    }
    throw std::invalid_argument("Invalid --cascade_model: " + s + " (expected ic|lt)");
}

EdgeProbMode parse_edge_prob_mode(const std::string& s) {
    const std::string v = to_lower_ascii(s);
    if (v == "wc") {
        return EdgeProbMode::Wc;
    }
    if (v == "uniform_p") {
        return EdgeProbMode::UniformP;
    }
    throw std::invalid_argument("Invalid --edge_prob_mode: " + s + " (expected wc|uniform_p)");
}

LinearSolverBackend parse_linear_solver_backend(const std::string& s) {
    const std::string v = to_lower_ascii(s);
    if (v == "jacobi_pcg") {
        return LinearSolverBackend::JacobiPcg;
    }
    if (v == "rchol_pcg") {
        return LinearSolverBackend::RcholPcg;
    }
    throw std::invalid_argument(
        "Invalid --linear_solver_backend: " + s + " (expected jacobi_pcg|rchol_pcg)");
}

InitSeedMode parse_init_seed_mode(const std::string& s) {
    const std::string v = to_lower_ascii(s);
    if (v == "top_outdegree") {
        return InitSeedMode::TopOutdegree;
    }
    if (v == "random") {
        return InitSeedMode::Random;
    }
    if (v == "specified") {
        return InitSeedMode::Specified;
    }
    throw std::invalid_argument(
        "Invalid --init_seed_mode: " + s +
        " (expected top_outdegree|random|specified)");
}

const char* to_string(AlgorithmType v) {
    switch (v) {
        case AlgorithmType::Rils:
            return "rils";
        case AlgorithmType::RilsLinear:
            return "rils_linear";
        case AlgorithmType::Baseline:
            return "baseline";
        default:
            return "unknown";
    }
}

const char* to_string(RunMode v) {
    switch (v) {
        case RunMode::Optimize:
            return "optimize";
        case RunMode::CalibrateLambda:
            return "calibrate_lambda";
        default:
            return "unknown";
    }
}

const char* to_string(PenaltyType v) {
    switch (v) {
        case PenaltyType::Pol:
            return "pol";
        case PenaltyType::Dis:
            return "dis";
        case PenaltyType::Int:
            return "int";
        default:
            return "unknown";
    }
}

const char* to_string(CascadeModel v) {
    switch (v) {
        case CascadeModel::Ic:
            return "ic";
        case CascadeModel::Lt:
            return "lt";
        default:
            return "unknown";
    }
}

const char* to_string(EdgeProbMode v) {
    switch (v) {
        case EdgeProbMode::Wc:
            return "wc";
        case EdgeProbMode::UniformP:
            return "uniform_p";
        default:
            return "unknown";
    }
}

const char* to_string(LinearSolverBackend v) {
    switch (v) {
        case LinearSolverBackend::JacobiPcg:
            return "jacobi_pcg";
        case LinearSolverBackend::RcholPcg:
            return "rchol_pcg";
        default:
            return "unknown";
    }
}

const char* to_string(InitSeedMode v) {
    switch (v) {
        case InitSeedMode::TopOutdegree:
            return "top_outdegree";
        case InitSeedMode::Random:
            return "random";
        case InitSeedMode::Specified:
            return "specified";
        default:
            return "unknown";
    }
}

}  // namespace orim
