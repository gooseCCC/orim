#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "orim/config.hpp"
#include "orim/graph_io.hpp"

namespace {

enum class OpinionDistType {
    Uniform,
    Exp,
    ThreeBinInDegree
};

struct OpinionGenConfig {
    std::string dataset_root = "dataset";
    std::string dataset_name;
    std::string input_graph_bin;
    std::string input_graph_txt;
    std::string output_opinion;
    OpinionDistType dist = OpinionDistType::Exp;
    double exp_lambda = 1.0;
    uint64_t rng_seed = 1;
};

void print_usage() {
    std::cout
        << "Usage:\n"
        << "  generate_opinion --dataset_name <name>\n"
        << "                   [--dataset_root <path>]\n"
        << "                   [--input_graph_bin <path>] [--input_graph_txt <path>]\n"
        << "                   [--output_opinion <path>]\n"
        << "                   [--dist <uniform|exp|three_bin>] [--exp_lambda <double>] [--seed <uint64>]\n";
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.rfind(prefix, 0) == 0;
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::pair<std::string, std::string> read_option(
    const std::vector<std::string>& args,
    std::size_t& i) {
    const std::string token = args[i];
    if (!starts_with(token, "--")) {
        throw std::invalid_argument("Invalid token: " + token);
    }
    const std::size_t eq_pos = token.find('=');
    if (eq_pos != std::string::npos) {
        return {token.substr(2, eq_pos - 2), token.substr(eq_pos + 1)};
    }
    if (i + 1 >= args.size()) {
        throw std::invalid_argument("Missing value for option: " + token);
    }
    ++i;
    return {token.substr(2), args[i]};
}

uint64_t parse_u64_or_throw(const std::string& name, const std::string& value) {
    std::size_t used = 0;
    const unsigned long long parsed = std::stoull(value, &used, 10);
    if (used != value.size()) {
        throw std::invalid_argument("Invalid " + name + ": " + value);
    }
    return static_cast<uint64_t>(parsed);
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

OpinionDistType parse_dist_or_throw(const std::string& value) {
    const std::string v = to_lower_ascii(value);
    if (v == "uniform") {
        return OpinionDistType::Uniform;
    }
    if (v == "exp") {
        return OpinionDistType::Exp;
    }
    if (v == "three_bin") {
        return OpinionDistType::ThreeBinInDegree;
    }
    throw std::invalid_argument("Invalid --dist: " + value + " (expected uniform|exp|three_bin)");
}

std::string default_txt_path(const std::string& dataset_root, const std::string& dataset_name) {
    std::filesystem::path p(dataset_root);
    p /= dataset_name;
    p /= dataset_name + ".txt";
    return p.string();
}

OpinionGenConfig parse_config_or_throw(const std::vector<std::string>& args) {
    OpinionGenConfig cfg{};
    bool has_dataset_name = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto opt = read_option(args, i);
        if (opt.first == "dataset_root") {
            cfg.dataset_root = opt.second;
        } else if (opt.first == "dataset_name") {
            cfg.dataset_name = opt.second;
            has_dataset_name = true;
        } else if (opt.first == "input_graph_bin") {
            cfg.input_graph_bin = opt.second;
        } else if (opt.first == "input_graph_txt") {
            cfg.input_graph_txt = opt.second;
        } else if (opt.first == "output_opinion") {
            cfg.output_opinion = opt.second;
        } else if (opt.first == "dist") {
            cfg.dist = parse_dist_or_throw(opt.second);
        } else if (opt.first == "exp_lambda") {
            cfg.exp_lambda = parse_double_or_throw("exp_lambda", opt.second);
        } else if (opt.first == "seed") {
            cfg.rng_seed = parse_u64_or_throw("seed", opt.second);
        } else {
            throw std::invalid_argument("Unknown option: --" + opt.first);
        }
    }

    if (!has_dataset_name) {
        throw std::invalid_argument("Missing required option: --dataset_name");
    }
    if (cfg.exp_lambda <= 0.0) {
        throw std::invalid_argument("--exp_lambda must be > 0");
    }

    if (cfg.input_graph_bin.empty()) {
        cfg.input_graph_bin = orim::build_dataset_bin_path(cfg.dataset_root, cfg.dataset_name);
    }
    if (cfg.input_graph_txt.empty()) {
        cfg.input_graph_txt = default_txt_path(cfg.dataset_root, cfg.dataset_name);
    }
    if (cfg.output_opinion.empty()) {
        cfg.output_opinion = orim::build_dataset_opinion_path(cfg.dataset_root, cfg.dataset_name);
    }
    return cfg;
}

orim::Graph load_graph_for_node_count(const OpinionGenConfig& cfg) {
    if (std::filesystem::exists(cfg.input_graph_bin)) {
        return orim::load_graph_from_binary(cfg.input_graph_bin);
    }
    if (std::filesystem::exists(cfg.input_graph_txt)) {
        return orim::load_graph_from_txt(cfg.input_graph_txt);
    }
    throw std::runtime_error(
        "Cannot find graph input. Tried:\n  bin: " + cfg.input_graph_bin + "\n  txt: " + cfg.input_graph_txt);
}

std::vector<double> sample_uniform_opinion(orim::NodeCount n, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::vector<double> out(static_cast<std::size_t>(n), 0.0);
    for (orim::NodeId u = 0; u < n; ++u) {
        out[u] = dist(rng);
    }
    return out;
}

std::vector<double> sample_exp_scaled_opinion(orim::NodeCount n, double lambda, std::mt19937_64& rng) {
    std::exponential_distribution<double> dist(lambda);
    std::vector<double> raw(static_cast<std::size_t>(n), 0.0);
    for (orim::NodeId u = 0; u < n; ++u) {
        raw[u] = dist(rng);
    }
    const auto minmax = std::minmax_element(raw.begin(), raw.end());
    const double lo = *minmax.first;
    const double hi = *minmax.second;
    if (!(hi > lo)) {
        std::vector<double> fallback(static_cast<std::size_t>(n), 0.5);
        return fallback;
    }

    const double inv = 1.0 / (hi - lo);
    for (double& x : raw) {
        x = (x - lo) * inv;
        x = std::min(1.0, std::max(0.0, x));
    }
    return raw;
}

std::vector<double> sample_three_bin_indegree_opinion(const orim::Graph& graph, std::mt19937_64& rng) {
    const orim::NodeCount n = graph.num_nodes();
    std::vector<double> out(static_cast<std::size_t>(n), 0.0);
    if (n == 0) {
        return out;
    }

    std::vector<double> score(static_cast<std::size_t>(n), 0.0);
    for (orim::NodeId u = 0; u < n; ++u) {
        const double d = static_cast<double>(graph.in_degree(u));
        score[static_cast<std::size_t>(u)] = std::log(1.0 + d);
    }

    std::vector<orim::NodeId> order(static_cast<std::size_t>(n), 0);
    for (orim::NodeId u = 0; u < n; ++u) {
        order[static_cast<std::size_t>(u)] = u;
    }
    std::stable_sort(order.begin(), order.end(), [&](orim::NodeId a, orim::NodeId b) {
        const double sa = score[static_cast<std::size_t>(a)];
        const double sb = score[static_cast<std::size_t>(b)];
        if (sa != sb) {
            return sa < sb;
        }
        return a < b;
    });

    const std::size_t n_sz = static_cast<std::size_t>(n);
    const std::size_t low_count = static_cast<std::size_t>(std::floor(0.3 * static_cast<double>(n_sz)));
    const std::size_t high_count = static_cast<std::size_t>(std::floor(0.3 * static_cast<double>(n_sz)));

    std::uniform_real_distribution<double> low_dist(0.3, 0.4);
    std::uniform_real_distribution<double> mid_dist(0.4, 0.6);
    std::uniform_real_distribution<double> high_dist(0.6, 0.7);

    for (std::size_t rank = 0; rank < n_sz; ++rank) {
        const orim::NodeId u = order[rank];
        if (rank < low_count) {
            out[static_cast<std::size_t>(u)] = low_dist(rng);
            continue;
        }
        if (rank >= n_sz - high_count) {
            out[static_cast<std::size_t>(u)] = high_dist(rng);
            continue;
        }
        out[static_cast<std::size_t>(u)] = mid_dist(rng);
    }
    return out;
}

const char* dist_name(const OpinionDistType dist) {
    switch (dist) {
        case OpinionDistType::Uniform:
            return "uniform";
        case OpinionDistType::Exp:
            return "exp_scaled";
        case OpinionDistType::ThreeBinInDegree:
            return "three_bin";
        default:
            return "unknown";
    }
}

void write_opinion_or_throw(const std::string& output_path, const std::vector<double>& opinion) {
    std::filesystem::path p(output_path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(output_path);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open output opinion file: " + output_path);
    }
    out << std::setprecision(17);
    for (double x : opinion) {
        out << x << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::string> args;
        args.reserve(static_cast<std::size_t>(argc > 0 ? argc - 1 : 0));
        for (int i = 1; i < argc; ++i) {
            args.emplace_back(argv[i]);
        }
        for (const std::string& token : args) {
            if (token == "--help" || token == "-h") {
                print_usage();
                return 0;
            }
        }

        const OpinionGenConfig cfg = parse_config_or_throw(args);
        const orim::Graph graph = load_graph_for_node_count(cfg);
        const orim::NodeCount n = graph.num_nodes();

        std::mt19937_64 rng(cfg.rng_seed);
        std::vector<double> opinion;
        if (cfg.dist == OpinionDistType::Uniform) {
            opinion = sample_uniform_opinion(n, rng);
        } else if (cfg.dist == OpinionDistType::Exp) {
            opinion = sample_exp_scaled_opinion(n, cfg.exp_lambda, rng);
        } else {
            opinion = sample_three_bin_indegree_opinion(graph, rng);
        }
        write_opinion_or_throw(cfg.output_opinion, opinion);

        const auto minmax = std::minmax_element(opinion.begin(), opinion.end());
        const double mean = std::accumulate(opinion.begin(), opinion.end(), 0.0) / static_cast<double>(n);
        std::cout << "Generated opinion file: " << cfg.output_opinion << '\n';
        std::cout << "n=" << n
                  << " dist=" << dist_name(cfg.dist)
                  << " seed=" << cfg.rng_seed
                  << " min=" << *minmax.first
                  << " max=" << *minmax.second
                  << " mean=" << mean
                  << '\n';
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << '\n';
        return 1;
    }
}
