#include "orim/seed_init.hpp"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace orim {

namespace {

constexpr uint64_t kInitSeedRngSalt = 0xA0761D6478BD642FULL;

uint64_t splitmix64(uint64_t value) {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

NodeId parse_node_id_or_throw(const std::string& token, const std::string& path) {
    std::size_t used = 0;
    unsigned long long parsed = 0;
    try {
        parsed = std::stoull(token, &used, 10);
    } catch (const std::exception&) {
        throw std::invalid_argument(
            "Invalid node ID '" + token + "' in initial seed file: " + path);
    }
    if (used != token.size() || parsed > static_cast<unsigned long long>(UINT32_MAX)) {
        throw std::invalid_argument(
            "Invalid node ID '" + token + "' in initial seed file: " + path);
    }
    return static_cast<NodeId>(parsed);
}

std::vector<NodeId> load_seed_nodes_from_file(const std::string& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Cannot open initial seed file: " + path);
    }

    std::vector<NodeId> nodes;
    std::string line;
    while (std::getline(input, line)) {
        const std::size_t comment_pos = line.find('#');
        if (comment_pos != std::string::npos) {
            line.erase(comment_pos);
        }
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream line_stream(line);
        std::string token;
        while (line_stream >> token) {
            nodes.push_back(parse_node_id_or_throw(token, path));
        }
    }
    return nodes;
}

void validate_seed_set_or_throw(
    const std::vector<NodeId>& nodes,
    const Graph& graph,
    SeedSize k) {
    if (nodes.size() != static_cast<std::size_t>(k)) {
        throw std::invalid_argument(
            "Initial seed set must contain exactly k=" + std::to_string(k) +
            " nodes; found " + std::to_string(nodes.size()));
    }

    std::vector<uint8_t> seen(static_cast<std::size_t>(graph.num_nodes()), 0);
    for (const NodeId node : nodes) {
        if (node >= graph.num_nodes()) {
            throw std::out_of_range(
                "Initial seed node " + std::to_string(node) +
                " is outside [0," + std::to_string(graph.num_nodes()) + ")");
        }
        if (seen[node] != 0U) {
            throw std::invalid_argument(
                "Initial seed set contains duplicate node ID: " + std::to_string(node));
        }
        seen[node] = 1;
    }
}

}  // namespace

std::vector<NodeId> init_seed_top_outdegree(const Graph& graph, SeedSize k) {
    const NodeCount n = graph.num_nodes();
    if (k > n) {
        throw std::invalid_argument("k cannot exceed number of nodes");
    }

    std::vector<NodeId> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), static_cast<NodeId>(0));
    std::sort(order.begin(), order.end(), [&graph](NodeId a, NodeId b) {
        const uint32_t da = graph.out_degree(a);
        const uint32_t db = graph.out_degree(b);
        if (da != db) {
            return da > db;
        }
        return a < b;
    });

    order.resize(static_cast<std::size_t>(k));
    return order;
}

std::vector<NodeId> init_seed_random(const Graph& graph, SeedSize k, uint64_t rng_seed) {
    const NodeCount n = graph.num_nodes();
    if (k > n) {
        throw std::invalid_argument("k cannot exceed number of nodes");
    }

    std::vector<NodeId> seeds(static_cast<std::size_t>(k));
    std::iota(seeds.begin(), seeds.end(), static_cast<NodeId>(0));

    // Reservoir sampling selects a uniform k-subset without allocating O(n) extra memory.
    std::mt19937_64 rng(splitmix64(rng_seed ^ kInitSeedRngSalt));
    for (uint64_t i = static_cast<uint64_t>(k); i < static_cast<uint64_t>(n); ++i) {
        std::uniform_int_distribution<uint64_t> pick(0, i);
        const uint64_t slot = pick(rng);
        if (slot < static_cast<uint64_t>(k)) {
            seeds[static_cast<std::size_t>(slot)] = static_cast<NodeId>(i);
        }
    }
    std::sort(seeds.begin(), seeds.end());
    return seeds;
}

std::vector<NodeId> init_seed_set(const Graph& graph, const RILSConfig& cfg) {
    std::vector<NodeId> seeds;
    switch (cfg.init_seed_mode) {
        case InitSeedMode::TopOutdegree:
            seeds = init_seed_top_outdegree(graph, cfg.k);
            break;
        case InitSeedMode::Random:
            seeds = init_seed_random(graph, cfg.k, cfg.rng_seed);
            break;
        case InitSeedMode::Specified:
            seeds = cfg.init_seed_file.empty()
                ? cfg.init_seed_nodes
                : load_seed_nodes_from_file(cfg.init_seed_file);
            validate_seed_set_or_throw(seeds, graph, cfg.k);
            break;
        default:
            throw std::invalid_argument("Unknown initial seed mode");
    }
    return seeds;
}

}  // namespace orim
