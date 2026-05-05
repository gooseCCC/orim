#include "orim/graph_io.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace orim {

namespace {

constexpr std::array<char, 8> kMagic = {'O', 'R', 'I', 'M', 'G', 'B', 'I', 'N'};
constexpr uint32_t kVersion = 1;

std::string trim(const std::string& s) {
    const std::size_t begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return {};
    }
    const std::size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

template <typename T>
void write_exact(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!out.good()) {
        throw std::runtime_error("Failed writing binary graph");
    }
}

template <typename T>
void read_exact(std::ifstream& in, T* value) {
    in.read(reinterpret_cast<char*>(value), sizeof(T));
    if (!in.good()) {
        throw std::runtime_error("Failed reading binary graph");
    }
}

}  // namespace

Graph load_graph_from_txt(const std::string& txt_path) {
    std::ifstream in(txt_path);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open txt graph: " + txt_path);
    }

    uint64_t n_u64 = 0;
    uint64_t m_u64 = 0;
    bool has_header = false;

    std::string line;
    while (std::getline(in, line)) {
        const std::string t = trim(line);
        if (t.empty()) {
            continue;
        }

        std::istringstream iss(t);
        std::string first;
        iss >> first;
        if (first == "#") {
            if (iss >> n_u64 >> m_u64) {
                has_header = true;
                break;
            }
            continue;
        }

        std::istringstream iss2(t);
        if (iss2 >> n_u64 >> m_u64) {
            has_header = true;
            break;
        }
        throw std::runtime_error("Invalid graph header line: " + t);
    }

    if (!has_header) {
        throw std::runtime_error("Graph header not found in txt: " + txt_path);
    }
    if (n_u64 > static_cast<uint64_t>(std::numeric_limits<NodeCount>::max())) {
        throw std::runtime_error("Node count out of uint32 range in: " + txt_path);
    }

    std::vector<std::pair<NodeId, NodeId>> edges;
    if (m_u64 > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("Edge count too large for memory reserve: " + txt_path);
    }
    edges.reserve(static_cast<std::size_t>(m_u64));

    std::size_t line_no = 1;
    while (std::getline(in, line)) {
        ++line_no;
        const std::string t = trim(line);
        if (t.empty() || t[0] == '#') {
            continue;
        }
        uint64_t u_u64 = 0;
        uint64_t v_u64 = 0;
        std::istringstream iss(t);
        if (!(iss >> u_u64 >> v_u64)) {
            throw std::runtime_error("Invalid edge line at " + std::to_string(line_no) + ": " + t);
        }
        if (u_u64 >= n_u64 || v_u64 >= n_u64) {
            throw std::runtime_error(
                "Edge endpoint out of range at line " + std::to_string(line_no) + ": " + t);
        }
        edges.emplace_back(static_cast<NodeId>(u_u64), static_cast<NodeId>(v_u64));
    }

    if (static_cast<uint64_t>(edges.size()) != m_u64) {
        throw std::runtime_error(
            "Edge count mismatch in txt graph: header m=" + std::to_string(m_u64) +
            ", parsed=" + std::to_string(edges.size()));
    }

    return Graph::from_edges(static_cast<NodeCount>(n_u64), std::move(edges));
}

void save_graph_to_binary(const Graph& graph, const std::string& bin_path) {
    std::filesystem::path out_path(bin_path);
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream out(bin_path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Cannot open output binary graph: " + bin_path);
    }

    out.write(kMagic.data(), static_cast<std::streamsize>(kMagic.size()));
    if (!out.good()) {
        throw std::runtime_error("Failed writing graph magic: " + bin_path);
    }

    write_exact<uint32_t>(out, kVersion);
    write_exact<uint32_t>(out, graph.num_nodes());
    write_exact<uint64_t>(out, graph.num_edges());

    for (const auto& e : graph.raw_edges()) {
        write_exact<uint32_t>(out, e.first);
        write_exact<uint32_t>(out, e.second);
    }
}

Graph load_graph_from_binary(const std::string& bin_path) {
    std::ifstream in(bin_path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open binary graph: " + bin_path);
    }

    std::array<char, 8> magic{};
    in.read(magic.data(), static_cast<std::streamsize>(magic.size()));
    if (!in.good() || magic != kMagic) {
        throw std::runtime_error("Invalid graph magic in binary: " + bin_path);
    }

    uint32_t version = 0;
    uint32_t n_u32 = 0;
    uint64_t m_u64 = 0;
    read_exact<uint32_t>(in, &version);
    if (version != kVersion) {
        throw std::runtime_error("Unsupported graph binary version: " + std::to_string(version));
    }
    read_exact<uint32_t>(in, &n_u32);
    read_exact<uint64_t>(in, &m_u64);

    if (m_u64 > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("Binary edge count too large for memory allocation");
    }

    std::vector<std::pair<NodeId, NodeId>> edges;
    edges.reserve(static_cast<std::size_t>(m_u64));
    for (uint64_t i = 0; i < m_u64; ++i) {
        uint32_t u = 0;
        uint32_t v = 0;
        read_exact<uint32_t>(in, &u);
        read_exact<uint32_t>(in, &v);
        if (u >= n_u32 || v >= n_u32) {
            throw std::runtime_error("Invalid edge endpoint in binary graph");
        }
        edges.emplace_back(static_cast<NodeId>(u), static_cast<NodeId>(v));
    }

    return Graph::from_edges(static_cast<NodeCount>(n_u32), std::move(edges));
}

}  // namespace orim
