#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "orim/types.hpp"

namespace orim {

struct Edge {
    NodeId to = 0;
    double prob = 0.0;
};

class Graph {
public:
    Graph() = default;
    Graph(NodeCount n, std::vector<std::pair<NodeId, NodeId>> edges);

    static Graph from_edges(NodeCount n, std::vector<std::pair<NodeId, NodeId>> edges);

    NodeCount num_nodes() const;
    EdgeCount num_edges() const;

    const std::vector<Edge>& out_neighbors(NodeId u) const;
    const std::vector<Edge>& in_neighbors(NodeId v) const;
    uint32_t out_degree(NodeId u) const;
    uint32_t in_degree(NodeId v) const;

    const std::vector<std::pair<NodeId, NodeId>>& raw_edges() const;

    void assign_edge_probabilities(EdgeProbMode mode, double uniform_p = 0.0);
    bool validate_lt_uniform_p_constraint(double uniform_p, NodeId* bad_node, double* incoming_sum) const;

private:
    void rebuild_adj_from_raw();

    NodeCount n_ = 0;
    EdgeCount m_ = 0;
    std::vector<std::pair<NodeId, NodeId>> raw_edges_;
    std::vector<std::vector<Edge>> out_neighbors_;
    std::vector<std::vector<Edge>> in_neighbors_;
    std::vector<uint32_t> indegree_;
    std::vector<uint32_t> outdegree_;
};

}  // namespace orim
