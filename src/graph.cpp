#include "orim/graph.hpp"

#include <limits>
#include <stdexcept>

namespace orim {

Graph::Graph(NodeCount n, std::vector<std::pair<NodeId, NodeId>> edges)
    : n_(n), raw_edges_(std::move(edges)) {
    rebuild_adj_from_raw();
}

Graph Graph::from_edges(NodeCount n, std::vector<std::pair<NodeId, NodeId>> edges) {
    return Graph(n, std::move(edges));
}

NodeCount Graph::num_nodes() const {
    return n_;
}

EdgeCount Graph::num_edges() const {
    return m_;
}

const std::vector<Edge>& Graph::out_neighbors(NodeId u) const {
    if (u >= n_) {
        throw std::out_of_range("out_neighbors: node out of range");
    }
    return out_neighbors_[u];
}

const std::vector<Edge>& Graph::in_neighbors(NodeId v) const {
    if (v >= n_) {
        throw std::out_of_range("in_neighbors: node out of range");
    }
    return in_neighbors_[v];
}

uint32_t Graph::out_degree(NodeId u) const {
    if (u >= n_) {
        throw std::out_of_range("out_degree: node out of range");
    }
    return outdegree_[u];
}

uint32_t Graph::in_degree(NodeId v) const {
    if (v >= n_) {
        throw std::out_of_range("in_degree: node out of range");
    }
    return indegree_[v];
}

const std::vector<std::pair<NodeId, NodeId>>& Graph::raw_edges() const {
    return raw_edges_;
}

void Graph::assign_edge_probabilities(EdgeProbMode mode, double uniform_p) {
    if (mode == EdgeProbMode::UniformP && (uniform_p <= 0.0 || uniform_p > 1.0)) {
        throw std::invalid_argument("uniform_p must be in (0,1]");
    }

    out_neighbors_.assign(n_, {});
    in_neighbors_.assign(n_, {});
    for (NodeId u = 0; u < n_; ++u) {
        out_neighbors_[u].reserve(outdegree_[u]);
        in_neighbors_[u].reserve(indegree_[u]);
    }

    for (const auto& e : raw_edges_) {
        const NodeId u = e.first;
        const NodeId v = e.second;
        double prob = 0.0;
        if (mode == EdgeProbMode::Wc) {
            prob = indegree_[v] == 0 ? 0.0 : 1.0 / static_cast<double>(indegree_[v]);
        } else {
            prob = uniform_p;
        }
        out_neighbors_[u].push_back(Edge{v, prob});
        in_neighbors_[v].push_back(Edge{u, prob});
    }
}

bool Graph::validate_lt_uniform_p_constraint(double uniform_p, NodeId* bad_node, double* incoming_sum) const {
    constexpr double kTol = 1e-12;
    for (NodeId v = 0; v < n_; ++v) {
        const double sum = static_cast<double>(indegree_[v]) * uniform_p;
        if (sum > 1.0 + kTol) {
            if (bad_node != nullptr) {
                *bad_node = v;
            }
            if (incoming_sum != nullptr) {
                *incoming_sum = sum;
            }
            return false;
        }
    }
    return true;
}

void Graph::rebuild_adj_from_raw() {
    const std::size_t m_size = raw_edges_.size();
    if (m_size > static_cast<std::size_t>(std::numeric_limits<EdgeCount>::max())) {
        throw std::overflow_error("Too many edges to fit EdgeCount");
    }
    m_ = static_cast<EdgeCount>(m_size);

    indegree_.assign(n_, 0);
    outdegree_.assign(n_, 0);
    for (const auto& e : raw_edges_) {
        const NodeId u = e.first;
        const NodeId v = e.second;
        if (u >= n_ || v >= n_) {
            throw std::out_of_range("Edge endpoint out of range in raw edge list");
        }
        ++outdegree_[u];
        ++indegree_[v];
    }

    out_neighbors_.assign(n_, {});
    in_neighbors_.assign(n_, {});
    for (NodeId u = 0; u < n_; ++u) {
        out_neighbors_[u].reserve(outdegree_[u]);
        in_neighbors_[u].reserve(indegree_[u]);
    }
    for (const auto& e : raw_edges_) {
        const NodeId u = e.first;
        const NodeId v = e.second;
        out_neighbors_[u].push_back(Edge{v, 0.0});
        in_neighbors_[v].push_back(Edge{u, 0.0});
    }
}

}  // namespace orim
