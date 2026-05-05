#include "orim/seed_init.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace orim {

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

}  // namespace orim
