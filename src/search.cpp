#include "orim/search.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <queue>
#include <stdexcept>
#include <utility>

#include "orim/objective_estimator.hpp"

namespace orim {

namespace {

constexpr std::size_t kCertPriorityTopL = 32;
constexpr double kImproveTol = 1e-12;

struct RankedAction {
    double gain = 0.0;
    SwapAction action{0, 0};
};

struct RankedActionWorseFirst {
    bool operator()(const RankedAction& a, const RankedAction& b) const {
        if (std::fabs(a.gain - b.gain) > kImproveTol) {
            return a.gain > b.gain;
        }
        if (a.action.first != b.action.first) {
            return a.action.first > b.action.first;
        }
        return a.action.second > b.action.second;
    }
};

std::vector<uint8_t> build_in_seed(NodeCount n, const std::vector<NodeId>& seed_set) {
    std::vector<uint8_t> in_seed(static_cast<std::size_t>(n), 0);
    for (NodeId u : seed_set) {
        if (u >= n) {
            throw std::out_of_range("Seed node out of range in search phase");
        }
        if (in_seed[u]) {
            throw std::invalid_argument("Duplicate seed node found in search phase");
        }
        in_seed[u] = 1;
    }
    return in_seed;
}

std::vector<SwapAction> extract_ranked_actions(
    std::priority_queue<RankedAction, std::vector<RankedAction>, RankedActionWorseFirst> heap) {
    std::vector<RankedAction> ranked;
    ranked.reserve(heap.size());
    while (!heap.empty()) {
        ranked.push_back(heap.top());
        heap.pop();
    }
    std::sort(ranked.begin(), ranked.end(), [](const RankedAction& a, const RankedAction& b) {
        if (std::fabs(a.gain - b.gain) > kImproveTol) {
            return a.gain > b.gain;
        }
        if (a.action.first != b.action.first) {
            return a.action.first < b.action.first;
        }
        return a.action.second < b.action.second;
    });

    std::vector<SwapAction> out;
    out.reserve(ranked.size());
    for (const RankedAction& ra : ranked) {
        out.push_back(ra.action);
    }
    return out;
}

}  // namespace

SearchResult run_search_phase_best_improving(
    const Graph& graph,
    const RILSConfig& cfg,
    const std::vector<NodeId>& start_seed_set,
    const std::vector<RRSet>& rr_sigma_search,
    const std::vector<PairRRSet>& prr_phi_search) {
    const NodeCount n = graph.num_nodes();
    if (start_seed_set.size() != static_cast<std::size_t>(cfg.k)) {
        throw std::invalid_argument("start_seed_set size must equal k");
    }

    SearchResult result{};
    result.seed_set = start_seed_set;
    result.in_seed = build_in_seed(n, start_seed_set);
    SigmaActionIndex sigma_index(rr_sigma_search, n, result.in_seed);
    std::optional<PairActionIndex> phi_index;
    if (cfg.lam > 0.0) {
        phi_index.emplace(cfg.penalty_type, prr_phi_search, n, result.in_seed);
    }

    while (true) {
        bool found = false;
        double best_gain = 0.0;
        std::size_t best_seed_pos = 0;
        NodeId best_v_in = 0;
        std::priority_queue<RankedAction, std::vector<RankedAction>, RankedActionWorseFirst>
            top_actions;

        for (std::size_t pos = 0; pos < result.seed_set.size(); ++pos) {
            const NodeId u_out = result.seed_set[pos];
            for (NodeId v_in = 0; v_in < n; ++v_in) {
                if (result.in_seed[v_in]) {
                    continue;
                }

                const double gain_sigma = sigma_index.gain_mean(u_out, v_in);
                double gain_phi = 0.0;
                if (cfg.lam > 0.0) {
                    gain_phi = phi_index->gain_mean(u_out, v_in);
                }
                const double gain_rho = gain_sigma - cfg.lam * gain_phi;

                if (!found || gain_rho > best_gain + kImproveTol) {
                    found = true;
                    best_gain = gain_rho;
                    best_seed_pos = pos;
                    best_v_in = v_in;
                }

                const RankedAction curr{gain_rho, SwapAction{u_out, v_in}};
                if (top_actions.size() < kCertPriorityTopL) {
                    top_actions.push(curr);
                } else {
                    const RankedAction& worst = top_actions.top();
                    const bool better_gain = curr.gain > worst.gain + kImproveTol;
                    const bool tie_gain = std::fabs(curr.gain - worst.gain) <= kImproveTol;
                    const bool better_tie = tie_gain &&
                        (curr.action.first < worst.action.first ||
                         (curr.action.first == worst.action.first &&
                          curr.action.second < worst.action.second));
                    if (better_gain || better_tie) {
                        top_actions.pop();
                        top_actions.push(curr);
                    }
                }
            }
        }

        if (!found || best_gain <= kImproveTol) {
            result.cert_priority_actions = extract_ranked_actions(std::move(top_actions));
            break;
        }

        const NodeId old_u = result.seed_set[best_seed_pos];
        result.seed_set[best_seed_pos] = best_v_in;
        result.in_seed[old_u] = 0;
        result.in_seed[best_v_in] = 1;
        sigma_index.apply_swap(old_u, best_v_in);
        if (phi_index.has_value()) {
            phi_index->apply_swap(old_u, best_v_in);
        }
        ++result.num_swaps;
    }

    return result;
}

SearchResult run_search_phase_linear_best_improving(
    const Graph& graph,
    const RILSConfig& cfg,
    const std::vector<NodeId>& start_seed_set,
    const std::vector<RRSet>& rr_sigma_search,
    const std::vector<WeightedRRSet>& weighted_rr_phi_search) {
    const NodeCount n = graph.num_nodes();
    if (start_seed_set.size() != static_cast<std::size_t>(cfg.k)) {
        throw std::invalid_argument("start_seed_set size must equal k");
    }

    SearchResult result{};
    result.seed_set = start_seed_set;
    result.in_seed = build_in_seed(n, start_seed_set);
    SigmaActionIndex sigma_index(rr_sigma_search, n, result.in_seed);
    std::optional<WeightedRRActionIndex> phi_index;
    if (cfg.lam > 0.0 && !weighted_rr_phi_search.empty()) {
        phi_index.emplace(weighted_rr_phi_search, n, result.in_seed);
    }

    while (true) {
        bool found = false;
        double best_gain = 0.0;
        std::size_t best_seed_pos = 0;
        NodeId best_v_in = 0;
        std::priority_queue<RankedAction, std::vector<RankedAction>, RankedActionWorseFirst>
            top_actions;

        for (std::size_t pos = 0; pos < result.seed_set.size(); ++pos) {
            const NodeId u_out = result.seed_set[pos];
            for (NodeId v_in = 0; v_in < n; ++v_in) {
                if (result.in_seed[v_in]) {
                    continue;
                }

                const double gain_sigma = sigma_index.gain_mean(u_out, v_in);
                const double gain_phi = phi_index.has_value()
                    ? phi_index->gain_mean(u_out, v_in)
                    : 0.0;
                const double gain_rho = gain_sigma - cfg.lam * gain_phi;

                if (!found || gain_rho > best_gain + kImproveTol) {
                    found = true;
                    best_gain = gain_rho;
                    best_seed_pos = pos;
                    best_v_in = v_in;
                }

                const RankedAction curr{gain_rho, SwapAction{u_out, v_in}};
                if (top_actions.size() < kCertPriorityTopL) {
                    top_actions.push(curr);
                } else {
                    const RankedAction& worst = top_actions.top();
                    const bool better_gain = curr.gain > worst.gain + kImproveTol;
                    const bool tie_gain = std::fabs(curr.gain - worst.gain) <= kImproveTol;
                    const bool better_tie = tie_gain &&
                        (curr.action.first < worst.action.first ||
                         (curr.action.first == worst.action.first &&
                          curr.action.second < worst.action.second));
                    if (better_gain || better_tie) {
                        top_actions.pop();
                        top_actions.push(curr);
                    }
                }
            }
        }

        if (!found || best_gain <= kImproveTol) {
            result.cert_priority_actions = extract_ranked_actions(std::move(top_actions));
            break;
        }

        const NodeId old_u = result.seed_set[best_seed_pos];
        result.seed_set[best_seed_pos] = best_v_in;
        result.in_seed[old_u] = 0;
        result.in_seed[best_v_in] = 1;
        sigma_index.apply_swap(old_u, best_v_in);
        if (phi_index.has_value()) {
            phi_index->apply_swap(old_u, best_v_in);
        }
        ++result.num_swaps;
    }

    return result;
}

}  // namespace orim
