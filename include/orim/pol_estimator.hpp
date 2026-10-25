#pragma once

#include <cstddef>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

#include "orim/graph.hpp"
#include "orim/types.hpp"

namespace orim {

class PolEstimatorContext {
public:
    static PolEstimatorContext from_graph_and_opinion_file(
        const Graph& graph,
        const std::string& opinion_file,
        double tau,
        double eta,
        LinearSolverBackend linear_solver_backend);

    NodeCount num_nodes() const;
    const std::vector<double>& initial_opinions() const { return s_; }
    const std::vector<double>& opinion_changes() const { return delta_s_; }
    double node_weight(PenaltyType penalty_type, NodeId u) const;
    double max_abs_node_weight(PenaltyType penalty_type) const;
    double pair_weight_times_n(PenaltyType penalty_type, NodeId u, NodeId v);
    std::vector<double> build_adjusted_innate(const std::vector<uint8_t>& influenced) const;
    double penalty_from_adjusted(PenaltyType penalty_type, const std::vector<double>& adjusted) const;

    // Compatibility helpers for existing pol-only call sites.
    double node_weight(NodeId u) const { return node_weight(PenaltyType::Pol, u); }
    double pair_weight_times_n(NodeId u, NodeId v) { return pair_weight_times_n(PenaltyType::Pol, u, v); }
    double polarization_from_adjusted(const std::vector<double>& adjusted) const {
        return penalty_from_adjusted(PenaltyType::Pol, adjusted);
    }

private:
    struct CachedMColumn {
        std::vector<double> column;
        std::list<uint64_t>::iterator lru_it;
    };

    explicit PolEstimatorContext(NodeCount n);

    static std::vector<double> load_opinion_vector_or_throw(const std::string& opinion_file, NodeCount n);
    void build_from_graph_and_opinion(
        const Graph& graph,
        const std::vector<double>& opinion,
        double tau,
        double eta,
        LinearSolverBackend linear_solver_backend);

    void multiply_system_matrix(const std::vector<double>& x, std::vector<double>* y) const;
    std::vector<double> solve_linear_system(const std::vector<double>& b) const;
    std::vector<double> solve_linear_system_jacobi_pcg(const std::vector<double>& b) const;
    std::vector<double> solve_linear_system_rchol_pcg(const std::vector<double>& b) const;
    void build_rchol_preconditioner();
    void apply_rchol_preconditioner(
        const std::vector<double>& rhs,
        std::vector<double>* lower_solve,
        std::vector<double>* out) const;
    const std::vector<double>& compute_m_column(PenaltyType penalty_type, NodeId v);
    const std::vector<double>& select_w_vector(PenaltyType penalty_type) const;
    static uint64_t pack_cache_key(PenaltyType penalty_type, NodeId v);

    NodeCount n_ = 0;
    std::vector<double> s_;
    std::vector<double> delta_s_;
    std::vector<double> w_pol_;
    std::vector<double> w_dis_;
    std::vector<double> w_int_;
    std::vector<Index> row_ptr_;   // CSR row pointers
    std::vector<NodeId> col_idx_;  // CSR column indices
    std::vector<double> values_;   // CSR non-zero values
    std::vector<double> diag_;     // diagonal of (I + L) for Jacobi preconditioner

    LinearSolverBackend linear_solver_backend_ = LinearSolverBackend::JacobiPcg;
    std::vector<Index> rchol_row_ptr_;    // CSR row pointers of upper-triangular factor G
    std::vector<NodeId> rchol_col_idx_;   // CSR col indices of G
    std::vector<double> rchol_values_;    // CSR values of G
    std::vector<double> rchol_diag_;      // diagonal of G
    std::vector<Index> rchol_t_row_ptr_;  // CSR row pointers of G^T
    std::vector<NodeId> rchol_t_col_idx_; // CSR col indices of G^T
    std::vector<double> rchol_t_values_;  // CSR values of G^T
    std::vector<double> rchol_t_diag_;    // diagonal of G^T (same as G)

    double cg_tol_ = 1e-4;
    uint32_t cg_max_iter_ = 2000;
    std::size_t max_cached_p_cols_ = 0;

    std::unordered_map<uint64_t, CachedMColumn> m_col_cache_;  // cache M(:,v) with bounded LRU
    std::list<uint64_t> m_col_lru_;                            // most-recent at front
};

}  // namespace orim
