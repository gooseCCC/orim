#include "orim/pol_estimator.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <streambuf>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

#include "../rchol/c++/rchol/rchol.hpp"
#include "../rchol/c++/sparse.hpp"

namespace orim {

namespace {

std::string trim(const std::string& s) {
    const std::size_t begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return {};
    }
    const std::size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

long double l2_norm_sq(const std::vector<double>& x) {
    long double acc = 0.0L;
    for (double v : x) {
        acc += static_cast<long double>(v) * static_cast<long double>(v);
    }
    return acc;
}

long double dot_prod(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("dot_prod: vector size mismatch");
    }
    long double acc = 0.0L;
    for (std::size_t i = 0; i < a.size(); ++i) {
        acc += static_cast<long double>(a[i]) * static_cast<long double>(b[i]);
    }
    return acc;
}

class NullStreamBuf final : public std::streambuf {
public:
    int overflow(int ch) override {
        return traits_type::not_eof(ch);
    }
};

class ScopedSilenceCout {
public:
    ScopedSilenceCout() : old_buf_(std::cout.rdbuf(&null_buf_)) {}
    ~ScopedSilenceCout() {
        std::cout.rdbuf(old_buf_);
    }

private:
    NullStreamBuf null_buf_;
    std::streambuf* old_buf_ = nullptr;
};

#ifdef __linux__
class ScopedAffinityRestore {
public:
    ScopedAffinityRestore() {
        saved_ok_ = (sched_getaffinity(0, sizeof(saved_mask_), &saved_mask_) == 0);
    }

    ~ScopedAffinityRestore() {
        if (saved_ok_) {
            (void)sched_setaffinity(0, sizeof(saved_mask_), &saved_mask_);
        }
    }

private:
    bool saved_ok_ = false;
    cpu_set_t saved_mask_{};
};
#else
class ScopedAffinityRestore {
public:
    ScopedAffinityRestore() = default;
};
#endif

void build_csr_transpose(
    NodeCount n,
    const std::vector<Index>& row_ptr,
    const std::vector<NodeId>& col_idx,
    const std::vector<double>& values,
    std::vector<Index>* t_row_ptr,
    std::vector<NodeId>* t_col_idx,
    std::vector<double>* t_values) {
    t_row_ptr->assign(static_cast<std::size_t>(n) + 1U, 0);
    t_col_idx->assign(col_idx.size(), 0);
    t_values->assign(values.size(), 0.0);

    for (NodeId i = 0; i < n; ++i) {
        for (Index p = row_ptr[i]; p < row_ptr[i + 1U]; ++p) {
            const NodeId j = col_idx[p];
            if (j >= n) {
                throw std::out_of_range("build_csr_transpose: column out of range");
            }
            ++((*t_row_ptr)[j + 1U]);
        }
    }
    for (NodeId i = 0; i < n; ++i) {
        (*t_row_ptr)[i + 1U] += (*t_row_ptr)[i];
    }

    std::vector<Index> next = *t_row_ptr;
    for (NodeId i = 0; i < n; ++i) {
        for (Index p = row_ptr[i]; p < row_ptr[i + 1U]; ++p) {
            const NodeId j = col_idx[p];
            const Index dst = next[j]++;
            (*t_col_idx)[dst] = i;
            (*t_values)[dst] = values[p];
        }
    }
}

void triangular_solve_lower_csr(
    NodeCount n,
    const std::vector<Index>& row_ptr,
    const std::vector<NodeId>& col_idx,
    const std::vector<double>& values,
    const std::vector<double>& diag,
    const std::vector<double>& rhs,
    std::vector<double>* out) {
    out->assign(static_cast<std::size_t>(n), 0.0);
    for (NodeId i = 0; i < n; ++i) {
        const double d = diag[i];
        if (std::fabs(d) <= 1e-30) {
            throw std::runtime_error("triangular_solve_lower_csr: zero diagonal");
        }
        double acc = rhs[i];
        for (Index p = row_ptr[i]; p < row_ptr[i + 1U]; ++p) {
            const NodeId j = col_idx[p];
            if (j >= i) {
                continue;
            }
            acc -= values[p] * (*out)[j];
        }
        (*out)[i] = acc / d;
    }
}

void triangular_solve_upper_csr(
    NodeCount n,
    const std::vector<Index>& row_ptr,
    const std::vector<NodeId>& col_idx,
    const std::vector<double>& values,
    const std::vector<double>& diag,
    const std::vector<double>& rhs,
    std::vector<double>* out) {
    out->assign(static_cast<std::size_t>(n), 0.0);
    for (NodeId rev = 0; rev < n; ++rev) {
        const NodeId i = static_cast<NodeId>(n - 1U - rev);
        const double d = diag[i];
        if (std::fabs(d) <= 1e-30) {
            throw std::runtime_error("triangular_solve_upper_csr: zero diagonal");
        }
        double acc = rhs[i];
        for (Index p = row_ptr[i]; p < row_ptr[i + 1U]; ++p) {
            const NodeId j = col_idx[p];
            if (j <= i) {
                continue;
            }
            acc -= values[p] * (*out)[j];
        }
        (*out)[i] = acc / d;
    }
}

}  // namespace

PolEstimatorContext::PolEstimatorContext(NodeCount n) : n_(n) {}

PolEstimatorContext PolEstimatorContext::from_graph_and_opinion_file(
    const Graph& graph,
    const std::string& opinion_file,
    double tau,
    double eta,
    LinearSolverBackend linear_solver_backend) {
    const NodeCount n = graph.num_nodes();
    PolEstimatorContext ctx(n);
    const std::vector<double> opinion = load_opinion_vector_or_throw(opinion_file, n);
    ctx.build_from_graph_and_opinion(graph, opinion, tau, eta, linear_solver_backend);
    return ctx;
}

NodeCount PolEstimatorContext::num_nodes() const {
    return n_;
}

double PolEstimatorContext::node_weight(PenaltyType penalty_type, NodeId u) const {
    if (u >= n_) {
        throw std::out_of_range("node_weight: node out of range");
    }
    const std::vector<double>& w = select_w_vector(penalty_type);
    return w[u];
}

double PolEstimatorContext::max_abs_node_weight(PenaltyType penalty_type) const {
    const std::vector<double>& weights = select_w_vector(penalty_type);
    double max_abs = 0.0;
    for (double weight : weights) {
        if (!std::isfinite(weight)) {
            throw std::runtime_error("max_abs_node_weight: non-finite node weight");
        }
        max_abs = std::max(max_abs, std::fabs(weight));
    }
    return max_abs;
}

double PolEstimatorContext::pair_weight_times_n(PenaltyType penalty_type, NodeId u, NodeId v) {
    if (u >= n_ || v >= n_) {
        throw std::out_of_range("pair_weight_times_n: node out of range");
    }
    const std::vector<double>& col = compute_m_column(penalty_type, v);
    return static_cast<double>(n_) * delta_s_[u] * col[u] * delta_s_[v];
}

std::vector<double> PolEstimatorContext::build_adjusted_innate(const std::vector<uint8_t>& influenced) const {
    if (influenced.size() != static_cast<std::size_t>(n_)) {
        throw std::invalid_argument("build_adjusted_innate: size mismatch");
    }
    std::vector<double> adjusted = s_;
    for (NodeId u = 0; u < n_; ++u) {
        if (influenced[u]) {
            adjusted[u] += delta_s_[u];
        }
    }
    return adjusted;
}

double PolEstimatorContext::penalty_from_adjusted(
    PenaltyType penalty_type,
    const std::vector<double>& adjusted) const {
    if (adjusted.size() != static_cast<std::size_t>(n_)) {
        throw std::invalid_argument("penalty_from_adjusted: size mismatch");
    }
    const std::vector<double> z = solve_linear_system(adjusted);

    switch (penalty_type) {
        case PenaltyType::Pol: {
            const double mean = std::accumulate(z.begin(), z.end(), 0.0) / static_cast<double>(n_);
            long double phi = 0.0L;
            for (double zi : z) {
                const long double d = static_cast<long double>(zi) - static_cast<long double>(mean);
                phi += d * d;
            }
            return static_cast<double>(phi);
        }
        case PenaltyType::Dis: {
            std::vector<double> sz;
            multiply_system_matrix(z, &sz);  // sz = (I + L) z
            long double phi = 0.0L;
            for (NodeId u = 0; u < n_; ++u) {
                const long double zu = static_cast<long double>(z[u]);
                const long double lu_zu =
                    static_cast<long double>(sz[u]) - static_cast<long double>(z[u]);  // L z
                phi += zu * lu_zu;
            }
            return static_cast<double>(std::max(0.0L, phi));
        }
        case PenaltyType::Int: {
            long double phi = 0.0L;
            for (NodeId u = 0; u < n_; ++u) {
                const long double d =
                    static_cast<long double>(adjusted[u]) - static_cast<long double>(z[u]);
                phi += d * d;
            }
            return static_cast<double>(phi);
        }
        default:
            throw std::runtime_error("Unknown penalty type in penalty_from_adjusted");
    }
}

std::vector<double> PolEstimatorContext::load_opinion_vector_or_throw(
    const std::string& opinion_file,
    NodeCount n) {
    std::ifstream in(opinion_file);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open opinion file: " + opinion_file);
    }

    std::vector<double> values;
    values.reserve(static_cast<std::size_t>(n));

    std::string line;
    while (std::getline(in, line)) {
        const std::string t = trim(line);
        if (t.empty() || t[0] == '#') {
            continue;
        }
        std::size_t pos = 0;
        while (pos < t.size()) {
            while (pos < t.size() && std::isspace(static_cast<unsigned char>(t[pos])) != 0) {
                ++pos;
            }
            if (pos >= t.size()) {
                break;
            }
            std::size_t used = 0;
            const double val = std::stod(t.substr(pos), &used);
            values.push_back(val);
            pos += used;
        }
    }

    if (values.size() != static_cast<std::size_t>(n)) {
        throw std::runtime_error(
            "Opinion file size mismatch: expected " + std::to_string(n) + " values, got " +
            std::to_string(values.size()) + " from " + opinion_file);
    }
    for (double x : values) {
        if (x < 0.0 || x > 1.0 || !std::isfinite(x)) {
            throw std::runtime_error("Opinion values must be finite and in [0,1]");
        }
    }
    return values;
}

void PolEstimatorContext::build_from_graph_and_opinion(
    const Graph& graph,
    const std::vector<double>& opinion,
    double tau,
    double eta,
    LinearSolverBackend linear_solver_backend) {
    if (opinion.size() != static_cast<std::size_t>(n_)) {
        throw std::invalid_argument("opinion size mismatch");
    }
    if (tau < 0.0 || tau > 1.0) {
        throw std::invalid_argument("tau must be in [0,1]");
    }
    if (eta < 0.0) {
        throw std::invalid_argument("eta must be >= 0");
    }

    s_ = opinion;
    delta_s_.assign(static_cast<std::size_t>(n_), 0.0);
    for (NodeId u = 0; u < n_; ++u) {
        const double s = opinion[u];
        if (s >= tau) {
            delta_s_[u] = std::min(eta, 1.0 - s);
        } else {
            delta_s_[u] = -std::min(eta, s);
        }
    }

    // Build sparse CSR for A = I + L, where L is the (undirected) Laplacian induced by raw edges.
    std::vector<std::unordered_map<NodeId, double>> rows(static_cast<std::size_t>(n_));
    for (NodeId i = 0; i < n_; ++i) {
        rows[i][i] = 1.0;
    }
    for (const auto& e : graph.raw_edges()) {
        const NodeId u = e.first;
        const NodeId v = e.second;
        if (u == v) {
            continue;
        }
        rows[u][u] += 1.0;
        rows[v][v] += 1.0;
        rows[u][v] -= 1.0;
        rows[v][u] -= 1.0;
    }

    row_ptr_.assign(static_cast<std::size_t>(n_) + 1U, 0);
    col_idx_.clear();
    values_.clear();
    diag_.assign(static_cast<std::size_t>(n_), 0.0);
    col_idx_.reserve(static_cast<std::size_t>(graph.num_edges()) * 2U + static_cast<std::size_t>(n_));
    values_.reserve(col_idx_.capacity());

    constexpr double kZeroTol = 1e-15;
    for (NodeId i = 0; i < n_; ++i) {
        row_ptr_[i] = col_idx_.size();
        auto it_diag = rows[i].find(i);
        if (it_diag == rows[i].end()) {
            throw std::runtime_error("Failed to build sparse system matrix: missing diagonal");
        }
        diag_[i] = it_diag->second;
        if (diag_[i] <= 1e-12) {
            throw std::runtime_error("Failed to build sparse system matrix: non-positive diagonal");
        }

        std::vector<std::pair<NodeId, double>> entries;
        entries.reserve(rows[i].size());
        for (const auto& kv : rows[i]) {
            if (std::fabs(kv.second) > kZeroTol) {
                entries.emplace_back(kv.first, kv.second);
            }
        }
        std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        for (const auto& kv : entries) {
            col_idx_.push_back(kv.first);
            values_.push_back(kv.second);
        }
    }
    row_ptr_[n_] = col_idx_.size();

    linear_solver_backend_ = linear_solver_backend;

    // Configure iterative solver and bounded cache.
    cg_tol_ = 1e-4;
    const uint32_t five_n = (n_ > std::numeric_limits<uint32_t>::max() / 5U)
        ? std::numeric_limits<uint32_t>::max()
        : (5U * n_);
    cg_max_iter_ = std::max<uint32_t>(500U, std::min<uint32_t>(5000U, five_n));
    max_cached_p_cols_ = (n_ <= 4096U) ? static_cast<std::size_t>(n_) : 512U;
    if (max_cached_p_cols_ == 0) {
        max_cached_p_cols_ = 1;
    }
    m_col_cache_.clear();
    m_col_lru_.clear();
    m_col_cache_.reserve(std::min(max_cached_p_cols_, static_cast<std::size_t>(n_)));

    if (linear_solver_backend_ == LinearSolverBackend::RcholPcg) {
        build_rchol_preconditioner();
    } else {
        rchol_row_ptr_.clear();
        rchol_col_idx_.clear();
        rchol_values_.clear();
        rchol_diag_.clear();
        rchol_t_row_ptr_.clear();
        rchol_t_col_idx_.clear();
        rchol_t_values_.clear();
        rchol_t_diag_.clear();
    }

    const std::vector<double> z = solve_linear_system(opinion);   // z = A s
    const std::vector<double> z2 = solve_linear_system(z);        // z2 = A^2 s
    const double mean_z = std::accumulate(z.begin(), z.end(), 0.0) / static_cast<double>(n_);

    w_pol_.assign(static_cast<std::size_t>(n_), 0.0);
    w_dis_.assign(static_cast<std::size_t>(n_), 0.0);
    w_int_.assign(static_cast<std::size_t>(n_), 0.0);
    for (NodeId u = 0; u < n_; ++u) {
        const double q_pol = z2[u] - mean_z;                  // (A^2 - J) s
        const double q_dis = z[u] - z2[u];                    // (A - A^2) s
        const double q_int = s_[u] - 2.0 * z[u] + z2[u];      // (I - 2A + A^2) s
        w_pol_[u] = 2.0 * delta_s_[u] * q_pol;
        w_dis_[u] = 2.0 * delta_s_[u] * q_dis;
        w_int_[u] = 2.0 * delta_s_[u] * q_int;
    }
}

void PolEstimatorContext::multiply_system_matrix(const std::vector<double>& x, std::vector<double>* y) const {
    if (x.size() != static_cast<std::size_t>(n_)) {
        throw std::invalid_argument("multiply_system_matrix: x size mismatch");
    }
    y->assign(static_cast<std::size_t>(n_), 0.0);
    for (NodeId i = 0; i < n_; ++i) {
        double acc = 0.0;
        for (Index p = row_ptr_[i]; p < row_ptr_[i + 1U]; ++p) {
            acc += values_[p] * x[col_idx_[p]];
        }
        (*y)[i] = acc;
    }
}

std::vector<double> PolEstimatorContext::solve_linear_system(const std::vector<double>& b) const {
    switch (linear_solver_backend_) {
        case LinearSolverBackend::JacobiPcg:
            return solve_linear_system_jacobi_pcg(b);
        case LinearSolverBackend::RcholPcg:
            return solve_linear_system_rchol_pcg(b);
        default:
            throw std::runtime_error("solve_linear_system: unknown linear solver backend");
    }
}

std::vector<double> PolEstimatorContext::solve_linear_system_jacobi_pcg(const std::vector<double>& b) const {
    if (b.size() != static_cast<std::size_t>(n_)) {
        throw std::invalid_argument("solve_linear_system_jacobi_pcg: rhs size mismatch");
    }
    if (n_ == 0) {
        return {};
    }

    std::vector<double> x(static_cast<std::size_t>(n_), 0.0);
    std::vector<double> r = b;  // x0 = 0 => r0 = b
    std::vector<double> z(static_cast<std::size_t>(n_), 0.0);
    std::vector<double> p(static_cast<std::size_t>(n_), 0.0);
    std::vector<double> ap(static_cast<std::size_t>(n_), 0.0);

    const long double norm_b = std::sqrt(l2_norm_sq(b));
    if (norm_b == 0.0L) {
        return x;
    }

    for (NodeId i = 0; i < n_; ++i) {
        z[i] = r[i] / diag_[i];
        p[i] = z[i];
    }
    long double rz_old = dot_prod(r, z);
    if (!(rz_old > 0.0L)) {
        throw std::runtime_error("solve_linear_system_jacobi_pcg: non-positive initial residual");
    }

    const long double target = cg_tol_ * std::max(1.0L, norm_b);
    long double res_norm = std::sqrt(l2_norm_sq(r));
    if (res_norm <= target) {
        return x;
    }

    for (uint32_t iter = 0; iter < cg_max_iter_; ++iter) {
        multiply_system_matrix(p, &ap);
        const long double p_ap = dot_prod(p, ap);
        if (std::fabs(static_cast<double>(p_ap)) <= 1e-30) {
            break;
        }

        const long double alpha = rz_old / p_ap;
        for (NodeId i = 0; i < n_; ++i) {
            x[i] += static_cast<double>(alpha * static_cast<long double>(p[i]));
            r[i] -= static_cast<double>(alpha * static_cast<long double>(ap[i]));
        }

        res_norm = std::sqrt(l2_norm_sq(r));
        if (res_norm <= target) {
            return x;
        }

        for (NodeId i = 0; i < n_; ++i) {
            z[i] = r[i] / diag_[i];
        }
        const long double rz_new = dot_prod(r, z);
        if (!(rz_new > 0.0L)) {
            break;
        }
        const long double beta = rz_new / rz_old;
        for (NodeId i = 0; i < n_; ++i) {
            p[i] = z[i] + static_cast<double>(beta * static_cast<long double>(p[i]));
        }
        rz_old = rz_new;
    }

    throw std::runtime_error(
        "solve_linear_system_jacobi_pcg: CG did not converge (residual=" +
        std::to_string(static_cast<double>(res_norm)) +
        ", target=" + std::to_string(static_cast<double>(target)) +
        ", max_iter=" + std::to_string(cg_max_iter_) + ")");
}

std::vector<double> PolEstimatorContext::solve_linear_system_rchol_pcg(const std::vector<double>& b) const {
    if (b.size() != static_cast<std::size_t>(n_)) {
        throw std::invalid_argument("solve_linear_system_rchol_pcg: rhs size mismatch");
    }
    if (n_ == 0) {
        return {};
    }
    if (rchol_row_ptr_.empty() || rchol_t_row_ptr_.empty()) {
        throw std::runtime_error("solve_linear_system_rchol_pcg: missing rchol preconditioner");
    }

    std::vector<double> x(static_cast<std::size_t>(n_), 0.0);
    std::vector<double> r = b;
    std::vector<double> z(static_cast<std::size_t>(n_), 0.0);
    std::vector<double> p(static_cast<std::size_t>(n_), 0.0);
    std::vector<double> ap(static_cast<std::size_t>(n_), 0.0);
    std::vector<double> lower_solve(static_cast<std::size_t>(n_), 0.0);

    const long double norm_b = std::sqrt(l2_norm_sq(b));
    if (norm_b == 0.0L) {
        return x;
    }

    apply_rchol_preconditioner(r, &lower_solve, &z);
    p = z;
    long double rz_old = dot_prod(r, z);
    if (!(rz_old > 0.0L)) {
        throw std::runtime_error("solve_linear_system_rchol_pcg: non-positive initial residual");
    }

    const long double target = cg_tol_ * std::max(1.0L, norm_b);
    long double res_norm = std::sqrt(l2_norm_sq(r));
    if (res_norm <= target) {
        return x;
    }

    for (uint32_t iter = 0; iter < cg_max_iter_; ++iter) {
        multiply_system_matrix(p, &ap);
        const long double p_ap = dot_prod(p, ap);
        if (std::fabs(static_cast<double>(p_ap)) <= 1e-30) {
            break;
        }

        const long double alpha = rz_old / p_ap;
        for (NodeId i = 0; i < n_; ++i) {
            x[i] += static_cast<double>(alpha * static_cast<long double>(p[i]));
            r[i] -= static_cast<double>(alpha * static_cast<long double>(ap[i]));
        }

        res_norm = std::sqrt(l2_norm_sq(r));
        if (res_norm <= target) {
            return x;
        }

        apply_rchol_preconditioner(r, &lower_solve, &z);
        const long double rz_new = dot_prod(r, z);
        if (!(rz_new > 0.0L)) {
            break;
        }
        const long double beta = rz_new / rz_old;
        for (NodeId i = 0; i < n_; ++i) {
            p[i] = z[i] + static_cast<double>(beta * static_cast<long double>(p[i]));
        }
        rz_old = rz_new;
    }

    throw std::runtime_error(
        "solve_linear_system_rchol_pcg: CG did not converge (residual=" +
        std::to_string(static_cast<double>(res_norm)) +
        ", target=" + std::to_string(static_cast<double>(target)) +
        ", max_iter=" + std::to_string(cg_max_iter_) + ")");
}

void PolEstimatorContext::build_rchol_preconditioner() {
    std::vector<std::size_t> row_ptr(static_cast<std::size_t>(n_) + 1U, 0);
    std::vector<std::size_t> col_idx(values_.size(), 0);
    for (NodeId i = 0; i < n_; ++i) {
        row_ptr[i] = row_ptr_[i];
    }
    row_ptr[n_] = row_ptr_[n_];
    for (Index p = 0; p < col_idx_.size(); ++p) {
        col_idx[p] = static_cast<std::size_t>(col_idx_[p]);
    }

    SparseCSR a_csr(row_ptr, col_idx, values_);
    SparseCSR g_csr;

    {
        ScopedAffinityRestore affinity_restore;
        ScopedSilenceCout silence_stdout;
        rchol(a_csr, g_csr);
    }
    // rchol() allocates output buffers but does not mark ownership on SparseCSR.
    // Marking it here avoids leaking factor memory when g_csr goes out of scope.
    g_csr.ownMemory = true;

    if (g_csr.N != static_cast<std::size_t>(n_)) {
        throw std::runtime_error("build_rchol_preconditioner: factor size mismatch");
    }

    const std::size_t nnz = g_csr.rowPtr[g_csr.N];
    rchol_row_ptr_.assign(g_csr.rowPtr, g_csr.rowPtr + g_csr.N + 1U);
    rchol_col_idx_.assign(nnz, 0);
    rchol_values_.assign(g_csr.val, g_csr.val + nnz);
    for (std::size_t p = 0; p < nnz; ++p) {
        if (g_csr.colIdx[p] > static_cast<std::size_t>(std::numeric_limits<NodeId>::max())) {
            throw std::runtime_error("build_rchol_preconditioner: column index overflow");
        }
        rchol_col_idx_[p] = static_cast<NodeId>(g_csr.colIdx[p]);
    }

    rchol_diag_.assign(static_cast<std::size_t>(n_), 0.0);
    for (NodeId i = 0; i < n_; ++i) {
        bool found_diag = false;
        for (Index p = rchol_row_ptr_[i]; p < rchol_row_ptr_[i + 1U]; ++p) {
            if (rchol_col_idx_[p] == i) {
                rchol_diag_[i] = rchol_values_[p];
                found_diag = true;
                break;
            }
        }
        if (!found_diag || std::fabs(rchol_diag_[i]) <= 1e-30) {
            throw std::runtime_error("build_rchol_preconditioner: missing/zero diagonal");
        }
    }

    build_csr_transpose(
        n_,
        rchol_row_ptr_,
        rchol_col_idx_,
        rchol_values_,
        &rchol_t_row_ptr_,
        &rchol_t_col_idx_,
        &rchol_t_values_);

    rchol_t_diag_.assign(static_cast<std::size_t>(n_), 0.0);
    for (NodeId i = 0; i < n_; ++i) {
        bool found_diag = false;
        for (Index p = rchol_t_row_ptr_[i]; p < rchol_t_row_ptr_[i + 1U]; ++p) {
            if (rchol_t_col_idx_[p] == i) {
                rchol_t_diag_[i] = rchol_t_values_[p];
                found_diag = true;
                break;
            }
        }
        if (!found_diag || std::fabs(rchol_t_diag_[i]) <= 1e-30) {
            throw std::runtime_error("build_rchol_preconditioner: transpose missing/zero diagonal");
        }
    }
}

void PolEstimatorContext::apply_rchol_preconditioner(
    const std::vector<double>& rhs,
    std::vector<double>* lower_solve,
    std::vector<double>* out) const {
    if (rhs.size() != static_cast<std::size_t>(n_)) {
        throw std::invalid_argument("apply_rchol_preconditioner: rhs size mismatch");
    }
    triangular_solve_lower_csr(
        n_,
        rchol_t_row_ptr_,
        rchol_t_col_idx_,
        rchol_t_values_,
        rchol_t_diag_,
        rhs,
        lower_solve);
    triangular_solve_upper_csr(
        n_,
        rchol_row_ptr_,
        rchol_col_idx_,
        rchol_values_,
        rchol_diag_,
        *lower_solve,
        out);
}

const std::vector<double>& PolEstimatorContext::select_w_vector(PenaltyType penalty_type) const {
    switch (penalty_type) {
        case PenaltyType::Pol:
            return w_pol_;
        case PenaltyType::Dis:
            return w_dis_;
        case PenaltyType::Int:
            return w_int_;
        default:
            throw std::runtime_error("Unknown penalty type in select_w_vector");
    }
}

uint64_t PolEstimatorContext::pack_cache_key(PenaltyType penalty_type, NodeId v) {
    const uint64_t type_tag =
        static_cast<uint64_t>(static_cast<uint32_t>(penalty_type));
    return (type_tag << 32U) | static_cast<uint64_t>(v);
}

const std::vector<double>& PolEstimatorContext::compute_m_column(
    PenaltyType penalty_type,
    NodeId v) {
    const uint64_t key = pack_cache_key(penalty_type, v);
    auto it = m_col_cache_.find(key);
    if (it != m_col_cache_.end()) {
        m_col_lru_.erase(it->second.lru_it);
        m_col_lru_.push_front(key);
        it->second.lru_it = m_col_lru_.begin();
        return it->second.column;
    }

    std::vector<double> e(static_cast<std::size_t>(n_), 0.0);
    e[v] = 1.0;
    const std::vector<double> a = solve_linear_system(e);   // A e_v
    const std::vector<double> a2 = solve_linear_system(a);  // A^2 e_v

    std::vector<double> col(static_cast<std::size_t>(n_), 0.0);
    switch (penalty_type) {
        case PenaltyType::Pol: {
            const double mean_a = std::accumulate(a.begin(), a.end(), 0.0) / static_cast<double>(n_);
            for (NodeId u = 0; u < n_; ++u) {
                col[u] = a2[u] - mean_a;  // (A^2 - J)e_v
            }
            break;
        }
        case PenaltyType::Dis: {
            for (NodeId u = 0; u < n_; ++u) {
                col[u] = a[u] - a2[u];  // (A - A^2)e_v
            }
            break;
        }
        case PenaltyType::Int: {
            for (NodeId u = 0; u < n_; ++u) {
                const double eye = (u == v) ? 1.0 : 0.0;
                col[u] = eye - 2.0 * a[u] + a2[u];  // (I - 2A + A^2)e_v
            }
            break;
        }
        default:
            throw std::runtime_error("Unknown penalty type in compute_m_column");
    }

    if (m_col_cache_.size() >= max_cached_p_cols_) {
        const uint64_t evict_key = m_col_lru_.back();
        m_col_lru_.pop_back();
        m_col_cache_.erase(evict_key);
    }
    m_col_lru_.push_front(key);
    auto ins = m_col_cache_.emplace(key, CachedMColumn{std::move(col), m_col_lru_.begin()});
    return ins.first->second.column;
}

}  // namespace orim
