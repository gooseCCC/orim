#include "orim/objective_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace orim {

namespace {

struct HitStatus {
    bool before = false;
    bool after = false;
};

HitStatus compute_hit_before_after(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const RRSet& rr) {
    HitStatus hs{};
    for (NodeId x : rr) {
        if (in_seed[x]) {
            hs.before = true;
            if (x != u_out) {
                hs.after = true;
            }
        }
        if (x == v_in) {
            hs.after = true;
        }
        if (hs.before && hs.after) {
            break;
        }
    }
    return hs;
}

double sigma_sample_gain(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const RRSet& rr,
    NodeCount n) {
    const HitStatus hs = compute_hit_before_after(in_seed, u_out, v_in, rr);
    const int diff = static_cast<int>(hs.after) - static_cast<int>(hs.before);
    return static_cast<double>(n) * static_cast<double>(diff);
}

double phi_sample_gain(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const PairRRSet& pair_rr,
    NodeCount n) {
    const HitStatus a = compute_hit_before_after(in_seed, u_out, v_in, pair_rr.rr_u);
    const HitStatus b = compute_hit_before_after(in_seed, u_out, v_in, pair_rr.rr_v);
    const double before_u = a.before ? 1.0 : 0.0;
    const double after_u = a.after ? 1.0 : 0.0;
    const double before_uv = (a.before && b.before) ? 1.0 : 0.0;
    const double after_uv = (a.after && b.after) ? 1.0 : 0.0;

    const double omega_before = before_u * pair_rr.w_u + before_uv * pair_rr.n_m_uv;
    const double omega_after = after_u * pair_rr.w_u + after_uv * pair_rr.n_m_uv;
    return static_cast<double>(n) * (omega_after - omega_before);
}

double phi_linear_sample_gain(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const WeightedRRSet& weighted_rr,
    NodeCount n) {
    const HitStatus hs = compute_hit_before_after(in_seed, u_out, v_in, weighted_rr.rr);
    const int diff = static_cast<int>(hs.after) - static_cast<int>(hs.before);
    return static_cast<double>(n) * weighted_rr.weight * static_cast<double>(diff);
}

MeanVariance mean_variance_from_counted_samples(double sum, double sum_sq, std::size_t count) {
    if (count == 0) {
        return MeanVariance{0.0, 0.0};
    }
    const double n = static_cast<double>(count);
    const double mean = sum / n;
    if (count == 1) {
        return MeanVariance{mean, 0.0};
    }
    const double raw = (sum_sq - n * mean * mean) / static_cast<double>(count - 1);
    return MeanVariance{mean, std::max(0.0, raw)};
}

}  // namespace

SigmaActionIndex::SigmaActionIndex(
    const std::vector<RRSet>& rr_pool,
    NodeCount n,
    const std::vector<uint8_t>& in_seed)
    : rr_pool_(rr_pool), n_(n) {
    if (in_seed.size() != static_cast<std::size_t>(n_)) {
        throw std::invalid_argument("SigmaActionIndex: in_seed size mismatch");
    }

    node_to_rr_.assign(static_cast<std::size_t>(n_), {});
    hit_count_.assign(rr_pool_.size(), 0);
    for (Index rid = 0; rid < rr_pool_.size(); ++rid) {
        for (NodeId x : rr_pool_[rid]) {
            if (x >= n_) {
                throw std::out_of_range("SigmaActionIndex: RR node out of range");
            }
            node_to_rr_[x].push_back(rid);
            if (in_seed[x]) {
                ++hit_count_[rid];
            }
        }
    }
    mark_.assign(rr_pool_.size(), 0);
    touched_.reserve(rr_pool_.size());
}

MeanVariance SigmaActionIndex::gain_impl(NodeId u_out, NodeId v_in, bool need_variance) const {
    if (u_out >= n_ || v_in >= n_) {
        throw std::out_of_range("SigmaActionIndex::gain_impl: node out of range");
    }
    if (rr_pool_.empty()) {
        return MeanVariance{0.0, 0.0};
    }

    touched_.clear();
    for (Index rid : node_to_rr_[u_out]) {
        if (mark_[rid] == 0) {
            touched_.push_back(rid);
        }
        mark_[rid] = static_cast<uint8_t>(mark_[rid] | 0x1U);
    }
    for (Index rid : node_to_rr_[v_in]) {
        if (mark_[rid] == 0) {
            touched_.push_back(rid);
        }
        mark_[rid] = static_cast<uint8_t>(mark_[rid] | 0x2U);
    }

    uint64_t num_pos = 0;
    uint64_t num_neg = 0;
    for (Index rid : touched_) {
        const uint8_t m = mark_[rid];
        if (m == 0x1U && hit_count_[rid] == 1U) {
            ++num_neg;
        } else if (m == 0x2U && hit_count_[rid] == 0U) {
            ++num_pos;
        }
        mark_[rid] = 0;
    }

    const long double N = static_cast<long double>(rr_pool_.size());
    const long double scale = static_cast<long double>(n_);
    const long double sum =
        scale * (static_cast<long double>(num_pos) - static_cast<long double>(num_neg));
    const long double mean = sum / N;

    if (!need_variance || rr_pool_.size() <= 1) {
        return MeanVariance{static_cast<double>(mean), 0.0};
    }

    const long double sum_sq = scale * scale *
        (static_cast<long double>(num_pos) + static_cast<long double>(num_neg));
    const long double raw = (sum_sq - N * mean * mean) / (N - 1.0L);
    const long double var = std::max(0.0L, raw);
    return MeanVariance{static_cast<double>(mean), static_cast<double>(var)};
}

double SigmaActionIndex::gain_mean(NodeId u_out, NodeId v_in) const {
    return gain_impl(u_out, v_in, false).mean;
}

MeanVariance SigmaActionIndex::gain_mean_variance(NodeId u_out, NodeId v_in) const {
    return gain_impl(u_out, v_in, true);
}

void SigmaActionIndex::apply_swap(NodeId u_out, NodeId v_in) {
    if (u_out >= n_ || v_in >= n_) {
        throw std::out_of_range("SigmaActionIndex::apply_swap: node out of range");
    }
    for (Index rid : node_to_rr_[u_out]) {
        if (hit_count_[rid] == 0) {
            throw std::logic_error("SigmaActionIndex::apply_swap: invalid hit_count underflow");
        }
        --hit_count_[rid];
    }
    for (Index rid : node_to_rr_[v_in]) {
        ++hit_count_[rid];
    }
}

PairActionIndex::PairActionIndex(
    PenaltyType penalty_type,
    const std::vector<PairRRSet>& pair_rr_pool,
    NodeCount n,
    const std::vector<uint8_t>& in_seed)
    : penalty_type_(penalty_type), pair_rr_pool_(pair_rr_pool), n_(n) {
    if (in_seed.size() != static_cast<std::size_t>(n_)) {
        throw std::invalid_argument("PairActionIndex: in_seed size mismatch");
    }

    node_to_pair_u_.assign(static_cast<std::size_t>(n_), {});
    node_to_pair_v_.assign(static_cast<std::size_t>(n_), {});
    hit_u_.assign(pair_rr_pool_.size(), 0);
    hit_v_.assign(pair_rr_pool_.size(), 0);

    for (Index pid = 0; pid < pair_rr_pool_.size(); ++pid) {
        for (NodeId x : pair_rr_pool_[pid].rr_u) {
            if (x >= n_) {
                throw std::out_of_range("PairActionIndex: rr_u node out of range");
            }
            node_to_pair_u_[x].push_back(pid);
            if (in_seed[x]) {
                ++hit_u_[pid];
            }
        }
        for (NodeId x : pair_rr_pool_[pid].rr_v) {
            if (x >= n_) {
                throw std::out_of_range("PairActionIndex: rr_v node out of range");
            }
            node_to_pair_v_[x].push_back(pid);
            if (in_seed[x]) {
                ++hit_v_[pid];
            }
        }
    }

    mask_.assign(pair_rr_pool_.size(), 0);
    touched_.reserve(pair_rr_pool_.size());
}

MeanVariance PairActionIndex::gain_impl(NodeId u_out, NodeId v_in, bool need_variance) const {
    if (u_out >= n_ || v_in >= n_) {
        throw std::out_of_range("PairActionIndex::gain_impl: node out of range");
    }
    if (pair_rr_pool_.empty()) {
        return MeanVariance{0.0, 0.0};
    }

    touched_.clear();
    auto add_mask = [this](const std::vector<Index>& ids, uint8_t bit) {
        for (Index pid : ids) {
            if (mask_[pid] == 0) {
                touched_.push_back(pid);
            }
            mask_[pid] = static_cast<uint8_t>(mask_[pid] | bit);
        }
    };
    add_mask(node_to_pair_u_[u_out], 0x1U);
    add_mask(node_to_pair_v_[u_out], 0x2U);
    add_mask(node_to_pair_u_[v_in], 0x4U);
    add_mask(node_to_pair_v_[v_in], 0x8U);

    long double sum = 0.0L;
    long double sum_sq = 0.0L;
    for (Index pid : touched_) {
        const uint8_t bits = mask_[pid];
        mask_[pid] = 0;

        const uint32_t hu = hit_u_[pid];
        const uint32_t hv = hit_v_[pid];
        const uint32_t hu_after = hu - ((bits & 0x1U) ? 1U : 0U) + ((bits & 0x4U) ? 1U : 0U);
        const uint32_t hv_after = hv - ((bits & 0x2U) ? 1U : 0U) + ((bits & 0x8U) ? 1U : 0U);

        const bool before_u = hu > 0U;
        const bool before_v = hv > 0U;
        const bool after_u = hu_after > 0U;
        const bool after_v = hv_after > 0U;
        const bool before_uv = before_u && before_v;
        const bool after_uv = after_u && after_v;

        const PairRRSet& prr = pair_rr_pool_[pid];
        const double delta_omega =
            static_cast<double>(static_cast<int>(after_u) - static_cast<int>(before_u)) * prr.w_u +
            static_cast<double>(static_cast<int>(after_uv) - static_cast<int>(before_uv)) *
                prr.n_m_uv;
        const long double y = static_cast<long double>(n_) * static_cast<long double>(delta_omega);
        sum += y;
        if (need_variance) {
            sum_sq += y * y;
        }
    }

    const long double N = static_cast<long double>(pair_rr_pool_.size());
    const long double mean = sum / N;
    if (!need_variance || pair_rr_pool_.size() <= 1) {
        return MeanVariance{static_cast<double>(mean), 0.0};
    }

    const long double raw = (sum_sq - N * mean * mean) / (N - 1.0L);
    const long double var = std::max(0.0L, raw);
    return MeanVariance{static_cast<double>(mean), static_cast<double>(var)};
}

double PairActionIndex::gain_mean(NodeId u_out, NodeId v_in) const {
    return gain_impl(u_out, v_in, false).mean;
}

MeanVariance PairActionIndex::gain_mean_variance(NodeId u_out, NodeId v_in) const {
    return gain_impl(u_out, v_in, true);
}

void PairActionIndex::apply_swap(NodeId u_out, NodeId v_in) {
    if (u_out >= n_ || v_in >= n_) {
        throw std::out_of_range("PairActionIndex::apply_swap: node out of range");
    }

    for (Index pid : node_to_pair_u_[u_out]) {
        if (hit_u_[pid] == 0U) {
            throw std::logic_error("PairActionIndex::apply_swap: invalid hit_u underflow");
        }
        --hit_u_[pid];
    }
    for (Index pid : node_to_pair_v_[u_out]) {
        if (hit_v_[pid] == 0U) {
            throw std::logic_error("PairActionIndex::apply_swap: invalid hit_v underflow");
        }
        --hit_v_[pid];
    }
    for (Index pid : node_to_pair_u_[v_in]) {
        ++hit_u_[pid];
    }
    for (Index pid : node_to_pair_v_[v_in]) {
        ++hit_v_[pid];
    }
}

WeightedRRActionIndex::WeightedRRActionIndex(
    const std::vector<WeightedRRSet>& weighted_rr_pool,
    NodeCount n,
    const std::vector<uint8_t>& in_seed)
    : weighted_rr_pool_(weighted_rr_pool), n_(n) {
    if (in_seed.size() != static_cast<std::size_t>(n_)) {
        throw std::invalid_argument("WeightedRRActionIndex: in_seed size mismatch");
    }

    node_to_rr_.assign(static_cast<std::size_t>(n_), {});
    hit_count_.assign(weighted_rr_pool_.size(), 0);
    for (Index rid = 0; rid < weighted_rr_pool_.size(); ++rid) {
        if (!std::isfinite(weighted_rr_pool_[rid].weight)) {
            throw std::invalid_argument("WeightedRRActionIndex: non-finite sample weight");
        }
        for (NodeId x : weighted_rr_pool_[rid].rr) {
            if (x >= n_) {
                throw std::out_of_range("WeightedRRActionIndex: RR node out of range");
            }
            node_to_rr_[x].push_back(rid);
            if (in_seed[x]) {
                ++hit_count_[rid];
            }
        }
    }
    mark_.assign(weighted_rr_pool_.size(), 0);
    touched_.reserve(weighted_rr_pool_.size());
}

MeanVariance WeightedRRActionIndex::gain_impl(
    NodeId u_out,
    NodeId v_in,
    bool need_variance) const {
    if (u_out >= n_ || v_in >= n_) {
        throw std::out_of_range("WeightedRRActionIndex::gain_impl: node out of range");
    }
    if (weighted_rr_pool_.empty()) {
        return MeanVariance{0.0, 0.0};
    }

    touched_.clear();
    for (Index rid : node_to_rr_[u_out]) {
        if (mark_[rid] == 0) {
            touched_.push_back(rid);
        }
        mark_[rid] = static_cast<uint8_t>(mark_[rid] | 0x1U);
    }
    for (Index rid : node_to_rr_[v_in]) {
        if (mark_[rid] == 0) {
            touched_.push_back(rid);
        }
        mark_[rid] = static_cast<uint8_t>(mark_[rid] | 0x2U);
    }

    long double sum = 0.0L;
    long double sum_sq = 0.0L;
    for (Index rid : touched_) {
        const uint8_t bits = mark_[rid];
        mark_[rid] = 0;

        int diff = 0;
        if (bits == 0x1U && hit_count_[rid] == 1U) {
            diff = -1;
        } else if (bits == 0x2U && hit_count_[rid] == 0U) {
            diff = 1;
        }
        if (diff == 0) {
            continue;
        }
        const long double y = static_cast<long double>(n_) *
            static_cast<long double>(weighted_rr_pool_[rid].weight) *
            static_cast<long double>(diff);
        sum += y;
        if (need_variance) {
            sum_sq += y * y;
        }
    }

    const long double N = static_cast<long double>(weighted_rr_pool_.size());
    const long double mean = sum / N;
    if (!need_variance || weighted_rr_pool_.size() <= 1) {
        return MeanVariance{static_cast<double>(mean), 0.0};
    }
    const long double raw = (sum_sq - N * mean * mean) / (N - 1.0L);
    return MeanVariance{
        static_cast<double>(mean),
        static_cast<double>(std::max(0.0L, raw))};
}

double WeightedRRActionIndex::gain_mean(NodeId u_out, NodeId v_in) const {
    return gain_impl(u_out, v_in, false).mean;
}

MeanVariance WeightedRRActionIndex::gain_mean_variance(NodeId u_out, NodeId v_in) const {
    return gain_impl(u_out, v_in, true);
}

void WeightedRRActionIndex::apply_swap(NodeId u_out, NodeId v_in) {
    if (u_out >= n_ || v_in >= n_) {
        throw std::out_of_range("WeightedRRActionIndex::apply_swap: node out of range");
    }
    for (Index rid : node_to_rr_[u_out]) {
        if (hit_count_[rid] == 0U) {
            throw std::logic_error("WeightedRRActionIndex::apply_swap: invalid hit_count underflow");
        }
        --hit_count_[rid];
    }
    for (Index rid : node_to_rr_[v_in]) {
        ++hit_count_[rid];
    }
}

double estimate_gain_sigma(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<RRSet>& rr_pool,
    NodeCount n) {
    if (rr_pool.empty()) {
        return 0.0;
    }
    double sum = 0.0;
    for (const RRSet& rr : rr_pool) {
        sum += sigma_sample_gain(in_seed, u_out, v_in, rr, n);
    }
    return sum / static_cast<double>(rr_pool.size());
}

MeanVariance estimate_gain_sigma_mean_variance(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<RRSet>& rr_pool,
    NodeCount n) {
    if (rr_pool.empty()) {
        return MeanVariance{0.0, 0.0};
    }
    double sum = 0.0;
    double sum_sq = 0.0;
    for (const RRSet& rr : rr_pool) {
        const double y = sigma_sample_gain(in_seed, u_out, v_in, rr, n);
        sum += y;
        sum_sq += y * y;
    }
    return mean_variance_from_counted_samples(sum, sum_sq, rr_pool.size());
}

double estimate_gain_phi(
    PenaltyType penalty_type,
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<PairRRSet>& pair_rr_pool,
    NodeCount n) {
    if (pair_rr_pool.empty()) {
        return 0.0;
    }
    (void)penalty_type;  // sample weights are precomputed based on selected penalty type
    double sum = 0.0;
    for (const PairRRSet& prr : pair_rr_pool) {
        sum += phi_sample_gain(in_seed, u_out, v_in, prr, n);
    }
    return sum / static_cast<double>(pair_rr_pool.size());
}

MeanVariance estimate_gain_phi_mean_variance(
    PenaltyType penalty_type,
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<PairRRSet>& pair_rr_pool,
    NodeCount n) {
    if (pair_rr_pool.empty()) {
        return MeanVariance{0.0, 0.0};
    }
    (void)penalty_type;  // sample weights are precomputed based on selected penalty type
    double sum = 0.0;
    double sum_sq = 0.0;
    for (const PairRRSet& prr : pair_rr_pool) {
        const double y = phi_sample_gain(in_seed, u_out, v_in, prr, n);
        sum += y;
        sum_sq += y * y;
    }
    return mean_variance_from_counted_samples(sum, sum_sq, pair_rr_pool.size());
}

double estimate_gain_phi_linear(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<WeightedRRSet>& weighted_rr_pool,
    NodeCount n) {
    if (weighted_rr_pool.empty()) {
        return 0.0;
    }
    double sum = 0.0;
    for (const WeightedRRSet& sample : weighted_rr_pool) {
        sum += phi_linear_sample_gain(in_seed, u_out, v_in, sample, n);
    }
    return sum / static_cast<double>(weighted_rr_pool.size());
}

MeanVariance estimate_gain_phi_linear_mean_variance(
    const std::vector<uint8_t>& in_seed,
    NodeId u_out,
    NodeId v_in,
    const std::vector<WeightedRRSet>& weighted_rr_pool,
    NodeCount n) {
    if (weighted_rr_pool.empty()) {
        return MeanVariance{0.0, 0.0};
    }
    double sum = 0.0;
    double sum_sq = 0.0;
    for (const WeightedRRSet& sample : weighted_rr_pool) {
        const double y = phi_linear_sample_gain(in_seed, u_out, v_in, sample, n);
        sum += y;
        sum_sq += y * y;
    }
    return mean_variance_from_counted_samples(sum, sum_sq, weighted_rr_pool.size());
}

}  // namespace orim
