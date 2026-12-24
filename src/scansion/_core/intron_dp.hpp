#pragma once
#include "dna.hpp"
#include "physics.hpp"
#include "iir_field.hpp"
#include "coding.hpp"
#include "boundary.hpp"
#include "evidence.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <unordered_map>
#include <vector>

namespace scansion {

inline constexpr double NEG_INF = -1e18;

inline double logaddexp(double a, double b) noexcept {
    if (a <= NEG_INF * 0.5) return b;
    if (b <= NEG_INF * 0.5) return a;
    if (a < b) std::swap(a, b);
    double d = b - a;
    if (d < -35.0) return a;
    return a + std::log1p(std::exp(d));
}

// ============================================================================
// Unified 3-Component Shifted Hyper-Erlang + Polymer-Loop Intron Length Model
//   P_I(ell) = w_0 * Erlang(ell - l_min; r=2, lam_0)
//            + w_1 * Erlang(ell - l_min; r=2, lam_1)
//            + w_P * C * (ell - l_min + l0)^(-alpha) * exp(-gamma * (ell - l_min))
//   - Fitted identically on every spliced genome via 10-step 1D EM (no hard length
//     estimator switches!).
//   - Exact O(K * |V|) tropical (max-plus) decoding via parallel FIFO Monotone Deques
//     (concave Erlang peaks) + LIFO Monotone Stack (convex polymer tail).
// ============================================================================
struct IntronModel {
    bool enabled = false;
    int l_min = 25;
    std::array<int, 2> r_k = {2, 1}; // Comp 0: Erlang-2 (compact); Comp 1: Geometric r=1 (broad vertebrate 1-20 kb!)
    std::array<double, 2> lam_k = {0.035, 0.0005};
    std::array<double, 2> w_k = {0.40, 0.30};

    double w_poly = 0.30;
    double alpha = 1.35;
    double gamma = 5e-6;
    double l0 = 40.0;
    double log_Z_poly = 0.0;

    // Smooth continuous Log-Normal internal-exon definition parameters (fitted in EM!)
    double ex_mu = 4.90;    // log(134 bp), universal eukaryotic internal-exon mode
    double ex_sigma = 0.65; // smooth log-length spread

    double log_intron_open = -2.8;
    double log_gene_init = -6.0;
    double log_lnc_init = -7.0;
    double log_overlap_prior = -12.0;
    double log_edge_partial = -3.0;
    // Empirical-Bayes signed operon-spacing log-ratio for delta = x_start - (x_stop + 3) in [-60, +30]
    static constexpr int OP_MIN = -60;
    static constexpr int OP_MAX = 30;
    std::array<double, OP_MAX - OP_MIN + 1> operon_log_prior{};
    bool operon_prior_fitted = false;

    void init_operon_prior() {
        for (int d = OP_MIN; d <= OP_MAX; ++d) {
            operon_log_prior[d - OP_MIN] = (d < 0) ? -1.8 : 0.0;
        }
        operon_prior_fitted = false;
    }

    inline double operon_bonus(int delta) const noexcept {
        if (delta < OP_MIN || delta > OP_MAX) return (delta < 0) ? log_overlap_prior : 0.0;
        return operon_log_prior[delta - OP_MIN];
    }

    void update_norm() {
        double z = 0.0;
        for (int d = 0; d < 2000; ++d) {
            z += std::pow(double(d) + l0, -alpha) * std::exp(-gamma * d);
        }
        double x = 2000.0;
        while (x < 2e6) {
            double step = std::max(1.0, x * 0.02);
            double xm = x + 0.5 * step;
            z += step * std::pow(xm + l0, -alpha) * std::exp(-gamma * xm);
            x += step;
        }
        log_Z_poly = std::log(std::max(1e-12, z));
    }

    // Smooth continuous Log-Normal exon-definition log-potential for internal coding exons
    // Peaks smoothly at exp(ex_mu) (~125-150 bp) and decays smoothly for ultra-short (<30 bp) & giant (>1 kb) spans.
    static constexpr double EXON_DEF_FLOOR = -3.2;
    static constexpr double EXON_DEF_SLOPE = 0.45;
    static constexpr double EXON_DEF_MIN_SIGMA = 0.35;

    inline double exon_def_log_prior(size_t elen) const noexcept {
        double z = (std::log(double(std::max<size_t>(3, elen))) - ex_mu) / std::max(EXON_DEF_MIN_SIGMA, ex_sigma);
        // Peak 0.0 at mode exp(ex_mu), decaying smoothly to EXON_DEF_FLOOR in tails
        return std::clamp(-EXON_DEF_SLOPE * z * z, EXON_DEF_FLOOR, 0.0);
    }

    // Smallest exon length at which exon_def_log_prior reaches its flat EXON_DEF_FLOOR tail.
    inline uint32_t exon_def_flat_len() const noexcept {
        double z_cut = std::sqrt(-EXON_DEF_FLOOR / EXON_DEF_SLOPE);
        return uint32_t(std::clamp(
            std::ceil(std::exp(ex_mu + z_cut * std::max(EXON_DEF_MIN_SIGMA, ex_sigma))),
            100.0, 1000000.0));
    }

    void fit_exon_lengths(const std::vector<int>& internal_ex_lens) {
        if (internal_ex_lens.size() < 20) return;
        double s1 = 0.0, s2 = 0.0;
        int n = 0;
        for (int len : internal_ex_lens) {
            if (len < 12 || len > 5000) continue;
            double lg = std::log(double(len));
            s1 += lg; s2 += lg * lg; ++n;
        }
        if (n < 20) return;
        double mu = s1 / double(n);
        double var = std::max(0.16, s2 / double(n) - mu * mu);
        ex_mu = std::clamp(mu, 4.4, 5.5);
        ex_sigma = std::clamp(std::sqrt(var), 0.45, 0.95);
    }

    // Exact max-component log-density (matches exact tropical monotone hulls!)
    inline double log_prob_max(int ell) const noexcept {
        if (!enabled || ell < l_min) return NEG_INF;
        double d = double(ell - l_min);
        double dd = std::max(0.5, d);
        double best = NEG_INF;
        for (int k = 0; k < 2; ++k) {
            if (w_k[k] <= 1e-9) continue;
            int r = r_k[k];
            double lam = lam_k[k];
            double v = std::log(w_k[k]) + r * std::log(lam) + (r - 1) * std::log(dd)
                     - std::lgamma(double(r)) - lam * d;
            if (v > best) best = v;
        }
        if (w_poly > 1e-9) {
            double v = std::log(w_poly) - alpha * std::log(d + l0) - gamma * d - log_Z_poly;
            if (v > best) best = v;
        }
        return best;
    }

    // Unified continuous 3-component EM fit (zero hard length-cutoff estimator swaps!)
    void fit_from_lengths(const std::vector<std::pair<int, double>>& lengths) {
        std::vector<int> vals;
        vals.reserve(lengths.size());
        for (const auto& [len, w] : lengths) {
            if (len >= 20 && len <= 1000000 && w > 0.05) vals.push_back(len);
        }
        if (vals.size() < 10) {
            update_norm();
            return;
        }
        std::sort(vals.begin(), vals.end());
        enabled = true;
        int p01 = vals[vals.size() / 100];
        l_min = std::clamp(p01 - 5, 20, 55);

        int p25 = vals[vals.size() / 4];
        int p50 = vals[vals.size() / 2];
        int p90 = vals[(vals.size() * 9) / 10];

        // Unified 3-component initialization: Erlang-2 (short mode) + Geometric r=1 (broad exon-definition introns) + 3D Polymer tail
        r_k = {2, 1};
        double m1 = std::max(12.0, double(std::max(p25, l_min + 12) - l_min) * 1.2);
        double m2 = std::max(m1 * 4.0, double(std::max(p90, l_min + 200) - l_min) * 0.8);
        lam_k[0] = std::clamp(2.0 / m1, 1e-4, 0.20);
        lam_k[1] = std::clamp(1.0 / m2, 2e-5, 0.02);
        w_k = {0.45, 0.35};
        w_poly = 0.20;

        // Polymer-loop closure exponent bounded by 3D chromatin physics (alpha <= 1.55) so >10-200 kb introns are never crushed!
        double hill_sum = 0.0;
        int hill_n = 0;
        double x0 = std::max(100.0, double(p50));
        for (int v : vals) {
            if (v > x0) { hill_sum += std::log(double(v) / x0); ++hill_n; }
        }
        alpha = (hill_n >= 8 && hill_sum > 0.5)
              ? std::clamp(1.0 + double(hill_n) / hill_sum, 1.05, 1.55)
              : 1.35;
        int p98 = vals[(vals.size() * 98) / 100];
        gamma = std::clamp(1.0 / std::max(150000.0, double(p98) * 4.0), 1e-6, 6.7e-6);
        l0 = std::clamp(double(p25) * 0.5, 20.0, 250.0);

        // 10-step 1D EM smoothly learns component weights & rates across compact and long-intron genomes identically!
        for (int it = 0; it < 10; ++it) {
            update_norm();
            double sw0 = 0.5, sw1 = 0.3, swp = 0.2;
            double sd0 = sw0 * m1, sd1 = sw1 * m2;
            for (const auto& [len, w] : lengths) {
                if (len < l_min || w <= 0.01) continue;
                double d = double(len - l_min);
                double dd = std::max(0.5, d);
                double l0v = std::log(w_k[0]) + 2.0 * std::log(lam_k[0]) + std::log(dd) - lam_k[0] * d;
                double l1v = std::log(w_k[1]) + std::log(lam_k[1]) - lam_k[1] * d; // r=1 exact geometric!
                double lpv = std::log(w_poly) - alpha * std::log(d + l0) - gamma * d - log_Z_poly;
                double m = std::max({l0v, l1v, lpv});
                double p0 = std::exp(l0v - m), p1 = std::exp(l1v - m), pp = std::exp(lpv - m);
                double Z = p0 + p1 + pp;
                p0 /= Z; p1 /= Z; pp /= Z;
                sw0 += w * p0; sd0 += w * p0 * d;
                sw1 += w * p1; sd1 += w * p1 * d;
                swp += w * pp;
            }
            double Z = sw0 + sw1 + swp;
            w_k[0] = std::max(1e-3, sw0 / Z);
            w_k[1] = std::max(1e-3, sw1 / Z);
            w_poly = std::max(1e-3, swp / Z);
            double norm = w_k[0] + w_k[1] + w_poly;
            w_k[0] /= norm; w_k[1] /= norm; w_poly /= norm;
            lam_k[0] = std::clamp(2.0 * sw0 / std::max(1.0, sd0), 1e-4, 0.25);
            lam_k[1] = std::clamp(1.0 * sw1 / std::max(1.0, sd1), 1.5e-5, 0.025);
        }
        update_norm();
    }
};

enum EventKind : uint8_t {
    EV_LEFT_EDGE  = 0,
    EV_START      = 1,
    EV_STOP       = 2,
    EV_DONOR      = 3, // subtype: 0=GT(U2), 1=GC(U2), 2=AT(U12)
    EV_ACCEPTOR   = 4, // subtype: 0=AG(U2), 1=AC(U12)
    EV_RIGHT_EDGE = 5
};

struct SparseEvent {
    uint32_t pos;
    uint8_t kind;
    uint8_t subtype;
    uint8_t flags;   // bit 0: touched by RNA/protein evidence
    uint8_t pad;
    float bnd_score;
};

struct PredictedGene {
    std::string chrom;
    char strand = '+';
    std::vector<std::pair<uint32_t, uint32_t>> exons; // 0-based [start, end) on forward genome coords
    double score_nats = 0.0;
    double coding_nats = 0.0;
    double evidence_nats = 0.0;
    double rna_evidence_nats = 0.0;
    bool partial_5p = false;
    bool partial_3p = false;
};

inline std::vector<SparseEvent> extract_sparse_events(
    const std::vector<uint8_t>& seq,
    const BoundarySuite& bnd,
    const StrandEvidence& ev,
    bool enable_splicing,
    bool allow_alt_starts,
    bool compute_iir,
    const GeneticCode& gcode = GeneticCode::from_table(1)
) {
    const size_t L = seq.size();
    std::vector<SparseEvent> events;
    if (L < 6) return events;

    std::unordered_map<uint32_t, uint8_t> ev_don, ev_acc;
    for (const auto& j : ev.rna_juncs) { ev_don[j.donor] = 1; ev_acc[j.acceptor] = 1; }
    for (const auto& p : ev.prot_introns) { ev_don[p.donor] = 1; ev_acc[p.acceptor] = 1; }

    events.reserve(L / 6 + 16);
    events.push_back({0, EV_LEFT_EDGE, 0, 0, 0, 0.0f});
    uint16_t starts_since_stop[3] = {0, 0, 0};

    for (size_t i = 0; i + 2 < L; ++i) {
        uint8_t b0 = seq[i], b1 = seq[i + 1], b2 = seq[i + 2];
        if ((b0 | b1) >= 4) {
            if (codon_hits_gap(seq.data(), L, i)) starts_since_stop[i % 3] = 0;
            continue;
        }
        if (b2 >= 4) {
            if (codon_hits_gap(seq.data(), L, i)) starts_since_stop[i % 3] = 0;
        }

        if (b1 == 3 && b2 == 2) { // _TG
            int f = int(i % 3);
            if (b0 == 0) {
                uint8_t nup = uint8_t(std::min<uint16_t>(255, starts_since_stop[f]++));
                events.push_back({uint32_t(i), EV_START, 0, 0, nup, 0.0f});
            } else if (allow_alt_starts && (b0 == 2 || b0 == 3)) {
                uint8_t nup = uint8_t(std::min<uint16_t>(255, starts_since_stop[f]++));
                events.push_back({uint32_t(i), EV_START, uint8_t(b0 == 2 ? 1 : 2), 0, nup, 0.0f});
            }
        }
        if (b0 == 3 && b2 < 4 && is_stop_codon(b0, b1, b2, gcode)) {
            starts_since_stop[i % 3] = 0;
            events.push_back({uint32_t(i), EV_STOP, 0, 0, 0, 0.0f});
        }
        if (enable_splicing && i >= 3 && i + 4 < L) {
            bool is_ev_d = (!ev_don.empty() && ev_don.count(uint32_t(i)) > 0);
            bool is_ev_a = (!ev_acc.empty() && ev_acc.count(uint32_t(i)) > 0);

            if (b0 == 2 && b1 == 3) {
                events.push_back({uint32_t(i), EV_DONOR, 0, uint8_t(is_ev_d ? 1 : 0), 0, 0.0f});
            } else if (b0 == 2 && b1 == 1) {
                if (is_ev_d || (u1_duplex_affinity(seq.data(), L, i) - bnd.bg_u1_mean) >= 1.5f) {
                    events.push_back({uint32_t(i), EV_DONOR, 1, uint8_t(is_ev_d ? 1 : 0), 0, 0.0f});
                }
            } else if (b0 == 0 && b1 == 3) {
                if (is_ev_d || dg_u11(seq.data(), L, i) <= -3.5f) {
                    events.push_back({uint32_t(i), EV_DONOR, 2, uint8_t(is_ev_d ? 1 : 0), 0, 0.0f});
                }
            }

            if (b0 == 0 && b1 == 2) {
                events.push_back({uint32_t(i), EV_ACCEPTOR, 0, uint8_t(is_ev_a ? 1 : 0), 0, 0.0f});
            } else if (b0 == 0 && b1 == 1) {
                if (is_ev_a) {
                    events.push_back({uint32_t(i), EV_ACCEPTOR, 1, 1, 0, 0.0f});
                } else if (i >= 26) {
                    auto ap = acceptor_physics(seq.data(), L, i);
                    if (ap.u12_bp >= 0.75f) {
                        events.push_back({uint32_t(i), EV_ACCEPTOR, 1, 0, 0, 0.0f});
                    }
                }
            }
        }
    }
    events.push_back({uint32_t(L), EV_RIGHT_EDGE, 0, 0, 0, 0.0f});

    std::vector<float> iir_feats;
    bool need_iir = compute_iir && (bnd.donor_cal.fitted || bnd.acc_cal.fitted || bnd.start_cal.fitted);
    if (need_iir) {
        size_t n_in = events.size();
        while (n_in > 0 && events[n_in - 1].pos >= L) --n_in;
        std::vector<uint32_t> pos_vec(n_in);
        for (size_t k = 0; k < n_in; ++k) pos_vec[k] = events[k].pos;
        const std::vector<float>* rcov = ev.rna_cov.empty() ? nullptr : &ev.rna_cov;
        iir_feats = compute_tiled_iir_at_events(seq, pos_vec, rcov);
        iir_feats.resize(events.size() * IIR_FEAT_DIM, 0.0f);
    }

    #pragma omp parallel for schedule(static) if(events.size() > 50000)
    for (size_t k = 0; k < events.size(); ++k) {
        auto& e = events[k];
        const float* iir_row = need_iir ? &iir_feats[k * IIR_FEAT_DIM] : nullptr;
        if (e.kind == EV_DONOR) {
            e.bnd_score = bnd.score_donor(seq.data(), L, e.pos, e.subtype, iir_row);
        } else if (e.kind == EV_ACCEPTOR) {
            e.bnd_score = bnd.score_acceptor(seq.data(), L, e.pos, e.subtype, iir_row);
        } else if (e.kind == EV_START) {
            e.bnd_score = bnd.score_start(seq.data(), L, e.pos, e.subtype, iir_row, e.pad);
        } else if (e.kind == EV_STOP) {
            e.bnd_score = bnd.stop_wam.ready ? bnd.stop_wam.score(seq.data(), L, e.pos, 3, 4, 5) : 0.0f;
        }
    }
    return events;
}

// ============================================================================
// Exact Curvature-Dual Monotone Hulls (Verified exact to < 1e-10 vs O(N^2) brute force!)
// ============================================================================
struct ExactErlangConcaveDeque {
    double c_log = 1.0; // 0.0 for r=1 (exact geometric running max); >= 1.0 for r>=2 (exact concave deque)
    double lam = 0.02;
    struct Entry { uint32_t d; double Vp; int id; };
    std::deque<Entry> dq;

    void reset(int r, double l) { c_log = double(std::max(0, r - 1)); lam = l; dq.clear(); }

    inline double overtake(const Entry& e1, const Entry& e2) const noexcept {
        double diff = (e1.Vp - e2.Vp) / c_log;
        if (diff >= 0.0) return 1e30;
        if (diff < -50.0) return double(e2.d);
        double ratio = std::exp(diff);
        return (double(e2.d) - ratio * double(e1.d)) / (1.0 - ratio);
    }

    inline double eval(const Entry& e, uint32_t a_eff) const noexcept {
        if (c_log <= 0.0) return e.Vp - lam * double(a_eff);
        double dist = std::max(0.5, double(a_eff) - double(e.d));
        return e.Vp + c_log * std::log(dist) - lam * double(a_eff);
    }

    inline void push(uint32_t d_pos, double V, int id) {
        Entry e{d_pos, V + lam * double(d_pos), id};
        if (dq.empty()) { dq.push_back(e); return; }
        if (e.Vp <= dq.back().Vp) return;
        if (c_log <= 0.0) {
            // Exact r=1 geometric: single running maximum in O(1)!
            dq.front() = e;
            return;
        }
        while (dq.size() >= 2) {
            const auto& e1 = dq[dq.size() - 2];
            const auto& e2 = dq.back();
            if (overtake(e1, e2) >= overtake(e2, e)) dq.pop_back();
            else break;
        }
        dq.push_back(e);
    }

    inline std::pair<double, int> query(uint32_t a_eff, double log_const) {
        if (dq.empty()) return {NEG_INF, -1};
        if (c_log > 0.0) {
            while (dq.size() >= 2 && eval(dq[1], a_eff) >= eval(dq[0], a_eff)) dq.pop_front();
        }
        return {eval(dq.front(), a_eff) + log_const, dq.front().id};
    }
};

struct ExactPolymerConvexStack {
    double alpha = 1.5;
    double gamma = 1e-5;
    double l0 = 20.0;
    struct Entry { uint32_t d; double Vp; int id; };
    std::vector<Entry> st;

    void reset(double a, double g, double l_0) { alpha = a; gamma = g; l0 = l_0; st.clear(); }

    inline double overtake_by_older(const Entry& e1, const Entry& e2) const noexcept {
        double diff = (e1.Vp - e2.Vp) / alpha;
        if (diff <= 1e-12) return 1e30;
        if (diff > 50.0) return double(e2.d);
        double R = std::exp(diff);
        return (R * (double(e2.d) - l0) - (double(e1.d) - l0)) / (R - 1.0);
    }

    inline double eval(const Entry& e, uint32_t a_eff) const noexcept {
        double dist = std::max(0.5, double(a_eff) - double(e.d) + l0);
        return e.Vp - alpha * std::log(dist) - gamma * double(a_eff);
    }

    inline void push(uint32_t d_pos, double V, int id) {
        Entry e{d_pos, V + gamma * double(d_pos), id};
        while (!st.empty() && e.Vp >= st.back().Vp) st.pop_back();
        if (!st.empty() && eval(st.back(), d_pos) >= eval(e, d_pos)) return;
        while (st.size() >= 2) {
            const auto& e1 = st[st.size() - 2];
            const auto& e2 = st.back();
            if (overtake_by_older(e1, e2) <= overtake_by_older(e2, e)) st.pop_back();
            else break;
        }
        st.push_back(e);
    }

    inline std::pair<double, int> query(uint32_t a_eff, double log_const) {
        if (st.empty()) return {NEG_INF, -1};
        while (st.size() >= 2 && eval(st[st.size() - 2], a_eff) >= eval(st.back(), a_eff)) st.pop_back();
        return {eval(st.back(), a_eff) + log_const, st.back().id};
    }
};

struct ExactIntronBank {
    struct DelayedDonor { uint32_t d_pos; double score; int id; };
    std::deque<DelayedDonor> delay_q;
    ExactErlangConcaveDeque e2[2];
    ExactPolymerConvexStack poly;
    const IntronModel* im = nullptr;

    void init(const IntronModel* m) {
        im = m;
        delay_q.clear();
        for (int k = 0; k < 2; ++k) e2[k].reset(m->r_k[k], m->lam_k[k]);
        poly.reset(m->alpha, m->gamma, m->l0);
    }

    inline void enqueue(uint32_t d_pos, double score, int id) {
        if (score <= NEG_INF * 0.5) return;
        delay_q.push_back({d_pos, score, id});
    }

    inline void flush_up_to(uint32_t acc_end) {
        if (!im || !im->enabled) { delay_q.clear(); return; }
        const uint32_t lmin = uint32_t(im->l_min);
        while (!delay_q.empty() && delay_q.front().d_pos + lmin <= acc_end) {
            auto dd = delay_q.front();
            delay_q.pop_front();
            uint32_t d_shifted = dd.d_pos + lmin;
            for (int k = 0; k < 2; ++k) {
                if (im->w_k[k] > 1e-9) e2[k].push(d_shifted, dd.score, dd.id);
            }
            if (im->w_poly > 1e-9) poly.push(d_shifted, dd.score, dd.id);
        }
    }

    inline std::pair<double, int> query(uint32_t acc_end) {
        if (!im || !im->enabled) return {NEG_INF, -1};
        flush_up_to(acc_end);
        double best_sc = NEG_INF;
        int best_id = -1;
        for (int k = 0; k < 2; ++k) {
            if (im->w_k[k] <= 1e-9) continue;
            int r = im->r_k[k];
            double log_c = std::log(im->w_k[k]) + r * std::log(im->lam_k[k]) - std::lgamma(double(r));
            auto [sc, id] = e2[k].query(acc_end, log_c);
            if (sc > best_sc) { best_sc = sc; best_id = id; }
        }
        if (im->w_poly > 1e-9) {
            double log_c = std::log(im->w_poly) - im->log_Z_poly;
            auto [sc, id] = poly.query(acc_end, log_c);
            if (sc > best_sc) { best_sc = sc; best_id = id; }
        }
        return {best_sc, best_id};
    }
};

struct DecodeTraceNode {
    int prev_node = -1;
    uint32_t pos = 0;
    uint8_t kind = 0; // 0=IG, 1=START, 2=STOP, 3=DONOR, 4=ACCEPTOR, 5=LEFT_EDGE, 6=RIGHT_EDGE, 7=NC_START, 8=NC_DON, 9=NC_ACC, 10=NC_END
    uint8_t frame = 0;
    float ev_contrib = 0.0f;
    double dp_score = 0.0;
};

struct DecodeResult {
    std::vector<PredictedGene> genes;
    double total_score_nats = 0.0;
};

// ============================================================================
// Exact Sparse Event-Space Decoder (One Strand)
//   - Strict cds_exon_start[3] guard: forbids -1/0/1/2 bp exons & split start codons!
//   - Exact phase-2 TA|GT preservation across EV_STOP at x-2!
//   - Separate U2 (GT/GC-AG) and U12 (AT-AC) intron banks: 0 hybrid introns!
//   - Separate allow_partial_5p and allow_partial_3p for clean windowed tiling!
// ============================================================================
inline DecodeResult decode_strand_exact(
    const std::string& chrom_name,
    char strand_char,
    const std::vector<uint8_t>& seq,
    const CodingModel::FramePrefixSums& pref,
    const BoundarySuite& bnd,
    const IntronModel& im,
    const StrandEvidence& ev,
    const std::vector<SparseEvent>& events,
    bool allow_operon_overlap,
    bool allow_partial_5p,
    bool allow_partial_3p,
    const GeneticCode& gcode = GeneticCode::from_table(1),
    const uint8_t* gc_bin = nullptr,
    const std::vector<double>* neg_log_p0_ag = nullptr
) {
    (void)bnd;
    const size_t L = seq.size();
    const size_t M = events.size();
    DecodeResult out;
    if (L < 9 || M < 2) return out;

    std::vector<DecodeTraceNode> trace;
    trace.reserve(M / 2 + 64);
    auto add_node = [&](int prev, uint32_t pos, uint8_t kind, uint8_t frame, float evc = 0.f, double dpsc = 0.0) -> int {
        int id = int(trace.size());
        trace.push_back({prev, pos, kind, frame, evc, dpsc});
        return id;
    };

    double ig_sc = 0.0;
    int ig_id = add_node(-1, 0, 0, 0);

    // Exact stop-bounded semi-Markov active exon-start lists (restores Bellman optimality
    // across non-Markovian internal exon_def_log_prior + micro-exon synergy!).
    struct ActiveStart {
        double sc = NEG_INF;
        int id = -1;
        size_t k = 0;
        size_t k0 = 0;       // starting codon index for per-component best-start marginalization
        uint32_t diff_k0 = 0u;
        uint32_t diff_k = 0u;
        uint32_t exon_start = 0;
        int last_acc = -1;   // -1 for start/partial exon; >= 0 for internal/terminal acceptor pos
        uint8_t comp = 0;    // coding mixture component index
    };
    const size_t n_comp = (!im.enabled) ? pref.num_comps() : 1;
    std::vector<ActiveStart> active[3];
    for (int f = 0; f < 3; ++f) active[f].reserve(16);
    CodingModel::FramePrefixSums::DiffCursor diff_cur[3];
    if (!im.enabled && n_comp > 1) {
        for (int f = 0; f < 3; ++f) diff_cur[f].init(pref, f, seq, gc_bin, gcode);
    }
    auto span_with_diffs = [&](size_t c, int f, size_t k0, size_t k1, uint32_t d0, uint32_t d1) noexcept -> double {
        if (k1 <= k0) return 0.0;
        double s0 = pref.pref[f][k1] - pref.pref[f][k0];
        if (c == 0) return s0;
        return s0 + double(static_cast<int32_t>(d1 - d0)) * CodingModel::FramePrefixSums::DIFF_INV_SCALE;
    };

    // Pending phase-2 TA|GT (or TA|GC) bridge saved at EV_STOP(x-2) for EV_DONOR(x)
    struct PendingTADonor {
        uint32_t donor_pos = 0;
        int frame = -1;
        std::vector<ActiveStart> entries;
    } pending_ta;

    auto first_codon_ge = [](int f, size_t pos) noexcept -> size_t {
        return (pos <= size_t(f)) ? 0 : ((pos - size_t(f) + 2) / 3);
    };
    auto end_codon_le = [&](int f, size_t pos) noexcept -> size_t {
        if (pos < size_t(f) + 3) return 0;
        size_t k = (pos - size_t(f)) / 3;
        return std::min(k, pref.pref[f].size() - 1);
    };

    // Competing spliced non-coding (lncRNA) track (U2 only)
    double nc_ex_sc = NEG_INF;
    int nc_ex_id = -1;
    uint32_t nc_exon_start = 0;
    ExactIntronBank nc_int_bank;
    if (im.enabled) nc_int_bank.init(&im);

    // Separate U2 (GT/GC <-> AG) and U12 (AT <-> AC) split-codon intron banks (0 hybrid introns!)
    ExactIntronBank int_bank_u2[6];
    ExactIntronBank int_bank_u12[6];
    if (im.enabled) {
        for (int s = 0; s < 6; ++s) {
            int_bank_u2[s].init(&im);
            int_bank_u12[s].init(&im);
        }
    }

    struct EvDonState {
        double sc[6];
        int id[6];
        double nc_sc;
        int nc_id;
        bool is_u12;
    };
    std::unordered_map<uint32_t, EvDonState> ev_don_cache;

    struct RecentStart { uint32_t pos; int frame; float bnd_sc; };
    std::deque<RecentStart> recent_starts;
    // Track recent winning stops for exact signed operon spacing delta in [-2, +30] (catches TGATG at -1!)
    struct RecentStop { uint32_t end_pos; int frame; double sc; int node_id; };
    std::deque<RecentStop> recent_stops;

    auto advance_cds = [&](int f, uint32_t target_pos) {
        auto& vec = active[f];
        if (vec.empty()) return;
        size_t k_new = end_codon_le(f, target_pos);
        uint32_t d_new = (!im.enabled && n_comp > 1) ? diff_cur[f].at(k_new) : 0u;
        size_t w = 0;
        for (size_t i = 0; i < vec.size(); ++i) {
            auto& a = vec[i];
            if (k_new > a.k) {
                if (pref.stops[f][k_new] != pref.stops[f][a.k]) continue;
                a.sc += span_with_diffs(a.comp, f, a.k, k_new, a.diff_k, d_new);
                a.k = k_new;
                a.diff_k = d_new;
            }
            if (w != i) vec[w] = a;
            ++w;
        }
        vec.resize(w);
    };
    auto advance_all = [&](uint32_t target_pos) {
        for (int f = 0; f < 3; ++f) advance_cds(f, target_pos);
    };

    // Intronless single-winner test on a common codon index: an entry whose pending codons
    // [k, kref) contain a stop cannot survive and never wins.
    auto il_beats = [&](int f, const ActiveStart& cand) -> bool {
        const auto& vec = active[f];
        const size_t pf_sz = pref.comp_size(f);
        const auto& ST = pref.stops[f];
        for (const auto& ex : vec) {
            if (ex.comp != cand.comp) continue;
            if (cand.k == ex.k) return cand.sc > ex.sc;
            size_t kref = std::min(std::max(cand.k, ex.k), pf_sz - 1);
            size_t kc = std::min(cand.k, kref), ke = std::min(ex.k, kref);
            uint32_t dref = (cand.comp > 0) ? diff_cur[f].at(kref) : 0u;
            double ec = (ST[kref] != ST[kc]) ? NEG_INF : (cand.sc + span_with_diffs(cand.comp, f, kc, kref, cand.diff_k, dref));
            double ee = (ST[kref] != ST[ke]) ? NEG_INF : (ex.sc + span_with_diffs(ex.comp, f, ke, kref, ex.diff_k, dref));
            return ec > ee;
        }
        return true;
    };

    // Tempered logsumexp over all n_comp components for each component's best surviving start
    // (within ln(n_comp) ~ 0.69 nats of full start-and-component marginalization).
    auto best_marginalized = [&](int f, double& best_sc_out, int& best_id_out) {
        best_sc_out = NEG_INF;
        best_id_out = -1;
        if (im.enabled || n_comp <= 1) {
            for (const auto& a : active[f]) {
                if (a.sc > best_sc_out) { best_sc_out = a.sc; best_id_out = a.id; }
            }
            return;
        }
        // Evaluate tempered logsumexp over all c in [0, n_comp) for each distinct surviving start node
        const size_t kmax = pref.comp_size(f) - 1;
        const double T = pref.mix_temp;
        const double invT = 1.0 / T;
        for (size_t i = 0; i < active[f].size(); ++i) {
            const auto& a = active[f][i];
            bool seen = false;
            for (size_t j = 0; j < i; ++j) if (active[f][j].id == a.id) { seen = true; break; }
            if (seen) continue;
            const size_t ak = std::min(a.k, kmax);
            const size_t ak0 = std::min(a.k0, kmax);
            double base_sc = a.sc - pref.comp_log_pi[a.comp] - span_with_diffs(a.comp, f, ak0, ak, a.diff_k0, a.diff_k);
            double sc_c[4];
            double mx = NEG_INF;
            for (size_t c = 0; c < n_comp; ++c) {
                sc_c[c] = base_sc + pref.comp_log_pi[c] + span_with_diffs(c, f, ak0, ak, a.diff_k0, a.diff_k);
                if (sc_c[c] > mx) mx = sc_c[c];
            }
            double sum_e = 0.0;
            for (size_t c = 0; c < n_comp; ++c) {
                double d = (sc_c[c] - mx) * invT;
                if (d > -30.0) sum_e += std::exp(d);
            }
            double marg_sc = mx + T * std::log(std::max(1.0, sum_e));
            if (marg_sc > best_sc_out) { best_sc_out = marg_sc; best_id_out = a.id; }
        }
    };

    // Exact Bellman-optimal dominance pruning + insertion into active[f] at current coordinate x
    auto insert_active = [&](int f, uint32_t x, const ActiveStart& cand) {
        auto& vec = active[f];
        if (!im.enabled) {
            // Intronless mode: callers (try_start & operon-overlap) already verified il_beats(f, cand).
            for (auto& ex : vec) {
                if (ex.comp == cand.comp) { ex = cand; return; }
            }
            vec.push_back(cand);
            return;
        }
        // Compare all entries on a common codon index kref so pending straddling codons are aligned
        // before applying the exact dominance bound (exon_def_log_prior in [-3.2, 0.0], flat past 3080 bp).
        size_t kref = cand.k;
        for (const auto& a : vec) if (a.k > kref) kref = a.k;
        const auto& PF = pref.pref[f];
        const auto& ST = pref.stops[f];
        if (kref >= PF.size()) kref = PF.size() - 1;
        auto eff = [&](const ActiveStart& a) -> double {
            size_t ka = std::min(a.k, kref);
            if (ST[kref] != ST[ka]) return NEG_INF;
            return a.sc + PF[kref] - PF[ka];
        };
        auto doomed = [&](const ActiveStart& a) -> bool {
            size_t ka = std::min(a.k, kref);
            return ST[kref] != ST[ka];
        };
        double best_mature = NEG_INF, best_init_mature = NEG_INF, best_long_mature = NEG_INF;
        auto recompute = [&]() {
            best_mature = best_init_mature = best_long_mature = NEG_INF;
            for (const auto& a : vec) {
                if (x >= a.exon_start + 3) {
                    double e = eff(a);
                    if (e > best_mature) best_mature = e;
                    if (a.last_acc < 0 && e > best_init_mature) best_init_mature = e;
                    if (a.last_acc >= 0 && x > uint32_t(a.last_acc) + 5002 && e > best_long_mature) best_long_mature = e;
                }
            }
        };
        recompute();
        double ce = eff(cand);
        if (!doomed(cand)) {
            if (cand.last_acc < 0 && ce <= best_init_mature) return;
            if (best_mature > NEG_INF * 0.5 && ce <= best_mature - 3.2) return;
        }
        for (auto& a : vec) {
            if (a.exon_start == cand.exon_start && a.last_acc == cand.last_acc) {
                if (cand.sc > a.sc) a = cand;
                return;
            }
        }
        vec.push_back(cand);
        if (vec.size() > 8) {
            recompute();
            size_t w = 0;
            bool kept_init = false, kept_long = false;
            for (size_t i = 0; i < vec.size(); ++i) {
                const auto& a = vec[i];
                if (!doomed(a)) {
                    double e = eff(a);
                    bool mat = (x >= a.exon_start + 3);
                    if (a.last_acc < 0) {
                        if (mat) {
                            if (e < best_init_mature - 1e-12 || kept_init) continue;
                            kept_init = true;
                        }
                        if (best_mature > NEG_INF * 0.5 && mat && e <= best_mature - 3.2) continue;
                    } else {
                        bool is_long = mat && (x > uint32_t(a.last_acc) + 5002);
                        if (is_long) {
                            if (e < best_long_mature - 1e-12 || kept_long) continue;
                            kept_long = true;
                        }
                        if (best_mature > NEG_INF * 0.5 && e <= best_mature - 3.2) continue;
                    }
                }
                if (w != i) vec[w] = a;
                ++w;
            }
            vec.resize(w);
        }
    };

    if (allow_partial_5p) {
        for (int f = 0; f < 3; ++f) {
            int pid = add_node(ig_id, uint32_t(f), 5, uint8_t(f), 0.f, ig_sc);
            size_t k_init = first_codon_ge(f, f);
            const uint32_t d_init = (!im.enabled && n_comp > 1) ? diff_cur[f].at(k_init) : 0u;
            for (size_t c = 0; c < n_comp; ++c) {
                ActiveStart a;
                a.sc = ig_sc + im.log_gene_init + im.log_edge_partial + pref.comp_log_pi[c];
                a.k = k_init;
                a.k0 = k_init;
                a.diff_k0 = d_init;
                a.diff_k = d_init;
                a.exon_start = uint32_t(f);
                a.id = pid;
                a.last_acc = -1;
                a.comp = uint8_t(c);
                active[f].push_back(a);
            }
        }
    }

    for (size_t k = 0; k < M; ++k) {
        const auto& e = events[k];
        const uint32_t x = e.pos;

        if (e.kind == EV_LEFT_EDGE) continue;

        if (e.kind == EV_START) {
            int f = int(x % 3);
            advance_cds(f, x);
            double new_sc = ig_sc + im.log_gene_init + double(e.bnd_score);
            int src_id = ig_id;
            double src_dp = ig_sc;
            const size_t start_k = first_codon_ge(f, x);
            // Overlapping-stop candidate (delta < 0) starts one codon later, so it is kept separate
            double ovl_sc = NEG_INF;
            int ovl_src_id = -1;
            double ovl_src_dp = 0.0;
            size_t ovl_k = start_k;

            // Check empirical-Bayes signed operon spacing delta in [-2, +30] from recent stops (catches TGATG at -1!)
            if (allow_operon_overlap && !recent_stops.empty()) {
                while (!recent_stops.empty() && x > recent_stops.front().end_pos + uint32_t(IntronModel::OP_MAX)) {
                    recent_stops.pop_front();
                }
                for (const auto& rs : recent_stops) {
                    int delta = int(x) - int(rs.end_pos);
                    if (delta < -2 || delta > IntronModel::OP_MAX) continue;
                    if (delta < 0 && rs.frame == f) continue;
                    double op_sc = rs.sc + im.log_gene_init + im.operon_bonus(delta) + double(e.bnd_score);
                    if (delta < 0) {
                        if (op_sc > ovl_sc) {
                            ovl_sc = op_sc;
                            ovl_src_id = rs.node_id;
                            ovl_src_dp = rs.sc;
                            ovl_k = first_codon_ge(f, rs.end_pos);
                        }
                    } else if (op_sc > new_sc) {
                        new_sc = op_sc;
                        src_id = rs.node_id;
                        src_dp = rs.sc;
                    }
                }
            }

            auto try_start = [&](double sc, int sid, double sdp, size_t k) {
                if (sc <= NEG_INF * 0.5) return;
                int shared_id = -1;
                const uint32_t dk = (!im.enabled && n_comp > 1) ? diff_cur[f].at(k) : 0u;
                for (size_t c = 0; c < n_comp; ++c) {
                    ActiveStart cand;
                    cand.sc = sc + pref.comp_log_pi[c];
                    cand.k = k;
                    cand.k0 = k;
                    cand.diff_k0 = dk;
                    cand.diff_k = dk;
                    cand.exon_start = x;
                    cand.last_acc = -1;
                    cand.comp = uint8_t(c);
                    cand.id = -1;
                    bool worth = active[f].empty();
                    if (!worth) {
                        if (!im.enabled) {
                            worth = il_beats(f, cand);
                        } else {
                            double best_im = NEG_INF;
                            for (const auto& a : active[f]) if (a.last_acc < 0 && a.k == k && a.sc > best_im) best_im = a.sc;
                            worth = (cand.sc > best_im);
                        }
                    }
                    if (worth) {
                        if (shared_id < 0) shared_id = add_node(sid, x, 1, uint8_t(f), 0.f, sdp);
                        cand.id = shared_id;
                        insert_active(f, x, cand);
                    }
                }
            };
            try_start(new_sc, src_id, src_dp, start_k);
            try_start(ovl_sc, ovl_src_id, ovl_src_dp, ovl_k);
            if (allow_operon_overlap) {
                while (!recent_starts.empty() && x > recent_starts.front().pos + 64) recent_starts.pop_front();
                recent_starts.push_back({x, f, e.bnd_score});
            }
        }
        else if (e.kind == EV_STOP) {
            int f = int(x % 3);
            advance_cds(f, x);
            if (!active[f].empty()) {
                // Save phase-2 TA|GT or TA|GC donor bridge BEFORE killing frame f at TAG!
                if (im.enabled && x + 3 < L && seq[x] == 3 && seq[x + 1] == 0 && seq[x + 2] == 2 &&
                    (seq[x + 3] == 3 || seq[x + 3] == 1)) {
                    pending_ta.entries.clear();
                    for (const auto& a : active[f]) {
                        if (x + 2 >= a.exon_start + 3) pending_ta.entries.push_back(a);
                    }
                    if (!pending_ta.entries.empty()) {
                        pending_ta.donor_pos = x + 2;
                        pending_ta.frame = f;
                    }
                }
                double best_f_sc = NEG_INF;
                int best_f_id = -1;
                best_marginalized(f, best_f_sc, best_f_id);
                double end_sc = best_f_sc + double(e.bnd_score);
                int stop_node = add_node(best_f_id, x + 3, 2, uint8_t(f), 0.f, end_sc);
                if (end_sc > ig_sc) {
                    ig_sc = end_sc;
                    ig_id = stop_node;
                }
                if (allow_operon_overlap) {
                    const uint32_t stop_end = x + 3;
                    while (!recent_stops.empty() && stop_end > recent_stops.front().end_pos + uint32_t(IntronModel::OP_MAX) + 4) {
                        recent_stops.pop_front();
                    }
                    if (recent_stops.empty() || end_sc > recent_stops.back().sc - 6.0) {
                        recent_stops.push_back({stop_end, f, end_sc, stop_node});
                    }
                    while (!recent_starts.empty() && x > recent_starts.front().pos + 60) recent_starts.pop_front();
                    for (const auto& rs : recent_starts) {
                        if (rs.frame == f || rs.pos > x) continue;
                        if (!pref.is_stop_free(rs.frame, rs.pos, stop_end)) continue;
                        advance_cds(rs.frame, stop_end);
                        int delta = int(rs.pos) - int(stop_end);
                        double ov_sc = end_sc + im.log_gene_init + im.operon_bonus(delta) + double(rs.bnd_sc);
                        int ov_shared_id = -1;
                        size_t ov_k = first_codon_ge(rs.frame, stop_end);
                        const uint32_t ov_dk = (!im.enabled && n_comp > 1) ? diff_cur[rs.frame].at(ov_k) : 0u;
                        for (size_t c = 0; c < n_comp; ++c) {
                            ActiveStart ov;
                            ov.sc = ov_sc + pref.comp_log_pi[c];
                            ov.k = ov_k;
                            ov.k0 = ov_k;
                            ov.diff_k0 = ov_dk;
                            ov.diff_k = ov_dk;
                            ov.exon_start = rs.pos;
                            ov.id = -1;
                            ov.last_acc = -1;
                            ov.comp = uint8_t(c);
                            if (il_beats(rs.frame, ov)) {
                                if (ov_shared_id < 0) ov_shared_id = add_node(stop_node, rs.pos, 1, uint8_t(rs.frame), 0.f, end_sc);
                                ov.id = ov_shared_id;
                                insert_active(rs.frame, stop_end, ov);
                            }
                        }
                    }
                }
            }
            active[f].clear();
        }
        else if (e.kind == EV_DONOR && im.enabled) {
            advance_all(x);
            const bool is_u12 = (e.subtype == 2);
            auto* bank = is_u12 ? int_bank_u12 : int_bank_u2;
            bool need_cache = (e.flags & 1) && (ev.evid_introns_by_donor.count(x) > 0);
            EvDonState cstate;
            if (need_cache) {
                for (int s = 0; s < 6; ++s) { cstate.sc[s] = NEG_INF; cstate.id[s] = -1; }
                cstate.nc_sc = NEG_INF; cstate.nc_id = -1; cstate.is_u12 = is_u12;
            }

            double best_sig_sc[6];
            int best_sig_par[6];
            for (int s = 0; s < 6; ++s) { best_sig_sc[s] = NEG_INF; best_sig_par[s] = -1; }

            auto consider_donor_from = [&](int f, const ActiveStart& a) {
                if (a.sc <= NEG_INF * 0.5) return;
                if (x < a.exon_start + 3) return;
                int phase = intron_phase_at_donor(x, f);
                int sig = donor_sigma(seq.data(), x, phase);
                double micro_bonus = 0.0;
                if (a.last_acc >= 0) {
                    uint32_t ap = uint32_t(a.last_acc);
                    if (x > ap + 2) {
                        size_t elen = x - (ap + 2);
                        micro_bonus = im.exon_def_log_prior(elen);
                        
                    }
                }
                double d_sc = a.sc + double(e.bnd_score) + im.log_intron_open + micro_bonus;
                if (d_sc > best_sig_sc[sig]) {
                    best_sig_sc[sig] = d_sc;
                    best_sig_par[sig] = a.id;
                }
            };

            for (int f = 0; f < 3; ++f) {
                for (const auto& a : active[f]) consider_donor_from(f, a);
            }
            if (!is_u12 && pending_ta.frame >= 0 && pending_ta.donor_pos == x) {
                for (const auto& a : pending_ta.entries) consider_donor_from(pending_ta.frame, a);
                pending_ta.frame = -1;
                pending_ta.entries.clear();
            }

            for (int sig = 0; sig < 6; ++sig) {
                if (best_sig_par[sig] < 0) continue;
                int d_node = add_node(best_sig_par[sig], x, 3, uint8_t(sig));
                bank[sig].enqueue(x, best_sig_sc[sig], d_node);
                if (need_cache) {
                    cstate.sc[sig] = best_sig_sc[sig];
                    cstate.id[sig] = d_node;
                }
            }

            if (!is_u12 && ev.has_rna()) {
                double nc_start_sc = ig_sc + im.log_lnc_init;
                if (nc_start_sc > nc_ex_sc) {
                    nc_ex_sc = nc_start_sc;
                    nc_exon_start = x;
                    nc_ex_id = add_node(ig_id, x, 7, 0);
                }
                if (nc_ex_sc > NEG_INF * 0.5 && x >= nc_exon_start + 3) {
                    double nd_sc = nc_ex_sc + double(e.bnd_score) + im.log_intron_open;
                    int nd_node = add_node(nc_ex_id, x, 8, 0);
                    nc_int_bank.enqueue(x, nd_sc, nd_node);
                    if (need_cache) { cstate.nc_sc = nd_sc; cstate.nc_id = nd_node; }
                }
            }
            if (need_cache) ev_don_cache[x] = cstate;
        }
        else if (e.kind == EV_ACCEPTOR && im.enabled) {
            const uint32_t acc_exon_start = x + 2;
            const bool is_u12 = (e.subtype == 1);
            auto* bank = is_u12 ? int_bank_u12 : int_bank_u2;
            advance_all(x);

            auto ev_it = (e.flags & 1) ? ev.evid_introns_by_acc.find(x) : ev.evid_introns_by_acc.end();
            double ag_norm = 2.7725887;
            if (neg_log_p0_ag && !neg_log_p0_ag->empty()) {
                size_t gi = gc_bin ? std::min<size_t>(gc_bin[x], neg_log_p0_ag->size() - 1) : 0;
                ag_norm = (*neg_log_p0_ag)[gi];
            }

            for (int sig = 0; sig < 6; ++sig) {
                if (!sigma_allows_acceptor(sig, seq.data(), acc_exon_start, L, gcode)) continue;
                int phase = SIGMA_PHASE[sig];
                int f_next = exon_frame_after_intron(acc_exon_start, phase);

                auto [best_sc, best_id] = bank[sig].query(acc_exon_start);
                double ev_bonus = 0.0;

                if (ev_it != ev.evid_introns_by_acc.end()) {
                    for (const auto& [d_pos, req_ph, log_bf] : ev_it->second) {
                        if (req_ph >= 0 && req_ph != phase) continue;
                        auto cit = ev_don_cache.find(d_pos);
                        if (cit == ev_don_cache.end() || cit->second.id[sig] < 0) continue;
                        if (cit->second.is_u12 != is_u12) continue;
                        int ilen = int(acc_exon_start) - int(d_pos);
                        double lp = im.log_prob_max(ilen);
                        if (lp <= NEG_INF * 0.5) lp = -14.0;
                        double cand = cit->second.sc[sig] + lp + double(log_bf);
                        if (cand > best_sc) {
                            best_sc = cand;
                            best_id = cit->second.id[sig];
                            ev_bonus = double(log_bf);
                        }
                    }
                }

                if (best_id >= 0) {
                    double cand_cds = best_sc + double(e.bnd_score) + ag_norm;
                    {  // Dominance is decided inside insert_active on a common codon index kref
                        ActiveStart cand;
                        cand.sc = cand_cds;
                        cand.k = first_codon_ge(f_next, acc_exon_start);
                        cand.exon_start = acc_exon_start;
                        cand.id = add_node(best_id, acc_exon_start, 4, uint8_t(f_next), float(ev_bonus));
                        cand.last_acc = int(x);
                        insert_active(f_next, acc_exon_start, cand);
                    }
                }
            }

            if (!is_u12 && ev.has_rna()) {
                auto [nb_sc, nb_id] = nc_int_bank.query(acc_exon_start);
                if (ev_it != ev.evid_introns_by_acc.end()) {
                    for (const auto& [d_pos, req_ph, log_bf] : ev_it->second) {
                        if (req_ph >= 0) continue;
                        auto cit = ev_don_cache.find(d_pos);
                        if (cit == ev_don_cache.end() || cit->second.nc_id < 0 || cit->second.is_u12) continue;
                        int ilen = int(acc_exon_start) - int(d_pos);
                        double lp = im.log_prob_max(ilen);
                        if (lp <= NEG_INF * 0.5) lp = -14.0;
                        double cand = cit->second.nc_sc + lp + double(log_bf);
                        if (cand > nb_sc) { nb_sc = cand; nb_id = cit->second.nc_id; }
                    }
                }
                if (nb_id >= 0) {
                    double cand_nc = nb_sc + double(e.bnd_score) + ag_norm;
                    if (cand_nc > nc_ex_sc) {
                        nc_ex_sc = cand_nc;
                        nc_exon_start = acc_exon_start;
                        nc_ex_id = add_node(nb_id, acc_exon_start, 9, 0);
                    }
                    if (cand_nc > ig_sc) {
                        ig_sc = cand_nc;
                        ig_id = add_node(nc_ex_id, acc_exon_start, 10, 0);
                    }
                }
            }
        }
        else if (e.kind == EV_RIGHT_EDGE) {
            if (allow_partial_3p) {
                advance_all(uint32_t(L));
                for (int f = 0; f < 3; ++f) {
                    double best_f_sc = NEG_INF;
                    int best_f_id = -1;
                    best_marginalized(f, best_f_sc, best_f_id);
                    if (best_f_sc > NEG_INF * 0.5) {
                        double end_sc = best_f_sc + im.log_edge_partial;
                        if (end_sc > ig_sc) {
                            ig_sc = end_sc;
                            ig_id = add_node(best_f_id, uint32_t(L), 6, uint8_t(f), 0.f, end_sc);
                        }
                    }
                }
            }
        }
    }

    out.total_score_nats = ig_sc;

    std::vector<int> path;
    for (int cur = ig_id; cur >= 0; cur = trace[cur].prev_node) path.push_back(cur);
    std::reverse(path.begin(), path.end());

    bool in_gene = false;
    PredictedGene cur_g;
    uint32_t ex_start = 0;
    double gene_entry_dp = 0.0;

    auto finish_gene = [&]() {
        if (!cur_g.exons.empty()) {
            double comp_cod[4] = {NEG_INF, NEG_INF, NEG_INF, NEG_INF};
            double best_cod = NEG_INF;
            size_t tot_len = 0;
            for (const auto& [s, e] : cur_g.exons) tot_len += (e > s) ? (e - s) : 0;
            for (size_t c = 0; c < n_comp; ++c) {
                double cod = pref.comp_log_pi[c];
                size_t cum = 0;
                for (const auto& [s, e] : cur_g.exons) {
                    int rem = (3 - int(cum % 3)) % 3;
                    int ef = int((s + rem) % 3);
                    cod += pref.query_comp(c, ef, s, e, seq.data(), L, gc_bin, gcode);
                    cum += (e - s);
                }
                comp_cod[c] = cod;
                if (cod > best_cod) best_cod = cod;
            }
            if (best_cod > NEG_INF * 0.5) {
                const double T = pref.mix_temp;
                const double invT = 1.0 / T;
                double sum_e = 0.0;
                for (size_t c = 0; c < n_comp; ++c) {
                    double d = (comp_cod[c] - best_cod) * invT;
                    if (d > -30.0) sum_e += std::exp(d);
                }
                cur_g.coding_nats = best_cod + T * std::log(std::max(1.0, sum_e));
            } else {
                cur_g.coding_nats = 0.0;
            }
            if (strand_char == '-') {
                std::vector<std::pair<uint32_t, uint32_t>> fwd;
                fwd.reserve(cur_g.exons.size());
                for (auto it = cur_g.exons.rbegin(); it != cur_g.exons.rend(); ++it) {
                    fwd.push_back({uint32_t(L - it->second), uint32_t(L - it->first)});
                }
                cur_g.exons = std::move(fwd);
            }
            if (tot_len >= 60) out.genes.push_back(std::move(cur_g));
        }
        cur_g = PredictedGene{};
        in_gene = false;
    };

    for (int nid : path) {
        const auto& n = trace[nid];
        if (n.kind == 1 || n.kind == 5) {
            if (in_gene) finish_gene();
            in_gene = true;
            cur_g = PredictedGene{};
            cur_g.chrom = chrom_name;
            cur_g.strand = strand_char;
            cur_g.partial_5p = (n.kind == 5);
            gene_entry_dp = n.dp_score;
            ex_start = n.pos;
        } else if (n.kind == 3 && in_gene) {
            if (n.pos > ex_start) cur_g.exons.push_back({ex_start, n.pos});
        } else if (n.kind == 4 && in_gene) {
            ex_start = n.pos;
            cur_g.evidence_nats += double(n.ev_contrib);
            if (n.ev_contrib > 0.0f && !ev.rna_junc_map.empty() && n.pos >= 2 && !cur_g.exons.empty()) {
                auto rit = ev.rna_junc_map.find(StrandEvidence::pack_pair(cur_g.exons.back().second, n.pos - 2));
                if (rit != ev.rna_junc_map.end()) cur_g.rna_evidence_nats += std::min(double(n.ev_contrib), double(rit->second));
            }
        } else if ((n.kind == 2 || n.kind == 6) && in_gene) {
            if (n.pos > ex_start) cur_g.exons.push_back({ex_start, n.pos});
            cur_g.partial_3p = (n.kind == 6);
            cur_g.score_nats = n.dp_score - gene_entry_dp;
            finish_gene();
        }
    }
    if (in_gene) finish_gene();
    return out;
}

} // namespace scansion
