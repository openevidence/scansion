#pragma once
// ============================================================================
// Exact O(M) Forward-Backward + Maximum Expected Accuracy (MEA) Gene Decoder
//   - Whole chromosomes stream through tiles with no seams, in memory bounded by the tiles in flight
//   - Candidate introns have no length cap and are found by a lossless bounded search
//   - RNA-supported alternative isoforms of each called locus
// ============================================================================
#include "intron_dp.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace scansion {

inline double fb_logaddexp(double a, double b) noexcept {
    if (a <= NEG_INF * 0.5) return b;
    if (b <= NEG_INF * 0.5) return a;
    if (a < b) std::swap(a, b);
    const double d = b - a;
    if (d < -36.0) return a;
    return a + std::log1p(std::exp(d));
}

struct SOEIntronKernel {
    static constexpr int K_POLY = 10;
    int l_min = 25;
    bool has_e2 = false;
    double log_w_e2 = NEG_INF;
    double lam_e2 = 0.035;
    double e2_d_peak = 0.0;
    double e2_log_peak = NEG_INF;
    double log_cox_intron_share = 0.0;
    double lam_emp_tail = 1e-5;
    double log_surv_z0 = 0.0;
    int n_exp = 0;
    double log_w[1 + K_POLY]{};
    double lam[1 + K_POLY]{};

    // Linear-domain tables for SOEIntronBank. Column j < n_exp is exponential component j, column N_COL - 1 is the
    // Erlang-2 rate. exp(-lam_j * dl) = dec_lo[dl & 255][j] * dec_hi[dl >> 8][j] for every dl < 65,536.
    static constexpr int N_COL = 2 + K_POLY;
    double w_lin[N_COL]{};
    double dec_lo[256][N_COL]{};
    double dec_hi[256][N_COL]{};

    inline double col_rate(int j) const noexcept {
        return (j == N_COL - 1) ? (has_e2 ? lam_e2 : 0.0) : ((j < n_exp) ? lam[j] : 0.0);
    }

    void init(const IntronModel& im) {
        l_min = im.l_min;
        has_e2 = (im.w_k[0] > 1e-9 && im.r_k[0] == 2);
        log_w_e2 = NEG_INF;
        lam_e2 = im.lam_k[0];
        if (has_e2) {
            log_w_e2 = std::log(im.w_k[0]) + 2.0 * std::log(lam_e2);
        }
        n_exp = 0;
        for (int k = 0; k < 2; ++k) {
            if (im.w_k[k] > 1e-9 && im.r_k[k] == 1 && n_exp < 1 + K_POLY) {
                log_w[n_exp] = std::log(im.w_k[k]) + std::log(im.lam_k[k]);
                lam[n_exp] = im.lam_k[k];
                ++n_exp;
            }
        }
        if (im.w_poly > 1e-9) {
            const double u_lo = std::log(1e-7);
            const double u_hi = std::log(15.0 / std::max(1.0, im.l0));
            const double du = (u_hi - u_lo) / double(K_POLY - 1);
            const double base = std::log(im.w_poly) - im.log_Z_poly + std::log(du) - std::lgamma(im.alpha);
            for (int j = 0; j < K_POLY; ++j) {
                const double u = u_lo + j * du;
                const double t = std::exp(u);
                const double lw = base + im.alpha * u - t * im.l0;
                if (lw > -60.0 && n_exp < 1 + K_POLY) {
                    log_w[n_exp] = lw;
                    lam[n_exp] = im.gamma + t;
                    ++n_exp;
                }
            }
        }
        // Normalize discrete kernel mass over d in [0, 1e7) (supports >1-10 Mb vertebrate/amphibian introns)
        double z = 0.0;
        for (int d = 0; d < 2000; ++d) z += std::exp(log_prob_d(double(d)));
        double x = 2000.0;
        while (x < 1e7) {
            double st = std::max(1.0, x * 0.02);
            z += st * std::exp(log_prob_d(x + 0.5 * st));
            x += st;
        }
        const double lz = std::log(std::max(1e-12, z));
        if (has_e2) log_w_e2 -= lz;
        for (int j = 0; j < n_exp; ++j) log_w[j] -= lz;
        if (has_e2) {
            e2_d_peak = std::max(0.0, 1.0 / std::max(1e-12, lam_e2) - 0.5);
            e2_log_peak = log_w_e2 + std::log(e2_d_peak + 0.5) - lam_e2 * e2_d_peak;
        } else {
            e2_d_peak = 0.0;
            e2_log_peak = NEG_INF;
        }
        // Exact Cox (1962) alternating exon-intron renewal process stationary intron time-share & survival normalizer:
        // Given empirical mean intron length mu_int, mean exon length mu_ex = exp(ex_mu + 0.5*ex_sigma^2), and per-exon
        // splicing probability p_spl = 1 - exp(-mu_ex * exp(log_intron_open)), a contig break inside a gene lands in an
        // intron with probability pi_int = (p_spl * mu_int) / (p_spl * mu_int + mu_ex).
        {
            const double mu_ex = std::exp(im.ex_mu + 0.5 * im.ex_sigma * im.ex_sigma);
            const double p_spl = -std::expm1(-mu_ex * std::exp(im.log_intron_open));
            const double eff_int = std::max(1e-6, p_spl * std::max(20.0, im.emp_mean_len));
            log_cox_intron_share = std::log(eff_int / (eff_int + mu_ex));
            lam_emp_tail = 1.0 / std::max(200.0, 4.0 * double(im.p98_len));
            double s0 = has_e2 ? (log_w_e2 + std::log(0.5 * lam_e2 + 1.0) - 2.0 * std::log(lam_e2)) : NEG_INF;
            for (int j = 0; j < n_exp; ++j) {
                const double lj = std::max(lam[j], lam_emp_tail);
                s0 = fb_logaddexp(s0, log_w[j] - std::log(lj));
            }
            log_surv_z0 = (s0 > NEG_INF * 0.5) ? s0 : 0.0;
        }
        for (int j = 0; j < N_COL; ++j) {
            const double r = col_rate(j);
            for (int i = 0; i < 256; ++i) {
                dec_lo[i][j] = std::exp(-r * double(i));
                dec_hi[i][j] = std::exp(-r * 256.0 * double(i));
            }
            w_lin[j] = (j == N_COL - 1) ? (has_e2 ? std::exp(log_w_e2) : 0.0) : ((j < n_exp) ? std::exp(log_w[j]) : 0.0);
        }
    }

    inline double log_prob_d(double d) const noexcept {
        double acc = has_e2 ? (log_w_e2 + std::log(d + 0.5) - lam_e2 * d) : NEG_INF;
        for (int j = 0; j < n_exp; ++j) {
            acc = fb_logaddexp(acc, log_w[j] - lam[j] * d);
        }
        return acc;
    }

    inline double log_prob(int ell) const noexcept {
        if (ell < l_min) return NEG_INF;
        return log_prob_d(double(ell - l_min));
    }

    inline double log_survival_d(double d) const noexcept {
        if (d <= 0.0) return log_cox_intron_share;
        double acc = has_e2 ? (log_w_e2 + std::log((d + 0.5) * lam_e2 + 1.0) - 2.0 * std::log(lam_e2) - lam_e2 * d) : NEG_INF;
        for (int j = 0; j < n_exp; ++j) {
            const double lj = std::max(lam[j], lam_emp_tail);
            acc = fb_logaddexp(acc, log_w[j] - std::log(lj) - lj * d);
        }
        return log_cox_intron_share + std::min(0.0, acc - log_surv_z0);
    }

    inline double log_survival(int ell) const noexcept {
        if (ell <= l_min) return log_cox_intron_share;
        return log_survival_d(double(ell - l_min));
    }

    // Exact monotonically non-increasing upper envelope: log_prob_upper(ell) >= sup_{ell' >= ell} log_prob(ell').
    // Every exponential component is strictly decreasing on d >= 0, while Erlang-2 (d+0.5)*exp(-lam_e2*d) peaks
    // uniquely at e2_d_peak = max(0, 1/lam_e2 - 0.5), so clamping Erlang-2 to e2_log_peak for d < e2_d_peak yields
    // a 100% lossless monotone bound that equals log_prob(ell) identically for all ell >= l_min + e2_d_peak!
    inline double log_prob_upper(int ell) const noexcept {
        if (ell < l_min) return NEG_INF;
        const double d = double(ell - l_min);
        double acc = NEG_INF;
        if (has_e2) {
            acc = (d < e2_d_peak) ? e2_log_peak : (log_w_e2 + std::log(d + 0.5) - lam_e2 * d);
        }
        for (int j = 0; j < n_exp; ++j) {
            acc = fb_logaddexp(acc, log_w[j] - lam[j] * d);
        }
        return acc;
    }
};

// Running sum over donors i of exp(v_i) * P_intron(r - r_i), held as one value per kernel component in the linear
// domain with a shared log scale `ref`. Moving the bank forward multiplies each component by its tabulated decay, so
// a donor costs one exp() and an acceptor query costs one log(), with no truncation of any term.
struct SOEIntronBank {
    static constexpr int NC = SOEIntronKernel::N_COL;
    const SOEIntronKernel* kn = nullptr;
    struct Delayed { uint32_t r_ready; double v; };
    std::vector<Delayed> dq;
    size_t dq_head = 0;
    uint32_t r_cur = 0;      // coordinate at which x[] and e2_b are expressed
    double ref = NEG_INF;    // log scale of x[] and e2_b
    double x[NC]{};          // x[j < n_exp]: exponential components; x[NC - 1]: Erlang-2 level
    double e2_b = 0.0;       // Erlang-2 first moment, sum of (d_i + 0.5) * exp(v_i - lam_e2 * d_i)

    void init(const SOEIntronKernel* k) {
        *this = SOEIntronBank{};
        kn = k;
    }

    void compact() {
        if (dq_head > 0) {
            dq.erase(dq.begin(), dq.begin() + std::ptrdiff_t(dq_head));
            dq_head = 0;
        }
    }

    void release() {
        std::vector<Delayed>{}.swap(dq);
        dq_head = 0;
    }

    inline void enqueue(uint32_t r_pos, double v) {
        if (v <= NEG_INF * 0.5) return;
        dq.push_back({r_pos + uint32_t(kn->l_min), v});
    }

    inline void advance(uint32_t r) noexcept {
        if (r <= r_cur) return;
        const uint32_t dl = r - r_cur;
        r_cur = r;
        e2_b += x[NC - 1] * double(dl);
        double e2_dec = 1.0;
        if (dl < 65536u) {
            const double* lo = kn->dec_lo[dl & 255u];
            const double* hi = kn->dec_hi[dl >> 8];
            for (int j = 0; j < NC; ++j) x[j] *= lo[j] * hi[j];
            e2_dec = lo[NC - 1] * hi[NC - 1];
        } else {
            for (int j = 0; j < NC; ++j) x[j] *= std::exp(-kn->col_rate(j) * double(dl));
            e2_dec = std::exp(-kn->col_rate(NC - 1) * double(dl));
        }
        e2_b *= e2_dec;
        // Values this far below the shared scale can never matter again; zero them before they turn subnormal.
        for (int j = 0; j < NC; ++j) x[j] = (x[j] < 1e-290) ? 0.0 : x[j];
        if (e2_b < 1e-290) e2_b = 0.0;
    }

    inline void add(double v) noexcept {
        if (std::fabs(v - ref) > 256.0) {
            double mx = e2_b;
            for (int j = 0; j < NC; ++j) mx = std::max(mx, x[j]);
            const double nref = (mx > 0.0) ? std::max(v, ref + std::log(mx)) : v;
            const double s = (mx > 0.0) ? std::exp(ref - nref) : 0.0;
            for (int j = 0; j < NC; ++j) x[j] *= s;
            e2_b *= s;
            ref = nref;
        }
        // Columns the kernel does not use have no decay, so they stay at zero: a mass kept there would pin `ref`
        const double e = std::exp(v - ref);
        for (int j = 0; j < kn->n_exp; ++j) x[j] += e;
        if (kn->has_e2) {
            x[NC - 1] += e;
            e2_b += 0.5 * e;
        }
    }

    inline void flush_up_to(uint32_t r) {
        while (dq_head < dq.size() && dq[dq_head].r_ready <= r) {
            advance(dq[dq_head].r_ready);
            add(dq[dq_head].v);
            ++dq_head;
        }
        if (dq_head >= 4096) compact();
    }

    inline double query(uint32_t r) {
        flush_up_to(r);
        advance(r);
        double sum = e2_b * kn->w_lin[NC - 1];
        for (int j = 0; j < NC - 1; ++j) sum += x[j] * kn->w_lin[j];
        return (sum > 0.0) ? ref + std::log(sum) : NEG_INF;
    }
};

// ============================================================================
// Shared internal structures for single-tile and checkpointed streamed FB-MEA
// ============================================================================
namespace fb_detail {

enum ExonType : uint8_t { EX_SINGLE = 0, EX_INIT = 1, EX_INTERNAL = 2, EX_TERM = 3 };

struct MEAExon {
    uint8_t type;
    uint8_t frame;
    uint8_t is_p5 : 1;
    uint8_t is_p3 : 1;
    uint8_t don_sig : 3;
    uint8_t alt_only : 1; // below the posterior floor, kept only because RNA junctions bound it (isoform DAG only)
    uint8_t pad : 2;
    uint32_t s, e; // global strand coordinates [s, e)
    int acc_id, don_id;
    double post;
    double llr;
    double pure_cod; // exact pure coding nats for [s, e) (precomputed while tile pref is resident)
    double raw_cod;  // exact raw coding nats for [s, e) (for uex_tot = raw_cod - pure_cod)
};

struct HotDon { uint32_t pos; int di; uint8_t sig; bool is_u12; double alpha_out; double ip_val; };
struct HotAcc { uint32_t pos; int ai; uint8_t sig; uint8_t f_next; bool is_u12; double beta_in; double ip_val; };

struct FBMarginals {
    std::vector<MEAExon> cand_exons;
    std::vector<HotDon> hot_dons_u2[6], hot_dons_u12[6];
    std::vector<HotAcc> hot_accs_u2[6], hot_accs_u12[6];
    std::unordered_map<int, double> p_don_tot;
    std::unordered_map<int, double> p_acc_tot;
    std::unordered_map<uint32_t, double> p_sta_map;
    std::unordered_map<uint32_t, double> p_stop_map;
};

struct FwdEntry {
    double sc = NEG_INF;
    size_t k = 0;            // codon index in CURRENT tile's pref
    uint32_t exon_start = 0; // GLOBAL strand coordinate
    bool is_internal = false;
    bool is_long = false;
};

struct PendingTAF {
    uint32_t donor_pos = 0; // GLOBAL strand coordinate
    int frame = -1;
    std::vector<FwdEntry> entries;
};

// Evidence-supported splice sites whose partner has not been reached yet (keyed by GLOBAL site coordinate)
struct EvSite {
    std::array<double, 6> v{NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF};
    double nc = NEG_INF; // spliced non-coding track
    double ip = 0.0;     // cumulative intron-body potential at the site
    bool u12 = false;
};

struct FwdState {
    double a_ig = 0.0;
    double a_nc_ex = NEG_INF;
    double a_p3_int_acc = NEG_INF;
    std::vector<FwdEntry> act[3];
    SOEIntronBank bank_u2[6], bank_u12[6];
    PendingTAF pta_f;
    std::unordered_map<uint32_t, EvSite> ev_don;
    void init(const SOEIntronKernel* kn) {
        *this = FwdState{};
        for (int s = 0; s < 6; ++s) { bank_u2[s].init(kn); bank_u12[s].init(kn); }
    }
    void compact_for_ckpt() {
        for (int s = 0; s < 6; ++s) { bank_u2[s].compact(); bank_u12[s].compact(); }
    }
};

struct BwdDonEntry {
    double sc = NEG_INF;
    double sc_spl = NEG_INF;
    double sc_p3 = NEG_INF;
    size_t k = 0;        // codon index in CURRENT tile's pref
    uint32_t d_pos = 0;  // GLOBAL strand coordinate
    int di = -1;         // GLOBAL donor id
    uint8_t sig = 0;
    bool is_long = false;
    bool ev = false;     // donor of an RNA/protein-supported intron
    float d_bnd = 0.0f;
    double d_p3_llr = 0.0;
    double cross_raw = 0.0;  // coding nats accumulated in RIGHT tiles past current tile's seam
    double cross_pure = 0.0; // pure coding nats accumulated in RIGHT tiles past current tile's seam
};

struct PendingTAB {
    bool active = false;
    uint32_t stop_pos = 0; // GLOBAL strand coordinate
    int frame = -1;
    BwdDonEntry ent;
};

struct BwdState {
    double b_ig = 0.0;
    double b_nc_ex = NEG_INF;
    double b_p5_int_acc = NEG_INF;
    std::vector<BwdDonEntry> bdon[3];
    double bterm_sc[3] = {NEG_INF, NEG_INF, NEG_INF};
    size_t bterm_k[3] = {0, 0, 0};
    uint32_t bterm_end[3] = {0, 0, 0}; // GLOBAL strand coordinate
    bool bterm_p3[3] = {false, false, false};
    double bterm_bnd[3] = {0.0, 0.0, 0.0};
    double bterm_cross_raw[3] = {0.0, 0.0, 0.0};
    double bterm_cross_pure[3] = {0.0, 0.0, 0.0};
    SOEIntronBank bank_u2[6], bank_u12[6];
    PendingTAB pta_b;
    std::unordered_map<uint32_t, EvSite> ev_acc;
    void init(const SOEIntronKernel* kn) {
        *this = BwdState{};
        for (int s = 0; s < 6; ++s) { bank_u2[s].init(kn); bank_u12[s].init(kn); }
    }
};

struct TileAlphas {
    std::vector<uint32_t> keep_idx;
    std::vector<int> ev_to_don, ev_to_acc, ev_to_sta, ev_to_sto;
    std::vector<double> alpha_sta_out;
    std::vector<double> alpha_stop_in;
    std::vector<double> alpha_don_out;
    std::vector<double> alpha_acc_out;
    std::vector<double> alpha_acc_in;
    double alpha_p5_out[3] = {NEG_INF, NEG_INF, NEG_INF};
    int don_base = 0;
    int acc_base = 0;
};

// Frame-exact local codon index helpers for a tile whose pref starts at global coordinate pad_lo (pad_lo % 3 == 0!)
inline size_t first_codon_ge_local(int f, size_t lpos) noexcept {
    return (lpos <= size_t(f)) ? 0 : ((lpos - size_t(f) + 2) / 3);
}
inline size_t end_codon_le_local(int f, size_t lpos, size_t pref_sz) noexcept {
    if (lpos < size_t(f) + 3) return 0;
    size_t k = (lpos - size_t(f)) / 3;
    return std::min(k, pref_sz - 1);
}

using EvByDon = std::unordered_map<uint32_t, std::vector<std::tuple<uint32_t, int, float>>>;

inline EvByDon index_evidence_by_donor(const StrandEvidence& ev) {
    EvByDon out;
    for (const auto& [apos, vec] : ev.evid_introns_by_acc) {
        for (const auto& [dpos, rph, lbf] : vec) out[dpos].push_back({apos, rph, lbf});
    }
    for (auto& [dp, vec] : out) std::sort(vec.begin(), vec.end());
    return out;
}

// Every event separates two segments at one boundary coordinate: a start, stop or donor at `pos`, an acceptor at
// pos + 2, where its exon begins. The DP visits events in boundary order and a tile owns the events whose boundary
// falls in [core_lo, core_hi), so no exon, codon or intron-bank query of a tile reaches left of its own seam.
inline uint32_t event_boundary(const SparseEvent& e) noexcept {
    return e.pos + (e.kind == EV_ACCEPTOR ? 2u : 0u);
}

inline std::vector<uint32_t> tile_event_order(
    const std::vector<SparseEvent>& events, size_t pad_lo, size_t core_lo, size_t core_hi, size_t full_L, float site_bnd_floor
) {
    std::vector<uint32_t> keep;
    keep.reserve(events.size() / 2 + 16);
    for (size_t k = 0; k < events.size(); ++k) {
        const auto& e = events[k];
        const size_t gb = pad_lo + size_t(event_boundary(e));
        if (e.kind == EV_LEFT_EDGE) {
            if (core_lo != 0 || gb != 0) continue;
        } else if (e.kind == EV_RIGHT_EDGE) {
            if (core_hi != full_L || gb != full_L) continue;
        } else if (gb < core_lo || gb >= core_hi) {
            continue;
        }
        if ((e.kind == EV_DONOR || e.kind == EV_ACCEPTOR) && !(e.flags & 1) && !(e.bnd_score > site_bnd_floor)) continue;
        // Input is sorted by pos, so this insertion moves an event past at most the acceptors 1 bp upstream of it.
        // At one boundary the acceptor comes first: an exon may begin exactly where a stop codon ends it.
        size_t j = keep.size();
        keep.push_back(uint32_t(k));
        while (j > 0) {
            const auto& p = events[keep[j - 1]];
            if (event_boundary(p) <= event_boundary(e)) break;
            keep[j] = keep[j - 1];
            --j;
        }
        keep[j] = uint32_t(k);
    }
    return keep;
}

// Run ONE tile's exact Forward pass (global coordinates [core_lo, core_hi) inside padded window [pad_lo, pad_hi), pad_lo % 3 == 0!).
inline void run_fwd_tile(
    const std::vector<uint8_t>& seq,
    const CodingModel::FramePrefixSums& pref,
    const IntronModel& im,
    const StrandEvidence& full_ev,
    const EvByDon& ev_by_don,
    const std::vector<SparseEvent>& events, // local coordinates relative to pad_lo
    size_t pad_lo,
    size_t core_lo,
    size_t core_hi,
    size_t full_L,
    bool allow_partial_5p,
    bool allow_partial_3p,
    const GeneticCode& gcode,
    const uint8_t* gc_bin,
    const std::vector<double>* neg_log_p0_ag,
    const SOEIntronKernel& kn,
    float site_bnd_floor,
    const double* intron_pref,
    double ip_offset,
    int don_base,
    int acc_base,
    FwdState& fs,
    TileAlphas* out_ta // nullptr during checkpoint-only forward pass!
) {
    const size_t W = seq.size();
    const uint32_t long_ex_cut = im.exon_def_flat_len();
    const bool use_nc = full_ev.has_rna();

    std::vector<uint32_t> keep_idx = tile_event_order(events, pad_lo, core_lo, core_hi, full_L, site_bnd_floor);
    const size_t M = keep_idx.size();

    int n_don = 0, n_acc = 0, n_sta = 0, n_sto = 0;
    if (out_ta) {
        out_ta->don_base = don_base;
        out_ta->acc_base = acc_base;
        out_ta->ev_to_don.assign(M, -1);
        out_ta->ev_to_acc.assign(M, -1);
        out_ta->ev_to_sta.assign(M, -1);
        out_ta->ev_to_sto.assign(M, -1);
        for (size_t i = 0; i < M; ++i) {
            switch (events[keep_idx[i]].kind) {
                case EV_DONOR:    out_ta->ev_to_don[i] = n_don++; break;
                case EV_ACCEPTOR: out_ta->ev_to_acc[i] = n_acc++; break;
                case EV_START:    out_ta->ev_to_sta[i] = n_sta++; break;
                case EV_STOP:     out_ta->ev_to_sto[i] = n_sto++; break;
                default: break;
            }
        }
        out_ta->alpha_sta_out.assign(n_sta, NEG_INF);
        out_ta->alpha_stop_in.assign(n_sto, NEG_INF);
        out_ta->alpha_don_out.assign(size_t(n_don) * 6, NEG_INF);
        out_ta->alpha_acc_out.assign(size_t(n_acc) * 3, NEG_INF);
        out_ta->alpha_acc_in.assign(size_t(n_acc) * 6, NEG_INF);
        for (int f = 0; f < 3; ++f) out_ta->alpha_p5_out[f] = NEG_INF;
        out_ta->keep_idx = keep_idx;
    }

    auto get_ag_norm = [&](uint32_t lx) noexcept -> double {
        if (neg_log_p0_ag && !neg_log_p0_ag->empty()) {
            size_t gi = gc_bin ? std::min<size_t>(gc_bin[lx], neg_log_p0_ag->size() - 1) : 0;
            return (*neg_log_p0_ag)[gi];
        }
        return 2.772588722239781;
    };
    auto ip_at_local = [&](size_t lpos) noexcept -> double {
        return intron_pref ? (ip_offset + intron_pref[lpos]) : 0.0;
    };

    // Re-anchor carried active entries from previous tile's seam to this tile's local codon index at core_lo!
    if (core_lo > 0) {
        const size_t l_seam = core_lo - pad_lo;
        for (int f = 0; f < 3; ++f) {
            const size_t k_seam = end_codon_le_local(f, l_seam, pref.pref[f].size());
            for (auto& a : fs.act[f]) {
                const size_t k_st = (size_t(a.exon_start) >= pad_lo) ? first_codon_ge_local(f, size_t(a.exon_start) - pad_lo) : 0;
                a.k = std::max(k_seam, k_st);
            }
        }
        if (fs.pta_f.frame >= 0) {
            const int f = fs.pta_f.frame;
            const size_t k_seam = end_codon_le_local(f, l_seam, pref.pref[f].size());
            for (auto& a : fs.pta_f.entries) {
                const size_t k_st = (size_t(a.exon_start) >= pad_lo) ? first_codon_ge_local(f, size_t(a.exon_start) - pad_lo) : 0;
                a.k = std::max(k_seam, k_st);
            }
        }
    }

    auto adv_fwd = [&](int f, size_t l_target) {
        auto& vec = fs.act[f];
        if (vec.empty()) return;
        const size_t knw = end_codon_le_local(f, l_target, pref.pref[f].size());
        size_t w = 0;
        for (size_t i = 0; i < vec.size(); ++i) {
            auto& a = vec[i];
            if (knw > a.k) {
                if (pref.stops[f][knw] != pref.stops[f][a.k]) continue;
                a.sc += pref.pref[f][knw] - pref.pref[f][a.k];
                a.k = knw;
            }
            if (w != i) vec[w] = a;
            ++w;
        }
        vec.resize(w);
    };

    if (core_lo == 0 && allow_partial_5p) {
        for (int f = 0; f < 3; ++f) {
            const double p5s = fs.a_ig + im.log_gene_init + im.log_edge_partial;
            if (out_ta) out_ta->alpha_p5_out[f] = p5s;
            fs.act[f].push_back({p5s, first_codon_ge_local(f, size_t(f)), uint32_t(f), false, false});
        }
    }

    for (size_t i = 0; i < M; ++i) {
        const auto& e = events[keep_idx[i]];
        const uint32_t lx = e.pos;
        const uint32_t gx = uint32_t(pad_lo + size_t(lx));
        if (e.kind == EV_LEFT_EDGE) continue;

        if (e.kind == EV_START) {
            const int f = int(gx % 3);
            adv_fwd(f, lx);
            const double so = fs.a_ig + im.log_gene_init + double(e.bnd_score);
            if (out_ta) out_ta->alpha_sta_out[out_ta->ev_to_sta[i]] = so;
            fs.act[f].push_back({so, first_codon_ge_local(f, lx), gx, false, false});
            int first_init = -1;
            size_t w = 0;
            for (size_t j = 0; j < fs.act[f].size(); ++j) {
                auto& a = fs.act[f][j];
                if (!a.is_internal && a.exon_start + 3 <= gx) {
                    if (first_init < 0) { first_init = int(w); if (w != j) fs.act[f][w] = a; ++w; }
                    else { fs.act[f][first_init].sc = fb_logaddexp(fs.act[f][first_init].sc, a.sc); }
                } else {
                    if (w != j) fs.act[f][w] = a;
                    ++w;
                }
            }
            fs.act[f].resize(w);
        } else if (e.kind == EV_STOP) {
            const int f = int(gx % 3);
            adv_fwd(f, lx);
            if (!fs.act[f].empty()) {
                if (gcode.stop_tag && size_t(lx) + 3 < W && seq[lx] == 3 && seq[lx + 1] == 0 && seq[lx + 2] == 2 &&
                    (seq[lx + 3] == 3 || seq[lx + 3] == 1)) {
                    fs.pta_f.entries.clear();
                    for (const auto& a : fs.act[f]) if (gx + 2 >= a.exon_start + 3) fs.pta_f.entries.push_back(a);
                    if (!fs.pta_f.entries.empty()) { fs.pta_f.donor_pos = gx + 2; fs.pta_f.frame = f; }
                }
                double sum_f = NEG_INF;
                for (const auto& a : fs.act[f]) sum_f = fb_logaddexp(sum_f, a.sc);
                const double st_in = sum_f + double(e.bnd_score);
                fs.a_ig = fb_logaddexp(fs.a_ig, st_in);
                if (out_ta) out_ta->alpha_stop_in[out_ta->ev_to_sto[i]] = st_in;
            }
            fs.act[f].clear();
        } else if (e.kind == EV_DONOR) {
            for (int f = 0; f < 3; ++f) adv_fwd(f, lx);
            const bool is_u12 = (e.subtype == 2);
            auto* bank = is_u12 ? fs.bank_u12 : fs.bank_u2;
            double sig_sum[6] = {NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF};
            const double d_base = double(e.bnd_score) + im.log_intron_open;
            auto add_from = [&](int f, const FwdEntry& a) {
                if (a.sc <= NEG_INF * 0.5 || gx < a.exon_start + 3) return;
                const int ph = intron_phase_at_donor(gx, f);
                const int sig = donor_sigma(seq.data(), lx, ph);
                const double ep = a.is_internal ? (a.is_long ? IntronModel::EXON_DEF_FLOOR : im.exon_def_log_prior(gx - a.exon_start)) : 0.0;
                sig_sum[sig] = fb_logaddexp(sig_sum[sig], a.sc + d_base + ep);
            };
            for (int f = 0; f < 3; ++f) {
                int first_long = -1;
                size_t w = 0;
                for (size_t j = 0; j < fs.act[f].size(); ++j) {
                    auto& a = fs.act[f][j];
                    add_from(f, a);
                    if (a.is_internal && gx >= a.exon_start + long_ex_cut) a.is_long = true;
                    if (a.is_long) {
                        if (first_long < 0) { first_long = int(w); if (w != j) fs.act[f][w] = a; ++w; }
                        else { fs.act[f][first_long].sc = fb_logaddexp(fs.act[f][first_long].sc, a.sc); }
                    } else {
                        if (w != j) fs.act[f][w] = a;
                        ++w;
                    }
                }
                fs.act[f].resize(w);
            }
            if (!is_u12 && fs.pta_f.frame >= 0 && fs.pta_f.donor_pos == gx) {
                for (const auto& a : fs.pta_f.entries) add_from(fs.pta_f.frame, a);
                fs.pta_f.frame = -1;
                fs.pta_f.entries.clear();
            }
            const double ip_d_fwd = ip_at_local(lx);
            const bool can_p3_int = (allow_partial_3p && !is_u12 && full_L > gx && (full_L - size_t(gx)) >= size_t(kn.l_min));
            const double w_p3_int = can_p3_int
                ? (im.log_edge_partial + kn.log_survival(int(full_L - size_t(gx))) - (intron_pref ? ip_d_fwd : 0.0))
                : NEG_INF;
            for (int s = 0; s < 6; ++s) {
                if (out_ta) out_ta->alpha_don_out[size_t(out_ta->ev_to_don[i]) * 6 + s] = sig_sum[s];
                if (sig_sum[s] > NEG_INF * 0.5) {
                    bank[s].enqueue(gx, sig_sum[s] - ip_d_fwd);
                    if (can_p3_int) fs.a_p3_int_acc = fb_logaddexp(fs.a_p3_int_acc, sig_sum[s] + w_p3_int);
                }
            }
            const bool need_c = (e.flags & 1) && (ev_by_don.count(gx) > 0);
            if (need_c) {
                EvSite& es = fs.ev_don[gx];
                std::copy(sig_sum, sig_sum + 6, es.v.begin());
                es.u12 = is_u12;
                es.ip = ip_d_fwd;
                if (use_nc && !is_u12) es.nc = fb_logaddexp(fs.a_nc_ex, fs.a_ig + im.log_lnc_init) + d_base;
            }
        } else if (e.kind == EV_ACCEPTOR) {
            const uint32_t las = lx + 2;
            const uint32_t gas = gx + 2;
            const bool is_u12 = (e.subtype == 1);
            auto* bank = is_u12 ? fs.bank_u12 : fs.bank_u2;
            for (int f = 0; f < 3; ++f) adv_fwd(f, lx);
            const double agn = get_ag_norm(lx);
            const double a_base = double(e.bnd_score) + agn;
            auto ev_it = (e.flags & 1) ? full_ev.evid_introns_by_acc.find(gx) : full_ev.evid_introns_by_acc.end();
            const double ip_as_fwd = ip_at_local(las);
            double f_sum[3] = {NEG_INF, NEG_INF, NEG_INF};
            for (int s = 0; s < 6; ++s) {
                if (!sigma_allows_acceptor(s, seq.data(), las, W, gcode)) continue;
                const int ph = SIGMA_PHASE[s];
                const int fn = exon_frame_after_intron(gas, ph);
                double ain = bank[s].query(gas);
                if (ain > NEG_INF * 0.5) ain += ip_as_fwd;
                if (allow_partial_5p && !is_u12 && (s == 0 || s == 2 || s == 5) && int(gas) >= kn.l_min) {
                    const double w_p5_int = im.log_gene_init + im.log_edge_partial - 1.0986122886681098
                                          + kn.log_survival(int(gas)) + (intron_pref ? ip_as_fwd : 0.0);
                    ain = fb_logaddexp(ain, w_p5_int);
                }
                if (ev_it != full_ev.evid_introns_by_acc.end()) {
                    for (const auto& [d_pos, req_ph, log_bf] : ev_it->second) {
                        if (req_ph >= 0 && req_ph != ph) continue;
                        auto cit = fs.ev_don.find(d_pos);
                        if (cit == fs.ev_don.end() || cit->second.u12 != is_u12) continue;
                        const double ad = cit->second.v[s];
                        if (ad <= NEG_INF * 0.5) continue;
                        const int ilen = int(gas) - int(d_pos);
                        const double lp = kn.log_prob(ilen);
                        const double ib = intron_pref ? (ip_as_fwd - cit->second.ip) : 0.0;
                        if (lp > NEG_INF * 0.5) {
                            if (log_bf > 1e-6f) ain = fb_logaddexp(ain, ad + lp + ib + std::log(std::expm1(double(log_bf))));
                        } else {
                            ain = fb_logaddexp(ain, ad - 14.0 + ib + double(log_bf));
                        }
                    }
                }
                if (out_ta) out_ta->alpha_acc_in[size_t(out_ta->ev_to_acc[i]) * 6 + s] = ain;
                if (ain > NEG_INF * 0.5) f_sum[fn] = fb_logaddexp(f_sum[fn], ain + a_base);
            }
            for (int fn = 0; fn < 3; ++fn) {
                if (out_ta) out_ta->alpha_acc_out[size_t(out_ta->ev_to_acc[i]) * 3 + fn] = f_sum[fn];
                if (f_sum[fn] > NEG_INF * 0.5) fs.act[fn].push_back({f_sum[fn], first_codon_ge_local(fn, las), gas, true, false});
            }
            if (use_nc && !is_u12 && ev_it != full_ev.evid_introns_by_acc.end()) {
                double ncin = NEG_INF;
                for (const auto& [d_pos, req_ph, log_bf] : ev_it->second) {
                    if (req_ph >= 0) continue;
                    auto cit = fs.ev_don.find(d_pos);
                    if (cit == fs.ev_don.end() || cit->second.nc <= NEG_INF * 0.5) continue;
                    const int ilen = int(gas) - int(d_pos);
                    const double lp = kn.log_prob(ilen);
                    const double ib = intron_pref ? (ip_as_fwd - cit->second.ip) : 0.0;
                    const double w_int = ((lp > NEG_INF * 0.5) ? (lp + double(log_bf)) : (-14.0 + double(log_bf))) + ib;
                    ncin = fb_logaddexp(ncin, cit->second.nc + w_int);
                }
                if (ncin > NEG_INF * 0.5) {
                    const double ncout = ncin + a_base;
                    fs.a_nc_ex = fb_logaddexp(fs.a_nc_ex, ncout);
                    fs.a_ig = fb_logaddexp(fs.a_ig, ncout);
                }
            }
        } else if (e.kind == EV_RIGHT_EDGE && allow_partial_3p) {
            for (int f = 0; f < 3; ++f) {
                adv_fwd(f, core_hi - pad_lo);
                double sum_f = NEG_INF;
                for (const auto& a : fs.act[f]) sum_f = fb_logaddexp(sum_f, a.sc);
                fs.a_ig = fb_logaddexp(fs.a_ig, sum_f + im.log_edge_partial);
            }
            if (fs.a_p3_int_acc > NEG_INF * 0.5) fs.a_ig = fb_logaddexp(fs.a_ig, fs.a_p3_int_acc + (intron_pref ? ip_at_local(full_L - pad_lo) : 0.0));
        }
    }

    // Advance surviving open exons to the exact codon seam at core_hi before handing off to next tile!
    if (core_hi < full_L) {
        const size_t l_end = core_hi - pad_lo;
        for (int f = 0; f < 3; ++f) adv_fwd(f, l_end);
        for (int s = 0; s < 6; ++s) {
            fs.bank_u2[s].flush_up_to(uint32_t(core_hi));
            fs.bank_u12[s].flush_up_to(uint32_t(core_hi));
        }
        // Drop evidence donors whose last partner acceptor has already been passed: only introns that really cross
        // the seam travel in the checkpoint.
        for (auto it = fs.ev_don.begin(); it != fs.ev_don.end(); ) {
            const uint32_t last_acc = std::get<0>(ev_by_don.at(it->first).back());
            it = (size_t(last_acc) + 2 < core_hi) ? fs.ev_don.erase(it) : std::next(it);
        }
    }
}

// Run ONE tile's exact Backward pass (right-to-left over [core_lo, core_hi) inside padded window [pad_lo, pad_hi)!).
inline void run_bwd_tile(
    const std::vector<uint8_t>& seq,
    const CodingModel::FramePrefixSums& pref,
    const IntronModel& im,
    const StrandEvidence& full_ev,
    const EvByDon& ev_by_don,
    const std::vector<SparseEvent>& events,
    const TileAlphas& ta,
    size_t pad_lo,
    size_t core_lo,
    size_t core_hi,
    size_t full_L,
    bool allow_partial_5p,
    bool allow_partial_3p,
    const GeneticCode& gcode,
    const uint8_t* gc_bin,
    const std::vector<double>* neg_log_p0_ag,
    const SOEIntronKernel& kn,
    const double* intron_pref,
    double ip_offset,
    double total_ip_end,
    double logZ,
    double log_pkeep,
    BwdState& bs,
    FBMarginals& marg
) {
    const size_t W = seq.size();
    const size_t M = ta.keep_idx.size();
    const uint32_t long_ex_cut = im.exon_def_flat_len();
    const bool use_nc = full_ev.has_rna();
    const uint32_t RMAX = uint32_t(full_L + 4);
    auto rev_r = [&](uint32_t gpos) noexcept -> uint32_t { return RMAX - gpos; };

    auto get_ag_norm = [&](uint32_t lx) noexcept -> double {
        if (neg_log_p0_ag && !neg_log_p0_ag->empty()) {
            size_t gi = gc_bin ? std::min<size_t>(gc_bin[lx], neg_log_p0_ag->size() - 1) : 0;
            return (*neg_log_p0_ag)[gi];
        }
        return 2.772588722239781;
    };
    auto ip_at_local = [&](size_t lpos) noexcept -> double {
        return intron_pref ? (ip_offset + intron_pref[lpos]) : 0.0;
    };

    // Codon index in this tile's prefix sums at which this tile stops counting an exon that ends at `ge`: the exon end
    // itself, or the first codon boundary at or after the right seam, whichever comes first. A right tile hands every
    // open exon over advanced to exactly that codon boundary, with the codons beyond it already in cross_raw/cross_pure.
    auto seam_end_codon = [&](int f, size_t ge) noexcept -> size_t {
        const size_t sz = pref.pref[f].size();
        const size_t k_hi = std::min(first_codon_ge_local(f, core_hi - pad_lo), sz - 1);
        return (ge <= pad_lo + W) ? std::min(k_hi, end_codon_le_local(f, ge - pad_lo, sz)) : k_hi;
    };
    auto term_cod_end = [&](int f) noexcept -> uint32_t { return bs.bterm_end[f] - (bs.bterm_p3[f] ? 0u : 3u); };

    // Re-anchor the exons left open by the right tile to this tile's codon indices
    if (core_hi < full_L) {
        for (int f = 0; f < 3; ++f) {
            if (bs.bterm_sc[f] > NEG_INF * 0.5) bs.bterm_k[f] = seam_end_codon(f, term_cod_end(f));
            for (auto& d : bs.bdon[f]) d.k = seam_end_codon(f, d.d_pos);
        }
        if (bs.pta_b.active) bs.pta_b.ent.k = seam_end_codon(bs.pta_b.frame, bs.pta_b.stop_pos);
    }

    auto adv_bwd = [&](int f, size_t l_exon_start) {
        const size_t k0 = first_codon_ge_local(f, l_exon_start);
        if (bs.bterm_sc[f] > NEG_INF * 0.5 && bs.bterm_k[f] > k0) {
            if (pref.stops[f][bs.bterm_k[f]] != pref.stops[f][k0]) bs.bterm_sc[f] = NEG_INF;
            else { bs.bterm_sc[f] += pref.pref[f][bs.bterm_k[f]] - pref.pref[f][k0]; bs.bterm_k[f] = k0; }
        }
        auto& vec = bs.bdon[f];
        size_t w = 0;
        for (size_t j = 0; j < vec.size(); ++j) {
            auto& d = vec[j];
            if (d.k > k0) {
                if (pref.stops[f][d.k] != pref.stops[f][k0]) continue;
                const double d_add = pref.pref[f][d.k] - pref.pref[f][k0];
                d.sc += d_add;
                if (d.sc_spl > NEG_INF * 0.5) d.sc_spl += d_add;
                if (d.sc_p3  > NEG_INF * 0.5) d.sc_p3  += d_add;
                d.k = k0;
            }
            if (w != j) vec[w] = d;
            ++w;
        }
        vec.resize(w);
    };

    // Raw and pure coding nats of exon [ls, ge) whose start is in this tile and whose end may lie in a right tile
    auto query_exon_cod = [&](int f, uint32_t ls, uint32_t ge, double cross_raw, double cross_pure) -> std::pair<double, double> {
        const size_t k0 = first_codon_ge_local(f, ls);
        const size_t k1 = seam_end_codon(f, ge);
        if (k1 <= k0) return {cross_raw, cross_pure};
        const double raw = pref.pref[f][k1] - pref.pref[f][k0];
        const double uex = pref.uex_pref[f].empty() ? 0.0 : (pref.uex_pref[f][k1] - pref.uex_pref[f][k0]);
        return {raw + cross_raw, raw - uex + cross_pure};
    };
    // Posterior-supported exons enter the MEA DAG. An exon whose splice sites are all evidence-supported is also kept
    // below the posterior floor, flagged alt_only: a minor isoform is nearly invisible in the single-path posterior.
    auto push_exon = [&](ExonType ty, int f, bool p5, bool p3, uint8_t sig, uint32_t s, uint32_t e, int acc, int don,
                         double logp, bool ev_bounded, double llr, double pure_c, double raw_c, uint8_t iph = 0) {
        const bool kept = (logp >= log_pkeep);
        if (!kept && !ev_bounded) return;
        marg.cand_exons.push_back({uint8_t(ty), uint8_t(f), uint8_t(p5 ? 1 : 0), uint8_t(p3 ? 1 : 0), sig, uint8_t(kept ? 0 : 1), iph,
                                   s, e, acc, don, std::min(1.0, std::exp(logp)), llr, pure_c, raw_c});
    };

    for (size_t i = M; i-- > 0; ) {
        const auto& e = events[ta.keep_idx[i]];
        const uint32_t lx = e.pos;
        const uint32_t gx = uint32_t(pad_lo + size_t(lx));

        if (e.kind == EV_RIGHT_EDGE) {
            if (allow_partial_3p) {
                for (int f = 0; f < 3; ++f) {
                    bs.bterm_sc[f] = bs.b_ig + im.log_edge_partial;
                    bs.bterm_k[f] = seam_end_codon(f, full_L);
                    bs.bterm_end[f] = uint32_t(full_L);
                    bs.bterm_p3[f] = true;
                    bs.bterm_bnd[f] = im.log_edge_partial;
                    bs.bterm_cross_raw[f] = 0.0;
                    bs.bterm_cross_pure[f] = 0.0;
                }
            }
        } else if (e.kind == EV_STOP) {
            const int f = int(gx % 3);
            bs.bdon[f].clear();
            bs.bterm_sc[f] = bs.b_ig + double(e.bnd_score);
            const size_t k_s = end_codon_le_local(f, lx, pref.pref[f].size());
            bs.bterm_k[f] = k_s;
            bs.bterm_end[f] = gx + 3;
            bs.bterm_p3[f] = false;
            const double stop_uex = (!pref.uex_pref[f].empty() && (k_s + 1) < pref.uex_pref[f].size())
                ? (pref.uex_pref[f][k_s + 1] - pref.uex_pref[f][k_s]) : 0.0;
            bs.bterm_bnd[f] = double(e.bnd_score) - stop_uex;
            bs.bterm_cross_raw[f] = 0.0;
            bs.bterm_cross_pure[f] = 0.0;
            const double ast = ta.alpha_stop_in[ta.ev_to_sto[i]];
            if (ast > NEG_INF * 0.5 && (ast + bs.b_ig - logZ) >= log_pkeep) {
                marg.p_stop_map[gx + 3] = std::min(1.0, std::exp(ast + bs.b_ig - logZ));
            }
            if (bs.pta_b.active && bs.pta_b.stop_pos > gx) bs.pta_b.active = false;
            if (bs.pta_b.active && bs.pta_b.stop_pos == gx && bs.pta_b.frame == f) {
                bs.bdon[f].push_back(bs.pta_b.ent);
                bs.pta_b.active = false;
            }
        } else if (e.kind == EV_DONOR) {
            const bool is_u12 = (e.subtype == 2);
            auto* bank = is_u12 ? bs.bank_u12 : bs.bank_u2;
            const int local_di = ta.ev_to_don[i];
            const int global_di = ta.don_base + local_di;
            const uint32_t rd = rev_r(gx);
            auto ev_it = (e.flags & 1) ? ev_by_don.find(gx) : ev_by_don.end();
            double bout[6] = {NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF};
            const double ip_d_bwd = ip_at_local(lx);
            for (int s = 0; s < 6; ++s) {
                double v = bank[s].query(rd);
                if (v > NEG_INF * 0.5) v -= ip_d_bwd;
                if (ev_it != ev_by_don.end()) {
                    const int ph = SIGMA_PHASE[s];
                    for (const auto& [a_pos, req_ph, log_bf] : ev_it->second) {
                        if (req_ph >= 0 && req_ph != ph) continue;
                        auto cit = bs.ev_acc.find(a_pos);
                        if (cit == bs.ev_acc.end() || cit->second.u12 != is_u12) continue;
                        const double ba = cit->second.v[s];
                        if (ba <= NEG_INF * 0.5) continue;
                        const int ilen = int(a_pos + 2) - int(gx);
                        const double lp = kn.log_prob(ilen);
                        const double ib = intron_pref ? (cit->second.ip - ip_d_bwd) : 0.0;
                        if (lp > NEG_INF * 0.5) {
                            if (log_bf > 1e-6f) v = fb_logaddexp(v, ba + lp + ib + std::log(std::expm1(double(log_bf))));
                        } else {
                            v = fb_logaddexp(v, ba - 14.0 + ib + double(log_bf));
                        }
                    }
                }
                bout[s] = v;
                const double ao = ta.alpha_don_out[size_t(local_di) * 6 + s];
                if (ao <= NEG_INF * 0.5 || v <= NEG_INF * 0.5) continue;
                const bool kept = (ao + v - logZ) >= log_pkeep;
                if (kept) {
                    auto& pd = marg.p_don_tot[global_di];
                    pd = std::min(1.0, pd + std::min(1.0, std::exp(ao + v - logZ)));
                }
                if (kept || ev_it != ev_by_don.end()) {
                    (is_u12 ? marg.hot_dons_u12[s] : marg.hot_dons_u2[s]).push_back({gx, global_di, uint8_t(s), is_u12, ao, ip_d_bwd});
                }
            }
            const bool can_p3_int = (allow_partial_3p && !is_u12 && full_L > gx && (full_L - size_t(gx)) >= size_t(kn.l_min));
            const double w_p3_int = can_p3_int
                ? (im.log_edge_partial + kn.log_survival(int(full_L - size_t(gx))) + (intron_pref ? (total_ip_end - ip_d_bwd) : 0.0))
                : NEG_INF;
            if (can_p3_int) {
                for (int s = 0; s < 6; ++s) {
                    const double ao = ta.alpha_don_out[size_t(local_di) * 6 + s];
                    if (ao > NEG_INF * 0.5 && (ao + w_p3_int - logZ) >= log_pkeep) {
                        auto& pd = marg.p_don_tot[global_di];
                        pd = std::min(1.0, pd + std::min(1.0, std::exp(ao + w_p3_int - logZ)));
                    }
                }
            }
            const double d_base = double(e.bnd_score) + im.log_intron_open;
            const bool is_tagt = (gcode.stop_tag && !is_u12 && lx >= 2 && size_t(lx) + 1 < W &&
                                  seq[lx - 2] == 3 && seq[lx - 1] == 0 && seq[lx] == 2 &&
                                  (seq[lx + 1] == 3 || seq[lx + 1] == 1));
            const int tagt_f = is_tagt ? int((gx - 2) % 3) : -1;
            for (int f = 0; f < 3; ++f) {
                const int ph = intron_phase_at_donor(gx, f);
                const int sig = donor_sigma(seq.data(), lx, ph);
                const double b_tot = fb_logaddexp(bout[sig], w_p3_int);
                if (b_tot <= NEG_INF * 0.5) continue;
                const BwdDonEntry ent{
                    b_tot + d_base,
                    (bout[sig] > NEG_INF * 0.5) ? (bout[sig] + d_base) : NEG_INF,
                    (w_p3_int  > NEG_INF * 0.5) ? (w_p3_int  + d_base) : NEG_INF,
                    end_codon_le_local(f, (is_tagt && f == tagt_f) ? (lx - 2) : lx, pref.pref[f].size()),
                    gx, global_di, uint8_t(sig), false, ev_it != ev_by_don.end(), e.bnd_score, d_base + w_p3_int, 0.0, 0.0
                };
                if (is_tagt && f == tagt_f) bs.pta_b = {true, gx - 2, f, ent};
                else bs.bdon[f].push_back(ent);
            }
            if (use_nc && !is_u12 && (e.flags & 1)) {
                double ncb = NEG_INF;
                if (ev_it != ev_by_don.end()) {
                    for (const auto& [a_pos, req_ph, log_bf] : ev_it->second) {
                        if (req_ph >= 0) continue;
                        auto cit = bs.ev_acc.find(a_pos);
                        if (cit == bs.ev_acc.end() || cit->second.nc <= NEG_INF * 0.5) continue;
                        const int ilen = int(a_pos + 2) - int(gx);
                        const double lp = kn.log_prob(ilen);
                        const double ib = intron_pref ? (cit->second.ip - ip_d_bwd) : 0.0;
                        const double w_int = ((lp > NEG_INF * 0.5) ? (lp + double(log_bf)) : (-14.0 + double(log_bf))) + ib;
                        ncb = fb_logaddexp(ncb, cit->second.nc + w_int);
                    }
                }
                if (ncb > NEG_INF * 0.5) {
                    const double nc_in = ncb + d_base;
                    bs.b_nc_ex = fb_logaddexp(bs.b_nc_ex, nc_in);
                    bs.b_ig = fb_logaddexp(bs.b_ig, nc_in + im.log_lnc_init);
                }
            }
        } else if (e.kind == EV_ACCEPTOR) {
            const uint32_t las = lx + 2;
            const uint32_t gas = gx + 2;
            const bool is_u12 = (e.subtype == 1);
            auto* bank = is_u12 ? bs.bank_u12 : bs.bank_u2;
            const int local_ai = ta.ev_to_acc[i];
            const int global_ai = ta.acc_base + local_ai;
            const bool ev_acc = (e.flags & 1) && (full_ev.evid_introns_by_acc.count(gx) > 0);
            for (int f = 0; f < 3; ++f) adv_bwd(f, las);
            const double agn = get_ag_norm(lx);
            const double a_base = double(e.bnd_score) + agn;
            double bout_f[3] = {NEG_INF, NEG_INF, NEG_INF};
            for (int f = 0; f < 3; ++f) {
                const double ao_f = ta.alpha_acc_out[size_t(local_ai) * 3 + f];
                if (bs.bterm_sc[f] > NEG_INF * 0.5) {
                    bout_f[f] = fb_logaddexp(bout_f[f], bs.bterm_sc[f]);
                    if (ao_f > NEG_INF * 0.5) {
                        const double logp = ao_f + bs.bterm_sc[f] - logZ;
                        if (logp >= log_pkeep || ev_acc) {
                            auto [raw_c, pure_c] = query_exon_cod(f, las, term_cod_end(f), bs.bterm_cross_raw[f], bs.bterm_cross_pure[f]);
                            push_exon(EX_TERM, f, false, bs.bterm_p3[f], 0, gas, bs.bterm_end[f], global_ai, -1, logp, ev_acc,
                                      a_base + raw_c + bs.bterm_bnd[f], pure_c, raw_c);
                        }
                    }
                }
                double long_tot = NEG_INF;
                for (size_t j = 0; j < bs.bdon[f].size(); ++j) {
                    const auto& d = bs.bdon[f][j];
                    if (d.d_pos >= gas + 3) {
                        const double ep = d.is_long ? IntronModel::EXON_DEF_FLOOR : im.exon_def_log_prior(d.d_pos - gas);
                        const double dv = d.sc + ep;
                        bout_f[f] = fb_logaddexp(bout_f[f], dv);
                        if (!d.is_long && ao_f > NEG_INF * 0.5) {
                            const bool ev_bounded = ev_acc && d.ev;
                            if (d.sc_spl > NEG_INF * 0.5) {
                                const double logp_s = ao_f + d.sc_spl + ep - logZ;
                                if (logp_s >= log_pkeep || ev_bounded) {
                                    auto [raw_c, pure_c] = query_exon_cod(f, las, d.d_pos, d.cross_raw, d.cross_pure);
                                    push_exon(EX_INTERNAL, f, false, false, d.sig, gas, d.d_pos, global_ai, d.di, logp_s, ev_bounded,
                                              a_base + raw_c + ep + double(d.d_bnd) + im.log_intron_open, pure_c, raw_c);
                                }
                            }
                            if (d.sc_p3 > NEG_INF * 0.5) {
                                const double logp_p3 = ao_f + d.sc_p3 + ep - logZ;
                                if (logp_p3 >= log_pkeep) {
                                    auto [raw_c, pure_c] = query_exon_cod(f, las, d.d_pos, d.cross_raw, d.cross_pure);
                                    push_exon(EX_TERM, f, false, true, 0, gas, d.d_pos, global_ai, d.di, logp_p3, false,
                                              a_base + raw_c + ep + d.d_p3_llr, pure_c, raw_c);
                                }
                            }
                        }
                    }
                    if (d.is_long || d.d_pos >= gas + long_ex_cut) {
                        long_tot = fb_logaddexp(long_tot, d.sc);
                    }
                }
                if (long_tot > NEG_INF * 0.5) {
                    const double long_keep_cut = long_tot + log_pkeep - 1e-6;
                    int first_long = -1;
                    size_t w = 0;
                    for (size_t j = 0; j < bs.bdon[f].size(); ++j) {
                        auto& d = bs.bdon[f][j];
                        const bool past = (d.is_long || d.d_pos >= gas + long_ex_cut);
                        if (past && !d.ev && (d.is_long || d.sc < long_keep_cut)) {
                            d.is_long = true;
                            if (first_long < 0) { first_long = int(w); if (w != j) bs.bdon[f][w] = d; ++w; }
                            else {
                                bs.bdon[f][first_long].sc = fb_logaddexp(bs.bdon[f][first_long].sc, d.sc);
                                bs.bdon[f][first_long].sc_spl = fb_logaddexp(bs.bdon[f][first_long].sc_spl, d.sc_spl);
                                bs.bdon[f][first_long].sc_p3 = fb_logaddexp(bs.bdon[f][first_long].sc_p3, d.sc_p3);
                            }
                        } else {
                            if (w != j) bs.bdon[f][w] = d;
                            ++w;
                        }
                    }
                    bs.bdon[f].resize(w);
                }
            }
            const uint32_t ra = rev_r(gas);
            EvSite es;
            const double ip_as_bwd = ip_at_local(las);
            for (int s = 0; s < 6; ++s) {
                if (!sigma_allows_acceptor(s, seq.data(), las, W, gcode)) continue;
                const int ph = SIGMA_PHASE[s];
                const int fn = exon_frame_after_intron(gas, ph);
                if (bout_f[fn] <= NEG_INF * 0.5) continue;
                const double bin = bout_f[fn] + a_base;
                es.v[s] = bin;
                bank[s].enqueue(ra, bin + ip_as_bwd);
                const double ain = ta.alpha_acc_in[size_t(local_ai) * 6 + s];
                if (ain <= NEG_INF * 0.5) continue;
                const bool kept = (ain + bin - logZ) >= log_pkeep;
                if (kept) {
                    auto& pa = marg.p_acc_tot[global_ai];
                    pa = std::min(1.0, pa + std::min(1.0, std::exp(ain + bin - logZ)));
                }
                if (kept || ev_acc) {
                    (is_u12 ? marg.hot_accs_u12[s] : marg.hot_accs_u2[s]).push_back({gx, global_ai, uint8_t(s), uint8_t(fn), is_u12, bin, ip_as_bwd});
                }
                if (allow_partial_5p && !is_u12 && (s == 0 || s == 2 || s == 5) && int(gas) >= kn.l_min) {
                    const double w_p5_int = im.log_gene_init + im.log_edge_partial - 1.0986122886681098
                                          + kn.log_survival(int(gas)) + (intron_pref ? ip_as_bwd : 0.0);
                    const double tot_p5 = w_p5_int + bin;
                    bs.b_p5_int_acc = fb_logaddexp(bs.b_p5_int_acc, tot_p5);
                    if ((tot_p5 - logZ) >= log_pkeep) {
                        const uint8_t iph = uint8_t((3 - ph) % 3);
                        if (bs.bterm_sc[fn] > NEG_INF * 0.5) {
                            const double lp_t = w_p5_int + a_base + bs.bterm_sc[fn] - logZ;
                            if (lp_t >= log_pkeep) {
                                auto [raw_c, pure_c] = query_exon_cod(fn, las, term_cod_end(fn), bs.bterm_cross_raw[fn], bs.bterm_cross_pure[fn]);
                                push_exon(EX_SINGLE, fn, true, bs.bterm_p3[fn], 0, gas, bs.bterm_end[fn], global_ai, -1, lp_t, false,
                                          w_p5_int + a_base + raw_c + bs.bterm_bnd[fn], pure_c, raw_c, iph);
                            }
                        }
                        for (const auto& d : bs.bdon[fn]) {
                            if (!d.is_long && d.d_pos >= gas + 3) {
                                const double ep = im.exon_def_log_prior(d.d_pos - gas);
                                if (d.sc_spl > NEG_INF * 0.5) {
                                    const double lp_s = w_p5_int + a_base + ep + d.sc_spl - logZ;
                                    if (lp_s >= log_pkeep) {
                                        auto [raw_c, pure_c] = query_exon_cod(fn, las, d.d_pos, d.cross_raw, d.cross_pure);
                                        push_exon(EX_INIT, fn, true, false, d.sig, gas, d.d_pos, global_ai, d.di, lp_s, false,
                                                  w_p5_int + a_base + raw_c + ep + double(d.d_bnd) + im.log_intron_open, pure_c, raw_c, iph);
                                    }
                                }
                                if (d.sc_p3 > NEG_INF * 0.5) {
                                    const double lp_p3 = w_p5_int + a_base + ep + d.sc_p3 - logZ;
                                    if (lp_p3 >= log_pkeep) {
                                        auto [raw_c, pure_c] = query_exon_cod(fn, las, d.d_pos, d.cross_raw, d.cross_pure);
                                        push_exon(EX_SINGLE, fn, true, true, 0, gas, d.d_pos, global_ai, d.di, lp_p3, false,
                                                  w_p5_int + a_base + raw_c + ep + d.d_p3_llr, pure_c, raw_c, iph);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (ev_acc) {
                es.u12 = is_u12;
                es.ip = ip_as_bwd;
                if (use_nc && !is_u12) {
                    const double ncout = fb_logaddexp(bs.b_nc_ex, bs.b_ig);
                    if (ncout > NEG_INF * 0.5) es.nc = ncout + a_base;
                }
                bs.ev_acc[gx] = es;
            }
        } else if (e.kind == EV_START) {
            const int f = int(gx % 3);
            adv_bwd(f, lx);
            const double so_a = ta.alpha_sta_out[ta.ev_to_sta[i]];
            double bout = NEG_INF;
            if (bs.bterm_sc[f] > NEG_INF * 0.5) {
                bout = fb_logaddexp(bout, bs.bterm_sc[f]);
                const double logp = so_a + bs.bterm_sc[f] - logZ;
                if (so_a > NEG_INF * 0.5 && logp >= log_pkeep) {
                    auto [raw_c, pure_c] = query_exon_cod(f, lx, term_cod_end(f), bs.bterm_cross_raw[f], bs.bterm_cross_pure[f]);
                    push_exon(EX_SINGLE, f, false, bs.bterm_p3[f], 0, gx, bs.bterm_end[f], -1, -1, logp, false,
                              im.log_gene_init + double(e.bnd_score) + raw_c + bs.bterm_bnd[f], pure_c, raw_c);
                }
            }
            for (const auto& d : bs.bdon[f]) {
                if (d.d_pos >= gx + 3) {
                    bout = fb_logaddexp(bout, d.sc);
                    if (!d.is_long && so_a > NEG_INF * 0.5) {
                        if (d.sc_spl > NEG_INF * 0.5) {
                            const double lp_s = so_a + d.sc_spl - logZ;
                            if (lp_s >= log_pkeep || d.ev) {
                                auto [raw_c, pure_c] = query_exon_cod(f, lx, d.d_pos, d.cross_raw, d.cross_pure);
                                push_exon(EX_INIT, f, false, false, d.sig, gx, d.d_pos, -1, d.di, lp_s, d.ev,
                                          im.log_gene_init + double(e.bnd_score) + raw_c + double(d.d_bnd) + im.log_intron_open, pure_c, raw_c);
                            }
                        }
                        if (d.sc_p3 > NEG_INF * 0.5) {
                            const double lp_p3 = so_a + d.sc_p3 - logZ;
                            if (lp_p3 >= log_pkeep) {
                                auto [raw_c, pure_c] = query_exon_cod(f, lx, d.d_pos, d.cross_raw, d.cross_pure);
                                push_exon(EX_SINGLE, f, false, true, 0, gx, d.d_pos, -1, d.di, lp_p3, false,
                                          im.log_gene_init + double(e.bnd_score) + raw_c + d.d_p3_llr, pure_c, raw_c);
                            }
                        }
                    }
                }
            }
            if (bout > NEG_INF * 0.5) {
                if (so_a > NEG_INF * 0.5 && (so_a + bout - logZ) >= log_pkeep) {
                    marg.p_sta_map[gx] = std::min(1.0, std::exp(so_a + bout - logZ));
                }
                bs.b_ig = fb_logaddexp(bs.b_ig, im.log_gene_init + double(e.bnd_score) + bout);
            }
        } else if (e.kind == EV_LEFT_EDGE && allow_partial_5p) {
            for (int f = 0; f < 3; ++f) {
                adv_bwd(f, size_t(f));
                const double so_a = ta.alpha_p5_out[f];
                const uint8_t iph = uint8_t((3 - f) % 3);
                double bout = NEG_INF;
                if (bs.bterm_sc[f] > NEG_INF * 0.5) {
                    bout = fb_logaddexp(bout, bs.bterm_sc[f]);
                    const double logp = so_a + bs.bterm_sc[f] - logZ;
                    if (so_a > NEG_INF * 0.5 && logp >= log_pkeep) {
                        auto [raw_c, pure_c] = query_exon_cod(f, uint32_t(f), term_cod_end(f), bs.bterm_cross_raw[f], bs.bterm_cross_pure[f]);
                        push_exon(EX_SINGLE, f, true, bs.bterm_p3[f], 0, uint32_t(f), bs.bterm_end[f], -1, -1, logp, false,
                                  im.log_gene_init + im.log_edge_partial + raw_c + bs.bterm_bnd[f], pure_c, raw_c, iph);
                    }
                }
                for (const auto& d : bs.bdon[f]) {
                    if (d.d_pos >= uint32_t(f) + 3) {
                        bout = fb_logaddexp(bout, d.sc);
                        if (!d.is_long && so_a > NEG_INF * 0.5) {
                            if (d.sc_spl > NEG_INF * 0.5) {
                                const double lp_s = so_a + d.sc_spl - logZ;
                                if (lp_s >= log_pkeep || d.ev) {
                                    auto [raw_c, pure_c] = query_exon_cod(f, uint32_t(f), d.d_pos, d.cross_raw, d.cross_pure);
                                    push_exon(EX_INIT, f, true, false, d.sig, uint32_t(f), d.d_pos, -1, d.di, lp_s, d.ev,
                                              im.log_gene_init + im.log_edge_partial + raw_c + double(d.d_bnd) + im.log_intron_open, pure_c, raw_c, iph);
                                }
                            }
                            if (d.sc_p3 > NEG_INF * 0.5) {
                                const double lp_p3 = so_a + d.sc_p3 - logZ;
                                if (lp_p3 >= log_pkeep) {
                                    auto [raw_c, pure_c] = query_exon_cod(f, uint32_t(f), d.d_pos, d.cross_raw, d.cross_pure);
                                    push_exon(EX_SINGLE, f, true, true, 0, uint32_t(f), d.d_pos, -1, d.di, lp_p3, false,
                                              im.log_gene_init + im.log_edge_partial + raw_c + d.d_p3_llr, pure_c, raw_c, iph);
                                }
                            }
                        }
                    }
                }
                if (bout > NEG_INF * 0.5) bs.b_ig = fb_logaddexp(bs.b_ig, im.log_gene_init + im.log_edge_partial + bout);
            }
            if (bs.b_p5_int_acc > NEG_INF * 0.5) bs.b_ig = fb_logaddexp(bs.b_ig, bs.b_p5_int_acc);
        }
    }

    // Advance the exons still open at the left seam to it, and bank the coding nats this tile contributed to each
    if (core_lo > 0) {
        const size_t l_lo = core_lo - pad_lo;
        for (int f = 0; f < 3; ++f) {
            const size_t k_lo = first_codon_ge_local(f, l_lo);
            adv_bwd(f, l_lo);
            auto add_cross = [&](size_t ge, double& cross_raw, double& cross_pure) {
                const size_t k_end = seam_end_codon(f, ge);
                if (k_end <= k_lo) return;
                const double raw = pref.pref[f][k_end] - pref.pref[f][k_lo];
                cross_raw += raw;
                cross_pure += raw - (pref.uex_pref[f].empty() ? 0.0 : (pref.uex_pref[f][k_end] - pref.uex_pref[f][k_lo]));
            };
            if (bs.bterm_sc[f] > NEG_INF * 0.5) add_cross(term_cod_end(f), bs.bterm_cross_raw[f], bs.bterm_cross_pure[f]);
            for (auto& d : bs.bdon[f]) add_cross(d.d_pos, d.cross_raw, d.cross_pure);
        }
        const uint32_t r_lo = rev_r(uint32_t(core_lo));
        for (int s = 0; s < 6; ++s) {
            bs.bank_u2[s].flush_up_to(r_lo);
            bs.bank_u12[s].flush_up_to(r_lo);
        }
        for (auto it = bs.ev_acc.begin(); it != bs.ev_acc.end(); ) {
            bool live = false;
            for (const auto& iv : full_ev.evid_introns_by_acc.at(it->first)) live = live || (size_t(std::get<0>(iv)) < core_lo);
            it = live ? std::next(it) : bs.ev_acc.erase(it);
        }
    }
}

// ============================================================================
// Shared Sparse Global MEA DAG + Cap-Free Intron Graph + Multi-Isoform K-Best
// ============================================================================
inline DecodeResult solve_mea_dag_and_isoforms(
    const std::string& chrom_name,
    char strand_char,
    size_t full_L,
    const StrandEvidence& ev,
    const EvByDon& ev_by_don,
    const SOEIntronKernel& kn,
    double logZ,
    double log_pkeep,
    FBMarginals& marg
) {
    constexpr double MEA_THRESH = 0.50;
    DecodeResult out;
    if (marg.cand_exons.empty()) return out;

    // ==================== SPARSE CAP-FREE HOT-INTRON EDGES ====================
    struct DNode { uint32_t pos; int di; uint8_t sig; };
    struct ANode { uint32_t pos; int ai; uint8_t sig; uint8_t f_next; };
    std::vector<DNode> dnodes;
    std::vector<ANode> anodes;
    std::unordered_map<uint64_t, int> dkey_to_id;
    auto mk_key = [](int idx, int sig) noexcept -> uint64_t {
        return (uint64_t(uint32_t(idx)) << 3) | uint64_t(sig);
    };

    struct MEAIntron { int dnode; int anode; double post; double llr; double ib; float ev_bf; float rna_ev_bf; bool rna_alt_only; };
    std::vector<MEAIntron> cand_introns;
    cand_introns.reserve(std::min<size_t>(4096, marg.cand_exons.size()));

    auto build_introns = [&](std::vector<HotDon>& hds, std::vector<HotAcc>& has, int sig) {
        if (hds.empty() || has.empty()) return;
        // Sort ascending by global coordinate (handles arbitrary tile order cleanly!)
        std::sort(hds.begin(), hds.end(), [](const HotDon& a, const HotDon& b) { return a.pos < b.pos; });
        std::sort(has.begin(), has.end(), [](const HotAcc& a, const HotAcc& b) { return a.pos < b.pos; });
        std::vector<int> dn_ids(hds.size()), an_ids(has.size());
        for (size_t u = 0; u < hds.size(); ++u) {
            dn_ids[u] = int(dnodes.size());
            dkey_to_id[mk_key(hds[u].di, sig)] = dn_ids[u];
            dnodes.push_back({hds[u].pos, hds[u].di, uint8_t(sig)});
        }
        for (size_t v = 0; v < has.size(); ++v) {
            an_ids[v] = int(anodes.size());
            anodes.push_back({has[v].pos, has[v].ai, uint8_t(sig), has[v].f_next});
        }
        // Max-tree over acceptors of (beta_in + ip_val). A subtree is skipped when even its best acceptor, placed at the
        // subtree's nearest position (log_prob_upper is non-increasing in length), cannot reach the posterior floor.
        // The search is lossless at any intron length and stays near-linear when the cumulative intron-body potential
        // drifts upward along the chromosome, where a single suffix maximum would never let the scan stop.
        const size_t nv = has.size();
        std::vector<double> mx_tree(2 * std::bit_ceil(nv), NEG_INF);
        const size_t leaf0 = mx_tree.size() / 2;
        for (size_t v = 0; v < nv; ++v) mx_tree[leaf0 + v] = has[v].beta_in + has[v].ip_val;
        for (size_t k = leaf0; k-- > 1; ) mx_tree[k] = std::max(mx_tree[2 * k], mx_tree[2 * k + 1]);
        const double lp_best = kn.log_prob_upper(kn.l_min);

        const int ph = SIGMA_PHASE[sig];
        size_t v_lo = 0;
        for (size_t u = 0; u < hds.size(); ++u) {
            const auto& hd = hds[u];
            while (v_lo < has.size() && has[v_lo].pos + 2 < hd.pos + uint32_t(kn.l_min)) ++v_lo;
            auto eit = ev_by_don.find(hd.pos);
            const bool has_ev_d = (eit != ev_by_don.end());
            // Joint log-posterior of intron (u, v); kept above the floor, or below it as an RNA-supported alternative
            auto try_pair = [&](size_t v, double lp0, float bf, float rna) {
                const auto& ha = has[v];
                const double ib = ha.ip_val - hd.ip_val;
                const double llr = lp0 + ib + double(bf);
                const double logp = hd.alpha_out + llr + ha.beta_in - logZ;
                const bool kept = (logp >= log_pkeep);
                if (kept || rna > 0.0f) {
                    cand_introns.push_back({dn_ids[u], an_ids[v], std::min(1.0, std::exp(logp)), llr, ib, bf, rna, !kept});
                }
            };
            auto is_evidence_pair = [&](uint32_t acc_pos) {
                if (!has_ev_d) return false;
                for (const auto& [apos, rph, lbf] : eit->second) {
                    if (apos == acc_pos && (rph < 0 || rph == ph)) return true;
                }
                return false;
            };

            const double base = hd.alpha_out - hd.ip_val - logZ;
            struct Node { size_t k, lo, hi; };
            Node stack[2 * 64];
            int sp = 0;
            stack[sp++] = {1, 0, leaf0};
            while (sp > 0) {
                const Node nd = stack[--sp];
                const size_t v0 = std::max(nd.lo, v_lo);
                if (nd.hi <= v_lo || v0 >= nv || base + lp_best + mx_tree[nd.k] < log_pkeep) continue;
                const int ilen = int(has[v0].pos + 2 - hd.pos);
                if (base + kn.log_prob_upper(ilen) + mx_tree[nd.k] < log_pkeep) continue;
                if (nd.hi - nd.lo == 1) {
                    if (!is_evidence_pair(has[v0].pos)) try_pair(v0, kn.log_prob(ilen), 0.0f, 0.0f);
                    continue;
                }
                const size_t mid = (nd.lo + nd.hi) / 2;
                stack[sp++] = {2 * nd.k + 1, mid, nd.hi};
                stack[sp++] = {2 * nd.k, nd.lo, mid};
            }
            // Evidence-supported introns are looked up directly: their Bayes factor is not part of the bound above
            if (has_ev_d) {
                for (const auto& [apos, rph, lbf] : eit->second) {
                    if (rph >= 0 && rph != ph) continue;
                    const uint32_t ap = apos;
                    auto vit = std::lower_bound(has.begin(), has.end(), ap, [](const HotAcc& a, uint32_t p) { return a.pos < p; });
                    const int ilen = int(ap + 2) - int(hd.pos);
                    if (vit == has.end() || vit->pos != ap || ilen <= 0) continue;
                    const double lp0 = kn.log_prob(ilen);
                    const float bf = std::max(0.0f, lbf);
                    auto rit = ev.rna_junc_map.find(StrandEvidence::pack_pair(hd.pos, ap));
                    const float rna = (rit != ev.rna_junc_map.end()) ? std::min(bf, rit->second) : 0.0f;
                    try_pair(size_t(vit - has.begin()), (lp0 > NEG_INF * 0.5) ? lp0 : -14.0, bf, rna);
                }
            }
        }
    };
    for (int s = 0; s < 6; ++s) {
        build_introns(marg.hot_dons_u2[s], marg.hot_accs_u2[s], s);
        build_introns(marg.hot_dons_u12[s], marg.hot_accs_u12[s], s);
    }

    // ==================== EXACT NON-OVERLAPPING DAG MEA DP ====================
    struct Step { uint32_t pos; uint8_t kind; uint32_t idx; }; // 0=IG_END, 1=DON_END, 2=INTRON, 3=EX_START
    std::vector<Step> steps;
    steps.reserve(marg.cand_exons.size() * 2 + cand_introns.size());
    for (uint32_t ei = 0; ei < marg.cand_exons.size(); ++ei) {
        const auto& ex = marg.cand_exons[ei];
        if (ex.alt_only) continue;
        steps.push_back({ex.s, 3, ei});
        steps.push_back({ex.e, uint8_t((ex.type == EX_SINGLE || ex.type == EX_TERM) ? 0 : 1), ei});
    }
    for (uint32_t ii = 0; ii < cand_introns.size(); ++ii) {
        if (!cand_introns[ii].rna_alt_only) {
            steps.push_back({anodes[cand_introns[ii].anode].pos + 2, 2, ii});
        }
    }
    std::sort(steps.begin(), steps.end(), [](const Step& a, const Step& b) {
        if (a.pos != b.pos) return a.pos < b.pos;
        if (a.kind != b.kind) return a.kind < b.kind;
        return a.idx < b.idx;
    });

    struct Trace { int prev; uint8_t is_intron; uint32_t idx; };
    std::vector<Trace> tr;
    tr.reserve(marg.cand_exons.size() + cand_introns.size() + 8);
    auto add_tr = [&](int prev, uint8_t is_i, uint32_t idx) -> int {
        const int id = int(tr.size());
        tr.push_back({prev, is_i, idx});
        return id;
    };

    double dp_ig = 0.0;
    int dp_ig_id = -1;
    std::vector<double> dp_don(dnodes.size(), NEG_INF), dp_acc(anodes.size(), NEG_INF);
    std::vector<int> dp_don_id(dnodes.size(), -1), dp_acc_id(anodes.size(), -1);
    std::vector<double> ex_in_sc(marg.cand_exons.size(), NEG_INF);
    std::vector<int> ex_in_id(marg.cand_exons.size(), -1);

    std::unordered_map<uint64_t, std::vector<int>> af_to_anodes;
    for (size_t u = 0; u < anodes.size(); ++u) {
        const uint64_t ky = (uint64_t(uint32_t(anodes[u].ai)) << 2) | uint64_t(anodes[u].f_next);
        af_to_anodes[ky].push_back(int(u));
    }
    std::vector<int> ex_dnode(marg.cand_exons.size(), -1);
    for (size_t ei = 0; ei < marg.cand_exons.size(); ++ei) {
        const auto& ex = marg.cand_exons[ei];
        if (ex.type == EX_INIT || ex.type == EX_INTERNAL) {
            auto it = dkey_to_id.find(mk_key(ex.don_id, ex.don_sig));
            if (it != dkey_to_id.end()) ex_dnode[ei] = it->second;
        }
    }

    auto get_pdon = [&](int di) noexcept -> double {
        auto it = marg.p_don_tot.find(di);
        return (it != marg.p_don_tot.end()) ? it->second : 0.0;
    };
    auto get_pacc = [&](int ai) noexcept -> double {
        auto it = marg.p_acc_tot.find(ai);
        return (it != marg.p_acc_tot.end()) ? it->second : 0.0;
    };

    auto ex_gain = [&](const MEAExon& ex) -> double {
        double g = ex.post - MEA_THRESH;
        if ((ex.type == EX_SINGLE || ex.type == EX_INIT) && !ex.is_p5) {
            auto it = marg.p_sta_map.find(ex.s);
            g += ((it != marg.p_sta_map.end()) ? it->second : ex.post) - MEA_THRESH;
        } else if (ex.type == EX_INTERNAL || ex.type == EX_TERM || (ex.is_p5 && ex.acc_id >= 0)) {
            g += get_pacc(ex.acc_id) - MEA_THRESH;
        }
        if ((ex.type == EX_SINGLE || ex.type == EX_TERM) && !ex.is_p3) {
            auto it = marg.p_stop_map.find(ex.e);
            g += ((it != marg.p_stop_map.end()) ? it->second : ex.post) - MEA_THRESH;
        } else if (ex.type == EX_INIT || ex.type == EX_INTERNAL || (ex.is_p3 && ex.don_id >= 0)) {
            g += get_pdon(ex.don_id) - MEA_THRESH;
        }
        return g;
    };

    for (const auto& st : steps) {
        if (st.kind == 0) {
            const uint32_t ei = st.idx;
            if (ex_in_sc[ei] <= NEG_INF * 0.5) continue;
            const double v = ex_in_sc[ei] + ex_gain(marg.cand_exons[ei]);
            if (v > dp_ig) { dp_ig = v; dp_ig_id = add_tr(ex_in_id[ei], 0, ei); }
        } else if (st.kind == 1) {
            const uint32_t ei = st.idx;
            const int dn = ex_dnode[ei];
            if (dn < 0 || ex_in_sc[ei] <= NEG_INF * 0.5) continue;
            const double v = ex_in_sc[ei] + ex_gain(marg.cand_exons[ei]);
            if (v > dp_don[dn]) { dp_don[dn] = v; dp_don_id[dn] = add_tr(ex_in_id[ei], 0, ei); }
        } else if (st.kind == 2) {
            const auto& in = cand_introns[st.idx];
            if (dp_don[in.dnode] <= NEG_INF * 0.5) continue;
            const double v = dp_don[in.dnode] + (in.post - MEA_THRESH);
            if (v > dp_acc[in.anode]) { dp_acc[in.anode] = v; dp_acc_id[in.anode] = add_tr(dp_don_id[in.dnode], 1, st.idx); }
        } else {
            const uint32_t ei = st.idx;
            const auto& ex = marg.cand_exons[ei];
            if (ex.type == EX_SINGLE || ex.type == EX_INIT) {
                ex_in_sc[ei] = dp_ig;
                ex_in_id[ei] = dp_ig_id;
            } else {
                const uint64_t ky = (uint64_t(uint32_t(ex.acc_id)) << 2) | uint64_t(ex.frame);
                auto it = af_to_anodes.find(ky);
                if (it != af_to_anodes.end()) {
                    double best = NEG_INF;
                    int bid = -1;
                    for (int an : it->second) {
                        if (dp_acc[an] > best) { best = dp_acc[an]; bid = dp_acc_id[an]; }
                    }
                    ex_in_sc[ei] = best;
                    ex_in_id[ei] = bid;
                }
            }
        }
    }

    out.total_score_nats = dp_ig;
    std::vector<int> path;
    for (int cur = dp_ig_id; cur >= 0; cur = tr[cur].prev) path.push_back(cur);
    std::reverse(path.begin(), path.end());

    // Exon and intron ids of each primary gene, for the isoform pass below
    struct Locus { std::vector<uint32_t> exons, introns; };
    std::vector<Locus> loci;
    Locus cur_l;

    auto to_fwd_exons = [&](const std::vector<std::pair<uint32_t, uint32_t>>& sex) {
        if (strand_char != '-') return sex;
        std::vector<std::pair<uint32_t, uint32_t>> fwd;
        fwd.reserve(sex.size());
        for (auto rit = sex.rbegin(); rit != sex.rend(); ++rit) {
            fwd.push_back({uint32_t(full_L - rit->second), uint32_t(full_L - rit->first)});
        }
        return fwd;
    };

    PredictedGene cur_g;
    double cur_pure = 0.0, cur_raw = 0.0;
    bool in_g = false;
    auto finish = [&]() {
        if (!cur_g.exons.empty()) {
            size_t tot = 0;
            for (const auto& [s, e] : cur_g.exons) tot += (e > s) ? (e - s) : 0;
            cur_g.coding_nats = cur_pure;
            cur_g.score_nats -= (cur_raw - cur_pure);
            cur_g.exons = to_fwd_exons(cur_g.exons);
            if (tot >= 60) {
                loci.push_back(std::move(cur_l));
                out.genes.push_back(std::move(cur_g));
            }
        }
        cur_l = Locus{};
        cur_g = PredictedGene{};
        cur_pure = 0.0; cur_raw = 0.0;
        in_g = false;
    };

    for (int tid : path) {
        const auto& t = tr[tid];
        if (t.is_intron) {
            if (in_g) {
                cur_l.introns.push_back(t.idx);
                cur_g.score_nats += cand_introns[t.idx].llr - cand_introns[t.idx].ib;
                cur_g.evidence_nats += double(cand_introns[t.idx].ev_bf);
                cur_g.rna_evidence_nats += double(cand_introns[t.idx].rna_ev_bf);
            }
        } else {
            const auto& ex = marg.cand_exons[t.idx];
            if (ex.type == EX_SINGLE || ex.type == EX_INIT) {
                if (in_g) finish();
                in_g = true;
                cur_g = PredictedGene{};
                cur_g.chrom = chrom_name;
                cur_g.strand = strand_char;
                cur_g.partial_5p = (ex.is_p5 != 0);
                cur_g.init_phase = ex.is_p5 ? ex.pad : 0;
            }
            if (in_g) {
                cur_g.exons.push_back({ex.s, ex.e});
                cur_l.exons.push_back(t.idx);
                cur_g.score_nats += ex.llr;
                cur_pure += ex.pure_cod;
                cur_raw += ex.raw_cod;
                if (ex.type == EX_SINGLE || ex.type == EX_TERM) {
                    cur_g.partial_3p = (ex.is_p3 != 0);
                    finish();
                }
            }
        }
    }
    if (in_g) finish();

    // ==================== RNA-SUPPORTED ALTERNATIVE ISOFORMS (.t2, .t3, ...) ====================
    // For each RNA junction (donor, acceptor) inside a locus that its primary transcript does not use, find the best
    // complete transcript through that junction. The search graph is the primary transcript, in whatever reading frame
    // an upstream change leaves it, plus its RNA-supported alternatives, so an isoform can differ from .t1 only where
    // reads say so, and several alternative junctions may combine (mutually exclusive exons). Prefix and suffix
    // maximize one objective, the single-gene log-likelihood ratio of the decoder (exon and intron terms both with
    // their neural part). The weakest alternative junction of the result is recorded as alt_rna_nats and tested
    // genome-wide by the caller.
    if (std::none_of(cand_introns.begin(), cand_introns.end(), [](const MEAIntron& in) { return in.rna_ev_bf > 0.0f; })) return out;
    std::vector<uint32_t> ex_by_s(marg.cand_exons.size());
    std::iota(ex_by_s.begin(), ex_by_s.end(), 0u);
    std::sort(ex_by_s.begin(), ex_by_s.end(), [&](uint32_t a, uint32_t b) {
        const auto& ea = marg.cand_exons[a]; const auto& eb = marg.cand_exons[b];
        return (ea.s != eb.s) ? (ea.s < eb.s) : (a < b);
    });
    static const std::vector<int> NO_NODES;
    auto anodes_of = [&](const MEAExon& ex) -> const std::vector<int>& {
        if (ex.acc_id < 0) return NO_NODES;
        auto it = af_to_anodes.find((uint64_t(uint32_t(ex.acc_id)) << 2) | uint64_t(ex.frame));
        return (it != af_to_anodes.end()) ? it->second : NO_NODES;
    };

    std::vector<double> pre_don(dnodes.size(), NEG_INF), suf_acc(anodes.size(), NEG_INF);
    std::vector<int> pre_don_ex(dnodes.size(), -1), suf_acc_ex(anodes.size(), -1);
    std::vector<int> ex_in(marg.cand_exons.size(), -1), ex_out(marg.cand_exons.size(), -1);
    std::vector<uint32_t> in_by_d(cand_introns.size());
    std::iota(in_by_d.begin(), in_by_d.end(), 0u);
    auto don_pos = [&](uint32_t ii) { return dnodes[cand_introns[ii].dnode].pos; };
    auto acc_end = [&](uint32_t ii) { return anodes[cand_introns[ii].anode].pos + 2; };
    std::sort(in_by_d.begin(), in_by_d.end(), [&](uint32_t a, uint32_t b) {
        return (don_pos(a) != don_pos(b)) ? (don_pos(a) < don_pos(b)) : (a < b);
    });

    for (size_t li = 0; li < loci.size(); ++li) {
        const Locus& lc = loci[li];
        if (lc.introns.empty()) continue;
        const uint32_t s_lo = marg.cand_exons[lc.exons.front()].s, s_hi = marg.cand_exons[lc.exons.back()].e;
        std::set<std::pair<uint32_t, uint32_t>> t1_junc, t1_exon;
        std::set<uint32_t> t1_don;
        std::map<uint32_t, uint8_t> t1_acc_frame;
        for (uint32_t ii : lc.introns) { t1_junc.insert({don_pos(ii), acc_end(ii)}); t1_don.insert(don_pos(ii)); }
        for (uint32_t ei : lc.exons) {
            const auto& ex = marg.cand_exons[ei];
            t1_exon.insert({ex.s, ex.e});
            if (ex.acc_id >= 0) t1_acc_frame[ex.s] = ex.frame;
        }

        std::vector<uint32_t> alts;
        std::unordered_map<int, std::vector<uint32_t>> into_acc, out_of_don;
        for (auto it = std::lower_bound(in_by_d.begin(), in_by_d.end(), s_lo, [&](uint32_t ii, uint32_t p) { return don_pos(ii) < p; });
             it != in_by_d.end() && don_pos(*it) < s_hi; ++it) {
            const uint32_t ii = *it;
            if (acc_end(ii) >= s_hi) continue;
            const bool own = t1_junc.count({don_pos(ii), acc_end(ii)}) > 0;
            if (!own && !(cand_introns[ii].rna_ev_bf > 0.0f)) continue;
            if (!own) alts.push_back(ii);
            into_acc[cand_introns[ii].anode].push_back(ii);
            out_of_don[cand_introns[ii].dnode].push_back(ii);
        }
        if (alts.empty()) continue;

        // Admit .t1's exons in any frame, exons with a splice site .t1 does not use (reachable only through an RNA
        // junction), and the new terminal exon a frame change opens at one of .t1's acceptors.
        std::vector<uint32_t> exs;
        for (auto it = std::lower_bound(ex_by_s.begin(), ex_by_s.end(), s_lo, [&](uint32_t ei, uint32_t p) {
                 return marg.cand_exons[ei].s < p; });
             it != ex_by_s.end() && marg.cand_exons[*it].s < s_hi; ++it) {
            const auto& ex = marg.cand_exons[*it];
            if (ex.type == EX_SINGLE || ex.e > s_hi) continue;
            const auto af = t1_acc_frame.find(ex.s);
            const bool new_acc = (ex.acc_id >= 0 && af == t1_acc_frame.end());
            const bool new_don = (ex.don_id >= 0 && !t1_don.count(ex.e));
            const bool new_term = (ex.type == EX_TERM && af != t1_acc_frame.end() && af->second != ex.frame);
            const bool own = (ex.type == EX_INIT) ? (*it == lc.exons.front()) : (t1_exon.count({ex.s, ex.e}) > 0);
            if (own || new_acc || new_don || new_term) exs.push_back(*it);
        }

        for (uint32_t ei : exs) { // ascending start: every donor upstream of ex.s is final
            const auto& ex = marg.cand_exons[ei];
            double best = (ex.type == EX_INIT) ? 0.0 : NEG_INF;
            for (int an : anodes_of(ex)) {
                for (uint32_t ii : into_acc[an]) {
                    if (pre_don_ex[cand_introns[ii].dnode] < 0) continue;
                    const double v = pre_don[cand_introns[ii].dnode] + cand_introns[ii].llr;
                    if (v > best) { best = v; ex_in[ei] = int(ii); }
                }
            }
            const int dn = ex_dnode[ei];
            if (dn < 0 || (ex.type != EX_INIT && ex_in[ei] < 0)) continue;
            best += ex.llr;
            if (best > pre_don[dn]) { pre_don[dn] = best; pre_don_ex[dn] = int(ei); }
        }
        for (size_t q = exs.size(); q-- > 0; ) { // descending start: every acceptor downstream of ex.e is final
            const uint32_t ei = exs[q];
            const auto& ex = marg.cand_exons[ei];
            double best = (ex.type == EX_TERM) ? 0.0 : NEG_INF;
            if (ex_dnode[ei] >= 0) {
                for (uint32_t ii : out_of_don[ex_dnode[ei]]) {
                    if (suf_acc_ex[cand_introns[ii].anode] < 0) continue;
                    const double v = suf_acc[cand_introns[ii].anode] + cand_introns[ii].llr;
                    if (v > best) { best = v; ex_out[ei] = int(ii); }
                }
            }
            if (ex.type != EX_TERM && ex_out[ei] < 0) continue;
            best += ex.llr;
            for (int an : anodes_of(ex)) if (best > suf_acc[an]) { suf_acc[an] = best; suf_acc_ex[an] = int(ei); }
        }

        std::sort(alts.begin(), alts.end(), [&](uint32_t a, uint32_t b) {
            const auto& ia = cand_introns[a]; const auto& ib = cand_introns[b];
            if (ia.rna_ev_bf != ib.rna_ev_bf) return ia.rna_ev_bf > ib.rna_ev_bf;
            return a < b;
        });
        auto& pg = out.genes[li];
        for (uint32_t ii : alts) {
            if (pre_don_ex[cand_introns[ii].dnode] < 0 || suf_acc_ex[cand_introns[ii].anode] < 0) continue;
            std::vector<uint32_t> iso_ex, iso_in;
            for (int ei = pre_don_ex[cand_introns[ii].dnode]; ; ) {
                iso_ex.push_back(uint32_t(ei));
                if (marg.cand_exons[ei].type == EX_INIT) break;
                iso_in.push_back(uint32_t(ex_in[ei]));
                ei = pre_don_ex[cand_introns[ex_in[ei]].dnode];
            }
            std::reverse(iso_ex.begin(), iso_ex.end());
            iso_in.push_back(ii);
            for (int ei = suf_acc_ex[cand_introns[ii].anode]; ; ) {
                iso_ex.push_back(uint32_t(ei));
                if (marg.cand_exons[ei].type == EX_TERM) break;
                iso_in.push_back(uint32_t(ex_out[ei]));
                ei = suf_acc_ex[cand_introns[ex_out[ei]].anode];
            }

            PredictedIsoform iso;
            iso.partial_5p = (marg.cand_exons[iso_ex.front()].is_p5 != 0);
            iso.init_phase = iso.partial_5p ? marg.cand_exons[iso_ex.front()].pad : 0;
            iso.partial_3p = (marg.cand_exons[iso_ex.back()].is_p3 != 0);
            std::vector<std::pair<uint32_t, uint32_t>> sex;
            size_t tot = 0;
            for (uint32_t ei : iso_ex) {
                const auto& ex = marg.cand_exons[ei];
                sex.push_back({ex.s, ex.e});
                tot += ex.e - ex.s;
                iso.score_nats += ex.llr - (ex.raw_cod - ex.pure_cod);
                iso.coding_nats += ex.pure_cod;
            }
            iso.alt_rna_nats = double(cand_introns[ii].rna_ev_bf);
            for (uint32_t jj : iso_in) {
                const auto& ci = cand_introns[jj];
                iso.score_nats += ci.llr - ci.ib;
                iso.evidence_nats += double(ci.ev_bf);
                iso.rna_evidence_nats += double(ci.rna_ev_bf);
                if (!t1_junc.count({don_pos(jj), acc_end(jj)})) iso.alt_rna_nats = std::min(iso.alt_rna_nats, double(ci.rna_ev_bf));
            }
            if (tot < 60) continue;
            iso.exons = to_fwd_exons(sex);
            bool shares_cds = false, dup = false;
            for (const auto& [a1, a2] : iso.exons) {
                for (const auto& [b1, b2] : pg.exons) shares_cds = shares_cds || (std::min(a2, b2) > std::max(a1, b1));
            }
            for (const auto& prev : pg.alt_isoforms) dup = dup || (prev.exons == iso.exons);
            if (shares_cds && !dup) pg.alt_isoforms.push_back(std::move(iso));
        }

        for (uint32_t ei : exs) {
            ex_in[ei] = ex_out[ei] = -1;
            if (ex_dnode[ei] >= 0) { pre_don[ex_dnode[ei]] = NEG_INF; pre_don_ex[ex_dnode[ei]] = -1; }
            for (int an : anodes_of(marg.cand_exons[ei])) { suf_acc[an] = NEG_INF; suf_acc_ex[an] = -1; }
        }
    }

    return out;
}

} // namespace fb_detail

// ============================================================================
// Single-tile Exact Forward-Backward + MEA Decoder (zero-overhead fast path)
// ============================================================================
inline DecodeResult decode_strand_fb_mea(
    const std::string& chrom_name,
    char strand_char,
    const std::vector<uint8_t>& seq,
    const CodingModel::FramePrefixSums& pref,
    const IntronModel& im,
    const StrandEvidence& ev,
    const std::vector<SparseEvent>& events,
    bool allow_partial_5p,
    bool allow_partial_3p,
    const GeneticCode& gcode = GeneticCode::from_table(1),
    const uint8_t* gc_bin = nullptr,
    const std::vector<double>* neg_log_p0_ag = nullptr,
    const SOEIntronKernel* pre_kn = nullptr,
    double* out_logz_fwd = nullptr,
    double* out_logz_bwd = nullptr,
    bool floor_off = false,
    const double* intron_pref = nullptr
) {
    const float SITE_BND_FLOOR = floor_off ? -1e9f : -3.0f;
    constexpr double POST_KEEP = 0.015;
    const double log_pkeep = std::log(POST_KEEP);

    const size_t L = seq.size();
    DecodeResult out;
    if (!im.enabled || L < 9 || events.size() < 2) return out;

    SOEIntronKernel kn_local;
    if (!pre_kn) kn_local.init(im);
    const SOEIntronKernel& kn = pre_kn ? *pre_kn : kn_local;

    const fb_detail::EvByDon ev_by_don = fb_detail::index_evidence_by_donor(ev);

    fb_detail::FwdState fs;
    fs.init(&kn);
    fb_detail::TileAlphas ta;
    fb_detail::run_fwd_tile(
        seq, pref, im, ev, ev_by_don, events,
        0, 0, L, L, allow_partial_5p, allow_partial_3p,
        gcode, gc_bin, neg_log_p0_ag, kn, SITE_BND_FLOOR,
        intron_pref, 0.0, 0, 0, fs, &ta
    );
    const double logZ = fs.a_ig;
    if (out_logz_fwd) *out_logz_fwd = logZ;
    // Release forward-only scratch before backward
    for (int s = 0; s < 6; ++s) { fs.bank_u2[s].release(); fs.bank_u12[s].release(); }
    for (int f = 0; f < 3; ++f) std::vector<fb_detail::FwdEntry>{}.swap(fs.act[f]);
    fs.ev_don.clear();

    fb_detail::BwdState bs;
    bs.init(&kn);
    fb_detail::FBMarginals marg;
    marg.cand_exons.reserve(std::min<size_t>(4096, ta.keep_idx.size()));
    fb_detail::run_bwd_tile(
        seq, pref, im, ev, ev_by_don, events, ta,
        0, 0, L, L, allow_partial_5p, allow_partial_3p,
        gcode, gc_bin, neg_log_p0_ag, kn,
        intron_pref, 0.0, (intron_pref ? intron_pref[L] : 0.0), logZ, log_pkeep, bs, marg
    );
    if (out_logz_bwd) *out_logz_bwd = bs.b_ig;
    for (int s = 0; s < 6; ++s) { bs.bank_u2[s].release(); bs.bank_u12[s].release(); }

    return fb_detail::solve_mea_dag_and_isoforms(
        chrom_name, strand_char, L, ev, ev_by_don, kn, logZ, log_pkeep, marg
    );
}

// ============================================================================
// Zero-Seam Checkpointed Whole-Chromosome Streamed FB-MEA Decoder
//   - The forward and backward frontiers (intron banks + open exons + open evidence introns, a few KB) cross every tile
//     seam, so logZ, posteriors and genes equal an unsplit decode of the whole chromosome at any gene or intron length.
//   - At most `resident` tile bundles exist at once, whatever the chromosome length. Events are recomputed with their
//     tile, never cached for the chromosome. The last `resident` tiles of the forward pass stay in memory for the
//     backward pass, so a chromosome of up to `resident` tiles is built exactly once.
//   - Called inside an OpenMP team, tiles build as tasks while the frontier recursions run; results do not depend on
//     the number of threads. An exception thrown by build_tile is rethrown to the caller.
//   - [range_lo, range_hi) restricts the decode to one part of the strand (range_lo a multiple of 3), read with its real
//     flanking sequence. Contig ends stay open for partial genes only where the range reaches them.
// ============================================================================
struct StreamTileBundle {
    size_t pad_lo = 0;
    size_t pad_hi = 0;
    bool has_cached_events = false;
    std::vector<uint8_t> seq;
    std::vector<uint8_t> gc_bin;
    CodingModel::FramePrefixSums pref;
    std::vector<SparseEvent> events;
    std::vector<double> intron_pref;
};

struct StreamOptions {
    size_t resident = 2;
    size_t range_lo = 0;
    size_t range_hi = std::numeric_limits<size_t>::max();
    // Context read on each side of a tile: the 32,768-bp warm-up apron of the IIR field, rounded up to whole codons.
    size_t halo = 32769;
};

template <typename TileBuilderFn>
inline DecodeResult decode_strand_fb_mea_streamed(
    const std::string& chrom_name,
    char strand_char,
    size_t full_L,
    const IntronModel& im,
    const StrandEvidence& full_ev,
    bool allow_partial_5p,
    bool allow_partial_3p,
    const GeneticCode& gcode,
    const std::vector<double>* neg_log_p0_ag,
    const SOEIntronKernel* pre_kn,
    bool floor_off,
    size_t tile_chunk_bp,
    TileBuilderFn&& build_tile, // void(size_t pad_lo, size_t pad_hi, StreamTileBundle& out), called concurrently
    double* out_logz_fwd = nullptr,
    double* out_logz_bwd = nullptr,
    const StreamOptions& opt = {}
) {
    const float SITE_BND_FLOOR = floor_off ? -1e9f : -3.0f;
    constexpr double POST_KEEP = 0.015;
    const double log_pkeep = std::log(POST_KEEP);

    const size_t r_lo = (opt.range_lo / 3) * 3;
    const size_t r_hi = std::min(full_L, opt.range_hi);
    if (!im.enabled || r_hi < r_lo + 9) return {};
    const size_t span = r_hi - r_lo;

    SOEIntronKernel kn_local;
    if (!pre_kn) kn_local.init(im);
    const SOEIntronKernel& kn = pre_kn ? *pre_kn : kn_local;

    // Contiguous tiles; every internal seam is a multiple of 3, so a codon has the same frame in tile and chromosome
    const size_t chunk = std::max<size_t>(3, tile_chunk_bp);
    const size_t n_tiles = (span + chunk - 1) / chunk;
    std::vector<size_t> seams(n_tiles + 1, r_lo);
    for (size_t t = 1; t < n_tiles; ++t) seams[t] = std::max(seams[t - 1] + 3, r_lo + ((t * span) / n_tiles / 3) * 3);
    seams[n_tiles] = r_hi;
    auto tile_pad = [&](size_t t) -> std::pair<size_t, size_t> {
        const size_t halo = (opt.halo / 3) * 3;
        return {(seams[t] > halo) ? (seams[t] - halo) : 0, std::min(full_L, seams[t + 1] + halo)};
    };

    const fb_detail::EvByDon ev_by_don = fb_detail::index_evidence_by_donor(full_ev);

    struct TileSlot { StreamTileBundle tb; fb_detail::TileAlphas ta; };
    const size_t n_res = std::clamp<size_t>(opt.resident, 1, n_tiles);
    const size_t n_ckpt = n_tiles - n_res; // tiles [0, n_ckpt) are released after the forward pass and rebuilt
    std::vector<std::unique_ptr<TileSlot>> slots(n_tiles);
    std::vector<fb_detail::FwdState> ckpts(n_ckpt);
    std::vector<std::vector<SparseEvent>> ev_cache(n_ckpt);
    std::vector<double> ip_offsets(n_tiles, 0.0);
    std::vector<int> don_bases(n_tiles, 0), acc_bases(n_tiles, 0);

    fb_detail::FwdState fs;
    fs.init(&kn);
    double running_ip = 0.0;
    int running_don = 0, running_acc = 0;

    auto build_slot = [&](size_t t) {
        auto sl = std::make_unique<TileSlot>();
        const auto [plo, phi] = tile_pad(t);
        if (t < n_ckpt && !ev_cache[t].empty()) {
            sl->tb.events = std::move(ev_cache[t]);
            sl->tb.has_cached_events = true;
        }
        build_tile(plo, phi, sl->tb);
        slots[t] = std::move(sl);
    };
    auto run_forward = [&](size_t t, fb_detail::FwdState& st, bool want_alphas) {
        TileSlot& sl = *slots[t];
        fb_detail::run_fwd_tile(
            sl.tb.seq, sl.tb.pref, im, full_ev, ev_by_don, sl.tb.events,
            tile_pad(t).first, seams[t], seams[t + 1], full_L, allow_partial_5p, allow_partial_3p,
            gcode, sl.tb.gc_bin.empty() ? nullptr : sl.tb.gc_bin.data(), neg_log_p0_ag, kn, SITE_BND_FLOOR,
            sl.tb.intron_pref.empty() ? nullptr : sl.tb.intron_pref.data(), ip_offsets[t],
            don_bases[t], acc_bases[t], st, want_alphas ? &sl.ta : nullptr
        );
    };
    auto forward_step = [&](size_t t) {
        TileSlot& sl = *slots[t];
        const size_t plo = tile_pad(t).first;
        don_bases[t] = running_don;
        acc_bases[t] = running_acc;
        for (uint32_t k : fb_detail::tile_event_order(sl.tb.events, plo, seams[t], seams[t + 1], full_L, SITE_BND_FLOOR)) {
            running_don += (sl.tb.events[k].kind == EV_DONOR);
            running_acc += (sl.tb.events[k].kind == EV_ACCEPTOR);
        }
        if (!sl.tb.intron_pref.empty()) {
            ip_offsets[t] = running_ip - sl.tb.intron_pref[seams[t] - plo];
            running_ip = ip_offsets[t] + sl.tb.intron_pref[seams[t + 1] - plo];
        }
        if (t < n_ckpt) {
            fs.compact_for_ckpt();
            ckpts[t] = fs;
        }
        run_forward(t, fs, t >= n_ckpt);
        if (t < n_ckpt) {
            const auto [plo_c, phi_c] = tile_pad(t);
            if (!slots[t]->tb.events.empty() && slots[t]->tb.events.size() <= (phi_c - plo_c) / 10) {
                ev_cache[t] = std::move(slots[t]->tb.events);
                ev_cache[t].shrink_to_fit();
            }
            slots[t].reset();
        }
    };

    double logZ = 0.0;
    fb_detail::BwdState bs;
    fb_detail::FBMarginals marg;
    auto rebuild_step = [&](size_t t) {
        build_slot(t);
        run_forward(t, ckpts[t], true);
        ckpts[t] = fb_detail::FwdState{};
    };
    auto backward_step = [&](size_t t) {
        TileSlot& sl = *slots[t];
        fb_detail::run_bwd_tile(
            sl.tb.seq, sl.tb.pref, im, full_ev, ev_by_don, sl.tb.events, sl.ta,
            tile_pad(t).first, seams[t], seams[t + 1], full_L, allow_partial_5p, allow_partial_3p,
            gcode, sl.tb.gc_bin.empty() ? nullptr : sl.tb.gc_bin.data(), neg_log_p0_ag, kn,
            sl.tb.intron_pref.empty() ? nullptr : sl.tb.intron_pref.data(), ip_offsets[t], running_ip, logZ, log_pkeep, bs, marg
        );
        slots[t].reset();
    };

    // Task graph: one dependence address per resident slot bounds the window, `chain` orders the frontier recursion.
    std::mutex err_mu;
    std::exception_ptr err;
    std::atomic<bool> failed{false};
    auto guarded = [&](auto&& fn) {
        if (failed.load()) return;
        try {
            fn();
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!err) err = std::current_exception();
            failed.store(true);
        }
    };
    std::vector<char> ring_v(n_res + 1, 0);
    [[maybe_unused]] char* ring = ring_v.data();
    [[maybe_unused]] char* chain = ring + n_res;

    for (size_t t = 0; t < n_tiles; ++t) {
#ifdef _OPENMP
        #pragma omp task default(shared) firstprivate(t) depend(inout: ring[t % n_res])
#endif
        guarded([&] { build_slot(t); });
#ifdef _OPENMP
        #pragma omp task default(shared) firstprivate(t) depend(inout: ring[t % n_res], chain[0])
#endif
        guarded([&] { forward_step(t); });
    }
#ifdef _OPENMP
    #pragma omp taskwait
#endif
    if (err) std::rethrow_exception(err);
    logZ = fs.a_ig;
    if (out_logz_fwd) *out_logz_fwd = logZ;
    bs.init(&kn);

    for (size_t t = n_tiles; t-- > 0; ) {
        if (t < n_ckpt) {
#ifdef _OPENMP
            #pragma omp task default(shared) firstprivate(t) depend(inout: ring[t % n_res])
#endif
            guarded([&] { rebuild_step(t); });
        }
#ifdef _OPENMP
        #pragma omp task default(shared) firstprivate(t) depend(inout: ring[t % n_res], chain[0])
#endif
        guarded([&] { backward_step(t); });
    }
#ifdef _OPENMP
    #pragma omp taskwait
#endif
    if (err) std::rethrow_exception(err);
    if (out_logz_bwd) *out_logz_bwd = bs.b_ig;

    return fb_detail::solve_mea_dag_and_isoforms(
        chrom_name, strand_char, full_L, full_ev, ev_by_don, kn, logZ, log_pkeep, marg
    );
}

} // namespace scansion
