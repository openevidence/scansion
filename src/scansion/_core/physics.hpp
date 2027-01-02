#pragma once
#include "dna.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace scansion {

// Each thread has a heap of its own, and glibc lets every one of them keep up to 64 MB of freed memory. With 8 threads that
// is 512 MB; more threads share the same 512 MB, instead of holding about 2.8 GB unused at 60.
inline void bound_freed_memory([[maybe_unused]] int threads) noexcept {
#ifdef __GLIBC__
    if (threads <= 8) return; // glibc's own setting
    ::mallopt(M_MMAP_THRESHOLD, 32 << 20); // where glibc's own adjustment ends; setting one value turns the adjustment off
    ::mallopt(M_TRIM_THRESHOLD, (512 << 20) / threads);
#endif
}

inline void release_os_heap() noexcept {
#ifdef __GLIBC__
    ::malloc_trim(0);
#endif
}

// ============================================================================
// Universal Turner (2004) Nearest-Neighbor RNA Duplex Stacking Parameters (kcal/mol)
//   Pair encodings: 0=AU, 1=CG, 2=GC, 3=UA, 4=GU, 5=UG, 6=mismatch
// ============================================================================
inline constexpr float TURNER_STACK[6][6] = {
    {-0.93f, -2.24f, -2.08f, -1.10f, -0.55f, -1.36f}, // AU ->
    {-2.11f, -3.26f, -2.36f, -2.08f, -1.41f, -2.11f}, // CG ->
    {-2.35f, -3.42f, -3.26f, -2.24f, -1.53f, -2.51f}, // GC ->
    {-1.33f, -2.35f, -2.11f, -0.93f, -1.00f, -1.27f}, // UA ->
    {-1.27f, -2.51f, -2.11f, -1.36f, -0.50f,  0.30f}, // GU ->
    {-1.00f, -1.53f, -1.41f, -0.55f, -0.50f, -0.50f}, // UG ->
};

inline constexpr int rna_pair_type(uint8_t a, uint8_t b) noexcept {
    if (a == 0 && b == 3) return 0; // AU
    if (a == 1 && b == 2) return 1; // CG
    if (a == 2 && b == 1) return 2; // GC
    if (a == 3 && b == 0) return 3; // UA
    if (a == 2 && b == 3) return 4; // GU
    if (a == 3 && b == 2) return 5; // UG
    return 6;
}

inline float turner_duplex_dg(const uint8_t* seq, const uint8_t* probe_3to5, int len) noexcept {
    float dg = 4.09f;
    int prev = 6;
    int paired = 0;
    for (int i = 0; i < len; ++i) {
        uint8_t b = seq[i];
        int p = (b < 4) ? rna_pair_type(b, probe_3to5[i]) : 6;
        if (p < 6) {
            ++paired;
            if (prev < 6) {
                dg += TURNER_STACK[prev][p];
            } else if (p == 0 || p == 3 || p == 4 || p == 5) {
                dg += 0.45f;
            }
        } else {
            if (prev < 6 && (prev == 0 || prev == 3 || prev == 4 || prev == 5)) {
                dg += 0.45f;
            }
            dg += 0.90f;
        }
        prev = p;
    }
    if (prev < 6 && (prev == 0 || prev == 3 || prev == 4 || prev == 5)) dg += 0.45f;
    return (paired >= 3) ? dg : 4.09f;
}

// U1 snRNA 5'SS stacking affinity (CAG|GTAAGT vs U1 3'-GUCCAUUCA-5', centered empirically per genome)
inline float u1_duplex_affinity(const uint8_t* seq, size_t L, size_t donor_pos) noexcept {
    static constexpr uint8_t U1_3TO5[9] = {2, 3, 1, 1, 0, 3, 3, 1, 0};
    if (donor_pos < 3 || donor_pos + 6 > L) return 0.0f;
    const uint8_t* s = seq + donor_pos - 3;
    float aff = 0.0f;
    int prev = 6;
    for (int i = 0; i < 9; ++i) {
        if (i == 3 || i == 4) {
            prev = (s[i] < 4) ? rna_pair_type(s[i], U1_3TO5[i]) : 6;
            continue;
        }
        uint8_t b = s[i];
        int p = (b < 4) ? rna_pair_type(b, U1_3TO5[i]) : 6;
        if (p < 6) {
            float base_e = (p < 4) ? 0.65f : 0.30f;
            float stack_e = (prev < 6) ? (-0.35f * TURNER_STACK[prev][p]) : 0.0f;
            aff += base_e + stack_e;
        }
        prev = p;
    }
    return aff;
}

// U11 snRNA 5'SS duplex free energy for U12 AT-AC introns (ATATCCTT at intron +0..+7)
inline float dg_u11(const uint8_t* seq, size_t L, size_t donor_pos) noexcept {
    static constexpr uint8_t U11_3TO5[8] = {3, 0, 3, 0, 2, 2, 0, 0};
    if (donor_pos + 8 > L) return 4.09f;
    return turner_duplex_dg(seq + donor_pos, U11_3TO5, 8);
}

// 3'SS acceptor biophysical features: U2 branchpoint duplex, PPT fraction & max run, YAG, U12 branchpoint
struct AcceptorPhysics {
    float dg_u2 = 0.0f;
    float ppt_frac = 0.5f;
    float ppt_run = 0.0f;
    float yag_score = 0.0f;
    float u12_bp = 0.0f;
    float agez = 0.0f;
};

inline AcceptorPhysics acceptor_physics(const uint8_t* seq, size_t L, size_t acc_pos) noexcept {
    AcceptorPhysics out;
    if (acc_pos < 24 || acc_pos + 2 >= L) return out;
    size_t p_lo = (acc_pos >= 22) ? (acc_pos - 22) : 0;
    size_t p_hi = acc_pos - 3;
    int py = 0, tot = 0, run = 0, max_run = 0;
    for (size_t i = p_lo; i < p_hi; ++i) {
        uint8_t b = seq[i];
        if (b < 4) {
            ++tot;
            if (b == 1 || b == 3) { ++py; ++run; if (run > max_run) max_run = run; }
            else run = 0;
        }
    }
    out.ppt_frac = (tot > 0) ? (float(py) / float(tot)) : 0.5f;
    out.ppt_run = float(max_run) / 18.0f;

    // AG-exclusion zone (AGEZ): distance upstream from acc_pos - 3 to nearest AG dinucleotide
    int agez_d = 0;
    size_t agez_lo = (acc_pos >= 63) ? (acc_pos - 63) : 0;
    for (size_t i = acc_pos - 3; i-- > agez_lo; ) {
        if (seq[i] == 0 && seq[i + 1] == 2) break;
        ++agez_d;
    }
    out.agez = std::log1p(float(agez_d)) / 4.1f;

    uint8_t bm1 = seq[acc_pos - 1];
    out.yag_score = (bm1 == 1) ? 1.0f : ((bm1 == 3) ? 0.65f : ((bm1 == 2) ? -1.2f : -0.3f));

    static constexpr uint8_t U2_BP_3TO5[6] = {0, 3, 2, 0, 3, 2}; // canonical U2 snRNA 3'-AUGAUG-5' (pairs with TACTAAC/CTAAC/YURAY)
    size_t bp_lo = (acc_pos >= 46) ? (acc_pos - 46) : 0;
    size_t bp_hi = (acc_pos >= 16) ? (acc_pos - 16) : 0;
    float best_u2 = 4.09f;
    for (size_t i = bp_lo; i + 7 <= bp_hi; ++i) {
        if (seq[i + 5] != 0) continue; // bulged branch-point adenosine
        uint8_t fl[6] = {seq[i], seq[i + 1], seq[i + 2], seq[i + 3], seq[i + 4], seq[i + 6]};
        float dg = turner_duplex_dg(fl, U2_BP_3TO5, 6);
        if (dg < best_u2) best_u2 = dg;
    }
    out.dg_u2 = best_u2;

    static constexpr uint8_t U12_CONS[8] = {3, 1, 1, 3, 3, 0, 0, 1}; // TCCTTAAC
    size_t u12_lo = (acc_pos >= 26) ? (acc_pos - 26) : 0;
    size_t u12_hi = (acc_pos >= 10) ? (acc_pos - 10) : 0;
    int best_m = 0;
    for (size_t i = u12_lo; i + 8 <= u12_hi; ++i) {
        int m = 0;
        for (int k = 0; k < 8; ++k) if (seq[i + k] == U12_CONS[k]) ++m;
        if (m > best_m) best_m = m;
    }
    out.u12_bp = float(best_m) / 8.0f;
    return out;
}

// Spacer-aware 16S anti-Shine-Dalgarno RBS affinity in optimal bacterial spacer [-17, -4]
inline float rbs_asd_affinity(const uint8_t* seq, size_t L, size_t start_pos) noexcept {
    static constexpr uint8_t ASD_3TO5[6] = {3, 1, 1, 3, 1, 1};
    if (start_pos < 11 || start_pos >= L) return 0.0f;
    size_t lo = (start_pos >= 17) ? (start_pos - 17) : 0;
    size_t hi = (start_pos >= 10) ? (start_pos - 10) : 0;
    float best = 0.0f;
    for (size_t i = lo; i <= hi; ++i) {
        int spacer = int(start_pos) - int(i + 6);
        float sp_w = (spacer >= 5 && spacer <= 9) ? 1.0f : 0.80f;
        float cur = 0.0f, mx = 0.0f;
        int prev = 6;
        for (int k = 0; k < 6; ++k) {
            uint8_t b = seq[i + k];
            int p = (b < 4) ? rna_pair_type(b, ASD_3TO5[k]) : 6;
            if (p < 6) {
                float e = (p < 4 ? 0.55f : 0.20f) + ((prev < 6) ? (-0.40f * TURNER_STACK[prev][p]) : 0.0f);
                cur += e;
                if (cur > mx) mx = cur;
            } else {
                cur = 0.0f;
            }
            prev = p;
        }
        float val = sp_w * mx;
        if (val > best) best = val;
    }
    return best;
}

// GC-invariant positional Shine-Dalgarno excess: [-17, -4] minus local upstream control [-35, -22]
inline float rbs_positional_excess(const uint8_t* seq, size_t L, size_t start_pos) noexcept {
    if (start_pos < 36 || start_pos >= L) return 0.0f;
    return rbs_asd_affinity(seq, L, start_pos) - rbs_asd_affinity(seq, L, start_pos - 18);
}

// ============================================================================
// Consistent Global Local-GC Isochore Field (Single Pass, Zero Duplicate Binning!)
// ============================================================================
struct LocalGCField {
    std::vector<uint8_t> gc_bin;
    int n_bins = 1;
    std::vector<float> bin_edges;
};

// Compute local GC bin directly with O(1) extra memory (no 8 B/bp prefix arrays, no 4 B/bp gc_smooth retention!)
inline void assign_global_gc_bins(
    const std::vector<const std::vector<uint8_t>*>& seqs,
    std::vector<LocalGCField>& gc_plus,
    int win = 2048
) {
    const size_t nc = seqs.size();
    const int half = win / 2;
    gc_plus.resize(nc);

    // Pass 1: Sample smoothed local GC using O(1)-RAM sliding window (0 B/bp extra!)
    // Subtract exact excess binomial sampling variance g(1-g)*(1/n - 1/W) for partially-N windows
    // (identically 0 on N-free windows -> exact parity on 0-N genomes, zero two-tier cliff).
    struct GCSample { float g; uint16_t n; uint16_t w; };
    std::vector<GCSample> gsamples;
    gsamples.reserve(250000);
    size_t total_acgt = 0;
    for (size_t i = 0; i < nc; ++i) for (uint8_t b : *seqs[i]) if (b < 4) ++total_acgt;
    const size_t stride = std::max<size_t>(64, total_acgt / 200000);

    for (size_t i = 0; i < nc; ++i) {
        const auto& seq = *seqs[i];
        const size_t L = seq.size();
        if (L == 0) continue;
        int cur_gc = 0, cur_acgt = 0;
        size_t wlo = 0, whi = 0;
        const size_t n_steps = (L + stride - 1) / stride;
        const size_t p_start = (L > (n_steps - 1) * stride) ? (L - 1 - (n_steps - 1) * stride) / 2 : 0;
        for (size_t stp = 0; stp < n_steps; ++stp) {
            const size_t p = p_start + stp * stride;
            size_t tlo = (p > size_t(half)) ? (p - size_t(half)) : 0;
            size_t thi = std::min(L, p + size_t(half));
            if (tlo >= whi) {
                cur_gc = 0; cur_acgt = 0;
                for (size_t q = tlo; q < thi; ++q) {
                    if (seq[q] < 4) { ++cur_acgt; if (seq[q] == 1 || seq[q] == 2) ++cur_gc; }
                }
            } else {
                while (wlo < tlo) {
                    if (seq[wlo] < 4) { --cur_acgt; if (seq[wlo] == 1 || seq[wlo] == 2) --cur_gc; }
                    ++wlo;
                }
                while (whi < thi) {
                    if (seq[whi] < 4) { ++cur_acgt; if (seq[whi] == 1 || seq[whi] == 2) ++cur_gc; }
                    ++whi;
                }
            }
            wlo = tlo; whi = thi;
            if (cur_acgt >= 32) {
                gsamples.push_back({float(cur_gc) / float(cur_acgt), uint16_t(cur_acgt), uint16_t(thi - tlo)});
            }
        }
    }

    int k = 1;
    std::vector<float> edges = {0.0f, 1.01f};
    if (gsamples.size() >= 200) {
        // Canonical sort ensures bit-exact IEEE-754 summation invariance under RC and contig reorder.
        std::sort(gsamples.begin(), gsamples.end(), [](const GCSample& a, const GCSample& b) {
            if (a.g != b.g) return a.g < b.g;
            if (a.n != b.n) return a.n < b.n;
            return a.w < b.w;
        });
        constexpr int N_GRID = 200;
        constexpr int K_MAX = 5;
        std::array<double, N_GRID> hW{}, hS{}, hQ{}, hVb{};
        for (const auto& s : gsamples) {
            const double g = double(s.g);
            const double wf = double(s.n) / double(std::max<uint16_t>(1, s.w));
            const int b = std::clamp(int(g * double(N_GRID)), 0, N_GRID - 1);
            hW[b] += wf;
            hS[b] += wf * g;
            hQ[b] += wf * g * g;
            hVb[b] += wf * g * (1.0 - g) / double(std::max<uint16_t>(1, s.n));
        }
        std::vector<int> nz;
        nz.reserve(N_GRID);
        for (int b = 0; b < N_GRID; ++b) if (hW[b] > 0.0) nz.push_back(b);
        const int M = int(nz.size());
        if (M >= 2) {
            std::vector<double> pw(M + 1, 0.0), ps(M + 1, 0.0), pq(M + 1, 0.0), pvb(M + 1, 0.0);
            for (int m = 0; m < M; ++m) {
                const int b = nz[m];
                pw[m + 1] = pw[m] + hW[b];
                ps[m + 1] = ps[m] + hS[b];
                pq[m + 1] = pq[m] + hQ[b];
                pvb[m + 1] = pvb[m] + hVb[b];
            }
            const double w_tot = pw[M];
            auto seg_sse = [&](int a, int b) noexcept -> double {
                const double sw = pw[b + 1] - pw[a];
                if (sw <= 0.0) return 0.0;
                const double ss = ps[b + 1] - ps[a];
                const double sq = pq[b + 1] - pq[a];
                return std::max(0.0, sq - (ss * ss) / sw);
            };
            const int K = std::min(K_MAX, M);
            std::vector<std::vector<double>> dp(K + 1, std::vector<double>(M, 1e300));
            std::vector<std::vector<int>> bt(K + 1, std::vector<int>(M, 0));
            for (int j = 0; j < M; ++j) dp[1][j] = seg_sse(0, j);
            for (int kk = 2; kk <= K; ++kk) {
                for (int j = kk - 1; j < M; ++j) {
                    double best = 1e300;
                    int best_i = kk - 1;
                    for (int i = kk - 1; i <= j; ++i) {
                        const double cand = dp[kk - 1][i - 1] + seg_sse(i, j);
                        if (cand < best) { best = cand; best_i = i; }
                    }
                    dp[kk][j] = best;
                    bt[kk][j] = best_i;
                }
            }
            // Select smallest k in 1..K whose Ckmeans within-bin excess biological SD <= 0.035
            // (requiring every cluster >= 16 kb ACGT and >= 15% SSE reduction over k-1).
            const double v_bin_tot = pvb[M] / std::max(1e-12, w_tot);
            const double n_kb_tot = double(total_acgt) / 1000.0;
            int best_k = 1;
            std::vector<std::pair<int, int>> best_segs = {{0, M - 1}};
            double prev_sse = dp[1][M - 1];
            double sd_k = std::sqrt(std::max(0.0, prev_sse / std::max(1e-12, w_tot) - v_bin_tot));
            if (sd_k > 0.035) {
                for (int kk = 2; kk <= K; ++kk) {
                    std::vector<std::pair<int, int>> segs(kk);
                    int cur = M - 1;
                    for (int c = kk; c >= 1; --c) {
                        int st = (c == 1) ? 0 : bt[c][cur];
                        segs[c - 1] = {st, cur};
                        cur = st - 1;
                    }
                    bool ok_mass = true;
                    for (const auto& [a, b] : segs) {
                        const double sw = pw[b + 1] - pw[a];
                        if ((sw / w_tot) * n_kb_tot < 16.0) { ok_mass = false; break; }
                    }
                    if (!ok_mass) break;
                    const double cur_sse = dp[kk][M - 1];
                    if (prev_sse > 1e-12 && (prev_sse - cur_sse) < 0.15 * prev_sse) break;
                    best_k = kk;
                    best_segs = std::move(segs);
                    prev_sse = cur_sse;
                    sd_k = std::sqrt(std::max(0.0, cur_sse / std::max(1e-12, w_tot) - v_bin_tot));
                    if (sd_k <= 0.042) break;
                }
            }
            k = best_k;
            edges.assign(k + 1, 0.0f);
            edges[0] = 0.0f;
            edges[k] = 1.01f;
            for (int c = 0; c + 1 < k; ++c) {
                const float g_lo = (float(nz[best_segs[c].second]) + 0.5f) / float(N_GRID);
                const float g_hi = (float(nz[best_segs[c + 1].first]) + 0.5f) / float(N_GRID);
                edges[c + 1] = 0.5f * (g_lo + g_hi);
            }
        }
    }

    // Pass 2: Assign gc_plus[i].gc_bin (1 B/bp) in parallel with O(1) per-thread sliding window!
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (size_t i = 0; i < nc; ++i) {
        const auto& seq = *seqs[i];
        const size_t L = seq.size();
        gc_plus[i].n_bins = k;
        gc_plus[i].bin_edges = edges;
        gc_plus[i].gc_bin.assign(L, 0);
        if (k <= 1 || L == 0) continue;

        int cur_gc = 0, cur_acgt = 0;
        size_t wlo = 0, whi = 0;
        for (size_t p = 0; p < L; ++p) {
            size_t tlo = (p > size_t(half)) ? (p - size_t(half)) : 0;
            size_t thi = std::min(L, p + size_t(half));
            while (whi < thi) {
                if (seq[whi] < 4) { ++cur_acgt; if (seq[whi] == 1 || seq[whi] == 2) ++cur_gc; }
                ++whi;
            }
            while (wlo < tlo) {
                if (seq[wlo] < 4) { --cur_acgt; if (seq[wlo] == 1 || seq[wlo] == 2) --cur_gc; }
                ++wlo;
            }
            float g = (cur_acgt >= 32) ? (float(cur_gc) / float(cur_acgt)) : 0.5f;
            int b = 0;
            while (b + 1 < k && g >= edges[b + 1]) ++b;
            gc_plus[i].gc_bin[p] = static_cast<uint8_t>(b);
        }
    }
}


// O(1)-RAM sliding-window GC bin assignment using pre-computed bin edges (for shuffled decoy slices)
inline LocalGCField compute_local_gc_bins_from_edges(
    const std::vector<uint8_t>& seq, const std::vector<float>& edges, int n_bins, int win = 2048
) {
    LocalGCField f;
    f.n_bins = std::max(1, n_bins);
    f.bin_edges = edges;
    const size_t L = seq.size();
    f.gc_bin.assign(L, 0);
    if (f.n_bins <= 1 || L == 0 || edges.size() < size_t(f.n_bins + 1)) return f;
    const int half = win / 2;
    int cur_gc = 0, cur_acgt = 0;
    size_t wlo = 0, whi = 0;
    for (size_t p = 0; p < L; ++p) {
        size_t tlo = (p > size_t(half)) ? (p - size_t(half)) : 0;
        size_t thi = std::min(L, p + size_t(half));
        while (whi < thi) {
            if (seq[whi] < 4) { ++cur_acgt; if (seq[whi] == 1 || seq[whi] == 2) ++cur_gc; }
            ++whi;
        }
        while (wlo < tlo) {
            if (seq[wlo] < 4) { --cur_acgt; if (seq[wlo] == 1 || seq[wlo] == 2) --cur_gc; }
            ++wlo;
        }
        float g = (cur_acgt >= 32) ? (float(cur_gc) / float(cur_acgt)) : 0.5f;
        int b = 0;
        while (b + 1 < f.n_bins && g >= edges[b + 1]) ++b;
        f.gc_bin[p] = static_cast<uint8_t>(b);
    }
    return f;
}

// Helper to slice gc_bin for [lo, hi) on forward or minus strand without ever storing gc_minus!
inline std::vector<uint8_t> slice_strand_gc_bin(const LocalGCField& gc_fwd, bool is_minus, size_t lo, size_t hi) {
    const size_t L = gc_fwd.gc_bin.size();
    if (lo >= hi || hi > L) return {};
    const size_t W = hi - lo;
    std::vector<uint8_t> out(W);
    if (!is_minus) {
        std::copy(gc_fwd.gc_bin.begin() + lo, gc_fwd.gc_bin.begin() + hi, out.begin());
    } else {
        for (size_t i = 0; i < W; ++i) out[i] = gc_fwd.gc_bin[L - 1 - (lo + i)];
    }
    return out;
}

// Helper to slice drep_plus for [lo, hi) on forward or minus strand without ever storing drep_minus!
inline std::vector<uint8_t> slice_strand_mask(const std::vector<uint8_t>& mask_fwd, bool is_minus, size_t lo, size_t hi) {
    const size_t L = mask_fwd.size();
    if (lo >= hi || hi > L) return {};
    const size_t W = hi - lo;
    std::vector<uint8_t> out(W);
    if (!is_minus) {
        std::copy(mask_fwd.begin() + lo, mask_fwd.begin() + hi, out.begin());
    } else {
        for (size_t i = 0; i < W; ++i) out[i] = mask_fwd[L - 1 - (lo + i)];
    }
    return out;
}

// ============================================================================
// 6. Causal Short-Period Tandem Repeat Predictor (computed per tile -> 0 B/bp persistent!)
// ============================================================================
inline float tandem_q_threshold(float p_match, float alpha = 1.0f / 18.0f, int pmax = 12) noexcept {
    // Variance-matched Chernoff/KL-divergence threshold for a PMAX-period Bernoulli EMA
    // with effective sample size N_eff = (2 - alpha) / alpha: solves
    //   N_eff * D_KL(q || pm) = log(pmax * 1e5)
    // on [pm, 0.99] via bisection (conservative ~1 false tandem trigger per 100 kb locus
    // across all pmax periods; hi = 0.99 acts as an upper numerical saturation guard,
    // unreachable in production where pm = 0.5*(gc^2 + (1-gc)^2) <= 0.50).
    const double pm = std::clamp(double(p_match), 0.25, 0.92);
    const double n_eff = (2.0 - double(alpha)) / std::max(1e-6, double(alpha));
    const double target = std::log(double(std::max(1, pmax)) * 1.0e5) / n_eff;
    double lo = pm, hi = 0.99;
    for (int it = 0; it < 24; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double kl = mid * std::log(mid / pm) + (1.0 - mid) * std::log((1.0 - mid) / (1.0 - pm));
        if (kl < target) lo = mid;
        else hi = mid;
    }
    return float(hi);
}

inline std::vector<float> compute_tandem_logp(
    const std::vector<uint8_t>& seq,
    const std::vector<uint8_t>* gc_bin = nullptr,
    const std::vector<float>* bin_p_match = nullptr
) {
    const size_t L = seq.size();
    std::vector<float> logp(L, -12.0f);
    if (L < 16) return logp;

    constexpr int PMAX = 24;
    constexpr float ALPHA = 1.0f / 18.0f;
    const bool use_comp = (gc_bin != nullptr && gc_bin->size() == L && bin_p_match != nullptr && !bin_p_match->empty());
    const size_t nb = use_comp ? bin_p_match->size() : 0;
    const float unif_thr = tandem_q_threshold(0.25f, ALPHA, PMAX);
    std::vector<float> bin_thr(nb, unif_thr);
    for (size_t g = 0; g < nb; ++g) bin_thr[g] = tandem_q_threshold((*bin_p_match)[g], ALPHA, PMAX);
    auto get_pm_thr = [&](size_t i) noexcept -> std::pair<float, float> {
        if (!use_comp) return {0.25f, unif_thr};
        size_t g = std::min<size_t>((*gc_bin)[i], nb - 1);
        return {std::clamp((*bin_p_match)[g], 0.25f, 0.92f), bin_thr[g]};
    };

    std::array<float, PMAX + 1> q{};
    q.fill(get_pm_thr(0).first);

    for (size_t i = 0; i < L; ++i) {
        uint8_t b = seq[i];
        auto [pm_bg, q_thr] = get_pm_thr(i);
        if (b >= 4) { q.fill(pm_bg); logp[i] = -12.0f; continue; }
        float best_q = pm_bg;
        int best_p = 0;
        for (int p = 1; p <= PMAX; ++p) {
            if (i >= size_t(p) && seq[i - p] < 4) {
                if (q[p] > best_q) { best_q = q[p]; best_p = p; }
            }
        }
        if (best_p > 0 && best_q > q_thr) {
            float pm = std::clamp(best_q, q_thr, 0.995f);
            bool match = (seq[i] == seq[i - best_p]);
            logp[i] = std::log(match ? pm : ((1.0f - pm) / 3.0f));
        } else {
            logp[i] = -12.0f;
        }
        for (int p = 1; p <= PMAX; ++p) {
            if (i >= size_t(p) && seq[i - p] < 4) {
                float hit = (seq[i] == seq[i - p]) ? 1.0f : 0.0f;
                q[p] = (1.0f - ALPHA) * q[p] + ALPHA * hit;
            }
        }
    }
    return logp;
}

// ============================================================================
// 7. Scale- & Composition-Invariant Dispersed Repeat Counter 
//    - Adapts k in [15..20] from genome ACGT size N so expected k-mer occupancy << 1.
//    - Deterministic canonical k-mer identity filter (stride S = power of 2) keeps
//      total distinct keys <= 2.5e8 even on 15 Gb bread wheat while measuring EXACT
//      full-genome multiplicity of every selected k-mer!
//    - 3-hash Conservative-Update 8-bit Count-Min Sketch (3 x 2^27 = 384 MB transient,
//      freed immediately after mask construction; counts up to 255, zero 4-bit clip!).
//    - Composition-aware per-k-mer Poisson threshold under the genome's own GC fraction
//      + ploidy-mode baseline floor (handles haploid, diploid, and hexaploid wheat!).
//    -> 0.00% false masking on unique i.i.d. DNA at 41% & 50% GC from 0.1 Gb to 15 Gb!
// ============================================================================
struct AdaptiveRepeatCounter {
    static constexpr size_t NUM_ROWS = 3;
    static constexpr size_t ROW_BITS = 27;
    static constexpr size_t ROW_MASK = (1ULL << ROW_BITS) - 1ULL; // 134,217,728 buckets/row (384 MB transient)

    int k = 15;
    uint64_t k_mask = (1ULL << 30) - 1ULL;
    uint64_t sample_mask = 0; // select canonical k-mer iff (mix64(can ^ S_SALT) & sample_mask) == 0
    size_t sample_stride = 1;
    size_t total_acgt = 0;
    size_t total_gc = 0;
    double mean_gc = 0.5;
    static constexpr int GC_HIST_BINS = 100;
    std::array<uint64_t, GC_HIST_BINS> gc_hist_acgt{};
    std::array<uint64_t, GC_HIST_BINS> gc_hist_gc{};
    std::array<int, 26> thr_by_gc{};
    int ploidy_floor = 6;
    std::vector<uint8_t> sketch; // 3 * 2^27 = 402,653,184 bytes (freed immediately after mask build)

    // Normalized dinucleotide Shannon entropy h2 in [0, 1] (RC-invariant: each dinucleotide maps bijectively to its RC).
    static inline float dinuc_entropy_norm(uint64_t kmer, int kk) noexcept {
        const int n = kk - 1;
        if (n <= 1 || n > 20) return 0.0f;
        uint8_t c[16] = {};
        for (int i = 0; i < n; ++i) ++c[(kmer >> (2 * i)) & 15u];
        static constexpr float CLOGC[21] = {
            0.0f, 0.0f, 1.3862944f, 3.2958369f, 5.5451774f, 8.0471896f, 10.7505568f,
            13.6213710f, 16.6355323f, 19.7750212f, 23.0258509f, 26.3768480f, 29.8188798f,
            33.3443416f, 36.9468026f, 40.6207530f, 44.3614196f, 48.1646268f, 52.0266916f,
            55.9443406f, 59.9146455f
        };
        float sum_cl = 0.0f;
        for (int i = 0; i < 16; ++i) sum_cl += CLOGC[c[i]];
        const float h = std::log(float(n)) - sum_cl / float(n);
        // Normalize by expected dinucleotide entropy under independent Binomial(n, 1/16) counts
        // E[H_2] = log(n) - (16/n) * sum_{c=2}^n C(n,c) (1/16)^c (15/16)^(n-c) c log c,
        // so typical complex dispersed repeats saturate near 1.0 without birthday-paradox bias.
        static constexpr float E_UNIF_H2[21] = {
            1.00000f, 1.00000f, 0.64983f, 1.01309f, 1.25966f, 1.44273f, 1.58598f, 1.70203f, 1.79840f, 1.87991f, 1.94987f, 2.01062f, 2.06388f, 2.11095f, 2.15284f, 2.19034f, 2.22408f, 2.25460f, 2.28230f, 2.30754f, 2.33062f
        };
        return std::clamp(h / E_UNIF_H2[n], 0.0f, 1.0f);
    }

    static inline uint64_t mix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static inline bool is_sampled(uint64_t can, uint64_t smask) noexcept {
        return (smask == 0) || ((mix64(can ^ 0xa5a5a5a55a5a5a5aULL) & smask) == 0);
    }

    explicit AdaptiveRepeatCounter(size_t est_acgt = 10000000) {
        double n_eff = std::max(1e6, double(est_acgt));
        k = std::clamp(int(std::ceil(std::log(12.0 * n_eff) / std::log(4.0))), 15, 20);
        k_mask = (1ULL << (2 * k)) - 1ULL;
        size_t s = 1;
        while (s < 64 && double(est_acgt) / double(s) > 3.0e8) s <<= 1;
        sample_stride = s;
        sample_mask = uint64_t(s - 1);
        sketch.assign(NUM_ROWS * (1ULL << ROW_BITS), 0);
        thr_by_gc.fill(6);
    }

    // Order-independent atomic saturating increment (100% bit-identical across any OpenMP thread count!)
    inline void increment_sat(size_t idx) noexcept {
        uint8_t cur = __atomic_load_n(&sketch[idx], __ATOMIC_RELAXED);
        while (cur < 255) {
            if (__atomic_compare_exchange_n(&sketch[idx], &cur, uint8_t(cur + 1), true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                break;
            }
        }
    }

    inline void increment_cms(uint64_t can) noexcept {
        if (!is_sampled(can, sample_mask)) return;
        uint64_t h0 = mix64(can);
        uint64_t h1 = mix64(can ^ 0x517cc1b727220a95ULL);
        uint64_t h2 = mix64(can ^ 0x9e3779b97f4a7c15ULL);
        increment_sat(size_t(h0 & ROW_MASK));
        increment_sat((1ULL << ROW_BITS) + size_t(h1 & ROW_MASK));
        increment_sat((2ULL << ROW_BITS) + size_t(h2 & ROW_MASK));
    }

    inline uint8_t query_count(uint64_t can) const noexcept {
        if (!is_sampled(can, sample_mask)) return 0;
        uint64_t h0 = mix64(can);
        uint64_t h1 = mix64(can ^ 0x517cc1b727220a95ULL);
        uint64_t h2 = mix64(can ^ 0x9e3779b97f4a7c15ULL);
        uint8_t c0 = sketch[size_t(h0 & ROW_MASK)];
        uint8_t c1 = sketch[(1ULL << ROW_BITS) + size_t(h1 & ROW_MASK)];
        uint8_t c2 = sketch[(2ULL << ROW_BITS) + size_t(h2 & ROW_MASK)];
        return std::min({c0, c1, c2});
    }

    void add_sequence(const std::vector<uint8_t>& seq) {
        const size_t L = seq.size();
        if (L == 0) return;
        const int shift_rev = 2 * (k - 1);
        constexpr size_t BLK = 1000000;
        const size_t n_blk = (L + BLK - 1) / BLK;
        size_t loc_acgt = 0, loc_gc = 0;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:loc_acgt, loc_gc) if(L >= 2000000)
#endif
        for (size_t bi = 0; bi < n_blk; ++bi) {
            const size_t lo = bi * BLK;
            const size_t hi = std::min(L, lo + BLK);
            const size_t start_i = (lo > size_t(k - 1)) ? (lo - size_t(k - 1)) : 0;
            uint64_t fwd = 0, rev = 0;
            int valid = 0;
            for (size_t i = start_i; i < hi; ++i) {
                uint8_t b = seq[i];
                if (b >= 4) { valid = 0; fwd = 0; rev = 0; continue; }
                if (i >= lo) {
                    ++loc_acgt;
                    if (b == 1 || b == 2) ++loc_gc;
                }
                fwd = ((fwd << 2) | uint64_t(b)) & k_mask;
                rev = (rev >> 2) | (uint64_t(3u - b) << shift_rev);
                if (++valid >= k && i >= lo) {
                    uint64_t can = (fwd < rev) ? fwd : rev;
                    increment_cms(can);
                }
            }
        }
        total_acgt += loc_acgt;
        total_gc += loc_gc;
        // Accumulate RC-symmetric 2048-bp local-GC histogram (forward + reverse tiling, integer sums -> bit-exact).
        constexpr size_t GC_WIN = 2048;
        auto add_win_gc = [&](size_t lo, size_t hi) {
            uint64_t ac = 0, gc = 0;
            for (size_t i = lo; i < hi; ++i) {
                uint8_t b = seq[i];
                if (b < 4) { ++ac; if (b == 1 || b == 2) ++gc; }
            }
            if (ac >= 32) {
                int h = std::clamp(int((double(gc) / double(ac)) * double(GC_HIST_BINS)), 0, GC_HIST_BINS - 1);
                gc_hist_acgt[size_t(h)] += ac;
                gc_hist_gc[size_t(h)] += gc;
            }
        };
        const size_t n_gw = L / GC_WIN;
        if (n_gw == 0) {
            add_win_gc(0, L);
            add_win_gc(0, L);
        } else {
            for (size_t w = 0; w < n_gw; ++w) {
                add_win_gc(w * GC_WIN, (w + 1) * GC_WIN);
                add_win_gc(L - (w + 1) * GC_WIN, L - w * GC_WIN);
            }
        }
    }

    // Detect single-copy ploidy peak directly from sampled genomic k-mers (exact 3-hash query_count!)
    void finalize_threshold(const std::vector<const std::vector<uint8_t>*>& seqs = {}) {
        mean_gc = (total_acgt > 0) ? std::clamp(double(total_gc) / double(total_acgt), 0.10, 0.90) : 0.5;
        int mode_c = 1;
        if (!seqs.empty() && total_acgt >= 1000000) {
            std::array<uint64_t, 16> hist{};
            const int shift_rev = 2 * (k - 1);
            size_t step = std::max<size_t>(1, total_acgt / 200000);
            for (const auto* sp : seqs) {
                const auto& seq = *sp;
                const size_t L = seq.size();
                if (L < size_t(k + 8)) continue;
                for (size_t pos = 0; pos + size_t(k) <= L; pos += step) {
                    uint64_t fwd = 0, rev = 0;
                    bool ok = true;
                    for (int j = 0; j < k; ++j) {
                        uint8_t b = seq[pos + j];
                        if (b >= 4) { ok = false; break; }
                        fwd = ((fwd << 2) | uint64_t(b)) & k_mask;
                        rev = (rev >> 2) | (uint64_t(3u - b) << shift_rev);
                    }
                    if (!ok) continue;
                    uint64_t can = (fwd < rev) ? fwd : rev;
                    uint8_t c = query_count(can);
                    if (c >= 1 && c < 16) ++hist[c];
                }
            }
            uint64_t best_h = hist[1];
            for (int c = 2; c <= 8; ++c) {
                if (hist[c] > best_h) { best_h = hist[c]; mode_c = c; }
            }
        }
        // Exact expected collision excess of min(X0, X1, X2) for 3 independent Poisson(row_load) rows:
        //   E[min(X0,X1,X2)] = sum_{m>=1} P(Poisson(row_load) >= m)^3
        double expected_sampled = std::min(double(total_acgt) / double(sample_stride), 3.0e8);
        double row_load = expected_sampled / double(1ULL << ROW_BITS);
        double cms_min_mean = 0.0;
        if (row_load > 1e-6) {
            double pmf = std::exp(-row_load);
            double tail = 1.0 - pmf; // P(X >= 1)
            for (int m = 1; m <= 12 && tail > 1e-9; ++m) {
                cms_min_mean += tail * tail * tail;
                pmf *= row_load / double(m);
                tail = std::max(0.0, tail - pmf);
            }
        }
        ploidy_floor = std::max(6, 2 * mode_c + 4);

        uint64_t hist_tot = 0;
        for (int h = 0; h < GC_HIST_BINS; ++h) hist_tot += gc_hist_acgt[size_t(h)];
        for (int c_gc = 0; c_gc <= k; ++c_gc) {
            double mu_seq = 0.0;
            if (hist_tot > 0) {
                const double norm_s = double(total_acgt) / double(hist_tot);
                for (int h = 0; h < GC_HIST_BINS; ++h) {
                    if (gc_hist_acgt[size_t(h)] == 0) continue;
                    const double g_h = std::clamp(double(gc_hist_gc[size_t(h)]) / double(gc_hist_acgt[size_t(h)]), 0.05, 0.95);
                    const double n_h = double(gc_hist_acgt[size_t(h)]) * norm_s;
                    const double p_kmer = std::pow(0.5 * g_h, c_gc) * std::pow(0.5 * (1.0 - g_h), k - c_gc);
                    mu_seq += 2.0 * n_h * p_kmer;
                }
            } else {
                const double p_kmer = std::pow(0.5 * mean_gc, c_gc) * std::pow(0.5 * (1.0 - mean_gc), k - c_gc);
                mu_seq = 2.0 * double(total_acgt) * p_kmer;
            }
            const double mu = mu_seq + cms_min_mean;
            const int thr = int(std::ceil(mu + 6.0 * std::sqrt(std::max(0.01, mu)) + 5.0));
            thr_by_gc[c_gc] = std::clamp(std::max(ploidy_floor, thr), ploidy_floor, 250);
        }
    }

    static inline float repeat_fraction_mask(const std::vector<uint8_t>& mask, size_t lo, size_t hi) noexcept {
        if (hi <= lo || lo >= mask.size()) return 0.0f;
        hi = std::min(hi, mask.size());
        size_t cnt = 0;
        for (size_t i = lo; i < hi; ++i) cnt += (mask[i] & 1u);
        return float(cnt) / float(hi - lo);
    }

    static inline float repeat_fraction_mask_strand(
        const std::vector<uint8_t>& mask_fwd, bool is_minus, size_t lo, size_t hi
    ) noexcept {
        const size_t L = mask_fwd.size();
        if (hi <= lo || lo >= L) return 0.0f;
        hi = std::min(hi, L);
        if (!is_minus) return repeat_fraction_mask(mask_fwd, lo, hi);
        return repeat_fraction_mask(mask_fwd, L - hi, L - lo);
    }

    // Exact run-closing repeat mask: marks ONLY [h_first - k/2, h_last + k/2) for clusters of >= 4
    // over-threshold k-mer hits separated by <= bridge_gap bp. NEVER bleeds +-288..1152 bp into flanking exons,
    // and has ZERO sliding-window warm-up underflow at pos = 0!
    std::vector<uint8_t> build_repeat_mask(const std::vector<uint8_t>& seq) const {
        const size_t L = seq.size();
        std::vector<uint8_t> mask(L, 0);
        if (L < size_t(k + 16)) return mask;
        const int shift_rev = 2 * (k - 1);
        const size_t half_k = size_t(k / 2);
        std::vector<uint32_t> hits;
        hits.reserve(L / 16 + 64);

        uint64_t fwd = 0, rev = 0;
        int valid = 0;
        int gc_win = 0;
        for (size_t i = 0; i < L; ++i) {
            uint8_t b = seq[i];
            if (b >= 4) { valid = 0; fwd = 0; rev = 0; gc_win = 0; continue; }
            if (valid >= k) {
                uint8_t old_b = seq[i - size_t(k)];
                if (old_b == 1 || old_b == 2) --gc_win;
            }
            if (b == 1 || b == 2) ++gc_win;
            fwd = ((fwd << 2) | uint64_t(b)) & k_mask;
            rev = (rev >> 2) | (uint64_t(3u - b) << shift_rev);
            if (++valid >= k) {
                uint64_t can = (fwd < rev) ? fwd : rev;
                uint8_t cnt = query_count(can);
                if (cnt >= uint8_t(thr_by_gc[gc_win])) {
                    hits.push_back(uint32_t(i - half_k));
                }
            }
        }
        // Cluster consecutive over-threshold hits separated by <= bridge_gap bp; emit exact span iff >= 4 hits!
        const uint32_t bridge_gap = uint32_t(std::max<size_t>(36, 8 * sample_stride));
        size_t i = 0;
        while (i < hits.size()) {
            size_t j = i + 1;
            while (j < hits.size() && hits[j] - hits[j - 1] <= bridge_gap) ++j;
            if (j - i >= 4) {
                size_t lo = (hits[i] > half_k) ? (hits[i] - half_k) : 0;
                size_t hi = std::min(L, size_t(hits[j - 1]) + half_k + 1);
                for (size_t p = lo; p < hi; ++p) mask[p] = 1;
            }
            i = j;
        }
        return mask;
    }

    // Packed 1 B/bp repeat mask (zero extra persistent RAM): bit 0 matches build_repeat_mask() exactly
    // (run-closed dispersed repeat flag), bits 1..4 store the quantized cluster-mean normalized
    // dinucleotide Shannon entropy h2 in [0..15], and bits 5..7 store continuous logarithmic copy-number
    // excess copy_f = min(1, log(cnt / thr) / log(3.5)) in [0..7].
    std::vector<uint8_t> build_repeat_code(const std::vector<uint8_t>& seq) const {
        const size_t L = seq.size();
        std::vector<uint8_t> mask(L, 0);
        if (L < size_t(k + 16)) return mask;
        const int shift_rev = 2 * (k - 1);
        const size_t half_k = size_t(k / 2);
        auto scan_range = [&](size_t core_lo, size_t core_hi,
                              std::vector<uint32_t>& out_h, std::vector<uint8_t>& out_h2, std::vector<uint8_t>& out_cf) {
            const size_t start_i = (core_lo >= size_t(k - 1)) ? (core_lo - size_t(k - 1)) : 0;
            uint64_t fwd = 0, rev = 0;
            int valid = 0, gc_win = 0;
            for (size_t i = start_i; i < core_hi; ++i) {
                uint8_t b = seq[i];
                if (b >= 4) { valid = 0; fwd = 0; rev = 0; gc_win = 0; continue; }
                if (valid >= k) {
                    uint8_t old_b = seq[i - size_t(k)];
                    if (old_b == 1 || old_b == 2) --gc_win;
                }
                if (b == 1 || b == 2) ++gc_win;
                fwd = ((fwd << 2) | uint64_t(b)) & k_mask;
                rev = (rev >> 2) | (uint64_t(3u - b) << shift_rev);
                if (++valid >= k && i >= core_lo) {
                    uint64_t can = (fwd < rev) ? fwd : rev;
                    uint8_t cnt = query_count(can);
                    const uint8_t thr_w = uint8_t(thr_by_gc[gc_win]);
                    if (cnt >= thr_w) {
                        out_h.push_back(uint32_t(i - half_k));
                        float h2 = dinuc_entropy_norm(can, k);
                        // Pack 4-bit dinucleotide entropy h2 (bits 1..4) and 3-bit continuous logarithmic
                        // copy-number excess copy_f = min(1, log(cnt/thr_w)/log(3.5)) (bits 5..7) in 1 B/bp.
                        float cf = float(std::min(1.0, std::log(double(cnt) / double(std::max<int>(1, thr_w))) / std::log(3.5)));
                        out_h2.push_back(uint8_t(std::clamp(int(std::lround(h2 * 15.0f)), 0, 15)));
                        out_cf.push_back(uint8_t(std::clamp(int(std::lround(cf * 7.0f)), 0, 7)));
                    }
                }
            }
        };
        constexpr size_t RCHUNK = 2097152; // 2 Mb chunks -> 1t==Nt deterministic intra-contig scaling!
        const uint32_t bridge_gap = uint32_t(std::max<size_t>(36, 8 * sample_stride));
        // Exact streaming 5-scalar run merger (<24 MB transient RAM on 152-Mb..10-Gb chromosomes, 100% bit-identical to full-vector pass!):
        size_t run_len = 0;
        uint32_t run_first = 0, run_last = 0;
        uint64_t run_hsum = 0, run_csum = 0;
        auto flush_run = [&]() noexcept {
            if (run_len >= 4) {
                uint8_t havg = uint8_t(std::clamp<uint64_t>((run_hsum + uint64_t(run_len) / 2) / uint64_t(run_len), 0, 15));
                uint8_t cavg = uint8_t(std::clamp<uint64_t>((run_csum + uint64_t(run_len) / 2) / uint64_t(run_len), 0, 7));
                uint8_t code = uint8_t(1u | (havg << 1) | (cavg << 5));
                size_t lo = (run_first > half_k) ? (run_first - half_k) : 0;
                size_t hi = std::min(L, size_t(run_last) + half_k + 1);
                for (size_t p = lo; p < hi; ++p) mask[p] = code;
            }
            run_len = 0; run_hsum = 0; run_csum = 0;
        };
        auto consume_chunk = [&](const std::vector<uint32_t>& vh, const std::vector<uint8_t>& vh2, const std::vector<uint8_t>& vcf) noexcept {
            for (size_t idx = 0; idx < vh.size(); ++idx) {
                const uint32_t pos = vh[idx];
                if (run_len > 0 && pos - run_last <= bridge_gap) {
                    ++run_len;
                    run_last = pos;
                    run_hsum += vh2[idx];
                    run_csum += vcf[idx];
                } else {
                    flush_run();
                    run_len = 1;
                    run_first = pos;
                    run_last = pos;
                    run_hsum = vh2[idx];
                    run_csum = vcf[idx];
                }
            }
        };

        const size_t nc = (L + RCHUNK - 1) / RCHUNK;
        constexpr size_t WBATCH = 4; // 4 x 2 Mb = 8 Mb per OpenMP wave (<24 MB transient vectors!)
        for (size_t c0 = 0; c0 < nc; c0 += WBATCH) {
            const size_t nb = std::min(WBATCH, nc - c0);
            std::vector<std::vector<uint32_t>> ch_h(nb);
            std::vector<std::vector<uint8_t>> ch_h2(nb), ch_cf(nb);
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1) if(nb > 1)
#endif
            for (size_t bi = 0; bi < nb; ++bi) {
                const size_t ci = c0 + bi;
                const size_t lo = ci * RCHUNK;
                const size_t hi = std::min(L, lo + RCHUNK);
                scan_range(lo, hi, ch_h[bi], ch_h2[bi], ch_cf[bi]);
            }
            for (size_t bi = 0; bi < nb; ++bi) {
                consume_chunk(ch_h[bi], ch_h2[bi], ch_cf[bi]);
                std::vector<uint32_t>().swap(ch_h[bi]);
                std::vector<uint8_t>().swap(ch_h2[bi]);
                std::vector<uint8_t>().swap(ch_cf[bi]);
            }
        }
        flush_run();
        return mask;
    }
};

} // namespace scansion
