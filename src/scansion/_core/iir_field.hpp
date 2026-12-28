#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace scansion {

// ============================================================================
// Multi-Scale Bidirectional IIR Context Field (Tiled Streaming)
//   8 power-of-3 scales tau_s = 3^s in [3, 9, 27, 81, 243, 729, 2187, 6561] bp
//   6 channels per scale (48 features/event):
//     c0: GC indicator (C/G = +1, A/T = 0)
//     c1: GC-skew (G = +1, C = -1, A/T = 0)
//     c2: AT-skew (A = +1, T = -1, C/G = 0)
//     c3: Pyrimidine-pyrimidine (YY) dinucleotide indicator
//     c4: CpG dinucleotide indicator
//     c5: log1p(RNA coverage) when RNA-seq GTF is provided (frame-blind)
//   Memory: tile buffer ~12 MB/thread; returned event feature matrix ~48 floats/event.
// ============================================================================

static constexpr int IIR_SCALES = 8;
static constexpr int IIR_CH = 6;
static constexpr int IIR_FEAT_DIM = IIR_SCALES * IIR_CH; // 48
static constexpr std::array<float, IIR_SCALES> IIR_TAUS = {
    3.0f, 9.0f, 27.0f, 81.0f, 243.0f, 729.0f, 2187.0f, 6561.0f
};

inline std::vector<float> compute_tiled_iir_at_events(
    const std::vector<uint8_t>& seq,
    const std::vector<uint32_t>& positions,
    const std::vector<float>* rna_cov = nullptr
) {
    const size_t L = seq.size();
    const size_t NE = positions.size();
    std::vector<float> feats(NE * IIR_FEAT_DIM, 0.0f);
    if (L == 0 || NE == 0) return feats;

    std::array<double, IIR_SCALES> alphas{}, one_m{};
    for (int s = 0; s < IIR_SCALES; ++s) {
        alphas[s] = -std::expm1(-1.0 / double(IIR_TAUS[s]));
        one_m[s] = 1.0 - alphas[s];
    }

    constexpr size_t TILE = 262144;   // 256 kb core tile
    constexpr size_t APRON = 32768;   // 32 kb warm-up apron (~5 * max_tau)
    const bool has_rna = (rna_cov != nullptr && rna_cov->size() == L);

    struct TileJob { size_t core_lo, core_hi, ev0, ev1; };
    std::vector<TileJob> jobs;
    size_t ev_cursor = 0;
    for (size_t core_lo = 0; core_lo < L && ev_cursor < NE; core_lo += TILE) {
        const size_t core_hi = std::min(L, core_lo + TILE);
        while (ev_cursor < NE && positions[ev_cursor] < core_lo) ++ev_cursor;
        size_t ev0 = ev_cursor;
        while (ev_cursor < NE && positions[ev_cursor] < core_hi) ++ev_cursor;
        size_t ev1 = ev_cursor;
        if (ev0 < ev1) jobs.push_back({core_lo, core_hi, ev0, ev1});
    }

    #ifdef _OPENMP
    const bool do_omp = (jobs.size() >= 4 && !omp_in_parallel());
        (void)do_omp;
    #endif

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) if(do_omp)
#endif
    for (size_t ji = 0; ji < jobs.size(); ++ji) {
        const size_t core_lo = jobs[ji].core_lo;
        const size_t core_hi = jobs[ji].core_hi;
        const size_t ev0 = jobs[ji].ev0;
        const size_t ev1 = jobs[ji].ev1;
        std::vector<float> u;

        const size_t win_lo = (core_lo > APRON) ? (core_lo - APRON) : 0;
        const size_t win_hi = std::min(L, core_hi + APRON);
        const size_t W = win_hi - win_lo;

        u.assign(W * IIR_CH, 0.0f);
        for (size_t i = 0; i < W; ++i) {
            const size_t gi = win_lo + i;
            const uint8_t b = seq[gi];
            float* up = &u[i * IIR_CH];
            if (b < 4) {
                up[0] = (b == 1 || b == 2) ? 1.0f : 0.0f;
                up[1] = (b == 2) ? 1.0f : ((b == 1) ? -1.0f : 0.0f);
                up[2] = (b == 0) ? 1.0f : ((b == 3) ? -1.0f : 0.0f);
                up[3] = (gi + 1 < L && (b == 1 || b == 3) && (seq[gi + 1] == 1 || seq[gi + 1] == 3)) ? 1.0f : 0.0f;
                up[4] = (gi + 1 < L && b == 1 && seq[gi + 1] == 2) ? 1.0f : 0.0f;
            }
            up[5] = has_rna ? std::log1p((*rna_cov)[gi]) : 0.0f;
        }

        std::array<double, IIR_CH> u_sum{};
        for (size_t i = 0; i < W; ++i) {
            const float* up = &u[i * IIR_CH];
            for (int c = 0; c < IIR_CH; ++c) u_sum[c] += double(up[c]);
        }
        std::array<double, IIR_CH> u_mean{};
        for (int c = 0; c < IIR_CH; ++c) u_mean[c] = u_sum[c] / double(std::max<size_t>(1, W));
        std::array<double, IIR_CH> state{};
        std::vector<double> f_acc(size_t(ev1 - ev0) * IIR_CH, 0.0);
        for (int s = 0; s < IIR_SCALES; ++s) {
            const double a = alphas[s];
            const double om = one_m[s];
            const int f_off = s * IIR_CH;

            // Forward pass: subtract h_s^+[pos]
            for (int c = 0; c < IIR_CH; ++c) state[c] = u_mean[c];
            size_t e_ptr = ev0;
            for (size_t i = 0; i < W; ++i) {
                const float* up = &u[i * IIR_CH];
                for (int c = 0; c < IIR_CH; ++c) state[c] = om * state[c] + a * double(up[c]);
                const size_t gi = win_lo + i;
                while (e_ptr < ev1 && positions[e_ptr] == gi) {
                    double* dst = &f_acc[size_t(e_ptr - ev0) * IIR_CH];
                    for (int c = 0; c < IIR_CH; ++c) dst[c] = -state[c];
                    ++e_ptr;
                }
            }

            // Backward pass: add h_s^-[pos] (guard against any out-of-range position >= win_hi!)
            for (int c = 0; c < IIR_CH; ++c) state[c] = u_mean[c];
            size_t r_ptr = ev1;
            while (r_ptr > ev0 && positions[r_ptr - 1] >= win_hi) --r_ptr;
            for (size_t i = W; i-- > 0;) {
                const float* up = &u[i * IIR_CH];
                for (int c = 0; c < IIR_CH; ++c) state[c] = om * state[c] + a * double(up[c]);
                const size_t gi = win_lo + i;
                while (r_ptr > ev0 && positions[r_ptr - 1] == gi) {
                    --r_ptr;
                    const double* acc_p = &f_acc[size_t(r_ptr - ev0) * IIR_CH];
                    float* dst = &feats[r_ptr * IIR_FEAT_DIM + f_off];
                    for (int c = 0; c < IIR_CH; ++c) dst[c] = float(acc_p[c] + state[c]);
                }
            }
        }
    }
    return feats;
}

} // namespace scansion
