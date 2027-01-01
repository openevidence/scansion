#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace scansion {

// ============================================================================
// Multi-Scale Bidirectional IIR Context Field (Single-Pass 8-Scale Register-Fused)
//   8 power-of-3 scales tau_s = 3^s in [3, 9, 27, 81, 243, 729, 2187, 6561] bp
//   6 channels per scale (48 features/event), zero transient 8-MB `u` buffer,
//   bit-for-bit IEEE-754 double-precision parity with scalar reference (`0.0f` diff!).
// ============================================================================

static constexpr int IIR_SCALES = 8;
static constexpr int IIR_CH = 6;
static constexpr int IIR_FEAT_DIM = IIR_SCALES * IIR_CH; // 48
static constexpr std::array<float, IIR_SCALES> IIR_TAUS = {
    3.0f, 9.0f, 27.0f, 81.0f, 243.0f, 729.0f, 2187.0f, 6561.0f
};

namespace detail_iir {

struct Base5 { double u0, u1, u2, u3, u4; };

inline constexpr std::array<Base5, 64> make_base5_lut() {
    std::array<Base5, 64> lut{};
    for (int b = 0; b < 8; ++b) {
        for (int bn = 0; bn < 8; ++bn) {
            Base5 v{0.0, 0.0, 0.0, 0.0, 0.0};
            if (b < 4) {
                v.u0 = (b == 1 || b == 2) ? 1.0 : 0.0;
                v.u1 = (b == 2) ? 1.0 : ((b == 1) ? -1.0 : 0.0);
                v.u2 = (b == 0) ? 1.0 : ((b == 3) ? -1.0 : 0.0);
                v.u3 = ((b == 1 || b == 3) && (bn == 1 || bn == 3)) ? 1.0 : 0.0;
                v.u4 = (b == 1 && bn == 2) ? 1.0 : 0.0;
            }
            lut[(b << 3) | bn] = v;
        }
    }
    return lut;
}

inline constexpr std::array<Base5, 64> BASE5_LUT = make_base5_lut();

#if defined(__x86_64__) || defined(_M_X64)
inline int detect_iir_isa() noexcept {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || (ecx & (1u << 27)) == 0) return 0;
    uint32_t xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    if ((xlo & 0x6u) != 0x6u) return 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    if ((xlo & 0xE6u) == 0xE6u && (ebx & (1u << 16)) != 0) return 2; // AVX-512F
    if ((ebx & (1u << 5)) != 0) return 1; // AVX2
    return 0;
}

__attribute__((target("avx512f")))
inline void run_tile_avx512(
    const uint8_t* seq, size_t L, size_t win_lo, size_t win_hi,
    const uint32_t* positions, size_t ev0, size_t ev1,
    const float* rna_ptr,
    const double* alphas, const double* one_m,
    float* feats
) {
    const size_t W = win_hi - win_lo;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
    for (size_t i = 0; i < W; ++i) {
        const size_t gi = win_lo + i;
        const unsigned b = std::min<unsigned>(4u, seq[gi]);
        const unsigned bn = (gi + 1 < L) ? std::min<unsigned>(4u, seq[gi + 1]) : 4u;
        const auto& lv = BASE5_LUT[(b << 3) | bn];
        s0 += lv.u0; s1 += lv.u1; s2 += lv.u2; s3 += lv.u3; s4 += lv.u4;
        if (rna_ptr) s5 += double(std::log1p(rna_ptr[gi]));
    }
    const double invW = 1.0 / double(std::max<size_t>(1, W));
    const double m0 = s0 * invW, m1 = s1 * invW, m2 = s2 * invW, m3 = s3 * invW, m4 = s4 * invW, m5 = s5 * invW;

    const __m512d va  = _mm512_loadu_pd(alphas);
    const __m512d vom = _mm512_loadu_pd(one_m);

    std::vector<double> f_acc(size_t(ev1 - ev0) * 48u, 0.0);

    // Single-pass 8-scale Forward recurrence in 5 (or 6) ZMM registers!
    __m512d st0 = _mm512_set1_pd(m0), st1 = _mm512_set1_pd(m1), st2 = _mm512_set1_pd(m2);
    __m512d st3 = _mm512_set1_pd(m3), st4 = _mm512_set1_pd(m4), st5 = _mm512_set1_pd(m5);
    size_t e_ptr = ev0;
    for (size_t i = 0; i < W; ++i) {
        const size_t gi = win_lo + i;
        const unsigned b = std::min<unsigned>(4u, seq[gi]);
        const unsigned bn = (gi + 1 < L) ? std::min<unsigned>(4u, seq[gi + 1]) : 4u;
        const auto& lv = BASE5_LUT[(b << 3) | bn];
        st0 = _mm512_add_pd(_mm512_mul_pd(vom, st0), _mm512_mul_pd(va, _mm512_set1_pd(lv.u0)));
        st1 = _mm512_add_pd(_mm512_mul_pd(vom, st1), _mm512_mul_pd(va, _mm512_set1_pd(lv.u1)));
        st2 = _mm512_add_pd(_mm512_mul_pd(vom, st2), _mm512_mul_pd(va, _mm512_set1_pd(lv.u2)));
        st3 = _mm512_add_pd(_mm512_mul_pd(vom, st3), _mm512_mul_pd(va, _mm512_set1_pd(lv.u3)));
        st4 = _mm512_add_pd(_mm512_mul_pd(vom, st4), _mm512_mul_pd(va, _mm512_set1_pd(lv.u4)));
        if (rna_ptr) {
            const double u5 = double(std::log1p(rna_ptr[gi]));
            st5 = _mm512_add_pd(_mm512_mul_pd(vom, st5), _mm512_mul_pd(va, _mm512_set1_pd(u5)));
        }
        if (e_ptr < ev1 && positions[e_ptr] == gi) {
            alignas(64) double a0[8], a1[8], a2[8], a3[8], a4[8], a5[8];
            _mm512_store_pd(a0, st0); _mm512_store_pd(a1, st1); _mm512_store_pd(a2, st2);
            _mm512_store_pd(a3, st3); _mm512_store_pd(a4, st4);
            if (rna_ptr) _mm512_store_pd(a5, st5);
            while (e_ptr < ev1 && positions[e_ptr] == gi) {
                double* dst = &f_acc[size_t(e_ptr - ev0) * 48u];
                for (int s = 0; s < 8; ++s) {
                    dst[s * 6 + 0] = -a0[s]; dst[s * 6 + 1] = -a1[s]; dst[s * 6 + 2] = -a2[s];
                    dst[s * 6 + 3] = -a3[s]; dst[s * 6 + 4] = -a4[s];
                    dst[s * 6 + 5] = rna_ptr ? -a5[s] : 0.0;
                }
                ++e_ptr;
            }
        }
    }

    // Single-pass 8-scale Backward recurrence!
    st0 = _mm512_set1_pd(m0); st1 = _mm512_set1_pd(m1); st2 = _mm512_set1_pd(m2);
    st3 = _mm512_set1_pd(m3); st4 = _mm512_set1_pd(m4); st5 = _mm512_set1_pd(m5);
    size_t r_ptr = ev1;
    while (r_ptr > ev0 && positions[r_ptr - 1] >= win_hi) --r_ptr;
    for (size_t i = W; i-- > 0;) {
        const size_t gi = win_lo + i;
        const unsigned b = std::min<unsigned>(4u, seq[gi]);
        const unsigned bn = (gi + 1 < L) ? std::min<unsigned>(4u, seq[gi + 1]) : 4u;
        const auto& lv = BASE5_LUT[(b << 3) | bn];
        st0 = _mm512_add_pd(_mm512_mul_pd(vom, st0), _mm512_mul_pd(va, _mm512_set1_pd(lv.u0)));
        st1 = _mm512_add_pd(_mm512_mul_pd(vom, st1), _mm512_mul_pd(va, _mm512_set1_pd(lv.u1)));
        st2 = _mm512_add_pd(_mm512_mul_pd(vom, st2), _mm512_mul_pd(va, _mm512_set1_pd(lv.u2)));
        st3 = _mm512_add_pd(_mm512_mul_pd(vom, st3), _mm512_mul_pd(va, _mm512_set1_pd(lv.u3)));
        st4 = _mm512_add_pd(_mm512_mul_pd(vom, st4), _mm512_mul_pd(va, _mm512_set1_pd(lv.u4)));
        if (rna_ptr) {
            const double u5 = double(std::log1p(rna_ptr[gi]));
            st5 = _mm512_add_pd(_mm512_mul_pd(vom, st5), _mm512_mul_pd(va, _mm512_set1_pd(u5)));
        }
        if (r_ptr > ev0 && positions[r_ptr - 1] == gi) {
            alignas(64) double b0[8], b1[8], b2[8], b3[8], b4[8], b5[8];
            _mm512_store_pd(b0, st0); _mm512_store_pd(b1, st1); _mm512_store_pd(b2, st2);
            _mm512_store_pd(b3, st3); _mm512_store_pd(b4, st4);
            if (rna_ptr) _mm512_store_pd(b5, st5);
            while (r_ptr > ev0 && positions[r_ptr - 1] == gi) {
                --r_ptr;
                const double* acc_p = &f_acc[size_t(r_ptr - ev0) * 48u];
                float* dst = &feats[r_ptr * 48u];
                for (int s = 0; s < 8; ++s) {
                    dst[s * 6 + 0] = float(acc_p[s * 6 + 0] + b0[s]);
                    dst[s * 6 + 1] = float(acc_p[s * 6 + 1] + b1[s]);
                    dst[s * 6 + 2] = float(acc_p[s * 6 + 2] + b2[s]);
                    dst[s * 6 + 3] = float(acc_p[s * 6 + 3] + b3[s]);
                    dst[s * 6 + 4] = float(acc_p[s * 6 + 4] + b4[s]);
                    dst[s * 6 + 5] = rna_ptr ? float(acc_p[s * 6 + 5] + b5[s]) : 0.0f;
                }
            }
        }
    }
}

__attribute__((target("avx2")))
inline void run_tile_avx2(
    const uint8_t* seq, size_t L, size_t win_lo, size_t win_hi,
    const uint32_t* positions, size_t ev0, size_t ev1,
    const float* rna_ptr,
    const double* alphas, const double* one_m,
    float* feats
) {
    const size_t W = win_hi - win_lo;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
    for (size_t i = 0; i < W; ++i) {
        const size_t gi = win_lo + i;
        const unsigned b = std::min<unsigned>(4u, seq[gi]);
        const unsigned bn = (gi + 1 < L) ? std::min<unsigned>(4u, seq[gi + 1]) : 4u;
        const auto& lv = BASE5_LUT[(b << 3) | bn];
        s0 += lv.u0; s1 += lv.u1; s2 += lv.u2; s3 += lv.u3; s4 += lv.u4;
        if (rna_ptr) s5 += double(std::log1p(rna_ptr[gi]));
    }
    const double invW = 1.0 / double(std::max<size_t>(1, W));
    const double m0 = s0 * invW, m1 = s1 * invW, m2 = s2 * invW, m3 = s3 * invW, m4 = s4 * invW, m5 = s5 * invW;

    const __m256d va_l = _mm256_loadu_pd(alphas), va_h = _mm256_loadu_pd(alphas + 4);
    const __m256d vm_l = _mm256_loadu_pd(one_m),  vm_h = _mm256_loadu_pd(one_m + 4);
    std::vector<double> f_acc(size_t(ev1 - ev0) * 48u, 0.0);

    __m256d st0l = _mm256_set1_pd(m0), st0h = _mm256_set1_pd(m0);
    __m256d st1l = _mm256_set1_pd(m1), st1h = _mm256_set1_pd(m1);
    __m256d st2l = _mm256_set1_pd(m2), st2h = _mm256_set1_pd(m2);
    __m256d st3l = _mm256_set1_pd(m3), st3h = _mm256_set1_pd(m3);
    __m256d st4l = _mm256_set1_pd(m4), st4h = _mm256_set1_pd(m4);
    __m256d st5l = _mm256_set1_pd(m5), st5h = _mm256_set1_pd(m5);

    size_t e_ptr = ev0;
    for (size_t i = 0; i < W; ++i) {
        const size_t gi = win_lo + i;
        const unsigned b = std::min<unsigned>(4u, seq[gi]);
        const unsigned bn = (gi + 1 < L) ? std::min<unsigned>(4u, seq[gi + 1]) : 4u;
        const auto& lv = BASE5_LUT[(b << 3) | bn];
        #define SCN_STEP256(SL, SH, UV) do { \
            const __m256d vu = _mm256_set1_pd(UV); \
            SL = _mm256_add_pd(_mm256_mul_pd(vm_l, SL), _mm256_mul_pd(va_l, vu)); \
            SH = _mm256_add_pd(_mm256_mul_pd(vm_h, SH), _mm256_mul_pd(va_h, vu)); \
        } while (0)
        SCN_STEP256(st0l, st0h, lv.u0); SCN_STEP256(st1l, st1h, lv.u1);
        SCN_STEP256(st2l, st2h, lv.u2); SCN_STEP256(st3l, st3h, lv.u3);
        SCN_STEP256(st4l, st4h, lv.u4);
        if (rna_ptr) SCN_STEP256(st5l, st5h, double(std::log1p(rna_ptr[gi])));
        if (e_ptr < ev1 && positions[e_ptr] == gi) {
            alignas(32) double a0[8], a1[8], a2[8], a3[8], a4[8], a5[8];
            _mm256_store_pd(a0, st0l); _mm256_store_pd(a0 + 4, st0h);
            _mm256_store_pd(a1, st1l); _mm256_store_pd(a1 + 4, st1h);
            _mm256_store_pd(a2, st2l); _mm256_store_pd(a2 + 4, st2h);
            _mm256_store_pd(a3, st3l); _mm256_store_pd(a3 + 4, st3h);
            _mm256_store_pd(a4, st4l); _mm256_store_pd(a4 + 4, st4h);
            if (rna_ptr) { _mm256_store_pd(a5, st5l); _mm256_store_pd(a5 + 4, st5h); }
            while (e_ptr < ev1 && positions[e_ptr] == gi) {
                double* dst = &f_acc[size_t(e_ptr - ev0) * 48u];
                for (int s = 0; s < 8; ++s) {
                    dst[s * 6 + 0] = -a0[s]; dst[s * 6 + 1] = -a1[s]; dst[s * 6 + 2] = -a2[s];
                    dst[s * 6 + 3] = -a3[s]; dst[s * 6 + 4] = -a4[s];
                    dst[s * 6 + 5] = rna_ptr ? -a5[s] : 0.0;
                }
                ++e_ptr;
            }
        }
    }

    st0l = _mm256_set1_pd(m0); st0h = _mm256_set1_pd(m0);
    st1l = _mm256_set1_pd(m1); st1h = _mm256_set1_pd(m1);
    st2l = _mm256_set1_pd(m2); st2h = _mm256_set1_pd(m2);
    st3l = _mm256_set1_pd(m3); st3h = _mm256_set1_pd(m3);
    st4l = _mm256_set1_pd(m4); st4h = _mm256_set1_pd(m4);
    st5l = _mm256_set1_pd(m5); st5h = _mm256_set1_pd(m5);

    size_t r_ptr = ev1;
    while (r_ptr > ev0 && positions[r_ptr - 1] >= win_hi) --r_ptr;
    for (size_t i = W; i-- > 0;) {
        const size_t gi = win_lo + i;
        const unsigned b = std::min<unsigned>(4u, seq[gi]);
        const unsigned bn = (gi + 1 < L) ? std::min<unsigned>(4u, seq[gi + 1]) : 4u;
        const auto& lv = BASE5_LUT[(b << 3) | bn];
        SCN_STEP256(st0l, st0h, lv.u0); SCN_STEP256(st1l, st1h, lv.u1);
        SCN_STEP256(st2l, st2h, lv.u2); SCN_STEP256(st3l, st3h, lv.u3);
        SCN_STEP256(st4l, st4h, lv.u4);
        if (rna_ptr) SCN_STEP256(st5l, st5h, double(std::log1p(rna_ptr[gi])));
        if (r_ptr > ev0 && positions[r_ptr - 1] == gi) {
            alignas(32) double b0[8], b1[8], b2[8], b3[8], b4[8], b5[8];
            _mm256_store_pd(b0, st0l); _mm256_store_pd(b0 + 4, st0h);
            _mm256_store_pd(b1, st1l); _mm256_store_pd(b1 + 4, st1h);
            _mm256_store_pd(b2, st2l); _mm256_store_pd(b2 + 4, st2h);
            _mm256_store_pd(b3, st3l); _mm256_store_pd(b3 + 4, st3h);
            _mm256_store_pd(b4, st4l); _mm256_store_pd(b4 + 4, st4h);
            if (rna_ptr) { _mm256_store_pd(b5, st5l); _mm256_store_pd(b5 + 4, st5h); }
            while (r_ptr > ev0 && positions[r_ptr - 1] == gi) {
                --r_ptr;
                const double* acc_p = &f_acc[size_t(r_ptr - ev0) * 48u];
                float* dst = &feats[r_ptr * 48u];
                for (int s = 0; s < 8; ++s) {
                    dst[s * 6 + 0] = float(acc_p[s * 6 + 0] + b0[s]);
                    dst[s * 6 + 1] = float(acc_p[s * 6 + 1] + b1[s]);
                    dst[s * 6 + 2] = float(acc_p[s * 6 + 2] + b2[s]);
                    dst[s * 6 + 3] = float(acc_p[s * 6 + 3] + b3[s]);
                    dst[s * 6 + 4] = float(acc_p[s * 6 + 4] + b4[s]);
                    dst[s * 6 + 5] = rna_ptr ? float(acc_p[s * 6 + 5] + b5[s]) : 0.0f;
                }
            }
        }
    }
    #undef SCN_STEP256
}
#endif

inline void run_tile_scalar(
    const uint8_t* seq, size_t L, size_t win_lo, size_t win_hi,
    const uint32_t* positions, size_t ev0, size_t ev1,
    const float* rna_ptr,
    const double* alphas, const double* one_m,
    float* feats
) {
    const size_t W = win_hi - win_lo;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
    for (size_t i = 0; i < W; ++i) {
        const size_t gi = win_lo + i;
        const unsigned b = std::min<unsigned>(4u, seq[gi]);
        const unsigned bn = (gi + 1 < L) ? std::min<unsigned>(4u, seq[gi + 1]) : 4u;
        const auto& lv = BASE5_LUT[(b << 3) | bn];
        s0 += lv.u0; s1 += lv.u1; s2 += lv.u2; s3 += lv.u3; s4 += lv.u4;
        if (rna_ptr) s5 += double(std::log1p(rna_ptr[gi]));
    }
    const double invW = 1.0 / double(std::max<size_t>(1, W));
    const double u_mean[6] = {s0 * invW, s1 * invW, s2 * invW, s3 * invW, s4 * invW, s5 * invW};
    std::vector<double> f_acc(size_t(ev1 - ev0) * 6u, 0.0);
    for (int s = 0; s < 8; ++s) {
        const double a = alphas[s], om = one_m[s];
        const int f_off = s * 6;
        double st[6] = {u_mean[0], u_mean[1], u_mean[2], u_mean[3], u_mean[4], u_mean[5]};
        size_t e_ptr = ev0;
        for (size_t i = 0; i < W; ++i) {
            const size_t gi = win_lo + i;
            const unsigned b = std::min<unsigned>(4u, seq[gi]);
            const unsigned bn = (gi + 1 < L) ? std::min<unsigned>(4u, seq[gi + 1]) : 4u;
            const auto& lv = BASE5_LUT[(b << 3) | bn];
            st[0] = om * st[0] + a * lv.u0; st[1] = om * st[1] + a * lv.u1;
            st[2] = om * st[2] + a * lv.u2; st[3] = om * st[3] + a * lv.u3;
            st[4] = om * st[4] + a * lv.u4;
            if (rna_ptr) st[5] = om * st[5] + a * double(std::log1p(rna_ptr[gi]));
            while (e_ptr < ev1 && positions[e_ptr] == gi) {
                double* dst = &f_acc[size_t(e_ptr - ev0) * 6u];
                for (int c = 0; c < 6; ++c) dst[c] = -st[c];
                ++e_ptr;
            }
        }
        for (int c = 0; c < 6; ++c) st[c] = u_mean[c];
        size_t r_ptr = ev1;
        while (r_ptr > ev0 && positions[r_ptr - 1] >= win_hi) --r_ptr;
        for (size_t i = W; i-- > 0;) {
            const size_t gi = win_lo + i;
            const unsigned b = std::min<unsigned>(4u, seq[gi]);
            const unsigned bn = (gi + 1 < L) ? std::min<unsigned>(4u, seq[gi + 1]) : 4u;
            const auto& lv = BASE5_LUT[(b << 3) | bn];
            st[0] = om * st[0] + a * lv.u0; st[1] = om * st[1] + a * lv.u1;
            st[2] = om * st[2] + a * lv.u2; st[3] = om * st[3] + a * lv.u3;
            st[4] = om * st[4] + a * lv.u4;
            if (rna_ptr) st[5] = om * st[5] + a * double(std::log1p(rna_ptr[gi]));
            while (r_ptr > ev0 && positions[r_ptr - 1] == gi) {
                --r_ptr;
                const double* acc_p = &f_acc[size_t(r_ptr - ev0) * 6u];
                float* dst = &feats[r_ptr * 48u + f_off];
                for (int c = 0; c < 6; ++c) dst[c] = float(acc_p[c] + st[c]);
            }
        }
    }
}

} // namespace detail_iir

inline std::vector<float> compute_tiled_iir_at_events(
    const std::vector<uint8_t>& seq,
    const std::vector<uint32_t>& positions,
    const std::vector<float>* rna_cov = nullptr
) {
    const size_t L = seq.size();
    const size_t NE = positions.size();
    std::vector<float> feats(NE * IIR_FEAT_DIM, 0.0f);
    if (L == 0 || NE == 0) return feats;

    alignas(64) double alphas[IIR_SCALES]{}, one_m[IIR_SCALES]{};
    for (int s = 0; s < IIR_SCALES; ++s) {
        alphas[s] = -std::expm1(-1.0 / double(IIR_TAUS[s]));
        one_m[s] = 1.0 - alphas[s];
    }

    constexpr size_t TILE = 262144;
    constexpr size_t APRON = 32768;
    const float* rna_ptr = (rna_cov != nullptr && rna_cov->size() == L) ? rna_cov->data() : nullptr;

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

#if defined(__x86_64__) || defined(_M_X64)
    static const int isa = detail_iir::detect_iir_isa();
#endif

#ifdef _OPENMP
    const bool do_omp = (jobs.size() >= 4 && !omp_in_parallel());
    (void)do_omp;
    #pragma omp parallel for schedule(dynamic, 1) if(do_omp)
#endif
    for (size_t ji = 0; ji < jobs.size(); ++ji) {
        const size_t core_lo = jobs[ji].core_lo;
        const size_t core_hi = jobs[ji].core_hi;
        const size_t ev0 = jobs[ji].ev0;
        const size_t ev1 = jobs[ji].ev1;
        const size_t win_lo = (core_lo > APRON) ? (core_lo - APRON) : 0;
        const size_t win_hi = std::min(L, core_hi + APRON);

#if defined(__x86_64__) || defined(_M_X64)
        if (isa == 2) {
            detail_iir::run_tile_avx512(seq.data(), L, win_lo, win_hi, positions.data(), ev0, ev1, rna_ptr, alphas, one_m, feats.data());
            continue;
        } else if (isa == 1) {
            detail_iir::run_tile_avx2(seq.data(), L, win_lo, win_hi, positions.data(), ev0, ev1, rna_ptr, alphas, one_m, feats.data());
            continue;
        }
#endif
        detail_iir::run_tile_scalar(seq.data(), L, win_lo, win_hi, positions.data(), ev0, ev1, rna_ptr, alphas, one_m, feats.data());
    }
    return feats;
}

} // namespace scansion
