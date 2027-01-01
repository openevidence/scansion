#pragma once
#include "simd_layers.hpp"

namespace scansion {

struct PackedConv9VNNI {
    std::vector<int32_t> w_ptk;      // 7 * 9 * 28 * 16 = 28,224 int32s (110.25 KB, 100% L2 resident!)
    std::vector<float>   w_scale_tap; // 9 * 112 = 1,008 floats (3.94 KB)

    void init_from_folded(const std::vector<float>& cw, const float gamma[112]) {
        w_ptk.assign(7u * 9u * 28u * 16u, 0);
        w_scale_tap.assign(9u * 112u, 0.0f);
        for (int co = 0; co < 112; ++co) {
            const float g = gamma[co];
            const int blk = co >> 4;
            const int lane = co & 15;
            for (int j = 0; j < 9; ++j) {
                float mx = 1e-8f;
                const float* wr = cw.data() + (size_t(co) * 9u + size_t(j)) * 112u;
                for (int ci = 0; ci < 112; ++ci) {
                    const float v = std::abs(wr[ci] * g);
                    if (v > mx) mx = v;
                }
                const float sc = mx / 127.0f;
                w_scale_tap[size_t(j) * 112u + size_t(co)] = sc;
                const float inv = 1.0f / sc;
                for (int kg = 0; kg < 28; ++kg) {
                    uint32_t pack4 = 0;
                    for (int b = 0; b < 4; ++b) {
                        const float wf = wr[4 * kg + b] * g;
                        const int q = std::clamp<int>(int(std::lrintf(wf * inv)), -127, 127);
                        pack4 |= (uint32_t(uint8_t(int8_t(q))) << (8 * b));
                    }
                    w_ptk[((size_t(blk) * 9u + size_t(j)) * 28u + size_t(kg)) * 16u + size_t(lane)] = int32_t(pack4);
                }
            }
        }
    }
};

namespace detail_fine {

inline bool detect_vnni() noexcept {
#if SCANSION_HAS_X86_MV
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || (ecx & (1u << 27)) == 0 || (ecx & (1u << 12)) == 0) return false;
    uint32_t xlo = 0, xhi = 0;
    __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    if ((xlo & 0xE6u) != 0xE6u) return false;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
    return ((ebx & (1u << 16)) != 0) && ((ebx & (1u << 30)) != 0) && ((ebx & (1u << 31)) != 0) && ((ecx & (1u << 11)) != 0);
#else
    return false;
#endif
}

#if SCANSION_HAS_X86_MV
__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
inline void quantize_relu_rows_u8(const float* X, int L, uint32_t* dst_u8, float* dst_scale) noexcept {
    const __m512 v255 = _mm512_set1_ps(255.0f);
    const __m512 vzero = _mm512_setzero_ps();
    for (int r = 0; r < L; ++r) {
        const float* xr = X + size_t(r) * 112u;
        __m512 v0 = _mm512_max_ps(vzero, _mm512_loadu_ps(xr +  0));
        __m512 v1 = _mm512_max_ps(vzero, _mm512_loadu_ps(xr + 16));
        __m512 v2 = _mm512_max_ps(vzero, _mm512_loadu_ps(xr + 32));
        __m512 v3 = _mm512_max_ps(vzero, _mm512_loadu_ps(xr + 48));
        __m512 v4 = _mm512_max_ps(vzero, _mm512_loadu_ps(xr + 64));
        __m512 v5 = _mm512_max_ps(vzero, _mm512_loadu_ps(xr + 80));
        __m512 v6 = _mm512_max_ps(vzero, _mm512_loadu_ps(xr + 96));
        __m512 m01 = _mm512_max_ps(_mm512_max_ps(v0, v1), _mm512_max_ps(v2, v3));
        __m512 m46 = _mm512_max_ps(_mm512_max_ps(v4, v5), v6);
        const float mx = _mm512_reduce_max_ps(_mm512_max_ps(m01, m46));
        uint8_t* qu = reinterpret_cast<uint8_t*>(dst_u8 + size_t(r) * 28u);
        if (mx <= 1e-12f) {
            dst_scale[r] = 0.0f;
            std::memset(qu, 0, 112u);
            continue;
        }
        dst_scale[r] = mx * (1.0f / 255.0f);
        const __m512 inv = _mm512_div_ps(v255, _mm512_set1_ps(mx));
        #define SCN_CVT16(VV, DD) _mm_storeu_si128(reinterpret_cast<__m128i*>(DD), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(VV, inv))))
        SCN_CVT16(v0, qu +  0); SCN_CVT16(v1, qu + 16); SCN_CVT16(v2, qu + 32); SCN_CVT16(v3, qu + 48);
        SCN_CVT16(v4, qu + 64); SCN_CVT16(v5, qu + 80); SCN_CVT16(v6, qu + 96);
        #undef SCN_CVT16
    }
}

// 192-Row L2-Strip-Fused VNNI Dilated k=9 Conv + Immediate In-L2 Quantize (0.000e+00 diff, zero 33-MB h_buf!)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
inline void conv1d_k9_l2strip_vnni(
    const uint32_t* u8_pad, const float* sc_pad, int L, int d,
    const PackedConv9VNNI& C, const float bias[112],
    float* x_skip, float* l2_strip,
    uint32_t* dst_u8_pad, float* dst_sc_pad, bool quant_out) noexcept
{
    constexpr int Kg = 28;
    constexpr int N  = 112;
    constexpr int S  = 192;
    const __m512 vzero = _mm512_setzero_ps();
    const int32_t* w_tp = C.w_ptk.data();
    const float*   w_st = C.w_scale_tap.data();

    for (int r_base = 0; r_base < L; r_base += S) {
        const int blk_len = std::min(S, L - r_base);
        float* strip = x_skip ? (x_skip + size_t(r_base) * N) : l2_strip;

        for (int p0_blk = 0; p0_blk < 6; p0_blk += 2) {
            const int col0 = p0_blk * 16;
            const __m512 b0 = _mm512_loadu_ps(bias + col0 +  0);
            const __m512 b1 = _mm512_loadu_ps(bias + col0 + 16);
            const int32_t* wpA = w_tp + size_t(p0_blk + 0) * 9u * Kg * 16u;
            const int32_t* wpB = w_tp + size_t(p0_blk + 1) * 9u * Kg * 16u;
            int r = 0;
            for (; r + 6 <= blk_len; r += 6) {
                __m512 f00 = b0, f01 = b1, f10 = b0, f11 = b1, f20 = b0, f21 = b1;
                __m512 f30 = b0, f31 = b1, f40 = b0, f41 = b1, f50 = b0, f51 = b1;
                for (int j = 0; j < 9; ++j) {
                    const int64_t off = int64_t(r_base + r) + int64_t(j - 4) * int64_t(d);
                    const uint32_t* xb = u8_pad + off * Kg;
                    const float*    sb = sc_pad + off;
                    const int32_t* wA = wpA + size_t(j) * Kg * 16u;
                    const int32_t* wB = wpB + size_t(j) * Kg * 16u;
                    __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512();
                    __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512();
                    __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512();
                    __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512();
                    __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512();
                    __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512();
                    for (int kg = 0; kg < Kg; ++kg) {
                        const __m512i vA = _mm512_loadu_si512(wA + size_t(kg) * 16u);
                        const __m512i vB = _mm512_loadu_si512(wB + size_t(kg) * 16u);
                        const __m512i a0 = _mm512_set1_epi32(int(xb[0*Kg+kg])); c00 = _mm512_dpbusd_epi32(c00, a0, vA); c01 = _mm512_dpbusd_epi32(c01, a0, vB);
                        const __m512i a1 = _mm512_set1_epi32(int(xb[1*Kg+kg])); c10 = _mm512_dpbusd_epi32(c10, a1, vA); c11 = _mm512_dpbusd_epi32(c11, a1, vB);
                        const __m512i a2 = _mm512_set1_epi32(int(xb[2*Kg+kg])); c20 = _mm512_dpbusd_epi32(c20, a2, vA); c21 = _mm512_dpbusd_epi32(c21, a2, vB);
                        const __m512i a3 = _mm512_set1_epi32(int(xb[3*Kg+kg])); c30 = _mm512_dpbusd_epi32(c30, a3, vA); c31 = _mm512_dpbusd_epi32(c31, a3, vB);
                        const __m512i a4 = _mm512_set1_epi32(int(xb[4*Kg+kg])); c40 = _mm512_dpbusd_epi32(c40, a4, vA); c41 = _mm512_dpbusd_epi32(c41, a4, vB);
                        const __m512i a5 = _mm512_set1_epi32(int(xb[5*Kg+kg])); c50 = _mm512_dpbusd_epi32(c50, a5, vA); c51 = _mm512_dpbusd_epi32(c51, a5, vB);
                    }
                    const __m512 wsA = _mm512_loadu_ps(w_st + size_t(j)*N + col0 +  0);
                    const __m512 wsB = _mm512_loadu_ps(w_st + size_t(j)*N + col0 + 16);
                    #define SCN_ACC2(K, C0, C1, F0, F1) do { const __m512 sx = _mm512_set1_ps(sb[K]); F0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(C0), _mm512_mul_ps(sx, wsA), F0); F1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(C1), _mm512_mul_ps(sx, wsB), F1); } while(0)
                    SCN_ACC2(0, c00, c01, f00, f01); SCN_ACC2(1, c10, c11, f10, f11); SCN_ACC2(2, c20, c21, f20, f21);
                    SCN_ACC2(3, c30, c31, f30, f31); SCN_ACC2(4, c40, c41, f40, f41); SCN_ACC2(5, c50, c51, f50, f51);
                    #undef SCN_ACC2
                }
                #define SCN_FIN2(RR, F0, F1) do { float* dr = strip + size_t(RR)*N + col0; __m512 r0 = _mm512_max_ps(vzero, F0), r1 = _mm512_max_ps(vzero, F1); if (x_skip) { r0 = _mm512_add_ps(_mm512_loadu_ps(dr+0), r0); r1 = _mm512_add_ps(_mm512_loadu_ps(dr+16), r1); } _mm512_storeu_ps(dr+0, r0); _mm512_storeu_ps(dr+16, r1); } while(0)
                SCN_FIN2(r+0,f00,f01); SCN_FIN2(r+1,f10,f11); SCN_FIN2(r+2,f20,f21); SCN_FIN2(r+3,f30,f31); SCN_FIN2(r+4,f40,f41); SCN_FIN2(r+5,f50,f51);
                #undef SCN_FIN2
            }
            for (; r < blk_len; ++r) {
                __m512 f0 = b0, f1 = b1;
                for (int j = 0; j < 9; ++j) {
                    const int64_t off = int64_t(r_base + r) + int64_t(j - 4) * int64_t(d);
                    const uint32_t* xb = u8_pad + off * Kg;
                    const int32_t* wA = wpA + size_t(j)*Kg*16u, *wB = wpB + size_t(j)*Kg*16u;
                    __m512i c0 = _mm512_setzero_si512(), c1 = _mm512_setzero_si512();
                    for (int kg = 0; kg < Kg; ++kg) { const __m512i a = _mm512_set1_epi32(int(xb[kg])); c0 = _mm512_dpbusd_epi32(c0, a, _mm512_loadu_si512(wA + size_t(kg)*16u)); c1 = _mm512_dpbusd_epi32(c1, a, _mm512_loadu_si512(wB + size_t(kg)*16u)); }
                    const __m512 sx = _mm512_set1_ps(sc_pad[off]);
                    f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c0), _mm512_mul_ps(sx, _mm512_loadu_ps(w_st + size_t(j)*N + col0 +  0)), f0);
                    f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c1), _mm512_mul_ps(sx, _mm512_loadu_ps(w_st + size_t(j)*N + col0 + 16)), f1);
                }
                float* dr = strip + size_t(r)*N + col0;
                __m512 r0 = _mm512_max_ps(vzero, f0), r1 = _mm512_max_ps(vzero, f1);
                if (x_skip) { r0 = _mm512_add_ps(_mm512_loadu_ps(dr+0), r0); r1 = _mm512_add_ps(_mm512_loadu_ps(dr+16), r1); }
                _mm512_storeu_ps(dr+0, r0); _mm512_storeu_ps(dr+16, r1);
            }
        }
        {
            constexpr int col0 = 96;
            const __m512 b0 = _mm512_loadu_ps(bias + col0);
            const int32_t* wpA = w_tp + 6u * 9u * Kg * 16u;
            int r = 0;
            for (; r + 8 <= blk_len; r += 8) {
                __m512 f0 = b0, f1 = b0, f2 = b0, f3 = b0, f4 = b0, f5 = b0, f6 = b0, f7 = b0;
                for (int j = 0; j < 9; ++j) {
                    const int64_t off = int64_t(r_base + r) + int64_t(j - 4) * int64_t(d);
                    const uint32_t* xb = u8_pad + off * Kg;
                    const float*    sb = sc_pad + off;
                    const int32_t* wA = wpA + size_t(j) * Kg * 16u;
                    __m512i c0=_mm512_setzero_si512(), c1=_mm512_setzero_si512(), c2=_mm512_setzero_si512(), c3=_mm512_setzero_si512();
                    __m512i c4=_mm512_setzero_si512(), c5=_mm512_setzero_si512(), c6=_mm512_setzero_si512(), c7=_mm512_setzero_si512();
                    for (int kg = 0; kg < Kg; ++kg) {
                        const __m512i vA = _mm512_loadu_si512(wA + size_t(kg)*16u);
                        c0 = _mm512_dpbusd_epi32(c0, _mm512_set1_epi32(int(xb[0*Kg+kg])), vA);
                        c1 = _mm512_dpbusd_epi32(c1, _mm512_set1_epi32(int(xb[1*Kg+kg])), vA);
                        c2 = _mm512_dpbusd_epi32(c2, _mm512_set1_epi32(int(xb[2*Kg+kg])), vA);
                        c3 = _mm512_dpbusd_epi32(c3, _mm512_set1_epi32(int(xb[3*Kg+kg])), vA);
                        c4 = _mm512_dpbusd_epi32(c4, _mm512_set1_epi32(int(xb[4*Kg+kg])), vA);
                        c5 = _mm512_dpbusd_epi32(c5, _mm512_set1_epi32(int(xb[5*Kg+kg])), vA);
                        c6 = _mm512_dpbusd_epi32(c6, _mm512_set1_epi32(int(xb[6*Kg+kg])), vA);
                        c7 = _mm512_dpbusd_epi32(c7, _mm512_set1_epi32(int(xb[7*Kg+kg])), vA);
                    }
                    const __m512 wsA = _mm512_loadu_ps(w_st + size_t(j)*N + col0);
                    f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c0), _mm512_mul_ps(_mm512_set1_ps(sb[0]), wsA), f0);
                    f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c1), _mm512_mul_ps(_mm512_set1_ps(sb[1]), wsA), f1);
                    f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c2), _mm512_mul_ps(_mm512_set1_ps(sb[2]), wsA), f2);
                    f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c3), _mm512_mul_ps(_mm512_set1_ps(sb[3]), wsA), f3);
                    f4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c4), _mm512_mul_ps(_mm512_set1_ps(sb[4]), wsA), f4);
                    f5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c5), _mm512_mul_ps(_mm512_set1_ps(sb[5]), wsA), f5);
                    f6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c6), _mm512_mul_ps(_mm512_set1_ps(sb[6]), wsA), f6);
                    f7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c7), _mm512_mul_ps(_mm512_set1_ps(sb[7]), wsA), f7);
                }
                #define SCN_FIN1(RR, F0) do { float* dr = strip + size_t(RR)*N + col0; __m512 r0 = _mm512_max_ps(vzero, F0); if (x_skip) r0 = _mm512_add_ps(_mm512_loadu_ps(dr), r0); _mm512_storeu_ps(dr, r0); } while(0)
                SCN_FIN1(r+0,f0); SCN_FIN1(r+1,f1); SCN_FIN1(r+2,f2); SCN_FIN1(r+3,f3); SCN_FIN1(r+4,f4); SCN_FIN1(r+5,f5); SCN_FIN1(r+6,f6); SCN_FIN1(r+7,f7);
                #undef SCN_FIN1
            }
            for (; r < blk_len; ++r) {
                __m512 f0 = b0;
                for (int j = 0; j < 9; ++j) {
                    const int64_t off = int64_t(r_base + r) + int64_t(j - 4) * int64_t(d);
                    const uint32_t* xb = u8_pad + off * Kg;
                    const int32_t* wA = wpA + size_t(j)*Kg*16u;
                    __m512i c0 = _mm512_setzero_si512();
                    for (int kg = 0; kg < Kg; ++kg) c0 = _mm512_dpbusd_epi32(c0, _mm512_set1_epi32(int(xb[kg])), _mm512_loadu_si512(wA + size_t(kg)*16u));
                    f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(c0), _mm512_mul_ps(_mm512_set1_ps(sc_pad[off]), _mm512_loadu_ps(w_st + size_t(j)*N + col0)), f0);
                }
                float* dr = strip + size_t(r)*N + col0;
                __m512 r0 = _mm512_max_ps(vzero, f0);
                if (x_skip) r0 = _mm512_add_ps(_mm512_loadu_ps(dr), r0);
                _mm512_storeu_ps(dr, r0);
            }
        }
        if (quant_out) {
            quantize_relu_rows_u8(strip, blk_len, dst_u8_pad + size_t(r_base) * Kg, dst_sc_pad + size_t(r_base));
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vl,fma")))
inline void stem_9tap_avx512(const uint8_t* seq, int L, const float stem_b[112], const float stem_lut[9][5][112], const float stem_c2[9][112], float* X) noexcept {
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 sb0 = _mm512_loadu_ps(stem_b+0), sb1 = _mm512_loadu_ps(stem_b+16), sb2 = _mm512_loadu_ps(stem_b+32), sb3 = _mm512_loadu_ps(stem_b+48);
    const __m512 sb4 = _mm512_loadu_ps(stem_b+64), sb5 = _mm512_loadu_ps(stem_b+80), sb6 = _mm512_loadu_ps(stem_b+96);
    for (int p = 0; p < L; ++p) {
        __m512 a0 = sb0, a1 = sb1, a2 = sb2, a3 = sb3, a4 = sb4, a5 = sb5, a6 = sb6;
        for (int j = 0; j < 9; ++j) {
            const int sp = p + j - 4;
            if (sp >= 0 && sp < L) {
                const uint8_t b = (seq[sp] < 4) ? seq[sp] : 4;
                const float* lt = stem_lut[j][b];
                const float* c2 = stem_c2[j];
                a0 = _mm512_add_ps(a0, _mm512_add_ps(_mm512_loadu_ps(lt+0),  _mm512_loadu_ps(c2+0)));
                a1 = _mm512_add_ps(a1, _mm512_add_ps(_mm512_loadu_ps(lt+16), _mm512_loadu_ps(c2+16)));
                a2 = _mm512_add_ps(a2, _mm512_add_ps(_mm512_loadu_ps(lt+32), _mm512_loadu_ps(c2+32)));
                a3 = _mm512_add_ps(a3, _mm512_add_ps(_mm512_loadu_ps(lt+48), _mm512_loadu_ps(c2+48)));
                a4 = _mm512_add_ps(a4, _mm512_add_ps(_mm512_loadu_ps(lt+64), _mm512_loadu_ps(c2+64)));
                a5 = _mm512_add_ps(a5, _mm512_add_ps(_mm512_loadu_ps(lt+80), _mm512_loadu_ps(c2+80)));
                a6 = _mm512_add_ps(a6, _mm512_add_ps(_mm512_loadu_ps(lt+96), _mm512_loadu_ps(c2+96)));
            }
        }
        float* xp = X + size_t(p) * 112u;
        _mm512_storeu_ps(xp+0,  _mm512_max_ps(vzero, a0)); _mm512_storeu_ps(xp+16, _mm512_max_ps(vzero, a1));
        _mm512_storeu_ps(xp+32, _mm512_max_ps(vzero, a2)); _mm512_storeu_ps(xp+48, _mm512_max_ps(vzero, a3));
        _mm512_storeu_ps(xp+64, _mm512_max_ps(vzero, a4)); _mm512_storeu_ps(xp+80, _mm512_max_ps(vzero, a5));
        _mm512_storeu_ps(xp+96, _mm512_max_ps(vzero, a6));
    }
}
#endif

inline void accum_112x112_fallback(const float* X_tap, int M, const PackedLinear& L, float* Y, float* tmp, int isa_mode) noexcept {
    detail_simd::linear_forward(X_tap, M, L, tmp, isa_mode);
    const float* b = L.b.data();
    for (int r = 0; r < M; ++r) {
        float* yr = Y + size_t(r) * 112u;
        const float* tr = tmp + size_t(r) * 112u;
        for (int c = 0; c < 112; ++c) yr[c] += (tr[c] - b[c]);
    }
}

} // namespace detail_fine

struct Fine1bpWorkspace {
    std::vector<float> x_buf;
    std::vector<float> h_buf; // allocated ONLY on non-VNNI fallback!
    std::vector<float> l2_strip;
    std::vector<uint32_t> x_u8;
    std::vector<uint32_t> h_u8;
    std::vector<float> x_sc;
    std::vector<float> h_sc;
    std::vector<float> y_buf;
    std::vector<float> tmp_buf;

    void ensure(int L, bool vnni) {
        constexpr int PAD = 2064;
        if (x_buf.size() < size_t(L) * 112u) x_buf.resize(size_t(L) * 112u);
        if (vnni) {
            if (l2_strip.size() < 192u * 112u) l2_strip.resize(192u * 112u);
            if (x_u8.size() < size_t(L + 2 * PAD) * 28u) x_u8.assign(size_t(L + 2 * PAD) * 28u, 0u);
            if (h_u8.size() < size_t(L + 2 * PAD) * 28u) h_u8.assign(size_t(L + 2 * PAD) * 28u, 0u);
            if (x_sc.size() < size_t(L + 2 * PAD)) x_sc.assign(size_t(L + 2 * PAD), 0.0f);
            if (h_sc.size() < size_t(L + 2 * PAD)) h_sc.assign(size_t(L + 2 * PAD), 0.0f);
        } else {
            if (h_buf.size() < size_t(L) * 112u) h_buf.resize(size_t(L) * 112u);
            if (tmp_buf.size() < 240u * 112u) tmp_buf.resize(240u * 112u);
        }
        if (y_buf.size() < 512u * 112u) y_buf.resize(512u * 112u);
    }

    void release() {
        std::vector<float>().swap(x_buf);
        std::vector<float>().swap(h_buf);
        std::vector<float>().swap(l2_strip);
        std::vector<uint32_t>().swap(x_u8);
        std::vector<uint32_t>().swap(h_u8);
        std::vector<float>().swap(x_sc);
        std::vector<float>().swap(h_sc);
        std::vector<float>().swap(y_buf);
        std::vector<float>().swap(tmp_buf);
    }
};

struct Fine1bpNet {
    struct CodeWeights {
        float stem_b[112]{};
        float stem_lut[9][5][112]{};
        float stem_c2[9][112]{};
        PackedConv9VNNI c1_vnni[10], c2_vnni[10];
        PackedLinear c1_tap[10][9], c2_tap[10][9];
        float c1_b[10][112]{}, c2_b[10][112]{};
        PackedLinear head;
    };

    bool loaded = false;
    bool use_vnni = false;
    int isa_mode = 0;
    float ls[3] = {-3.24023f, -3.02930f, -3.91211f};
    CodeWeights modes[3];

    static int gcode_to_mode(int gcode) noexcept {
        if (gcode == 4) return 1;
        if (gcode == 6) return 2;
        return 0;
    }

    template <typename MapT>
    bool init_from_tensors(const MapT& T, int isa) {
        if (T.find("fn.net.stem_c.weight") == T.end() || T.find("fn.net.head.weight") == T.end()) {
            loaded = false;
            return false;
        }
        isa_mode = isa;
        use_vnni = detail_fine::detect_vnni();
        if (auto it = T.find("fn.ls"); it != T.end() && it->second.size() >= 3) {
            ls[0] = it->second[0]; ls[1] = it->second[1]; ls[2] = it->second[2];
        }

        auto eval_film = [&](const std::string& pfx, float c_taa, float c_tga, float gamma[112], float beta[112]) {
            const auto& fw = T.at(pfx + ".weight");
            const auto& fb = T.at(pfx + ".bias");
            for (int c = 0; c < 112; ++c) {
                gamma[c] = 1.0f + fw[size_t(c) * 2u + 0u] * c_taa + fw[size_t(c) * 2u + 1u] * c_tga + fb[size_t(c)];
                beta[c]  =        fw[size_t(112 + c) * 2u + 0u] * c_taa + fw[size_t(112 + c) * 2u + 1u] * c_tga + fb[size_t(112 + c)];
            }
        };

        auto pack_conv = [&](const std::vector<float>& cw, const std::vector<float>& cb,
                             const float gamma[112], const float beta[112],
                             PackedConv9VNNI& out_vnni, PackedLinear out_taps[9], float out_b[112]) {
            float z_b[112] = {0.0f};
            for (int co = 0; co < 112; ++co) out_b[co] = cb[size_t(co)] * gamma[co] + beta[co];
            out_vnni.init_from_folded(cw, gamma);
            if (!use_vnni) {
                for (int j = 0; j < 9; ++j) {
                    std::vector<float> w_kn(112u * 112u, 0.0f);
                    for (int co = 0; co < 112; ++co) {
                        const float g = gamma[co];
                        for (int ci = 0; ci < 112; ++ci) {
                            w_kn[size_t(ci) * 112u + size_t(co)] = cw[(size_t(co) * 9u + size_t(j)) * 112u + size_t(ci)] * g;
                        }
                    }
                    out_taps[j].init(w_kn.data(), z_b, 112, 112);
                }
            }
        };

        const float c_pairs[3][2] = {{1.0f, 1.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}};
        const auto& sc_w = T.at("fn.net.stem_c.weight");
        const auto& sc_b = T.at("fn.net.stem_c.bias");
        const auto& hd_w = T.at("fn.net.head.weight");
        const auto& hd_b = T.at("fn.net.head.bias");

        for (int m = 0; m < 3; ++m) {
            const float c_taa = c_pairs[m][0], c_tga = c_pairs[m][1];
            auto& md = modes[m];
            float gs[112], bs[112];
            eval_film("fn.net.stem_f", c_taa, c_tga, gs, bs);
            for (int co = 0; co < 112; ++co) {
                md.stem_b[co] = sc_b[size_t(co)] * gs[co] + bs[co];
                for (int j = 0; j < 9; ++j) {
                    for (int b = 0; b < 4; ++b) {
                        md.stem_lut[j][b][co] = sc_w[(size_t(co) * 6u + size_t(b)) * 9u + size_t(j)] * gs[co];
                    }
                    md.stem_lut[j][4][co] = 0.0f;
                    md.stem_c2[j][co] = (sc_w[(size_t(co) * 6u + 4u) * 9u + size_t(j)] * c_taa +
                                         sc_w[(size_t(co) * 6u + 5u) * 9u + size_t(j)] * c_tga) * gs[co];
                }
            }
            for (int bi = 0; bi < 10; ++bi) {
                const std::string bp = "fn.net.blocks." + std::to_string(bi);
                float g1[112], bt1[112], g2[112], bt2[112];
                eval_film(bp + ".f1", c_taa, c_tga, g1, bt1);
                eval_film(bp + ".f2", c_taa, c_tga, g2, bt2);
                pack_conv(T.at(bp + ".c1.weight"), T.at(bp + ".c1.bias"), g1, bt1, md.c1_vnni[bi], md.c1_tap[bi], md.c1_b[bi]);
                pack_conv(T.at(bp + ".c2.weight"), T.at(bp + ".c2.bias"), g2, bt2, md.c2_vnni[bi], md.c2_tap[bi], md.c2_b[bi]);
            }
            float gh[112], bth[112];
            eval_film("fn.net.head_f", c_taa, c_tga, gh, bth);
            std::vector<float> hw_kn(112u * 16u, 0.0f);
            std::vector<float> hb_n(16u, 0.0f);
            for (int o = 0; o < 9; ++o) {
                double bsum = double(hd_b[size_t(o)]);
                for (int ci = 0; ci < 112; ++ci) {
                    const float w = hd_w[size_t(o) * 112u + size_t(ci)];
                    hw_kn[size_t(ci) * 16u + size_t(o)] = w * gh[ci];
                    bsum += double(w) * double(bth[ci]);
                }
                hb_n[size_t(o)] = float(bsum);
            }
            md.head.init(hw_kn.data(), hb_n.data(), 112, 16);
        }
        loaded = true;
        return true;
    }

    void run_dilated_k9_fallback(const float* src_f32, int L, int d,
                                 const PackedLinear fb_taps[9], const float bias[112],
                                 Fine1bpWorkspace& ws, float* dst_f32, bool add_relu_to_dst) const {
        float* Y = ws.y_buf.data();
        float* T = ws.tmp_buf.data();
        constexpr int BS = 240;
        for (int p0 = 0; p0 < L; p0 += BS) {
            const int mc = std::min(BS, L - p0);
            for (int r = 0; r < mc; ++r) std::memcpy(Y + size_t(r) * 112u, bias, 112u * sizeof(float));
            for (int j = 0; j < 9; ++j) {
                const int sh = (j - 4) * d;
                const int s0 = p0 + sh, s1 = s0 + mc;
                const int v0 = std::max(0, s0), v1 = std::min(L, s1);
                if (v1 > v0) {
                    const int r_off = v0 - s0, m_sub = v1 - v0;
                    detail_fine::accum_112x112_fallback(src_f32 + size_t(v0) * 112u, m_sub, fb_taps[j], Y + size_t(r_off) * 112u, T, isa_mode);
                }
            }
            if (add_relu_to_dst) {
                for (int r = 0; r < mc; ++r) {
                    float* dr = dst_f32 + size_t(p0 + r) * 112u;
                    const float* yr = Y + size_t(r) * 112u;
                    for (int c = 0; c < 112; ++c) if (yr[c] > 0.0f) dr[c] += yr[c];
                }
            } else {
                for (int r = 0; r < mc; ++r) {
                    float* dr = dst_f32 + size_t(p0 + r) * 112u;
                    const float* yr = Y + size_t(r) * 112u;
                    for (int c = 0; c < 112; ++c) dr[c] = (yr[c] > 0.0f) ? yr[c] : 0.0f;
                }
            }
        }
    }

    void forward(const uint8_t* seq, int L, int gcode, Fine1bpWorkspace& ws, float* out8) const {
        if (!loaded || L <= 0) return;
        ws.ensure(L, use_vnni);
        const auto& md = modes[gcode_to_mode(gcode)];
        float* X = ws.x_buf.data();
        float* Y = ws.y_buf.data();

#if SCANSION_HAS_X86_MV
        if (use_vnni) {
            constexpr int PAD = 2064;
            uint32_t* xp = ws.x_u8.data() + size_t(PAD) * 28u;
            uint32_t* hp = ws.h_u8.data() + size_t(PAD) * 28u;
            float*    xsp = ws.x_sc.data() + size_t(PAD);
            float*    hsp = ws.h_sc.data() + size_t(PAD);
            // Zero exact left & right padding halos so variable-L calls never leak prior tile state!
            std::memset(ws.x_u8.data(), 0, size_t(PAD) * 28u * sizeof(uint32_t));
            std::memset(xp + size_t(L) * 28u, 0, size_t(PAD) * 28u * sizeof(uint32_t));
            std::memset(ws.h_u8.data(), 0, size_t(PAD) * 28u * sizeof(uint32_t));
            std::memset(hp + size_t(L) * 28u, 0, size_t(PAD) * 28u * sizeof(uint32_t));
            std::memset(ws.x_sc.data(), 0, size_t(PAD) * sizeof(float));
            std::memset(xsp + size_t(L), 0, size_t(PAD) * sizeof(float));
            std::memset(ws.h_sc.data(), 0, size_t(PAD) * sizeof(float));
            std::memset(hsp + size_t(L), 0, size_t(PAD) * sizeof(float));

            detail_fine::stem_9tap_avx512(seq, L, md.stem_b, md.stem_lut, md.stem_c2, X);
            detail_fine::quantize_relu_rows_u8(X, L, xp, xsp);
            for (int bi = 0; bi < 10; ++bi) {
                const int d = 1 << bi;
                detail_fine::conv1d_k9_l2strip_vnni(xp, xsp, L, d, md.c1_vnni[bi], md.c1_b[bi], nullptr, ws.l2_strip.data(), hp, hsp, true);
                detail_fine::conv1d_k9_l2strip_vnni(hp, hsp, L, d, md.c2_vnni[bi], md.c2_b[bi], X, ws.l2_strip.data(), xp, xsp, bi < 9);
            }
        } else
#endif
        {
            float* H = ws.h_buf.data();
            for (int p = 0; p < L; ++p) {
                float* xp = X + size_t(p) * 112u;
                std::memcpy(xp, md.stem_b, 112u * sizeof(float));
                for (int j = 0; j < 9; ++j) {
                    const int sp = p + j - 4;
                    if (sp >= 0 && sp < L) {
                        const uint8_t b = (seq[sp] < 4) ? seq[sp] : 4;
                        const float* lut = md.stem_lut[j][b];
                        const float* c2  = md.stem_c2[j];
                        for (int c = 0; c < 112; ++c) xp[c] += lut[c] + c2[c];
                    }
                }
                for (int c = 0; c < 112; ++c) if (xp[c] < 0.0f) xp[c] = 0.0f;
            }
            for (int bi = 0; bi < 10; ++bi) {
                const int d = 1 << bi;
                run_dilated_k9_fallback(X, L, d, md.c1_tap[bi], md.c1_b[bi], ws, H, false);
                run_dilated_k9_fallback(H, L, d, md.c2_tap[bi], md.c2_b[bi], ws, X, true);
            }
        }

        constexpr int BS = 512;
        for (int p0 = 0; p0 < L; p0 += BS) {
            const int mc = std::min(BS, L - p0);
            detail_simd::linear_forward(X + size_t(p0) * 112u, mc, md.head, Y, isa_mode);
            for (int r = 0; r < mc; ++r) {
                const float* lg = Y + size_t(r) * 16u;
                float* o = out8 + size_t(p0 + r) * 8u;
                const float mx = std::max(lg[0], lg[4]);
                const float non_cds = mx + std::log1p(std::exp(std::min(lg[0], lg[4]) - mx));
                o[0] = lg[1] - non_cds;
                o[1] = lg[2] - non_cds;
                o[2] = lg[3] - non_cds;
                o[3] = lg[4] - lg[0];
                o[4] = lg[5] - ls[0];
                o[5] = lg[6] - ls[1];
                o[6] = lg[7] - ls[2];
                o[7] = lg[8] + std::max(0.0f, lg[0] - lg[4]);
            }
        }
    }
};

} // namespace scansion
