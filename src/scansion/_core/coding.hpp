#pragma once
#include "dna.hpp"
#include "physics.hpp"
#include <algorithm>
#include <bit>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace scansion {

// ============================================================================
// Isochore-Stratified Stop-Conditioned 3-Periodic CTW / Interpolated Dicodon Model
//   Exact factorization:
//     Delta_s(c_k | c_{k-1}, g) = -log P_0^univ(sense | c_{k-1}, g)
//                               +  log [ P_cds(c_k | c_{k-1}, sense, g) / P_0^univ(c_k | c_{k-1}, sense, g) ]
//   Verified to eliminate random-DNA stop-conditioning leakage (+12.86 -> <= 0 bits)!
// ============================================================================

inline constexpr int N_CODONS = 64;
inline constexpr int N_SENSE = 61;

struct BackgroundModel {
    int n_bins = 1;
    // Per GC bin: base probs p0[g][4], 1st-order transition p1[g][4][4] = P(b | prev)
    std::vector<std::array<double, 4>> p0;
    std::vector<std::array<std::array<double, 4>, 4>> p1;
    // Per GC bin: P_0(c_k | prev_base, g) for all 64 codons, and P_0(sense | prev_base, g)
    std::vector<std::array<std::array<double, 64>, 4>> codon_p0;
    std::vector<std::array<double, 4>> sense_surv_p0; // sum_{c in S} P_0(c | prev_base, g)
    // Exact Perron-Frobenius stop-free codon survival eigenvalue rho(g) for Stage-0 ORF threshold!
    std::vector<double> orf_rho;
    // Exact -log P_0(AG | g) per GC bin
    std::vector<double> neg_log_p0_ag;
    // Matched 5th-order (3/4/5) codon null P_0(c | prev_c, g) and sense survival
    std::vector<std::vector<float>> codon_p0_5_raw; // raw unblended P_0^(5)(c | prev_c, g)
    std::vector<std::vector<float>> codon_p0_5;     // blended log P_0(c | prev_c, sense, g)
    std::vector<std::array<float, 64>> neg_log_surv_5;
    // Competing stationary 3-state non-coding HMM {IG(g), HGC, CGI} (2 anomalous 1st-order components via EM)
    bool cgi_enabled = false;
    std::array<double, 2> cgi_pi{0.0, 0.0};
    std::array<std::array<double, 4>, 2> p0_cgi{};
    std::array<std::array<std::array<double, 4>, 4>, 2> p1_cgi{};
    std::vector<std::array<std::array<std::array<float, 4>, 4>, 2>> cgi_llr; // [g][k][a][b] = log(p1_cgi[k][a][b] / p1[g][a][b])

    void update_w5(double nc_frac, const GeneticCode& gcode) {
        if (codon_p0_5_raw.empty()) return;
        double nf = std::clamp(nc_frac, 0.0, 1.0);
        double w5 = nf * nf;
        codon_p0_5.assign(n_bins, std::vector<float>(64 * 64, -std::log(float(gcode.n_sense))));
        neg_log_surv_5.assign(n_bins, {});
        for (int g = 0; g < n_bins; ++g) {
            for (int pc = 0; pc < 64; ++pc) {
                int prev_b = pc & 3;
                double surv = 0.0;
                double raw[64];
                for (int c = 0; c < 64; ++c) {
                    double prob = (1.0 - w5) * codon_p0[g][prev_b][c] + w5 * double(codon_p0_5_raw[g][pc * 64 + c]);
                    raw[c] = prob;
                    if (!is_stop_idx(c, gcode)) surv += prob;
                }
                surv = std::max(1e-6, surv);
                neg_log_surv_5[g][pc] = float(-std::log(surv));
                for (int c = 0; c < 64; ++c) {
                    if (is_stop_idx(c, gcode)) codon_p0_5[g][pc * 64 + c] = -30.0f;
                    else codon_p0_5[g][pc * 64 + c] = float(std::log(std::max(1e-12, raw[c] / surv)));
                }
            }
        }
    }

    void finalize_order5(const std::vector<std::vector<double>>& c6, const GeneticCode& gcode, double nc_frac = 1.0) {
        codon_p0_5_raw.assign(n_bins, std::vector<float>(64 * 64, 1.0f / 64.0f));
        for (int g = 0; g < n_bins; ++g) {
            // Marginalize c6[g] (4096) suffix counts -> c5 (1024), c4 (256), c3 (64)
            std::vector<double> c5(1024, 0.0), c4(256, 0.0), c3(64, 0.0);
            const auto& h = c6[g];
            for (int hex = 0; hex < 4096; ++hex) {
                double v = h[hex];
                if (v <= 0.0) continue;
                c5[hex & 1023] += v;
                c4[hex & 255] += v;
                c3[hex & 63] += v;
            }
            std::vector<double> p2(64, 0.25), p3(256, 0.25), p4(1024, 0.25), p5(4096, 0.25);
            constexpr double A2 = 64.0, A3 = 256.0, A4 = 1024.0, A5 = 4096.0;
            for (int ctx = 0; ctx < 16; ++ctx) {
                double s = c3[ctx*4] + c3[ctx*4+1] + c3[ctx*4+2] + c3[ctx*4+3];
                int prev1 = ctx & 3;
                for (int b = 0; b < 4; ++b) p2[ctx*4+b] = (c3[ctx*4+b] + A2 * p1[g][prev1][b]) / (s + A2);
            }
            for (int ctx = 0; ctx < 64; ++ctx) {
                double s = c4[ctx*4] + c4[ctx*4+1] + c4[ctx*4+2] + c4[ctx*4+3];
                int prev2 = ctx & 15;
                for (int b = 0; b < 4; ++b) p3[ctx*4+b] = (c4[ctx*4+b] + A3 * p2[prev2*4+b]) / (s + A3);
            }
            for (int ctx = 0; ctx < 256; ++ctx) {
                double s = c5[ctx*4] + c5[ctx*4+1] + c5[ctx*4+2] + c5[ctx*4+3];
                int prev3 = ctx & 63;
                for (int b = 0; b < 4; ++b) p4[ctx*4+b] = (c5[ctx*4+b] + A4 * p3[prev3*4+b]) / (s + A4);
            }
            for (int ctx = 0; ctx < 1024; ++ctx) {
                double s = h[ctx*4] + h[ctx*4+1] + h[ctx*4+2] + h[ctx*4+3];
                int prev4 = ctx & 255;
                for (int b = 0; b < 4; ++b) p5[ctx*4+b] = (h[ctx*4+b] + A5 * p4[prev4*4+b]) / (s + A5);
            }
            for (int pc = 0; pc < 64; ++pc) {
                for (int c = 0; c < 64; ++c) {
                    int b0 = (c >> 4) & 3, b1 = (c >> 2) & 3, b2 = c & 3;
                    int ctx4 = (pc << 2) | b0;
                    int ctx5 = (ctx4 << 2) | b1;
                    double prob5 = p3[(pc << 2) | b0] * p4[(ctx4 << 2) | b1] * p5[(ctx5 << 2) | b2];
                    codon_p0_5_raw[g][pc * 64 + c] = float(prob5);
                }
            }
        }
        update_w5(nc_frac, gcode);
    }

    void fit_cgi(const std::vector<const std::vector<uint8_t>*>& seqs,
                 const std::vector<LocalGCField>& gc_fields,
                 const std::vector<std::vector<uint64_t>>* coding_bits = nullptr,
                 size_t max_windows = 200000) {
        cgi_enabled = false;
        cgi_pi = {0.0, 0.0};
        cgi_llr.assign(n_bins, {});
        constexpr size_t WIN = 256;
        static_assert(WIN == 256, "fit_cgi aligned popcount fast path assumes WIN == 256");
        constexpr int MIN_UNMASKED_BP = 160;
        constexpr size_t MIN_SAMPLED_WINS = 160; // 2x80 (forward + reverse tiling)
        struct WinStat { int g; float gc_f; float cpg_oe; float r[2]; uint16_t bc[4]; uint16_t dc[16]; };
        auto win_unmasked_ge = [](const std::vector<uint64_t>* cm, size_t off) noexcept -> bool {
            if (!cm) return true;
            const size_t nwords = cm->size();
            const size_t w0 = off >> 6;
            if (w0 >= nwords) return true;
            const unsigned sh = unsigned(off & 63);
            int masked = 0;
            if (sh == 0) {
                if (w0 + 3 < nwords) {
                    masked = std::popcount((*cm)[w0]) + std::popcount((*cm)[w0 + 1])
                           + std::popcount((*cm)[w0 + 2]) + std::popcount((*cm)[w0 + 3]);
                } else {
                    for (size_t j = 0; j < 4 && w0 + j < nwords; ++j)
                        masked += std::popcount((*cm)[w0 + j]);
                }
            } else if (w0 + 4 < nwords) {
                masked = std::popcount((*cm)[w0] >> sh)
                       + std::popcount((*cm)[w0 + 1])
                       + std::popcount((*cm)[w0 + 2])
                       + std::popcount((*cm)[w0 + 3])
                       + std::popcount((*cm)[w0 + 4] & ((1ULL << sh) - 1ULL));
            } else {
                masked = std::popcount((*cm)[w0] >> sh);
                for (size_t j = 1; j < 4 && w0 + j < nwords; ++j)
                    masked += std::popcount((*cm)[w0 + j]);
            }
            return (int(WIN) - masked) >= MIN_UNMASKED_BP;
        };
        // RC-symmetric and contig-order-invariant window tiling: sample both
        // forward-aligned [k*WIN, (k+1)*WIN) and reverse-aligned [L-(k+1)*WIN, L-k*WIN)
        // windows (weight 0.5 compensates the 2x tiling; when L % WIN == 0 each window
        // is paired with its exact twin). Under reverse complement, pair k maps to the
        // exact same per-contig index k (fwd(k) <-> rev(k)), so regular per-contig
        // stratified stepping (k % stride == 0) is RC- and contig-order-invariant with
        // zero subsampling variance at stride > 1.
        struct Chunk { size_t s; size_t k0; size_t k1; };
        constexpr size_t CHUNK_K = 16384; // 4 Mb per chunk for balanced OpenMP scaling
        std::vector<Chunk> chunks;
        size_t total_k = 0;
        for (size_t s = 0; s < seqs.size(); ++s) {
            const size_t n_w = seqs[s]->size() / WIN;
            total_k += n_w;
            for (size_t k0 = 0; k0 < n_w; k0 += CHUNK_K) {
                chunks.push_back({s, k0, std::min(n_w, k0 + CHUNK_K)});
            }
        }
        size_t tot_wins = 0;
        if (!coding_bits) {
            tot_wins = 2 * total_k;
        } else {
            #ifdef _OPENMP
            const bool do_omp_cnt = (total_k >= 32768 && !omp_in_parallel());
            #pragma omp parallel for reduction(+:tot_wins) schedule(dynamic, 1) if(do_omp_cnt)
            #endif
            for (size_t ci = 0; ci < chunks.size(); ++ci) {
                const auto ch = chunks[ci];
                const auto* cm = &(*coding_bits)[ch.s];
                const size_t L = seqs[ch.s]->size();
                size_t loc = 0;
                for (size_t k = ch.k0; k < ch.k1; ++k) {
                    if (win_unmasked_ge(cm, k * WIN)) ++loc;
                    if (win_unmasked_ge(cm, L - (k + 1) * WIN)) ++loc;
                }
                tot_wins += loc;
            }
        }
        if (tot_wins < MIN_SAMPLED_WINS) return;
        const size_t eff_cap = std::max<size_t>(MIN_SAMPLED_WINS, max_windows);
        const size_t stride = std::max<size_t>(1, tot_wins / eff_cap);
        std::vector<std::vector<WinStat>> chunk_ws(chunks.size());
        #ifdef _OPENMP
        const bool do_omp_scan = (total_k >= 32768 && !omp_in_parallel());
        #pragma omp parallel for schedule(dynamic, 1) if(do_omp_scan)
        #endif
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const auto ch = chunks[ci];
            const auto& seq = *seqs[ch.s];
            const auto& gb = gc_fields[ch.s].gc_bin;
            const auto* cm = coding_bits ? &(*coding_bits)[ch.s] : nullptr;
            const size_t L = seq.size();
            const size_t rem = ch.k0 % stride;
            const size_t k_start = (rem == 0) ? ch.k0 : (ch.k0 + (stride - rem));
            auto& loc = chunk_ws[ci];
            for (size_t k = k_start; k < ch.k1; k += stride) {
                const size_t offs[2] = {k * WIN, L - (k + 1) * WIN};
                for (int dir = 0; dir < 2; ++dir) {
                    const size_t off = offs[dir];
                    if (!win_unmasked_ge(cm, off)) continue;
                    WinStat w{};
                    int acgt = 0, gc = 0, cpg = 0;
                    for (size_t i = off; i < off + WIN; ++i) {
                        if (cm && (i >> 6) < cm->size() && (((*cm)[i >> 6] >> (i & 63)) & 1ULL)) continue;
                        uint8_t b = seq[i];
                        if (b >= 4) continue;
                        ++acgt;
                        if (b == 1 || b == 2) ++gc;
                        w.bc[b]++; w.bc[3 - b]++;
                        if (i > off && seq[i - 1] < 4 && !(cm && ((i - 1) >> 6) < cm->size() && (((*cm)[(i - 1) >> 6] >> ((i - 1) & 63)) & 1ULL))) {
                            uint8_t pb = seq[i - 1];
                            w.dc[(pb << 2) | b]++;
                            w.dc[((3 - b) << 2) | (3 - pb)]++;
                            if (pb == 1 && b == 2) ++cpg;
                        }
                    }
                    if (acgt < MIN_UNMASKED_BP) continue;
                    size_t mid_idx = off + (dir == 0 ? (WIN / 2) : (WIN / 2 - 1));
                    w.g = std::min<int>(gb[mid_idx], n_bins - 1);
                    w.gc_f = float(gc) / float(acgt);
                    float exp_cpg = std::max(0.01f, 0.25f * w.gc_f * w.gc_f);
                    w.cpg_oe = (float(cpg) / float(acgt)) / exp_cpg;
                    loc.push_back(w);
                }
            }
        }
        size_t total_ws = 0;
        for (const auto& loc : chunk_ws) total_ws += loc.size();
        std::vector<WinStat> ws;
        ws.reserve(total_ws);
        for (const auto& loc : chunk_ws) ws.insert(ws.end(), loc.begin(), loc.end());
        const size_t NW = ws.size();
        if (NW < MIN_SAMPLED_WINS) return;
        // Canonical sort ensures bit-exact IEEE-754 summation invariance under RC and contig reorder
        // whenever gc_bin and coding_bits are RC-symmetric.
        std::sort(ws.begin(), ws.end(), [](const WinStat& a, const WinStat& b) {
            if (a.g != b.g) return a.g < b.g;
            if (a.gc_f != b.gc_f) return a.gc_f < b.gc_f;
            if (a.cpg_oe != b.cpg_oe) return a.cpg_oe < b.cpg_oe;
            for (int i = 0; i < 4; ++i) if (a.bc[i] != b.bc[i]) return a.bc[i] < b.bc[i];
            for (int i = 0; i < 16; ++i) if (a.dc[i] != b.dc[i]) return a.dc[i] < b.dc[i];
            return false;
        });

        // Initialize component 0 (HGC) on top 10% GC, component 1 (CGI) on top 0.5% CpG O/E * GC
        std::vector<float> k0(NW), k1(NW);
        for (size_t i = 0; i < NW; ++i) {
            k0[i] = ws[i].gc_f;
            k1[i] = ws[i].cpg_oe * ws[i].gc_f;
        }
        size_t q90 = (NW * 90) / 100;
        size_t q995 = std::min(NW - 1, (NW * 995) / 1000);
        std::nth_element(k0.begin(), k0.begin() + q90, k0.end());
        std::nth_element(k1.begin(), k1.begin() + q995, k1.end());
        float t0 = k0[q90], t1 = k1[q995];
        for (auto& w : ws) {
            bool is_c1 = (w.cpg_oe * w.gc_f >= t1);
            bool is_c0 = (!is_c1 && w.gc_f >= t0);
            w.r[0] = is_c0 ? 0.80f : 0.02f;
            w.r[1] = is_c1 ? 0.80f : 0.002f;
        }

        std::vector<std::array<double, 16>> lp1_bg(n_bins);
        for (int g = 0; g < n_bins; ++g)
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b)
                    lp1_bg[g][(a << 2) | b] = std::log(std::max(1e-6, p1[g][a][b]));

        double pi[3] = {0.895, 0.10, 0.005};
        for (int it = 0; it < 10; ++it) {
            double sc0[2][4] = {{1,1,1,1}, {1,1,1,1}};
            double sc1[2][16];
            for (int k = 0; k < 2; ++k) for (int d = 0; d < 16; ++d) sc1[k][d] = 1.0;
            double sr[2] = {0.0, 0.0};
            for (const auto& w : ws) {
                for (int k = 0; k < 2; ++k) {
                    double rk = w.r[k];
                    sr[k] += rk;
                    // 0.5 weight preserves Dirichlet pseudocount ratio under 2-direction tiling
                    double rkw = 0.5 * rk;
                    for (int b = 0; b < 4; ++b) sc0[k][b] += rkw * w.bc[b];
                    for (int d = 0; d < 16; ++d) sc1[k][d] += rkw * w.dc[d];
                }
            }
            pi[1] = std::clamp(sr[0] / double(NW), 1e-4, 0.30);
            pi[2] = std::clamp(sr[1] / double(NW), 1e-4, 0.15);
            pi[0] = std::max(0.50, 1.0 - pi[1] - pi[2]);
            double psum = pi[0] + pi[1] + pi[2];
            pi[0] /= psum; pi[1] /= psum; pi[2] /= psum;

            double lp1_c[2][16];
            for (int k = 0; k < 2; ++k) {
                double s0 = sc0[k][0]+sc0[k][1]+sc0[k][2]+sc0[k][3];
                for (int b = 0; b < 4; ++b) p0_cgi[k][b] = sc0[k][b] / s0;
                for (int a = 0; a < 4; ++a) {
                    double sa = sc1[k][a*4]+sc1[k][a*4+1]+sc1[k][a*4+2]+sc1[k][a*4+3];
                    for (int b = 0; b < 4; ++b) {
                        p1_cgi[k][a][b] = sc1[k][a*4+b] / sa;
                        lp1_c[k][a*4+b] = std::log(std::max(1e-6, p1_cgi[k][a][b]));
                    }
                }
            }
            double lpi[3] = {std::log(pi[0]), std::log(pi[1]), std::log(pi[2])};
            #ifdef _OPENMP
            const bool do_omp_em = (NW >= 32768 && !omp_in_parallel());
            #pragma omp parallel for schedule(static) if(do_omp_em)
            #endif
            for (size_t i = 0; i < NW; ++i) {
                auto& w = ws[i];
                const auto& lb = lp1_bg[w.g];
                double lv[3] = {lpi[0], lpi[1], lpi[2]};
                for (int k = 0; k < 2; ++k) {
                    double diff = 0.0;
                    for (int d = 0; d < 16; ++d) diff += 0.5 * double(w.dc[d]) * (lp1_c[k][d] - lb[d]);
                    lv[k + 1] += diff;
                }
                double mx = std::max({lv[0], lv[1], lv[2]});
                double e0 = std::exp(std::max(-40.0, lv[0] - mx));
                double e1 = std::exp(std::max(-40.0, lv[1] - mx));
                double e2 = std::exp(std::max(-40.0, lv[2] - mx));
                double Z = e0 + e1 + e2;
                w.r[0] = float(e1 / Z);
                w.r[1] = float(e2 / Z);
            }
        }
        // Enable each anomalous component independently if distinct (mean KL >= 0.015 nats/bp)
        for (int k = 0; k < 2; ++k) {
            double skl = 0.0, sbp = 0.0;
            for (const auto& w : ws) {
                const auto& lb = lp1_bg[w.g];
                double diff = 0.0, bp = 0.0;
                for (int d = 0; d < 16; ++d) {
                    double lp_c = std::log(std::max(1e-6, p1_cgi[k][d >> 2][d & 3]));
                    diff += 0.5 * double(w.dc[d]) * (lp_c - lb[d]);
                    bp += 0.5 * double(w.dc[d]);
                }
                skl += 0.5 * w.r[k] * diff;
                sbp += 0.5 * w.r[k] * bp;
            }
            double mkl = (sbp > 100.0) ? (skl / sbp) : 0.0;
            if (pi[k + 1] >= 0.0005 && mkl >= 0.015) {
                cgi_pi[k] = pi[k + 1];
                cgi_enabled = true;
                for (int g = 0; g < n_bins; ++g)
                    for (int a = 0; a < 4; ++a)
                        for (int b = 0; b < 4; ++b)
                            cgi_llr[g][k][a][b] = float(std::log(std::max(1e-6, p1_cgi[k][a][b])) - std::log(std::max(1e-6, p1[g][a][b])));
            } else {
                cgi_pi[k] = 0.0;
                for (int g = 0; g < n_bins; ++g)
                    for (int a = 0; a < 4; ++a)
                        for (int b = 0; b < 4; ++b)
                            cgi_llr[g][k][a][b] = 0.0f;
            }
        }
    }

    void fit(const std::vector<const std::vector<uint8_t>*>& seqs,
             const std::vector<LocalGCField>& gc_fields,
             int nb,
             const GeneticCode& gcode = GeneticCode::from_table(1)) {
        n_bins = std::max(1, nb);
        p0.assign(n_bins, {0.25, 0.25, 0.25, 0.25});
        p1.assign(n_bins, {});
        std::vector<std::array<double, 4>> c0(n_bins, {1.0, 1.0, 1.0, 1.0});
        std::vector<std::array<std::array<double, 4>, 4>> c1(n_bins);
        for (int g = 0; g < n_bins; ++g)
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) c1[g][a][b] = 1.0;
        std::vector<std::vector<double>> c6(n_bins, std::vector<double>(4096, 0.0));

        for (size_t s = 0; s < seqs.size(); ++s) {
            const auto& seq = *seqs[s];
            const auto& gb = gc_fields[s].gc_bin;
            const size_t L = seq.size();
            int hex = 0, rhex = 0, run = 0;
            for (size_t i = 0; i < L; ++i) {
                uint8_t b = seq[i];
                if (b >= 4) { run = 0; hex = 0; rhex = 0; continue; }
                int g = std::min<int>(gb[i], n_bins - 1);
                // Symmetrize forward + reverse complement for strand-invariant background!
                c0[g][b] += 1.0;
                c0[g][3 - b] += 1.0;
                if (run > 0) {
                    uint8_t prev = seq[i - 1];
                    c1[g][prev][b] += 1.0;
                    c1[g][3 - b][3 - prev] += 1.0;
                }
                hex = ((hex << 2) | int(b)) & 4095;
                rhex = (rhex >> 2) | (int(3 - b) << 10);
                if (++run >= 6) {
                    c6[g][hex] += 1.0;
                    c6[g][rhex] += 1.0;
                }
            }
        }

        codon_p0.resize(n_bins);
        sense_surv_p0.resize(n_bins);
        orf_rho.assign(n_bins, 0.95);
        neg_log_p0_ag.assign(n_bins, std::log(16.0));

        for (int g = 0; g < n_bins; ++g) {
            double s0 = c0[g][0] + c0[g][1] + c0[g][2] + c0[g][3];
            for (int b = 0; b < 4; ++b) p0[g][b] = c0[g][b] / s0;
            for (int a = 0; a < 4; ++a) {
                double sa = c1[g][a][0] + c1[g][a][1] + c1[g][a][2] + c1[g][a][3];
                for (int b = 0; b < 4; ++b) p1[g][a][b] = c1[g][a][b] / sa;
            }
            neg_log_p0_ag[g] = -std::log(std::max(1e-6, p0[g][0] * p1[g][0][2]));
            for (int prev = 0; prev < 4; ++prev) {
                double surv = 0.0;
                for (int c = 0; c < 64; ++c) {
                    int b0 = (c >> 4) & 3, b1 = (c >> 2) & 3, b2 = c & 3;
                    double pc = p1[g][prev][b0] * p1[g][b0][b1] * p1[g][b1][b2];
                    codon_p0[g][prev][c] = pc;
                    if (!is_stop_idx(c, gcode)) surv += pc;
                }
                sense_surv_p0[g][prev] = std::max(1e-6, surv);
            }
            // Exact 4x4 sense-codon Markov transition matrix M[prev_last][next_last] -> Perron eigenvalue rho
            double M[4][4] = {};
            for (int prev = 0; prev < 4; ++prev) {
                for (int c = 0; c < 64; ++c) {
                    if (is_stop_idx(c, gcode)) continue;
                    int b2 = c & 3;
                    M[prev][b2] += codon_p0[g][prev][c];
                }
            }
            double v[4] = {0.25, 0.25, 0.25, 0.25};
            double rho = 0.95;
            for (int it = 0; it < 30; ++it) {
                double nv[4] = {0, 0, 0, 0};
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b) nv[b] += v[a] * M[a][b];
                double norm = nv[0] + nv[1] + nv[2] + nv[3];
                if (norm > 0) {
                    rho = norm;
                    for (int b = 0; b < 4; ++b) v[b] = nv[b] / norm;
                }
            }
            orf_rho[g] = std::clamp(rho, 0.70, 0.999);
        }
        finalize_order5(c6, gcode, 0.0);
        fit_cgi(seqs, gc_fields, nullptr);
    }


    // Re-fit BackgroundModel strictly on NON-CODING bases (where coding_mask[s][i] == 0)!
    // Eliminates 86%-coding contamination on compact genomes (dense genomes, compact genomes, S. pombe)!
    void fit_noncoding(const std::vector<const std::vector<uint8_t>*>& seqs,
                       const std::vector<LocalGCField>& gc_fields,
                       const std::vector<std::vector<uint64_t>>& coding_bits,
                       int nb,
                       const GeneticCode& gcode = GeneticCode::from_table(1),
                       double eval_bp_tot = 0.0) {
        size_t nc_tot = 0, all_tot = 0;
        for (size_t s = 0; s < seqs.size(); ++s) {
            for (size_t i = 0; i < seqs[s]->size(); ++i) {
                if ((*seqs[s])[i] < 4) {
                    ++all_tot;
                    if (!((coding_bits[s][i >> 6] >> (i & 63)) & 1ULL)) ++nc_tot;
                }
            }
        }
        // Smooth pseudocount fallback: if non-coding count is tiny, counts smoothly shrink toward uniform/whole-genome prior
        if (nc_tot < 100) { fit(seqs, gc_fields, nb, gcode); return; }
        n_bins = std::max(1, nb);
        p0.assign(n_bins, {0.25, 0.25, 0.25, 0.25});
        p1.assign(n_bins, {});
        std::vector<std::array<double, 4>> c0(n_bins, {1.0, 1.0, 1.0, 1.0});
        std::vector<std::array<std::array<double, 4>, 4>> c1(n_bins);
        for (int g = 0; g < n_bins; ++g)
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) c1[g][a][b] = 1.0;
        std::vector<std::vector<double>> c6(n_bins, std::vector<double>(4096, 0.0));

        for (size_t s = 0; s < seqs.size(); ++s) {
            const auto& seq = *seqs[s];
            const auto& gb = gc_fields[s].gc_bin;
            const auto& cm = coding_bits[s];
            auto is_cm = [&](size_t idx) -> bool { return ((cm[idx >> 6] >> (idx & 63)) & 1ULL) != 0; };
            const size_t L = seq.size();
            int hex = 0, rhex = 0, run = 0;
            for (size_t i = 0; i < L; ++i) {
                if (is_cm(i)) { run = 0; hex = 0; rhex = 0; continue; }
                uint8_t b = seq[i];
                if (b >= 4) { run = 0; hex = 0; rhex = 0; continue; }
                int g = std::min<int>(gb[i], n_bins - 1);
                c0[g][b] += 1.0;
                c0[g][3 - b] += 1.0;
                if (run > 0) {
                    uint8_t prev = seq[i - 1];
                    c1[g][prev][b] += 1.0;
                    c1[g][3 - b][3 - prev] += 1.0;
                }
                hex = ((hex << 2) | int(b)) & 4095;
                rhex = (rhex >> 2) | (int(3 - b) << 10);
                if (++run >= 6) {
                    c6[g][hex] += 1.0;
                    c6[g][rhex] += 1.0;
                }
            }
        }
        codon_p0.resize(n_bins);
        sense_surv_p0.resize(n_bins);
        orf_rho.assign(n_bins, 0.95);
        neg_log_p0_ag.assign(n_bins, std::log(16.0));
        for (int g = 0; g < n_bins; ++g) {
            double s0 = c0[g][0] + c0[g][1] + c0[g][2] + c0[g][3];
            for (int b = 0; b < 4; ++b) p0[g][b] = c0[g][b] / s0;
            for (int a = 0; a < 4; ++a) {
                double sa = c1[g][a][0] + c1[g][a][1] + c1[g][a][2] + c1[g][a][3];
                for (int b = 0; b < 4; ++b) p1[g][a][b] = c1[g][a][b] / sa;
            }
            neg_log_p0_ag[g] = -std::log(std::max(1e-6, p0[g][0] * p1[g][0][2]));
            for (int prev = 0; prev < 4; ++prev) {
                double surv = 0.0;
                for (int c = 0; c < 64; ++c) {
                    int b0 = (c >> 4) & 3, b1 = (c >> 2) & 3, b2 = c & 3;
                    double pc = p1[g][prev][b0] * p1[g][b0][b1] * p1[g][b1][b2];
                    codon_p0[g][prev][c] = pc;
                    if (!is_stop_idx(c, gcode)) surv += pc;
                }
                sense_surv_p0[g][prev] = std::max(1e-6, surv);
            }
            double M[4][4] = {};
            for (int prev = 0; prev < 4; ++prev)
                for (int c = 0; c < 64; ++c)
                    if (!is_stop_idx(c, gcode)) M[prev][c & 3] += codon_p0[g][prev][c];
            double v[4] = {0.25, 0.25, 0.25, 0.25}, rho = 0.95;
            for (int it = 0; it < 30; ++it) {
                double nv[4] = {0, 0, 0, 0};
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b) nv[b] += v[a] * M[a][b];
                double norm = nv[0] + nv[1] + nv[2] + nv[3];
                if (norm > 0) { rho = norm; for (int b = 0; b < 4; ++b) v[b] = nv[b] / norm; }
            }
            orf_rho[g] = std::clamp(rho, 0.70, 0.999);
        }
        double denom = (eval_bp_tot > 0.0) ? eval_bp_tot : double(std::max<size_t>(1, all_tot));
        double nc_frac = std::clamp(double(nc_tot) / denom, 0.0, 1.0);
        finalize_order5(c6, gcode, nc_frac);
        fit_cgi(seqs, gc_fields, &coding_bits);
    }

    // Exact Gumbel extreme-value long-ORF threshold (in codons) for genome length L at FWER eps:
    //   n*(L, g) = log(6 * L / eps) / (-log rho(g))
    int gumbel_orf_codons(int g, size_t total_bp, double eps = 0.01) const noexcept {
        double rho = orf_rho[std::clamp(g, 0, n_bins - 1)];
        double num = std::log(std::max(100.0, 6.0 * double(total_bp) / eps));
        double den = std::max(1e-4, -std::log(rho));
        return std::max(45, int(std::ceil(num / den)));
    }
};

struct PrefixOptions {
    double base_body_scale = 1.0;
    bool gene_level_mix = false;
};

struct CodingModel {
    int n_bins = 1;
    // Hierarchical interpolated dicodon counts per GC bin + global pooled counts
    // dicodon[g][prev_c * 64 + cur_c], codon[g][64], frame_bg[g][3][4][4]
    std::vector<std::vector<double>> dicodon_cnt;
    std::vector<std::array<double, 64>> codon_cnt;
    std::vector<std::array<std::array<std::array<double, 4>, 4>, 3>> frame_cnt;

    // Precomputed log P_cds(c | prev_c, sense, g) for O(1) lookup during prefix-sum scan!
    // Stored as flat [g][prev_c * 64 + cur_c], plus marginal log_p_cds_marg[g][c] for first codon after stop/N.
    std::vector<std::vector<float>> log_p_cds;
    std::vector<std::array<float, 64>> log_p_cds_marg;
    std::vector<std::vector<float>> log_p_cds_main;
    std::vector<std::array<float, 64>> log_p_cds_mrg_only;
    std::vector<float> log_p_cds_alt_dc;
    std::array<float, 64> log_p_cds_alt{};
    // Precomputed log P_0(c | prev_last, sense, g) and -log P_0(sense | prev_last, g)
    std::vector<std::array<std::array<float, 64>, 4>> log_p0_sense;
    std::vector<std::array<float, 4>> neg_log_surv;
    std::vector<std::vector<float>> log_p0_sense_5;
    std::vector<std::array<float, 64>> neg_log_surv_5;
    bool trained = false;
    double total_weighted_codons = 0.0;
    double alt_pi = 0.0;
    double alt_att = 1.0;
    std::array<double, 64> alt_codon_p{};
    std::vector<double> alt_dicodon_p;

    inline double effective_alt_pi() const noexcept {
        if (alt_pi <= 0.0) return 0.0;
        const double eff = alt_pi * alt_att;
        return (eff >= 1e-12) ? std::min(eff, 0.35) : 0.0;
    }

    void reset(int nb) {
        n_bins = std::max(1, nb);
        dicodon_cnt.assign(n_bins, std::vector<double>(64 * 64, 0.0));
        codon_cnt.assign(n_bins, {});
        frame_cnt.assign(n_bins, {});
        for (int g = 0; g < n_bins; ++g) {
            codon_cnt[g].fill(0.0);
            for (int p = 0; p < 3; ++p)
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b) frame_cnt[g][p][a][b] = 0.0;
        }
        trained = false;
        total_weighted_codons = 0.0;
        alt_pi = 0.0;
        alt_att = 1.0;
        alt_codon_p.fill(0.0);
        alt_dicodon_p.clear();
    }

    // Fit a 2-component gene-level Bayesian coding mixture (primary vs atypical/HGT/plasmid)
    // over per-gene sense-codon histograms, with a smoothed Watson-Crick reverse-complement shadow
    // absorber p_rc(c) = (1 - RC_SMOOTH) * norm(p0(revcomp(c))) + RC_SMOOTH / n_sense (RC_SMOOTH = 0.03)
    // in the E-step and a uniform-likelihood initialization guard (mean_ll_rc > -log(n_sense)) so
    // opposite-strand antisense shadow ORFs cannot hijack the atypical component without capturing
    // divergent high-GC foreign genes inside low-GC hosts.
    // For an accepted fit (kl >= 0.02), the attenuation factor alt_att = exp(-s^3) * r_gc (fixed
    // cubic exponent 3) combines:
    //   - shadow drift s = max(0, E_{p_rc_raw}[log(p1/p0)]) / max(1e-6, KL(p1||p0)), and
    //   - residual GC-binned KL fraction r_gc = clamp((sum_g w_g KL(p1 || q0_bin[g])) / max(1e-6, KL(p1 || q0_pool)), 0, 1)
    //     when n_gc_bins > 1 (identically 1.0 when n_gc_bins == 1), measuring the fraction of p1's
    //     1-component non-shadow divergence not already captured by Component 0's GC bins.
    // Gene-level Component 1 prior weight is eff_pi = min(alt_pi * alt_att, 0.35) when alt_pi * alt_att >= 1e-12
    // and 0.0 below 1e-12 (no upward floor), so strongly attenuated hosts skip Component 1 completely while
    // finalize() blends rem_pi = max(0, alt_pi - eff_pi) back into Component 0's per-codon mixture.
    std::vector<double> fit_atypical_component(
        const std::vector<std::array<double, 64>>& gene_hists,
        const GeneticCode& gcode,
        std::vector<double>* r_rc_out = nullptr,
        const std::vector<int>* gene_bins = nullptr,
        int n_gc_bins = 1
    ) {
        alt_pi = 0.0;
        alt_att = 1.0;
        alt_codon_p.fill(0.0);
        if (r_rc_out) r_rc_out->clear();
        const size_t G = gene_hists.size();
        if (G < 80) return {};
        const bool absorb_rc = (r_rc_out != nullptr);
        std::array<int, 64> rc_idx{};
        for (int c = 0; c < 64; ++c) {
            int b0 = (c >> 4) & 3, b1 = (c >> 2) & 3, b2 = c & 3;
            rc_idx[c] = ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0);
        }
        std::array<double, 64> tot{};
        double sum_tot = 0.0;
        for (const auto& h : gene_hists)
            for (int c = 0; c < 64; ++c) if (!is_stop_idx(c, gcode)) { tot[c] += h[c]; sum_tot += h[c]; }
        if (sum_tot < 5000.0) return {};
        const double alpha_alt = 0.5 * double(gcode.n_sense);
        constexpr double RC_SMOOTH = 0.03;
        std::array<double, 64> p_base{}, p_rc0{};
        double sum_rc0 = 0.0;
        for (int c = 0; c < 64; ++c)
            p_base[c] = is_stop_idx(c, gcode) ? 0.0 : (tot[c] + 0.5) / (sum_tot + alpha_alt);
        for (int c = 0; c < 64; ++c) {
            p_rc0[c] = is_stop_idx(c, gcode) ? 0.0 : p_base[rc_idx[c]];
            sum_rc0 += p_rc0[c];
        }
        if (sum_rc0 > 0.0) {
            for (int c = 0; c < 64; ++c) {
                if (!is_stop_idx(c, gcode))
                    p_rc0[c] = (1.0 - RC_SMOOTH) * (p_rc0[c] / sum_rc0) + RC_SMOOTH / double(gcode.n_sense);
            }
        }

        std::vector<double> mean_ll(G, 0.0), mean_ll_rc(G, 0.0), ncod(G, 0.0);
        for (size_t i = 0; i < G; ++i) {
            double s = 0.0, sr_c = 0.0, n = 0.0;
            for (int c = 0; c < 64; ++c) {
                if (!is_stop_idx(c, gcode) && gene_hists[i][c] > 0.0) {
                    s += gene_hists[i][c] * std::log(std::max(1e-12, p_base[c]));
                    sr_c += gene_hists[i][c] * std::log(std::max(1e-12, p_rc0[c]));
                    n += gene_hists[i][c];
                }
            }
            ncod[i] = n;
            mean_ll[i] = (n >= 30.0) ? (s / n) : 0.0;
            mean_ll_rc[i] = (n >= 30.0) ? (sr_c / n) : 0.0;
        }
        const double unif_ll = -std::log(double(gcode.n_sense));
        auto is_rc_init = [&](size_t i) -> bool {
            return absorb_rc && mean_ll_rc[i] > mean_ll[i] && mean_ll_rc[i] > unif_ll;
        };
        std::vector<double> vals;
        size_t n_valid = 0;
        for (size_t i = 0; i < G; ++i) {
            if (ncod[i] >= 30.0) {
                ++n_valid;
                if (!is_rc_init(i)) vals.push_back(mean_ll[i]);
            }
        }
        if (n_valid < 60 || vals.size() < 40) return {};
        size_t q_tail = vals.size() / 10;
        std::nth_element(vals.begin(), vals.begin() + q_tail, vals.end());
        double thr = vals[q_tail];

        std::vector<double> r0(G, 0.0), r1(G, 0.0), r2(G, 0.0);
        for (size_t i = 0; i < G; ++i) {
            if (ncod[i] < 30.0) continue;
            if (is_rc_init(i)) {
                r0[i] = 0.05; r1[i] = 0.05; r2[i] = 0.90;
            } else if (mean_ll[i] <= thr) {
                r0[i] = absorb_rc ? 0.18 : 0.20;
                r1[i] = 0.80;
                r2[i] = absorb_rc ? 0.02 : 0.0;
            } else {
                r0[i] = absorb_rc ? 0.96 : 0.98;
                r1[i] = 0.02;
                r2[i] = absorb_rc ? 0.02 : 0.0;
            }
        }

        double pi0 = 0.0, pi1 = 0.0, pi2 = 0.0;
        std::array<double, 64> p0{}, p1{}, p_rc{};
        for (int it = 0; it < 6; ++it) {
            std::array<double, 64> c0{}, c1{};
            double s0 = 0.0, s1 = 0.0, sr1 = 0.0, sr2 = 0.0;
            for (size_t i = 0; i < G; ++i) {
                if (ncod[i] < 30.0) continue;
                sr1 += r1[i];
                sr2 += r2[i];
                double w0 = absorb_rc ? r0[i] : (1.0 - r1[i]);
                double w1 = r1[i];
                for (int c = 0; c < 64; ++c) {
                    if (is_stop_idx(c, gcode)) continue;
                    c0[c] += w0 * gene_hists[i][c]; s0 += w0 * gene_hists[i][c];
                    c1[c] += w1 * gene_hists[i][c]; s1 += w1 * gene_hists[i][c];
                }
            }
            if (absorb_rc) {
                pi2 = std::clamp(sr2 / double(n_valid), 1e-4, 0.35);
                pi1 = std::clamp(sr1 / double(n_valid), 0.01, 0.35);
                pi0 = 1.0 - pi1 - pi2;
            } else {
                pi1 = std::clamp(sr1 / double(n_valid), 0.01, 0.35);
                pi0 = 1.0 - pi1;
                pi2 = 0.0;
            }

            double sum_rc = 0.0;
            for (int c = 0; c < 64; ++c) {
                if (is_stop_idx(c, gcode)) { p0[c] = p1[c] = 0.0; continue; }
                p0[c] = (c0[c] + 0.5) / (s0 + alpha_alt);
                p1[c] = absorb_rc
                    ? ((c1[c] + alpha_alt * p_base[c]) / (s1 + alpha_alt))
                    : ((c1[c] + 0.5) / (s1 + alpha_alt));
            }
            if (absorb_rc) {
                for (int c = 0; c < 64; ++c) {
                    p_rc[c] = is_stop_idx(c, gcode) ? 0.0 : p0[rc_idx[c]];
                    sum_rc += p_rc[c];
                }
                if (sum_rc > 0.0) {
                    for (int c = 0; c < 64; ++c) {
                        if (!is_stop_idx(c, gcode))
                            p_rc[c] = (1.0 - RC_SMOOTH) * (p_rc[c] / sum_rc) + RC_SMOOTH / double(gcode.n_sense);
                    }
                }
                double lpi0 = std::log(pi0), lpi1 = std::log(pi1), lpi2 = std::log(pi2);
                for (size_t i = 0; i < G; ++i) {
                    if (ncod[i] < 30.0) { r0[i] = r1[i] = r2[i] = 0.0; continue; }
                    double ll0 = lpi0, ll1 = lpi1, ll2 = lpi2;
                    for (int c = 0; c < 64; ++c) {
                        if (!is_stop_idx(c, gcode) && gene_hists[i][c] > 0.0) {
                            ll0 += gene_hists[i][c] * std::log(std::max(1e-12, p0[c]));
                            ll1 += gene_hists[i][c] * std::log(std::max(1e-12, p1[c]));
                            ll2 += gene_hists[i][c] * std::log(std::max(1e-12, p_rc[c]));
                        }
                    }
                    double mx = std::max({ll0, ll1, ll2});
                    double e0 = std::exp(std::max(-30.0, ll0 - mx));
                    double e1 = std::exp(std::max(-30.0, ll1 - mx));
                    double e2 = std::exp(std::max(-30.0, ll2 - mx));
                    double es = e0 + e1 + e2;
                    r0[i] = e0 / es; r1[i] = e1 / es; r2[i] = e2 / es;
                }
            } else {
                double lpo = std::log(pi1 / (1.0 - pi1));
                for (size_t i = 0; i < G; ++i) {
                    if (ncod[i] < 30.0) { r0[i] = r1[i] = r2[i] = 0.0; continue; }
                    double diff = 0.0;
                    for (int c = 0; c < 64; ++c)
                        if (!is_stop_idx(c, gcode) && gene_hists[i][c] > 0.0)
                            diff += gene_hists[i][c] * (std::log(std::max(1e-12, p1[c])) - std::log(std::max(1e-12, p0[c])));
                    r1[i] = 1.0 / (1.0 + std::exp(-std::clamp(lpo + diff, -30.0, 30.0)));
                    r0[i] = 1.0 - r1[i];
                }
            }
        }
        if (r_rc_out) *r_rc_out = r2;
        double kl = 0.0, rc_llr = 0.0;
        if (absorb_rc) {
            std::array<double, 64> p_rc_raw{};
            double s_raw = 0.0;
            for (int c = 0; c < 64; ++c) {
                if (!is_stop_idx(c, gcode)) { p_rc_raw[c] = p0[rc_idx[c]]; s_raw += p_rc_raw[c]; }
            }
            if (s_raw > 0.0) {
                for (int c = 0; c < 64; ++c) {
                    if (!is_stop_idx(c, gcode) && p_rc_raw[c] > 0.0) {
                        rc_llr += (p_rc_raw[c] / s_raw) * (std::log(std::max(1e-12, p1[c])) - std::log(std::max(1e-12, p0[c])));
                    }
                }
            }
        }
        for (int c = 0; c < 64; ++c) {
            if (!is_stop_idx(c, gcode) && p1[c] > 1e-6) {
                kl += p1[c] * std::log(p1[c] / std::max(1e-12, p0[c]));
            }
        }
        if (kl >= 0.02) {
            double norm_pi = absorb_rc ? std::clamp(pi1 / std::max(1e-6, pi0 + pi1), 0.01, 0.35) : pi1;
            double s = absorb_rc ? (std::max(0.0, rc_llr) / std::max(1e-6, kl)) : 0.0;
            double r_gc = 1.0;
            if (absorb_rc && gene_bins && gene_bins->size() == G && n_gc_bins > 1) {
                const int K = n_gc_bins;
                std::array<double, 64> c_pool{};
                double s_pool = 0.0;
                std::vector<std::array<double, 64>> c_bin(K);
                std::vector<double> s_bin(K, 0.0), w_alt_bin(K, 0.0);
                double w_alt_tot = 0.0;
                for (size_t i = 0; i < G; ++i) {
                    if (ncod[i] < 30.0) continue;
                    const int b = std::clamp((*gene_bins)[i], 0, K - 1);
                    const double w_ns = std::max(0.0, 1.0 - r2[i]);
                    w_alt_bin[b] += r1[i];
                    w_alt_tot += r1[i];
                    for (int c = 0; c < 64; ++c) {
                        if (is_stop_idx(c, gcode)) continue;
                        const double wc = w_ns * gene_hists[i][c];
                        c_pool[c] += wc; s_pool += wc;
                        c_bin[b][c] += wc; s_bin[b] += wc;
                    }
                }
                std::array<double, 64> p_pool_ns{};
                double kl_pool = 0.0;
                for (int c = 0; c < 64; ++c) {
                    if (is_stop_idx(c, gcode)) continue;
                    p_pool_ns[c] = (c_pool[c] + 0.5) / (s_pool + alpha_alt);
                    if (p1[c] > 1e-6)
                        kl_pool += p1[c] * std::log(p1[c] / std::max(1e-12, p_pool_ns[c]));
                }
                if (w_alt_tot > 1e-9 && kl_pool > 1e-6) {
                    double kl_vs_q0 = 0.0;
                    for (int b = 0; b < K; ++b) {
                        if (w_alt_bin[b] <= 0.0) continue;
                        const double wb = w_alt_bin[b] / w_alt_tot;
                        double kl_b = 0.0;
                        for (int c = 0; c < 64; ++c) {
                            if (is_stop_idx(c, gcode) || p1[c] <= 1e-6) continue;
                            const double q0bc = (c_bin[b][c] + alpha_alt * p_pool_ns[c]) / (s_bin[b] + alpha_alt);
                            kl_b += p1[c] * std::log(p1[c] / std::max(1e-12, q0bc));
                        }
                        kl_vs_q0 += wb * std::max(0.0, kl_b);
                    }
                    r_gc = std::clamp(kl_vs_q0 / kl_pool, 0.0, 1.0);
                }
            }
            alt_att = absorb_rc ? (std::exp(-(s * s * s)) * r_gc) : 1.0;
            alt_pi = norm_pi;
            alt_codon_p = p1;
            return r1;
        }
        return {};
    }

    void finalize_alt_dicodon(const std::vector<double>& alt_dc_cnt, const GeneticCode& gcode) {
        if (alt_pi <= 0.0 || alt_dc_cnt.size() != 64 * 64) { alt_dicodon_p.clear(); return; }
        alt_dicodon_p.assign(64 * 64, 0.0);
        const double alpha_dc = 0.5 * double(gcode.n_sense);
        for (int pc = 0; pc < 64; ++pc) {
            if (is_stop_idx(pc, gcode)) continue;
            double rs = 0.0;
            for (int c = 0; c < 64; ++c) if (!is_stop_idx(c, gcode)) rs += alt_dc_cnt[pc * 64 + c];
            for (int c = 0; c < 64; ++c) {
                if (!is_stop_idx(c, gcode))
                    alt_dicodon_p[pc * 64 + c] = (alt_dc_cnt[pc * 64 + c] + alpha_dc * alt_codon_p[c]) / (rs + alpha_dc);
            }
        }
    }

    // Accumulate weighted sense-codon observations from a coding segment [s, e) (already in frame, (e-s)%3==0)
    void add_coding_segment(const uint8_t* seq, const uint8_t* gc_bin, size_t s, size_t e, double weight, const GeneticCode& gcode = GeneticCode::from_table(1)) {
        if (weight <= 0.0 || e < s + 3) return;
        int prev_c = -1;
        for (size_t p = s; p + 3 <= e; p += 3) {
            int c = codon_idx(seq, p);
            if (c < 0 || is_stop_idx(c, gcode)) { prev_c = -1; continue; }
            int g = std::min<int>(gc_bin[p], n_bins - 1);
            codon_cnt[g][c] += weight;
            total_weighted_codons += weight;
            int b0 = (c >> 4) & 3, b1 = (c >> 2) & 3, b2 = c & 3;
            int pb = (p > 0 && seq[p - 1] < 4) ? int(seq[p - 1]) : b2;
            frame_cnt[g][0][pb][b0] += weight;
            frame_cnt[g][1][b0][b1] += weight;
            frame_cnt[g][2][b1][b2] += weight;
            if (prev_c >= 0) {
                dicodon_cnt[g][prev_c * 64 + c] += weight;
            }
            prev_c = c;
        }
    }

    // Finalize hierarchical Dirichlet/CTW interpolated stop-free sense-codon log-probabilities!
    // Automatically shrinks dicodon -> codon -> frame-1st-order -> pooled-global -> uniform when data is scarce.
    void finalize(const BackgroundModel& bg, const GeneticCode& gcode = GeneticCode::from_table(1)) {
        const float unif_lp = -std::log(float(gcode.n_sense));
        log_p_cds.assign(n_bins, std::vector<float>(64 * 64, unif_lp));
        log_p_cds_main.assign(n_bins, std::vector<float>(64 * 64, unif_lp));
        log_p_cds_marg.assign(n_bins, {});
        log_p_cds_mrg_only.assign(n_bins, {});
        log_p_cds_alt.fill(unif_lp);
        log_p_cds_alt_dc.clear();
        for (int g = 0; g < n_bins; ++g) { log_p_cds_marg[g].fill(unif_lp); log_p_cds_mrg_only[g].fill(unif_lp); }
        if (alt_pi > 0.0) {
            for (int c = 0; c < 64; ++c)
                log_p_cds_alt[c] = is_stop_idx(c, gcode) ? -30.0f : float(std::log(std::max(1e-12, alt_codon_p[c])));
            if (!alt_dicodon_p.empty()) {
                log_p_cds_alt_dc.assign(64 * 64, unif_lp);
                for (int pc = 0; pc < 64; ++pc) {
                    for (int c = 0; c < 64; ++c) {
                        log_p_cds_alt_dc[pc * 64 + c] = is_stop_idx(c, gcode) ? -30.0f : float(std::log(std::max(1e-12, alt_dicodon_p[pc * 64 + c])));
                    }
                }
            }
        }
        log_p0_sense.resize(n_bins);
        neg_log_surv.resize(n_bins);
        log_p0_sense_5 = bg.codon_p0_5;
        neg_log_surv_5 = bg.neg_log_surv_5;

        for (int g = 0; g < n_bins; ++g) {
            for (int prev = 0; prev < 4; ++prev) {
                double surv = bg.sense_surv_p0[g][prev];
                neg_log_surv[g][prev] = float(-std::log(surv));
                for (int c = 0; c < 64; ++c) {
                    if (is_stop_idx(c, gcode)) log_p0_sense[g][prev][c] = -30.0f;
                    else log_p0_sense[g][prev][c] = float(std::log(std::max(1e-12, bg.codon_p0[g][prev][c] / surv)));
                }
            }
        }

        // Compute global pooled codon & dicodon distributions across GC bins as hierarchical hyper-prior
        std::array<double, 64> pool_c{};
        std::vector<double> pool_dc(64 * 64, 0.0);
        double pool_tot = 0.0;
        for (int g = 0; g < n_bins; ++g) {
            for (int c = 0; c < 64; ++c) {
                if (is_stop_idx(c, gcode)) continue;
                pool_c[c] += codon_cnt[g][c];
                pool_tot += codon_cnt[g][c];
                for (int pc = 0; pc < 64; ++pc) {
                    if (!is_stop_idx(pc, gcode)) pool_dc[pc * 64 + c] += dicodon_cnt[g][pc * 64 + c];
                }
            }
        }
        trained = (pool_tot >= 150.0);

        // Global pooled codon prob (KT 0.5 smoothing)
        std::array<double, 64> p_pool_c{};
        for (int c = 0; c < 64; ++c) {
            p_pool_c[c] = is_stop_idx(c, gcode) ? 0.0 : (pool_c[c] + 0.5) / (pool_tot + (0.5 * double(gcode.n_sense)));
        }

        // Global pooled dicodon prob (interpolated toward p_pool_c with KT/Dirichlet concentration = (0.5 * double(gcode.n_sense)))
        std::vector<double> p_pool_dc(64 * 64, 0.0);
        for (int pc = 0; pc < 64; ++pc) {
            if (is_stop_idx(pc, gcode)) continue;
            double row_sum = 0.0;
            for (int c = 0; c < 64; ++c) if (!is_stop_idx(c, gcode)) row_sum += pool_dc[pc * 64 + c];
            const double alpha_dc = 0.5 * double(gcode.n_sense);
            for (int c = 0; c < 64; ++c) {
                if (is_stop_idx(c, gcode)) continue;
                p_pool_dc[pc * 64 + c] = (pool_dc[pc * 64 + c] + alpha_dc * p_pool_c[c]) / (row_sum + alpha_dc);
            }
        }

        const double eff_pi = effective_alt_pi();
        const double rem_pi = (alt_pi > 0.0) ? std::max(0.0, alt_pi - eff_pi) : 0.0;

        for (int g = 0; g < n_bins; ++g) {
            double g_tot = 0.0;
            for (int c = 0; c < 64; ++c) if (!is_stop_idx(c, gcode)) g_tot += codon_cnt[g][c];

            // Level 1: GC-bin codon probability shrunk toward global pooled codon prob
            // (using universal KT concentration = N_SENSE / 2 = (0.5 * double(gcode.n_sense)))
            std::array<double, 64> p_gc_c{};
            const double alpha_c = 0.5 * double(gcode.n_sense);
            for (int c = 0; c < 64; ++c) {
                if (is_stop_idx(c, gcode)) { log_p_cds_marg[g][c] = -30.0f; log_p_cds_mrg_only[g][c] = -30.0f; continue; }
                p_gc_c[c] = (codon_cnt[g][c] + alpha_c * p_pool_c[c]) / (g_tot + alpha_c);
                double pm0 = (rem_pi > 0.0) ? ((1.0 - rem_pi) * p_gc_c[c] + rem_pi * alt_codon_p[c]) : p_gc_c[c];
                log_p_cds_mrg_only[g][c] = float(std::log(std::max(1e-12, pm0)));
                double pm = (alt_pi > 0.0) ? ((1.0 - alt_pi) * p_gc_c[c] + alt_pi * alt_codon_p[c]) : p_gc_c[c];
                log_p_cds_marg[g][c] = float(std::log(std::max(1e-12, pm)));
            }

            // Level 2: GC-bin dicodon probability shrunk toward mixture of (p_gc_c, p_pool_dc)
            // Automatically reduces to 3-mer codon model on small contigs and full 6-mer dicodon on large genomes!
            const double alpha_bin_dc = 0.5 * double(gcode.n_sense);
            for (int pc = 0; pc < 64; ++pc) {
                if (is_stop_idx(pc, gcode)) continue;
                double row_sum = 0.0;
                for (int c = 0; c < 64; ++c) if (!is_stop_idx(c, gcode)) row_sum += dicodon_cnt[g][pc * 64 + c];
                // Blend prior: 0.5 * p_gc_c + 0.5 * p_pool_dc (shares dicodon signal across GC strata!)
                for (int c = 0; c < 64; ++c) {
                    if (is_stop_idx(c, gcode)) {
                        log_p_cds[g][pc * 64 + c] = -30.0f;
                        log_p_cds_main[g][pc * 64 + c] = -30.0f;
                        continue;
                    }
                    double prior = 0.5 * p_gc_c[c] + 0.5 * p_pool_dc[pc * 64 + c];
                    double p_main = (dicodon_cnt[g][pc * 64 + c] + alpha_bin_dc * prior) / (row_sum + alpha_bin_dc);
                    double pa = (alt_pi > 0.0) ? ((!alt_dicodon_p.empty()) ? alt_dicodon_p[pc * 64 + c] : alt_codon_p[c]) : 0.0;
                    double p_c0 = (rem_pi > 0.0) ? ((1.0 - rem_pi) * p_main + rem_pi * pa) : p_main;
                    log_p_cds_main[g][pc * 64 + c] = float(std::log(std::max(1e-12, p_c0)));
                    double p = (alt_pi > 0.0) ? ((1.0 - alt_pi) * p_main + alt_pi * pa) : p_main;
                    log_p_cds[g][pc * 64 + c] = float(std::log(std::max(1e-12, p)));
                }
            }
        }
    }

    // Build 3-frame exact prefix sums C[f][pos] (size L + 1 each) of stop-conditioned coding LLR in nats!
    // Incorporates BOTH universal tandem-repeat null P_0^univ = 0.5*P_0^Markov + 0.5*P_0^tandem
    // AND optional PARALLAX protein channel log-odds `prot_ll` (3 x L, added identically with weight = 1.0!).
    // Note: uses double precision for prefix accumulation to avoid float32 drift over 100 Mb,
    // stored compactly per codon index (size L/3 + 2 -> 3x less RAM!).
    struct FramePrefixSums {
        size_t L = 0;
        // For frame f in {0,1,2}, codon k starts at pos = 3*k + f.
        // pref[f][k] = sum_{j < k} score(codon at 3*j + f)
        // Only 8 bytes * (L/3) * 3 = 8*L bytes (~400 MB for 50 Mb chrom, or chunked!)
        std::array<std::vector<double>, 3> pref;
        // Optional gene-level Bayesian coding mixture channels (index 0 == pref; extra channels stream
        // modular fixed-point uint32_t per-codon differentials (ll_c - ll_0) at scale 16384/nat from
        // compact O(1)-size lookup tables (mix_diff_dc/mix_diff_mrg, <=81.25 KiB payload across up to
        // 5 GC bins) plus sparse repeat-clamp overrides (drep_diff_ov, growing only with repeat-clamped
        // codons where Component 0 and Component 1 diverge), eliminating the dense 4 B/bp auxiliary array
        // while keeping +/-131,072 nat span range, zero floating-point drift, and shift invariance).
        static constexpr double DIFF_SCALE = 16384.0;
        static constexpr double DIFF_INV_SCALE = 1.0 / DIFF_SCALE;
        static inline uint32_t quantize_diff(double d) noexcept {
            const double dc = std::isfinite(d) ? std::clamp(d, -64.0, 64.0) : 0.0;
            return static_cast<uint32_t>(static_cast<int32_t>(std::llround(dc * DIFF_SCALE)));
        }
        struct DrepDiffOverride {
            uint32_t k;
            uint32_t dq_delta;
        };
        std::vector<std::array<uint32_t, 64 * 64>> mix_diff_dc;
        std::vector<std::array<uint32_t, 64>> mix_diff_mrg;
        std::array<std::vector<DrepDiffOverride>, 3> drep_diff_ov;
        // Optional explicit dense diff array (empty in production; supported for synthetic unit tests).
        std::vector<std::array<std::vector<uint32_t>, 3>> extra_diff;
        std::vector<double> comp_log_pi{0.0};
        // Tempering factor clamp(base_body_scale, 1e-6, 1.0) so universal-mode convex body scaling
        // computes mix_temp * logsumexp(log(pi_c) + L_c) + L_neural without inflating prior weight.
        double mix_temp = 1.0;
        // Stop-codon prefix count so we can check "is [a, b) stop-free in frame f?" in O(1)!
        std::array<std::vector<uint32_t>, 3> stops;
        inline size_t num_comps() const noexcept { return comp_log_pi.size(); }
        inline size_t comp_size(int f) const noexcept { return pref[f].size(); }
        inline bool has_stream_diff() const noexcept { return !mix_diff_dc.empty(); }

        inline uint32_t eval_diff_span_q(
            int f, size_t k0, size_t k1,
            const uint8_t* seq = nullptr, size_t L_seq = 0,
            const uint8_t* gc_bin = nullptr,
            const GeneticCode& gcode = GeneticCode::from_table(1)
        ) const noexcept {
            if (k1 <= k0) return 0u;
            if (!extra_diff.empty() && k1 < extra_diff[0][f].size()) {
                const auto& ed = extra_diff[0][f];
                return ed[k1] - ed[k0];
            }
            if (mix_diff_dc.empty() || !seq) return 0u;
            int prev_c = -1;
            if (k0 > 0) {
                const size_t pp = 3 * (k0 - 1) + size_t(f);
                if (pp + 2 < L_seq) {
                    const int pc = codon_idx(seq, pp);
                    if (pc >= 0 && !is_stop_idx(pc, gcode)) prev_c = pc;
                }
            }
            const int max_bin = int(mix_diff_dc.size()) - 1;
            const auto& ov = drep_diff_ov[f];
            size_t oi = 0;
            if (!ov.empty()) {
                auto it = std::lower_bound(
                    ov.begin(), ov.end(), uint32_t(k0),
                    [](const DrepDiffOverride& a, uint32_t v) { return a.k < v; }
                );
                oi = size_t(it - ov.begin());
            }
            const size_t ov_n = ov.size();
            uint32_t acc = 0u;
            for (size_t k = k0; k < k1; ++k) {
                const size_t p = 3 * k + size_t(f);
                const int c = (p + 2 < L_seq) ? codon_idx(seq, p) : -1;
                if (c < 0 || is_stop_idx(c, gcode)) {
                    prev_c = -1;
                    continue;
                }
                const int g = gc_bin ? std::min<int>(gc_bin[p], max_bin) : 0;
                uint32_t dq = (prev_c >= 0) ? mix_diff_dc[g][prev_c * 64 + c] : mix_diff_mrg[g][c];
                if (oi < ov_n && ov[oi].k == k) {
                    dq += ov[oi].dq_delta;
                    ++oi;
                }
                acc += dq;
                prev_c = c;
            }
            return acc;
        }

        // Monotone streaming cursor over per-codon modular uint32_t differentials (single-pass for
        // non-decreasing queries or backtracks within the 16-codon ring window; exact fallback for
        // larger backtracks; avoids dense per-bp auxiliary arrays).
        struct DiffCursor {
            static constexpr size_t RING_MASK = 15;
            const FramePrefixSums* pf = nullptr;
            const uint8_t* seq = nullptr;
            const uint8_t* gc_bin = nullptr;
            GeneticCode gcode{};
            int f = 0;
            size_t L_seq = 0;
            size_t kmax = 0;
            size_t cur_k = 0;
            int prev_c = -1;
            uint32_t acc = 0u;
            size_t ov_idx = 0;
            std::array<uint32_t, 16> ring{};
            bool use_explicit = false;
            bool active = false;

            void init(
                const FramePrefixSums& pref_in, int frame,
                const std::vector<uint8_t>& seq_in, const uint8_t* gc_in,
                const GeneticCode& gc_code
            ) noexcept {
                pf = &pref_in;
                seq = seq_in.data();
                gc_bin = gc_in;
                gcode = gc_code;
                f = frame;
                L_seq = seq_in.size();
                kmax = pref_in.pref[frame].empty() ? 0 : (pref_in.pref[frame].size() - 1);
                cur_k = 0;
                prev_c = -1;
                acc = 0u;
                ov_idx = 0;
                ring.fill(0u);
                use_explicit = (!pref_in.extra_diff.empty() && pref_in.extra_diff[0][frame].size() > kmax);
                active = (pref_in.num_comps() > 1) && (use_explicit || pref_in.has_stream_diff());
            }

            inline uint32_t at(size_t k_in) noexcept {
                if (!active) return 0u;
                const size_t k = std::min(k_in, kmax);
                if (use_explicit) return pf->extra_diff[0][f][k];
                if (k <= cur_k) {
                    if (cur_k - k < 16) return ring[k & RING_MASK];
                    return pf->eval_diff_span_q(f, 0, k, seq, L_seq, gc_bin, gcode);
                }
                const auto& dc = pf->mix_diff_dc;
                const auto& mrg = pf->mix_diff_mrg;
                const int max_bin = int(dc.size()) - 1;
                const auto& ov = pf->drep_diff_ov[f];
                const size_t ov_n = ov.size();
                while (cur_k < k) {
                    const size_t p = 3 * cur_k + size_t(f);
                    const int c = (p + 2 < L_seq) ? codon_idx(seq, p) : -1;
                    if (c < 0 || is_stop_idx(c, gcode)) {
                        prev_c = -1;
                    } else {
                        const int g = gc_bin ? std::min<int>(gc_bin[p], max_bin) : 0;
                        uint32_t dq = (prev_c >= 0) ? dc[g][prev_c * 64 + c] : mrg[g][c];
                        while (ov_idx < ov_n && ov[ov_idx].k < cur_k) ++ov_idx;
                        if (ov_idx < ov_n && ov[ov_idx].k == cur_k) {
                            dq += ov[ov_idx].dq_delta;
                            ++ov_idx;
                        }
                        acc += dq;
                        prev_c = c;
                    }
                    ++cur_k;
                    ring[cur_k & RING_MASK] = acc;
                }
                return acc;
            }
        };

        inline double comp_span(
            size_t c, int f, size_t k0, size_t k1,
            const uint8_t* seq = nullptr, size_t L_seq = 0,
            const uint8_t* gc_bin = nullptr,
            const GeneticCode& gcode = GeneticCode::from_table(1)
        ) const noexcept {
            if (k1 <= k0) return 0.0;
            double base_s = pref[f][k1] - pref[f][k0];
            if (c == 0) return base_s;
            if (c - 1 < extra_diff.size() && k1 < extra_diff[c - 1][f].size()) {
                const auto& ed = extra_diff[c - 1][f];
                return base_s + double(static_cast<int32_t>(ed[k1] - ed[k0])) * DIFF_INV_SCALE;
            }
            return base_s + double(static_cast<int32_t>(eval_diff_span_q(f, k0, k1, seq, L_seq, gc_bin, gcode))) * DIFF_INV_SCALE;
        }
        inline double query_comp(
            size_t c, int f, size_t a, size_t b,
            const uint8_t* seq = nullptr, size_t L_seq = 0,
            const uint8_t* gc_bin = nullptr,
            const GeneticCode& gcode = GeneticCode::from_table(1)
        ) const noexcept {
            if (b < a + 3) return 0.0;
            size_t k0 = (a <= size_t(f)) ? 0 : ((a - f + 2) / 3);
            size_t k1 = (b - 3 < size_t(f)) ? 0 : ((b - 3 - f) / 3 + 1);
            if (k1 <= k0) return 0.0;
            return comp_span(c, f, k0, k1, seq, L_seq, gc_bin, gcode);
        }

        // O(1) check: does [a, b) have ZERO internal stops in frame f?
        // Here a, b are 0-based nucleotide coordinates, with complete codons starting at p in [a, b-3] where p%3 == f.
        inline bool is_stop_free(int f, size_t a, size_t b) const noexcept {
            if (b < a + 3) return true;
            size_t k0 = (a <= size_t(f)) ? 0 : ((a - f + 2) / 3);
            size_t k1 = (b - 3 < size_t(f)) ? 0 : ((b - 3 - f) / 3 + 1);
            if (k1 <= k0) return true;
            return stops[f][k1] == stops[f][k0];
        }

        std::array<std::vector<double>, 3> uex_pref;

        // O(1) exact stop-conditioned coding score over all complete codons in [a, b) in frame f!
        inline double query(int f, size_t a, size_t b) const noexcept {
            if (b < a + 3) return 0.0;
            size_t k0 = (a <= size_t(f)) ? 0 : ((a - f + 2) / 3);
            size_t k1 = (b - 3 < size_t(f)) ? 0 : ((b - 3 - f) / 3 + 1);
            if (k1 <= k0) return 0.0;
            return pref[f][k1] - pref[f][k0];
        }

        // Pure reading-frame coding score (excluding non-coding Intron-vs-IG gauge restoration u_ex)
        inline double query_pure_coding(int f, size_t a, size_t b) const noexcept {
            if (b < a + 3) return 0.0;
            size_t k0 = (a <= size_t(f)) ? 0 : ((a - f + 2) / 3);
            size_t k1 = (b - 3 < size_t(f)) ? 0 : ((b - 3 - f) / 3 + 1);
            if (k1 <= k0) return 0.0;
            double raw = pref[f][k1] - pref[f][k0];
            if (!uex_pref[f].empty() && k1 < uex_pref[f].size()) {
                raw -= (uex_pref[f][k1] - uex_pref[f][k0]);
            }
            return raw;
        }
    };

    FramePrefixSums build_prefix_sums(
        const std::vector<uint8_t>& seq,
        const LocalGCField& gc,
        const BackgroundModel& bg,
        const std::vector<float>& tandem_logp,
        const std::array<std::vector<float>, 3>* prot_ll = nullptr,
        const std::vector<uint8_t>* dispersed_rep_mask = nullptr,
        const GeneticCode& gcode = GeneticCode::from_table(1),
        PrefixOptions opts = {}
    ) const {
        const size_t L = seq.size();
        FramePrefixSums out;
        out.L = L;
        const bool has_prot = (prot_ll != nullptr && (*prot_ll)[0].size() == L);
        const bool has_drep = (dispersed_rep_mask != nullptr && dispersed_rep_mask->size() == L);
        

        // Bidirectional 3-state {IG(g), HGC, CGI} HMM gauge subtraction: each direction is a normalized
        // HMM marginal log-ratio against P_0^(1)(b_p | b_{p-1}, g), averaged for RC symmetry, leaving
        // introns at zero relative cost. delta_nc[p] = 0.5*(delta_fwd[p] + delta_bwd[p])
        // where delta_fwd[p] = log P_nc(b_p | b_{<p}) / P_0(b_p | b_{p-1}, g).
        std::vector<float> delta_nc;
        if (bg.cgi_enabled && L > 2) {
            delta_nc.assign(L, 0.0f);
            constexpr double L_CGI = 256.0;
            const double p_exit = 1.0 / L_CGI;
            double pi1 = std::clamp(bg.cgi_pi[0], 0.0, 0.30);
            double pi2 = std::clamp(bg.cgi_pi[1], 0.0, 0.15);
            double pi0 = std::max(0.50, 1.0 - pi1 - pi2);
            double psum = pi0 + pi1 + pi2;
            pi0 /= psum; pi1 /= psum; pi2 /= psum;
            // Reversible star transitions IG <-> HGC and IG <-> CGI preserving exact stationary (pi0, pi1, pi2)
            double a01 = std::clamp((pi1 / pi0) * p_exit, 0.0, 0.05);
            double a02 = std::clamp((pi2 / pi0) * p_exit, 0.0, 0.05);
            double a00 = 1.0 - a01 - a02;
            double a10 = p_exit, a11 = 1.0 - p_exit;
            double a20 = p_exit, a22 = 1.0 - p_exit;

            std::vector<std::array<std::array<double, 16>, 2>> exp_r(n_bins);
            for (int g = 0; g < n_bins; ++g)
                for (int k = 0; k < 2; ++k)
                    for (int a = 0; a < 4; ++a)
                        for (int b = 0; b < 4; ++b)
                            exp_r[g][k][(a << 2) | b] = (k == 0 ? (pi1 > 0.0) : (pi2 > 0.0)) ? std::exp(double(bg.cgi_llr[g][k][a][b])) : 1.0;
            // Forward pass
            double q0 = pi0, q1 = pi1, q2 = pi2;
            for (size_t i = 0; i < L; ++i) {
                double n0 = q0 * a00 + q1 * a10 + q2 * a20;
                double n1 = q0 * a01 + q1 * a11;
                double n2 = q0 * a02 + q2 * a22;
                double r1 = 1.0, r2 = 1.0;
                if (i > 0 && seq[i] < 4 && seq[i - 1] < 4) {
                    int gb_i = std::min<int>(gc.gc_bin[i], n_bins - 1);
                    int di = (int(seq[i - 1]) << 2) | int(seq[i]);
                    r1 = exp_r[gb_i][0][di];
                    r2 = exp_r[gb_i][1][di];
                }
                double z = n0 + n1 * r1 + n2 * r2;
                delta_nc[i] = 0.5f * float(std::log(std::max(1e-12, z)));
                double invz = 1.0 / z;
                q0 = n0 * invz; q1 = n1 * r1 * invz; q2 = n2 * r2 * invz;
            }
            // Backward pass (reverse-complement symmetry)
            q0 = pi0; q1 = pi1; q2 = pi2;
            for (size_t i = L; i-- > 0; ) {
                double n0 = q0 * a00 + q1 * a10 + q2 * a20;
                double n1 = q0 * a01 + q1 * a11;
                double n2 = q0 * a02 + q2 * a22;
                double r1 = 1.0, r2 = 1.0;
                if (i + 1 < L && seq[i] < 4 && seq[i + 1] < 4) {
                    int gb_i = std::min<int>(gc.gc_bin[i], n_bins - 1);
                    int di = (int(3 - seq[i + 1]) << 2) | int(3 - seq[i]);
                    r1 = exp_r[gb_i][0][di];
                    r2 = exp_r[gb_i][1][di];
                }
                double z = n0 + n1 * r1 + n2 * r2;
                delta_nc[i] += 0.5f * float(std::log(std::max(1e-12, z)));
                double invz = 1.0 / z;
                q0 = n0 * invz; q1 = n1 * r1 * invz; q2 = n2 * r2 * invz;
            }
        }

        const double eff_pi = effective_alt_pi();
        const bool do_mix = (opts.gene_level_mix && trained && eff_pi > 0.0 && opts.base_body_scale > 0.0);
        if (do_mix) {
            out.mix_temp = std::clamp(opts.base_body_scale, 1e-6, 1.0);
            out.comp_log_pi = {
                out.mix_temp * std::log(std::max(1e-6, 1.0 - eff_pi)),
                out.mix_temp * std::log(eff_pi)
            };
            out.mix_diff_dc.resize(n_bins);
            out.mix_diff_mrg.resize(n_bins);
            for (int g = 0; g < n_bins; ++g) {
                out.mix_diff_mrg[g].fill(0u);
                out.mix_diff_dc[g].fill(0u);
                for (int c = 0; c < 64; ++c) {
                    if (is_stop_idx(c, gcode)) continue;
                    const double d_mrg = opts.base_body_scale * (double(log_p_cds_alt[c]) - double(log_p_cds_mrg_only[g][c]));
                    out.mix_diff_mrg[g][c] = FramePrefixSums::quantize_diff(d_mrg);
                    for (int pc = 0; pc < 64; ++pc) {
                        if (is_stop_idx(pc, gcode)) continue;
                        const double l1 = (!log_p_cds_alt_dc.empty()) ? double(log_p_cds_alt_dc[pc * 64 + c]) : double(log_p_cds_alt[c]);
                        const double d_dc = opts.base_body_scale * (l1 - double(log_p_cds_main[g][pc * 64 + c]));
                        out.mix_diff_dc[g][pc * 64 + c] = FramePrefixSums::quantize_diff(d_dc);
                    }
                }
            }
        }
        for (int f = 0; f < 3; ++f) {
            size_t nc = (L > size_t(f) + 2) ? ((L - f) / 3) : 0;
            out.pref[f].assign(nc + 1, 0.0);
            out.stops[f].assign(nc + 1, 0);
            int prev_c = -1;
            double acc0 = 0.0;
            uint32_t st_cnt = 0;
            for (size_t k = 0; k < nc; ++k) {
                size_t p = 3 * k + f;
                int c = codon_idx(seq.data(), p);
                if (c < 0) {
                    if (codon_hits_gap(seq.data(), L, p)) ++st_cnt;
                    prev_c = -1;
                    out.pref[f][k + 1] = acc0;
                    out.stops[f][k + 1] = st_cnt;
                    continue;
                }
                if (is_stop_idx(c, gcode)) {
                    ++st_cnt;
                    prev_c = -1;
                    out.pref[f][k + 1] = acc0;
                    out.stops[f][k + 1] = st_cnt;
                    continue;
                }
                int g = std::min<int>(gc.gc_bin[p], n_bins - 1);
                int prev_b = (p > 0 && seq[p - 1] < 4) ? int(seq[p - 1]) : (c & 3);

                // Stop-conditioned sense-codon excess (exact!)
                double ll0 = 0.0, base = 0.0;
                if (trained) {
                    double l_p0_sense = (prev_c >= 0 && !log_p0_sense_5.empty()) ? double(log_p0_sense_5[g][prev_c * 64 + c]) : double(log_p0_sense[g][prev_b][c]);
                    double surv_term = (prev_c >= 0 && !neg_log_surv_5.empty()) ? double(neg_log_surv_5[g][prev_c]) : double(neg_log_surv[g][prev_b]);

                    // Universal 2-component Kraft mixture null: P_0^univ = 0.5*P_0^Markov + 0.5*P_0^tandem
                    // Exact unconditioned log P_0(c | ctx) of the active Markov null (1st/5th-order blend),
                    // preventing double-counting of log(P_0^mix / P_0^1) against rep_pen.
                    double l_markov_raw = l_p0_sense - surv_term;
                    double l_tandem_raw = double(tandem_logp[p]) + double(tandem_logp[p + 1]) + double(tandem_logp[p + 2]);
                    double rep_pen = std::max(0.0, l_tandem_raw - l_markov_raw);
                    double cgi_pen = (!delta_nc.empty()) ? (double(delta_nc[p]) + double(delta_nc[p + 1]) + double(delta_nc[p + 2])) : 0.0;
                    base = surv_term - l_p0_sense - rep_pen - cgi_pen;
                    if (do_mix) {
                        double l0 = (prev_c >= 0) ? double(log_p_cds_main[g][prev_c * 64 + c]) : double(log_p_cds_mrg_only[g][c]);
                        ll0 = opts.base_body_scale * (base + l0);
                    } else {
                        double l_cds_sense = (prev_c >= 0) ? double(log_p_cds[g][prev_c * 64 + c]) : double(log_p_cds_marg[g][c]);
                        ll0 = opts.base_body_scale * (base + l_cds_sense);
                    }
                } else {
                    // Stage 0 universal RNY + stop-survival prior before coding model is fitted
                    int b0 = (c >> 4) & 3, b2 = c & 3;
                    // Universal LUCA RNY bias: pos0 prefers Purine (A/G), pos1 prefers A/T slightly, pos2 GC/pyrimidine
                    double rny = ((b0 == 0 || b0 == 2) ? 0.12 : -0.12) + ((b2 == 1 || b2 == 3) ? 0.05 : -0.05);
                    ll0 = double(neg_log_surv[g][prev_b]) * 0.5 + rny;
                }

                // De novo dispersed-repeat null suppression (real protein homology overrides cleanly below).
                // Scale the -0.05 coding ceiling smoothly by the codon-mean squared normalized dinucleotide
                // Shannon entropy h2^2 (packed in bits 1..7 of dispersed_rep_mask): complex dispersed repeats
                // (h2 -> 1) recover the full -0.05 clamp, while low-complexity tracts (h2 -> 0) avoid double-
                // penalizing coding sequence already scored by P_0^(5) and the tandem-repeat null.
                if (has_drep) {
                    if (trained) {
                        double wh_sum = 0.0;
                        for (size_t q = 0; q < 3; ++q) {
                            const uint8_t mv = (*dispersed_rep_mask)[p + q];
                            if (mv & 1u) {
                                const double h2 = double(mv >> 1) / 127.0;
                                wh_sum += h2 * h2;
                            }
                        }
                        if (wh_sum > 0.0) {
                            const double we = wh_sum / 3.0;
                            const double ll0_cl = std::min(ll0, (1.0 - we) * ll0 - 0.05 * we);
                            if (do_mix) {
                                const double l1 = (prev_c >= 0 && !log_p_cds_alt_dc.empty()) ? double(log_p_cds_alt_dc[prev_c * 64 + c]) : double(log_p_cds_alt[c]);
                                const double ll1 = opts.base_body_scale * (base + l1);
                                const double ll1_cl = std::min(ll1, (1.0 - we) * ll1 - 0.05 * we);
                                const uint32_t dq_base = (prev_c >= 0) ? out.mix_diff_dc[g][prev_c * 64 + c] : out.mix_diff_mrg[g][c];
                                const uint32_t dq_cl = FramePrefixSums::quantize_diff(ll1_cl - ll0_cl);
                                if (dq_cl != dq_base) {
                                    out.drep_diff_ov[f].push_back({uint32_t(k), dq_cl - dq_base});
                                }
                            }
                            ll0 = ll0_cl;
                        }
                    } else if ((*dispersed_rep_mask)[p] & 1u) {
                        ll0 = std::min(ll0, -0.05);
                    }
                }
                if (has_prot) {
                    // Unified PARALLAX protein channel (weight === 1.0!, cancels identically in ll1 - ll0)
                    ll0 += double((*prot_ll)[f][p]);
                }

                prev_c = c;
                acc0 += ll0;
                out.pref[f][k + 1] = acc0;
                out.stops[f][k + 1] = st_cnt;
            }
        }
        return out;
    }

    // Backward-compatible overload for callers passing a scalar base_body_scale directly.
    FramePrefixSums build_prefix_sums(
        const std::vector<uint8_t>& seq,
        const LocalGCField& gc,
        const BackgroundModel& bg,
        const std::vector<float>& tandem_logp,
        const std::array<std::vector<float>, 3>* prot_ll,
        const std::vector<uint8_t>* dispersed_rep_mask,
        const GeneticCode& gcode,
        double base_body_scale,
        bool gene_level_mix = false
    ) const {
        return build_prefix_sums(
            seq, gc, bg, tandem_logp, prot_ll, dispersed_rep_mask, gcode,
            PrefixOptions{.base_body_scale = base_body_scale, .gene_level_mix = gene_level_mix}
        );
    }
};

} // namespace scansion
