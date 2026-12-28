#pragma once
#include "dna.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace scansion {

struct RnaJunction {
    uint32_t donor;
    uint32_t acceptor;
    float count;
    float log_bf;
};

struct RnaExonInterval {
    uint32_t start;
    uint32_t end;
    float cov;
};

struct ProtBlock {
    uint32_t start;
    uint32_t end;
    int frame;          // 0, 1, or 2 in strand space
    float ll_per_codon; // per-codon alignment log-odds
};

struct ProtIntron {
    uint32_t donor;
    uint32_t acceptor;
    int phase;          // 0, 1, 2, or -1
    float log_bf;
};

struct StrandEvidence {
    std::vector<RnaJunction> rna_juncs;
    std::vector<RnaExonInterval> rna_exons; // compact 12 B/exon interval store (0 B/bp persistent!)
    std::vector<float> rna_cov;             // populated ONLY transiently inside a decode tile!
    std::vector<ProtBlock> prot_blocks;
    std::vector<ProtIntron> prot_introns;

    struct PairHash {
        size_t operator()(uint64_t k) const noexcept {
            k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
            return size_t(k ^ (k >> 33));
        }
    };
    std::unordered_map<uint64_t, float, PairHash> rna_junc_map;
    std::unordered_map<uint64_t, std::pair<int, float>, PairHash> prot_intron_map;
    std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, float>>> evid_introns_by_donor;
    std::unordered_map<uint32_t, std::vector<std::tuple<uint32_t, int, float>>> evid_introns_by_acc;

    static inline uint64_t pack_pair(uint32_t d, uint32_t a) noexcept {
        return (uint64_t(d) << 32) | uint64_t(a);
    }

    bool has_rna() const noexcept { return !rna_juncs.empty() || !rna_exons.empty() || !rna_cov.empty(); }
    bool has_prot() const noexcept { return !prot_blocks.empty() || !prot_introns.empty(); }

    void sort_intervals() {
        std::sort(rna_exons.begin(), rna_exons.end(), [](const RnaExonInterval& a, const RnaExonInterval& b) {
            return a.start < b.start;
        });
        std::sort(prot_blocks.begin(), prot_blocks.end(), [](const ProtBlock& a, const ProtBlock& b) {
            return a.start < b.start;
        });
    }

    // Index already-calibrated junctions & protein introns (NEVER overwrites globally calibrated log_bf!)
    void index_introns(size_t L) {
        rna_junc_map.clear();
        prot_intron_map.clear();
        evid_introns_by_donor.clear();
        evid_introns_by_acc.clear();

        for (const auto& j : rna_juncs) {
            uint64_t key = pack_pair(j.donor, j.acceptor);
            auto it = rna_junc_map.find(key);
            if (it == rna_junc_map.end() || j.log_bf > it->second) rna_junc_map[key] = j.log_bf;
        }
        for (const auto& pi : prot_introns) {
            uint64_t key = pack_pair(pi.donor, pi.acceptor);
            auto it = prot_intron_map.find(key);
            if (it == prot_intron_map.end() || pi.log_bf > it->second.second) prot_intron_map[key] = {pi.phase, pi.log_bf};
        }

        std::unordered_map<uint64_t, std::tuple<uint32_t, uint32_t, int, float>, PairHash> merged;
        for (const auto& [k, bf] : rna_junc_map) {
            merged[k] = {uint32_t(k >> 32), uint32_t(k & 0xffffffffULL), -1, bf};
        }
        for (const auto& [k, pf] : prot_intron_map) {
            auto it = merged.find(k);
            if (it == merged.end()) {
                merged[k] = {uint32_t(k >> 32), uint32_t(k & 0xffffffffULL), pf.first, pf.second};
            } else {
                std::get<2>(it->second) = pf.first;
                std::get<3>(it->second) += pf.second;
            }
        }
        for (const auto& [k, tup] : merged) {
            auto [d, a, ph, bf] = tup;
            if (d < L && a + 2 <= L && a > d + 10) {
                evid_introns_by_donor[d].push_back({a, bf});
                evid_introns_by_acc[a].push_back({d, ph, bf});
            }
        }
    }

    // Exact two-group Geometric-vs-Geometric log Bayes factor:
    //   H1 (true expressed junction): Geom(mean M = median library depth)
    //   H0 (depth-scaled spurious noise): Geom(mean eps * M, where eps combines baseline slippage & noncanonical noise)
    // Strictly decreasing in library depth M at fixed read count c, strictly increasing in c,
    // and converging to depth-invariant log(eps) + ((1 - eps) / eps) * (c / M) as M -> inf.
    static inline float compute_rna_log_bf(float c, float med, float eps) noexcept {
        if (std::isnan(c) || std::isnan(med) || std::isnan(eps) || !(c > 0.0f) || !(med >= 0.0f)) return 0.0f;
        if (std::isinf(c)) return (c > 0.0f && std::isfinite(med)) ? 18.0f : 0.0f;
        if (!std::isfinite(med)) return 0.0f;
        const double M = std::max(1.0, double(med));
        const double e = std::clamp(double(eps), 0.005, 0.25);
        const double llr = (double(c) + 1.0) * std::log((1.0 + e * M) / (1.0 + M)) - double(c) * std::log(e);
        return std::isfinite(llr) ? float(std::clamp(llr, 0.0, 18.0)) : 0.0f;
    }

    // Apply globally fitted depth-normalized empirical-Bayes calibration (med, eps) ONCE per genome
    void apply_global_rna_calibration(size_t L, float med, float eps) {
        if (!rna_juncs.empty()) {
            std::unordered_map<uint64_t, float, PairHash> sum_cnt;
            sum_cnt.reserve(rna_juncs.size() * 2);
            for (const auto& j : rna_juncs) {
                if (!(j.count > 0.0f)) continue;
                if (j.acceptor <= j.donor + 10 || j.acceptor + 2 > L) continue;
                sum_cnt[pack_pair(j.donor, j.acceptor)] += j.count;
            }
            rna_juncs.clear();
            rna_juncs.reserve(sum_cnt.size());
            for (const auto& [k, cnt] : sum_cnt) {
                if (!(cnt > 0.0f)) continue;
                float bf = compute_rna_log_bf(cnt, med, eps);
                if (bf > 0.0f) {
                    rna_juncs.push_back({uint32_t(k >> 32), uint32_t(k & 0xffffffffULL), cnt, bf});
                }
            }
        }
        sort_intervals();
        index_introns(L);
    }

    void calibrate_and_index(size_t L) {
        std::vector<float> cnts;
        cnts.reserve(rna_juncs.size());
        for (const auto& j : rna_juncs) if (j.count > 0.0f) cnts.push_back(j.count);
        float med = 2.0f;
        if (!cnts.empty()) {
            std::nth_element(cnts.begin(), cnts.begin() + cnts.size() / 2, cnts.end());
            med = std::max(1.0f, cnts[cnts.size() / 2]);
        }
        apply_global_rna_calibration(L, med, 0.005f);
    }

    // Rasterize RNA coverage ONLY for tile [win_lo, win_hi) -> O(W) transient RAM (0 B/bp persistent!)
    std::vector<float> rasterize_rna_cov(size_t win_lo, size_t win_hi) const {
        if (rna_exons.empty() || win_lo >= win_hi) return {};
        const size_t W = win_hi - win_lo;
        std::vector<float> cov(W, 0.0f);
        for (const auto& ex : rna_exons) {
            if (ex.start >= win_hi) break;
            if (ex.end <= win_lo) continue;
            size_t lo = std::max<size_t>(ex.start, win_lo) - win_lo;
            size_t hi = std::min<size_t>(ex.end, win_hi) - win_lo;
            for (size_t x = lo; x < hi; ++x) cov[x] += ex.cov;
        }
        return cov;
    }

    // Rasterize 3-frame protein codon log-odds ONLY for tile [win_lo, win_hi) -> O(W) transient RAM (0 B/bp persistent!)
    std::array<std::vector<float>, 3> rasterize_prot_codon_ll(size_t win_lo, size_t win_hi) const {
        std::array<std::vector<float>, 3> pll;
        if (prot_blocks.empty() || win_lo >= win_hi) return pll;
        const size_t W = win_hi - win_lo;
        for (int f = 0; f < 3; ++f) pll[f].assign(W, 0.0f);
        for (const auto& b : prot_blocks) {
            if (b.start >= win_hi) break;
            if (b.end <= win_lo) continue;
            int wf = int((b.frame - int(win_lo % 3) + 3) % 3);
            size_t s = std::max<size_t>(b.start, win_lo);
            size_t rem = (s - b.start) % 3;
            if (rem != 0) s += (3 - rem);
            size_t e = std::min<size_t>(b.end, win_hi);
            for (size_t p = s; p + 3 <= e; p += 3) {
                size_t lp = p - win_lo;
                if (b.ll_per_codon > pll[wf][lp]) pll[wf][lp] = b.ll_per_codon;
            }
        }
        return pll;
    }
};

} // namespace scansion
