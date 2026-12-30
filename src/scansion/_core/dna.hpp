#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace scansion {

// 2-bit DNA encoding: A=0, C=1, G=2, T=3, N/other=4
inline uint8_t encode_base(char c) noexcept {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': case 'U': case 'u': return 3;
        default: return 4;
    }
}

inline bool is_softmasked_base(char c) noexcept {
    return c == 'a' || c == 'c' || c == 'g' || c == 't' || c == 'u';
}

inline uint8_t comp_base(uint8_t b) noexcept {
    return (b < 4) ? static_cast<uint8_t>(3u - b) : 4u;
}

inline std::vector<uint8_t> encode_seq(const std::string& s) {
    std::vector<uint8_t> out(s.size());
    for (size_t i = 0; i < s.size(); ++i) out[i] = encode_base(s[i]);
    return out;
}

inline std::vector<uint8_t> revcomp_seq(const std::vector<uint8_t>& s) {
    const size_t n = s.size();
    std::vector<uint8_t> rc(n);
    for (size_t i = 0; i < n; ++i) rc[i] = comp_base(s[n - 1 - i]);
    return rc;
}

inline std::vector<uint8_t> slice_strand_seq(const std::vector<uint8_t>& fwd, bool is_minus, size_t lo, size_t hi) {
    const size_t L = fwd.size();
    if (lo >= hi || hi > L) return {};
    const size_t W = hi - lo;
    std::vector<uint8_t> out(W);
    if (!is_minus) {
        std::copy(fwd.begin() + lo, fwd.begin() + hi, out.begin());
    } else {
        for (size_t i = 0; i < W; ++i) out[i] = comp_base(fwd[L - 1 - (lo + i)]);
    }
    return out;
}

inline int codon_idx(const uint8_t* s, size_t pos) noexcept {
    uint8_t a = s[pos], b = s[pos + 1], c = s[pos + 2];
    if ((a | b | c) >= 4) return -1;
    return (int(a) << 4) | (int(b) << 2) | int(c);
}

// Parameterized Translation Table (Table 1/11 Standard, Table 4 Mold/Mycoplasma, Table 6 Ciliate)
struct GeneticCode {
    int table_id = 1;
    std::array<bool, 64> stop_mask{};
    int n_sense = 61;
    bool stop_taa = true;
    bool stop_tag = true;
    bool stop_tga = true;

    static GeneticCode from_table(int tid) noexcept {
        GeneticCode gc;
        gc.table_id = tid;
        gc.stop_mask.fill(false);
        if (tid == 4) {
            gc.stop_taa = true; gc.stop_tag = true; gc.stop_tga = false;
            gc.stop_mask[48] = true; gc.stop_mask[50] = true;
            gc.n_sense = 62;
        } else if (tid == 6) {
            gc.stop_taa = false; gc.stop_tag = false; gc.stop_tga = true;
            gc.stop_mask[56] = true;
            gc.n_sense = 63;
        } else {
            gc.table_id = (tid == 11) ? 11 : 1;
            gc.stop_taa = true; gc.stop_tag = true; gc.stop_tga = true;
            gc.stop_mask[48] = true; gc.stop_mask[50] = true; gc.stop_mask[56] = true;
            gc.n_sense = 61;
        }
        return gc;
    }

    inline bool is_stop_idx(int c) const noexcept {
        return (c >= 0 && c < 64) ? stop_mask[c] : false;
    }

    inline bool is_stop_bases(uint8_t a, uint8_t b, uint8_t c) const noexcept {
        if ((a | b | c) >= 4) return false;
        return stop_mask[(int(a) << 4) | (int(b) << 2) | int(c)];
    }

    inline double local_stop_prob(double g) const noexcept {
        double a = (1.0 - g) * 0.5, gg = g * 0.5;
        double ps = 0.0;
        if (stop_taa) ps += a * a * a;
        if (stop_tag) ps += a * a * gg;
        if (stop_tga) ps += a * gg * a;
        return ps;
    }
};

inline bool is_stop_idx(int c, const GeneticCode& gc) noexcept { return gc.is_stop_idx(c); }
inline bool is_stop_idx(int c) noexcept { return c == 48 || c == 50 || c == 56; }
inline bool is_stop_codon(uint8_t a, uint8_t b, uint8_t c, const GeneticCode& gc) noexcept {
    return gc.is_stop_bases(a, b, c);
}
inline bool is_stop_codon(uint8_t a, uint8_t b, uint8_t c) noexcept {
    return a == 3 && ((b == 0 && (c == 0 || c == 2)) || (b == 2 && c == 0));
}

inline bool is_atg(uint8_t a, uint8_t b, uint8_t c) noexcept { return a == 0 && b == 3 && c == 2; }
inline bool is_alt_start(uint8_t a, uint8_t b, uint8_t c) noexcept { return (a == 2 || a == 3) && b == 3 && c == 2; }

// 6 Exact Split-Codon Phase-Border States Sigma_6
static constexpr int NUM_SIGMA = 6;
inline constexpr int SIGMA_PHASE[6] = {0, 1, 1, 2, 2, 2};

inline int intron_phase_at_donor(size_t donor_pos, int exon_frame) noexcept {
    return static_cast<int>((donor_pos + 3 - static_cast<size_t>(exon_frame)) % 3);
}

inline int donor_sigma(const uint8_t* seq, size_t donor_pos, int phase) noexcept {
    if (phase == 0) return 0;
    if (phase == 1) {
        if (donor_pos < 1) return 2;
        return (seq[donor_pos - 1] == 3) ? 1 : 2;
    }
    if (donor_pos < 2) return 5;
    uint8_t b0 = seq[donor_pos - 2], b1 = seq[donor_pos - 1];
    if (b0 == 3 && b1 == 0) return 3; // TA
    if (b0 == 3 && b1 == 2) return 4; // TG
    return 5;
}

inline bool sigma_allows_acceptor(
    int sigma, const uint8_t* seq, size_t acc_exon_start, size_t L,
    const GeneticCode& gc = GeneticCode::from_table(1)
) noexcept {
    if (sigma == 0 || sigma == 2 || sigma == 5) return true;
    if (sigma == 1) {
        if (acc_exon_start + 1 >= L) return true;
        uint8_t b1 = seq[acc_exon_start], b2 = seq[acc_exon_start + 1];
        if (b1 == 0 && b2 == 0 && gc.stop_taa) return false;
        if (b1 == 0 && b2 == 2 && gc.stop_tag) return false;
        if (b1 == 2 && b2 == 0 && gc.stop_tga) return false;
        return true;
    }
    if (sigma == 3) {
        if (acc_exon_start >= L) return true;
        uint8_t b2 = seq[acc_exon_start];
        if (b2 == 0 && gc.stop_taa) return false;
        if (b2 == 2 && gc.stop_tag) return false;
        return true;
    }
    if (acc_exon_start >= L) return true;
    return !(seq[acc_exon_start] == 0 && gc.stop_tga);
}

inline int exon_frame_after_intron(size_t acc_exon_start, int intron_phase) noexcept {
    int rem = (3 - intron_phase) % 3;
    return static_cast<int>((acc_exon_start + rem) % 3);
}

// Exact Altschul-Erickson (1985) Local Dinucleotide-Preserving Eulerian Shuffle
inline std::vector<uint8_t> euler_dinuc_shuffle(
    const std::vector<uint8_t>& seq, uint64_t seed = 20261215ULL, size_t win = 2000
) {
    std::vector<uint8_t> out = seq;
    std::mt19937_64 rng(seed);
    const size_t n = seq.size();
    for (size_t base = 0; base < n; base += win) {
        size_t hi = std::min(n, base + win);
        size_t pos = base;
        while (pos < hi) {
            while (pos < hi && seq[pos] >= 4) ++pos;
            size_t seg_lo = pos;
            while (pos < hi && seq[pos] < 4) ++pos;
            size_t seg_hi = pos;
            size_t m = seg_hi - seg_lo;
            if (m <= 3) continue;

            std::array<std::vector<uint8_t>, 4> adj;
            for (int v = 0; v < 4; ++v) adj[v].reserve(m / 3 + 4);
            for (size_t i = seg_lo; i + 1 < seg_hi; ++i) adj[seq[i]].push_back(seq[i + 1]);
            const uint8_t start_v = seq[seg_lo];
            const uint8_t end_v = seq[seg_hi - 1];

            bool ok = false;
            for (int attempt = 0; attempt < 64 && !ok; ++attempt) {
                std::array<int, 4> parent = {-1, -1, -1, -1};
                bool valid = true;
                for (int v = 0; v < 4; ++v) {
                    if (v == end_v || adj[v].empty()) continue;
                    std::uniform_int_distribution<size_t> d(0, adj[v].size() - 1);
                    parent[v] = int(adj[v][d(rng)]);
                }
                for (int v = 0; v < 4 && valid; ++v) {
                    if (v == end_v || adj[v].empty()) continue;
                    int cur = v;
                    for (int steps = 0; steps < 5; ++steps) {
                        if (cur == end_v) break;
                        cur = parent[cur];
                        if (cur < 0) { valid = false; break; }
                    }
                    if (cur != end_v) valid = false;
                }
                if (!valid) continue;

                std::array<std::vector<uint8_t>, 4> edges = adj;
                for (int v = 0; v < 4; ++v) {
                    if (edges[v].empty()) continue;
                    if (v != end_v) {
                        auto it = std::find(edges[v].begin(), edges[v].end(), static_cast<uint8_t>(parent[v]));
                        if (it != edges[v].end()) {
                            std::swap(*it, edges[v].back());
                            std::shuffle(edges[v].begin(), edges[v].end() - 1, rng);
                        }
                    } else {
                        std::shuffle(edges[v].begin(), edges[v].end(), rng);
                    }
                }
                std::array<size_t, 4> head = {0, 0, 0, 0};
                uint8_t cur = start_v;
                out[seg_lo] = cur;
                size_t written = 1;
                while (head[cur] < edges[cur].size()) {
                    cur = edges[cur][head[cur]++];
                    out[seg_lo + written++] = cur;
                }
                if (written == m) ok = true;
            }
            if (!ok) std::shuffle(out.begin() + seg_lo, out.begin() + seg_hi, rng);
        }
    }
    return out;
}

inline bool codon_hits_gap(const uint8_t* seq, size_t L, size_t pos) noexcept {
    if (pos + 3 > L) return true;
    for (size_t k = 0; k < 3; ++k) {
        size_t i = pos + k;
        if (seq[i] < 4) continue;
        size_t lo = i, hi = i + 1;
        while (lo > 0 && seq[lo - 1] >= 4 && (i - lo) < 4) --lo;
        while (hi < L && seq[hi] >= 4 && (hi - lo) < 4) ++hi;
        if (hi - lo >= 4) return true;
    }
    return false;
}

} // namespace scansion
