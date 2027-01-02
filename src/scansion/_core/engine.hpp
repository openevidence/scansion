#pragma once
#ifdef _WIN32
#include <cstdio>
#include <mutex>
#else
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach/mach.h>
#endif
static_assert(sizeof(off_t) >= 8, "SCANSION requires 64-bit off_t for streaming universal bundles");
#endif
#include "dna.hpp"
#include "physics.hpp"
#include "iir_field.hpp"
#include "coding.hpp"
#include "boundary.hpp"
#include "evidence.hpp"
#include "intron_dp.hpp"
#include "fb_mea.hpp"
#include "neural_model.hpp"
#include <functional>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace scansion {

// Memory this process can still take without swapping or being killed: the system's available memory, lowered to the
// room left in every cgroup (v2 or v1) that holds the process. File cache the kernel can drop counts as room.
// 2 GiB where nothing can be read. It only sets how much work runs at once; results never depend on it.
inline size_t avail_ram_bytes([[maybe_unused]] const std::string& root_dir = "") { // root_dir: where /proc and /sys are, for tests
    constexpr size_t UNREADABLE = size_t(2) << 30;
#if defined(__linux__)
    size_t avail = std::numeric_limits<size_t>::max();
    auto read_key = [](const std::string& path, const std::string& key, size_t& out) -> bool {
        std::ifstream f(path);
        std::string k;
        while (f >> k) {
            if (key.empty()) { // the file is one number, or "max"
                if (k.empty() || k.find_first_not_of("0123456789") != std::string::npos) return false;
                out = size_t(std::strtoull(k.c_str(), nullptr, 10));
                return true;
            }
            if (k == key) return bool(f >> out);
        }
        return false;
    };
    size_t kb = 0;
    if (read_key(root_dir + "/proc/meminfo", "MemAvailable:", kb)) avail = kb * 1024;
    auto limit_by = [&](const std::string& root, std::string dir, const char* f_max, const char* f_cur, const char* k_file) {
        for (;;) { // the process's own group, then each of its parents
            const std::string d = root + dir + "/";
            size_t lim = 0, cur = 0, file = 0;
            if (read_key(d + f_max, "", lim) && read_key(d + f_cur, "", cur)) {
                read_key(d + "memory.stat", k_file, file);
                const size_t used = cur - std::min(cur, file);
                avail = std::min(avail, lim - std::min(lim, used));
            }
            if (dir.empty()) break;
            dir.resize(dir.find_last_of('/'));
        }
    };
    std::ifstream cg(root_dir + "/proc/self/cgroup");
    for (std::string ln; std::getline(cg, ln); ) { // "0::/path" (v2) or "N:memory:/path" (v1)
        const size_t c1 = ln.find(':'), c2 = (c1 == std::string::npos) ? c1 : ln.find(':', c1 + 1);
        if (c2 == std::string::npos) continue;
        const std::string ctl = ln.substr(c1 + 1, c2 - c1 - 1);
        std::string dir = ln.substr(c2 + 1);
        if (dir.empty() || dir[0] != '/' || dir == "/") dir.clear();
        if (ctl.empty()) limit_by(root_dir + "/sys/fs/cgroup", dir, "memory.max", "memory.current", "inactive_file");
        else if (ctl == "memory") limit_by(root_dir + "/sys/fs/cgroup/memory", dir, "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file");
    }
    return (avail == std::numeric_limits<size_t>::max()) ? UNREADABLE : avail;
#elif defined(__APPLE__)
    vm_statistics64_data_t vs;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    vm_size_t page = 0;
    const mach_port_t host = mach_host_self();
    if (host_page_size(host, &page) != KERN_SUCCESS ||
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vs), &n) != KERN_SUCCESS) return UNREADABLE;
    return (size_t(vs.free_count) + size_t(vs.inactive_count)) * size_t(page);
#else
    return UNREADABLE;
#endif
}

struct ContigInput {
    std::string name;
    std::vector<uint8_t> seq;
    StrandEvidence ev_plus;
    StrandEvidence ev_minus; // coordinates in reverse-complement strand space
    std::vector<uint8_t> softmask_bits = {}; // 1 bit/bp RepeatMasker/EDTA soft-mask (empty if all uppercase)
};

// How many streamed strands of >= 24 Mb decode side by side, and how many tiles each keeps resident. Resident tiles over
// all of them come to half the threads, as for the two strands of one chromosome, or to what fits in a quarter of the
// memory available, at about 48 MB a tile (524 kb plus flanks: prefix sums, events, posteriors).
struct StreamSlots { size_t strands; size_t resident; };
inline StreamSlots plan_stream_slots(size_t n_giant, size_t threads, size_t avail_bytes) {
    constexpr size_t TILE_BYTES = 48000000ULL;
    const size_t tiles = std::max<size_t>(2, std::min(threads / 2, avail_bytes / 4 / TILE_BYTES));
    const size_t strands = std::clamp<size_t>(tiles / 2, 1, std::max<size_t>(1, n_giant));
    return {strands, std::clamp<size_t>(tiles / strands, 2, 8)};
}

// Network workers: one per thread and per job, as long as their workspaces fit in a quarter of the memory available and in
// 2.2 GiB (22 workers), which cover a batch of 64 tiles in three rounds. On 60 threads, 24 to 60 workers were no faster than
// each other.
inline int plan_network_workers(size_t threads, size_t jobs, size_t avail_bytes, size_t workspace_bytes) {
    constexpr size_t MAX_BYTES = size_t(2.2 * double(1ULL << 30));
    return int(std::max<size_t>(1, std::min({threads, jobs, std::min(avail_bytes / 4, MAX_BYTES) / workspace_bytes})));
}

struct EngineConfig {
    double fdr_q = 0.05;         // Shuffled-decoy target-decoy score cutoff level
    double fwer_alpha = 0.001;   // Global out-of-fold coding compression bound
    int max_em_iters = 5;        // Self-stopping EM upper cap
    int threads = 0;
    uint64_t seed = 0; // 0 = default deterministic internal decoy shuffle seeds
    bool allow_partial = true;
    int gcode_table = 0;         // 0 = auto-detect (1/4/6), else explicit table (1, 4, 6, 11)
    std::string universal_plan_dir;   // Internal: dump canonical metadata, base sites, and Stage-3 decoy slices
    std::string universal_apply_dir;
    std::string universal_hook_dir;  // Internal: apply neural site + frame-body potentials symmetrically to contigs & decoys
    std::string neural_model_path;   // Native C++20 .smod bundle path
};

struct EngineDiagnostics {
    size_t total_bp = 0;
    double mean_gc = 0.0;
    int gc_bins = 1;
    int genetic_code = 1;
    bool splicing_enabled = false;
    bool operon_overlap_enabled = false;
    bool alt_starts_enabled = false;
    bool rbs_enabled = false;
    int em_iters_run = 0;
    double intron_median_bp = 0.0;
    double fdr_score_threshold = 0.0;
    size_t n_stage0_seeds = 0;
    size_t n_stage0_exon_seeds = 0;
    size_t n_genes_raw = 0;
    size_t n_genes_decoy = 0;
    size_t n_genes_final = 0;
    double wall_sec = 0.0;
    std::string termination_reason = "ok";
};

struct AnnotateOutput {
    std::vector<PredictedGene> genes;
    EngineDiagnostics diag;
};

// Universal Z_3 Codon-Position Asymmetry Test
struct Z3Stats {
    double chi2 = 0.0;
    double r0 = 0.5, r1 = 0.5;
    double gc0 = 0.5, gc1 = 0.5, gc2 = 0.5;
    int n_codons = 0;
};

inline Z3Stats compute_z3_stats(const uint8_t* seq, size_t s, size_t e) noexcept {
    Z3Stats st;
    int cnt[3][4] = {};
    int tot = 0;
    for (size_t p = s; p + 3 <= e; p += 3) {
        uint8_t b0 = seq[p], b1 = seq[p + 1], b2 = seq[p + 2];
        if ((b0 | b1 | b2) >= 4) continue;
        ++cnt[0][b0]; ++cnt[1][b1]; ++cnt[2][b2];
        ++tot;
    }
    st.n_codons = tot;
    if (tot < 15) return st;
    double d_tot = double(tot);
    st.r0 = double(cnt[0][0] + cnt[0][2]) / d_tot;
    st.r1 = double(cnt[1][0] + cnt[1][2]) / d_tot;
    st.gc0 = double(cnt[0][1] + cnt[0][2]) / d_tot;
    st.gc1 = double(cnt[1][1] + cnt[1][2]) / d_tot;
    st.gc2 = double(cnt[2][1] + cnt[2][2]) / d_tot;
    double chi2 = 0.0;
    for (int b = 0; b < 4; ++b) {
        double col = double(cnt[0][b] + cnt[1][b] + cnt[2][b]);
        double exp_v = col / 3.0;
        if (exp_v < 1.0) continue;
        for (int k = 0; k < 3; ++k) {
            double diff = double(cnt[k][b]) - exp_v;
            chi2 += (diff * diff) / exp_v;
        }
    }
    st.chi2 = chi2;
    return st;
}

template <typename Block, typename LenFn>
inline std::vector<Block> sample_blocks_proportional(const std::vector<Block>& avail, size_t target_bp, LenFn len_fn) {
    size_t total = 0;
    for (const auto& b : avail) total += len_fn(b);
    if (total <= target_bp || avail.empty()) return avail;
    // Size-independent systematic index sampling: selects every (1/keep_frac)-th block
    // regardless of length, preserving uniform spatial coverage without starving full blocks.
    const double keep_frac = double(target_bp) / double(total);
    std::vector<Block> picked;
    picked.reserve(size_t(double(avail.size()) * keep_frac) + 4);
    size_t prev_bucket = 0;
    for (size_t i = 0; i < avail.size(); ++i) {
        size_t cur_bucket = size_t(std::floor(double(i + 1) * keep_frac));
        if (cur_bucket > prev_bucket) {
            picked.push_back(avail[i]);
            prev_bucket = cur_bucket;
        }
    }
    if (picked.empty()) picked.push_back(avail[avail.size() / 2]);
    return picked;
}

struct SeedSegment {
    size_t contig_idx;
    bool is_minus;
    uint32_t start;
    uint32_t end;
    double weight;
    bool has_start_codon;
    bool is_internal_exon;
};

// ============================================================================
// Stage-0 Universal Seeding (Works Across All GC Regimes 25%-75% & Kingdoms!)
//   1. Joint stop-survival + Z_3 codon-asymmetry ORF seeds (works across low- and high-GC genomes)
//   2. Physics-anchored internal [AG ... GT] exon seeds (bootstraps multi-exon eukaryotes!)
//   3. Validated protein homology seed blocks when supplied.
// ============================================================================
inline std::pair<std::vector<SeedSegment>, size_t> extract_stage0_seeds(
    const std::vector<ContigInput>& contigs,
    const std::vector<LocalGCField>& gc_plus,
    const BackgroundModel& bg,
    const std::vector<std::vector<uint8_t>>& drep_plus,
    const BoundarySuite& bnd,
    size_t total_bp,
    const GeneticCode& gcode = GeneticCode::from_table(1),
    double fdr_q = 0.05,
    bool scan_exon_seeds = true
) {
    const double gumbel_logp = std::log(std::max(100.0, 6.0 * double(total_bp) / std::max(1e-4, fdr_q)));
    const size_t NC = contigs.size();

    // A. Protein blocks + joint (stop-survival + Z_3) ORF seeds — OpenMP parallel over 2*NC strands,
    //    slicing RC per 4 Mb chunk so ZERO whole-genome rc_seqs array is ever allocated!
    constexpr size_t SBLK = 4000000; // 4 Mb chunks -> 1t==Nt deterministic intra-contig scaling to 64-128 cores!
    constexpr size_t SOV  = 30000;
    struct S0Chunk { size_t ci; bool is_m; size_t core_lo; size_t core_hi; bool first_chunk; };
    std::vector<S0Chunk> s0_chunks;
    for (size_t si = 0; si < NC * 2; ++si) {
        const size_t ci = si / 2;
        const bool is_m = (si % 2 == 1);
        const size_t L = contigs[ci].seq.size();
        if (L < 90) continue;
        for (size_t core_lo = 0; core_lo < L; core_lo += SBLK) {
            s0_chunks.push_back({ci, is_m, core_lo, std::min(L, core_lo + SBLK), core_lo == 0});
        }
    }
    std::vector<std::vector<SeedSegment>> per_strand_seeds(s0_chunks.size());
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (size_t ki = 0; ki < s0_chunks.size(); ++ki) {
        const size_t ci = s0_chunks[ki].ci;
        const bool is_m = s0_chunks[ki].is_m;
        const size_t core_lo = s0_chunks[ki].core_lo;
        const size_t core_hi = s0_chunks[ki].core_hi;
        const auto& fwd = contigs[ci].seq;
        const size_t L = fwd.size();
        auto& out_s = per_strand_seeds[ki];
        const auto& ev = is_m ? contigs[ci].ev_minus : contigs[ci].ev_plus;

        if (s0_chunks[ki].first_chunk) {
            for (const auto& pb : ev.prot_blocks) {
                uint32_t s = std::min<uint32_t>(pb.start, uint32_t(L));
                uint32_t e = std::min<uint32_t>(pb.end, uint32_t(L));
                if (e >= s + 60 && pb.ll_per_codon > 0.3f) {
                    out_s.push_back({ci, is_m, s, e, 2.0, false, false});
                }
            }
        }

        {
            size_t wlo = (core_lo > SOV) ? (core_lo - SOV) : 0;
            size_t whi = std::min(L, core_hi + SOV);
            std::vector<uint8_t> seq = slice_strand_seq(fwd, is_m, wlo, whi);
            const size_t WL = seq.size();

            for (int f = 0; f < 3; ++f) {
                size_t last_stop = size_t(f);
                std::vector<size_t> starts_in_orf;
                for (size_t p = size_t(f); p + 3 <= WL; p += 3) {
                    int c = codon_idx(seq.data(), p);
                    if (c < 0) {
                        if (codon_hits_gap(seq.data(), WL, p)) {
                            last_stop = p + 3;
                            starts_in_orf.clear();
                        }
                        continue;
                    }
                    // Record ATG (14), GTG (46), and TTG (62) candidate starts!
                    if (c == 14 || c == 46 || c == 62) starts_in_orf.push_back(p);
                    if (is_stop_idx(c, gcode)) {
                        size_t orf_s = last_stop;
                        bool has_s = false;
                        if (!starts_in_orf.empty()) { orf_s = starts_in_orf.front(); has_s = true; }

                        size_t orf_len = (p > orf_s) ? (p - orf_s) : 0;
                        size_t g_mid = wlo + orf_s + orf_len / 2;
                        if (orf_len >= 240 && g_mid >= core_lo && g_mid < core_hi) {
                            size_t gc_idx = is_m ? (L - 1 - g_mid) : g_mid;
                            int g = gc_plus[ci].gc_bin[gc_idx];
                            int n_cod = int(orf_len / 3);
                            double stop_surp = double(n_cod) * (-std::log(std::clamp(bg.orf_rho[g], 0.70, 0.998)));
                            auto z3 = compute_z3_stats(seq.data(), orf_s, p);
                            bool pass_joint = (stop_surp + 0.5 * z3.chi2 >= gumbel_logp + 8.0)
                                           && (z3.r0 >= 0.50 && (z3.gc0 - z3.gc1) >= 0.02 && z3.chi2 >= 18.0);
                            if (pass_joint) {
                                float rf = AdaptiveRepeatCounter::repeat_fraction_mask_strand(
                                    drep_plus[ci], is_m, wlo + orf_s, wlo + p
                                );
                                if (rf < 0.25f) {
                                    size_t best_start = orf_s;
                                    if (starts_in_orf.size() > 1) {
                                        double best_sc = -1e9;
                                        size_t max_pos = orf_s + (orf_len * 3) / 10;
                                        for (size_t ap : starts_in_orf) {
                                            if (ap < orf_s || ap > max_pos) continue;
                                            int ac = codon_idx(seq.data(), ap);
                                            double c_bon = (ac == 14) ? 1.0 : ((ac == 46) ? 0.0 : -0.4);
                                            double rbs = double(rbs_asd_affinity(seq.data(), WL, ap));
                                            double koz = (ap >= 3 && (seq[ap - 3] == 0 || seq[ap - 3] == 2)) ? 0.8 : 0.0;
                                            double sc = rbs + koz + c_bon - 0.002 * double(ap - orf_s);
                                            if (sc > best_sc) { best_sc = sc; best_start = ap; }
                                        }
                                    }
                                    out_s.push_back({ci, is_m, uint32_t(wlo + best_start), uint32_t(wlo + p), 1.0 - double(rf), has_s, false});
                                }
                            }
                        }
                        last_stop = p + 3;
                        starts_in_orf.clear();
                    }
                }
            }
        }
    }

    std::vector<SeedSegment> seeds;
    for (auto& v : per_strand_seeds) {
        seeds.insert(seeds.end(), v.begin(), v.end());
    }

    // B. Stratified physics-anchored internal [AG ... GT] exon seeder (64 Mb spread evenly across ALL contigs!)
    if (!scan_exon_seeds) return {std::move(seeds), 0};
    constexpr size_t SCAN_BUDGET = 64000000;
    constexpr size_t EBLK = 500000;
    struct ExBlk { size_t ci, off, len; };
    std::vector<ExBlk> avail_eb;
    for (size_t ci = 0; ci < NC; ++ci) {
        size_t L = contigs[ci].seq.size();
        for (size_t off = 0; off < L; off += EBLK) {
            size_t len = std::min(EBLK, L - off);
            if (len < 500) continue;
            size_t nn = 0;
            for (size_t q = off; q < off + len; q += 64) if (contigs[ci].seq[q] < 4) ++nn;
            if (nn * 64 * 4 >= len) avail_eb.push_back({ci, off, len});
        }
    }
    std::vector<ExBlk> pick_eb = sample_blocks_proportional(avail_eb, SCAN_BUDGET, [](const ExBlk& b) { return b.len; });

    std::vector<std::vector<SeedSegment>> per_eb_seeds(pick_eb.size() * 2);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (size_t bi = 0; bi < pick_eb.size() * 2; ++bi) {
        const auto& eb = pick_eb[bi / 2];
        const bool is_m = (bi % 2 == 1);
        const size_t L = contigs[eb.ci].seq.size();
        const size_t s_lo = is_m ? (L - (eb.off + eb.len)) : eb.off;
        const size_t s_hi = is_m ? (L - eb.off) : (eb.off + eb.len);
        if (s_hi <= s_lo + 160) continue;
        std::vector<uint8_t> seq = slice_strand_seq(contigs[eb.ci].seq, is_m, s_lo, s_hi);
        const size_t WL = seq.size();
        auto& out_e = per_eb_seeds[bi];

        std::vector<size_t> strong_accs;
        for (size_t i = 50; i + 50 < WL; ++i) {
            if (seq[i] == 0 && seq[i + 1] == 2) {
                auto ap = acceptor_physics(seq.data(), WL, i);
                if (ap.yag_score > 0.0f && (ap.ppt_frac >= bnd.bg_ppt_mean + 0.08f || ap.dg_u2 <= -2.5f)) {
                    strong_accs.push_back(i);
                }
            }
        }
        size_t a_ptr = 0;
        for (size_t d = 120; d + 50 < WL; ++d) {
            if (seq[d] != 2 || seq[d + 1] != 3) continue;
            float u1_exc = u1_duplex_affinity(seq.data(), WL, d) - bnd.bg_u1_mean;
            if (u1_exc < 1.8f) continue;

            while (a_ptr < strong_accs.size() && strong_accs[a_ptr] + 600 < d) ++a_ptr;
            for (size_t j = a_ptr; j < strong_accs.size(); ++j) {
                size_t a = strong_accs[j];
                if (a + 75 > d) break;
                size_t es = a + 2, ee = d;
                size_t elen = ee - es;
                int ex_gc = 0, fl_gc = 0, fl_n = 0;
                for (size_t q = es; q < ee; ++q) if (seq[q] == 1 || seq[q] == 2) ++ex_gc;
                for (size_t q = (a > 100 ? a - 100 : 0); q < a; ++q) { if (seq[q] < 4) { ++fl_n; if (seq[q] == 1 || seq[q] == 2) ++fl_gc; } }
                for (size_t q = d + 2; q < std::min(WL, d + 102); ++q) { if (seq[q] < 4) { ++fl_n; if (seq[q] == 1 || seq[q] == 2) ++fl_gc; } }
                double ex_gcf = double(ex_gc) / double(elen);
                double fl_gcf = (fl_n > 20) ? (double(fl_gc) / double(fl_n)) : 0.5;
                if (ex_gcf < fl_gcf + 0.04) continue;

                int best_f = -1;
                double best_z = 0.0;
                for (int f = 0; f < 3; ++f) {
                    size_t fs = es + size_t(f);
                    bool has_stop = false;
                    for (size_t p = fs; p + 3 <= ee; p += 3) {
                        int c = codon_idx(seq.data(), p);
                        if (c < 0 || is_stop_idx(c, gcode)) { has_stop = true; break; }
                    }
                    if (has_stop) continue;
                    auto z3 = compute_z3_stats(seq.data(), fs, ee);
                    if (z3.n_codons >= 24 && z3.r0 >= 0.53 && (z3.r0 - z3.r1) >= 0.07 &&
                        (z3.gc0 - z3.gc1) >= 0.07 && z3.chi2 >= 18.0) {
                        bool flank_stop = false;
                        for (size_t q = (fs >= 48 ? fs - 48 : fs % 3); q + 3 <= fs; q += 3) {
                            int c = codon_idx(seq.data(), q);
                            if (c >= 0 && is_stop_idx(c, gcode)) { flank_stop = true; break; }
                        }
                        if (!flank_stop) {
                            size_t q0 = ee - ((ee - fs) % 3);
                            for (size_t q = q0; q + 3 <= std::min(WL, q0 + 48); q += 3) {
                                int c = codon_idx(seq.data(), q);
                                if (c >= 0 && is_stop_idx(c, gcode)) { flank_stop = true; break; }
                            }
                        }
                        if (flank_stop && z3.chi2 > best_z) { best_z = z3.chi2; best_f = f; }
                    }
                }
                if (best_f >= 0) {
                    float rf = AdaptiveRepeatCounter::repeat_fraction_mask_strand(
                        drep_plus[eb.ci], is_m, s_lo + es, s_lo + ee
                    );
                    if (rf < 0.25f) {
                        out_e.push_back({eb.ci, is_m, uint32_t(s_lo + es + size_t(best_f)), uint32_t(s_lo + ee), 0.85, false, true});
                        break;
                    }
                }
            }
        }
    }

    size_t n_exon_seeds = 0;
    for (auto& v : per_eb_seeds) {
        n_exon_seeds += v.size();
        seeds.insert(seeds.end(), v.begin(), v.end());
    }
    return {std::move(seeds), n_exon_seeds};
}

inline bool splice_wams_clean(const uint8_t* seq, size_t L, size_t dp, size_t ap) noexcept {
    if (dp < 3 || dp + 6 > L || ap < 20 || ap + 3 > L) return false;
    for (size_t p = dp - 3; p < dp + 6; ++p) if (seq[p] >= 4) return false;
    for (size_t p = ap - 20; p < ap + 3; ++p) if (seq[p] >= 4) return false;
    return true;
}

inline bool gene_intron_wams_clean(const std::vector<uint8_t>& fwd, bool is_minus, uint32_t e_end, uint32_t next_start) noexcept {
    const size_t L = fwd.size();
    if (e_end + 10 >= next_start || next_start > L) return false;
    if (!is_minus) {
        return splice_wams_clean(fwd.data(), L, e_end, next_start - 2);
    } else {
        // Minus strand: forward [e_end, next_start) maps to strand dp = L - next_start, ap = L - e_end - 2
        // Donor WAM [dp-3, dp+6) in minus coords = forward [next_start - 6, next_start + 3)
        // Acceptor WAM [ap-20, ap+3) in minus coords = forward [e_end - 1, e_end + 22)
        if (next_start < 6 || next_start + 3 > L || e_end < 1 || e_end + 22 > L) return false;
        for (size_t p = next_start - 6; p < next_start + 3; ++p) if (fwd[p] >= 4) return false;
        for (size_t p = e_end - 1; p < e_end + 22; ++p) if (fwd[p] >= 4) return false;
        return true;
    }
}

inline size_t acgt_coprime_step(size_t total_acgt, size_t denom, size_t floor_v = 1) {
    size_t st = std::max<size_t>(floor_v, total_acgt / std::max<size_t>(1, denom));
    if (st % 3 == 0) ++st;
    return st;
}
inline size_t count_all_acgt(const std::vector<ContigInput>& contigs) {
    size_t n = 0;
    for (const auto& c : contigs) for (uint8_t b : c.seq) if (b < 4) ++n;
    return n;
}

inline void calibrate_physics_baselines(
    const std::vector<ContigInput>& contigs,
    BoundarySuite& bnd
) {
    double u1_sum = 0.0, u1_n = 0.0;
    double ppt_sum = 0.0, ppt_n = 0.0;
    double rbs_sum = 0.0, rbs_n = 0.0;
    const size_t total_acgt_bg = count_all_acgt(contigs);
    const size_t step = std::max<size_t>(1, (total_acgt_bg * 2) / 60000);

    std::vector<std::array<uint8_t, 128>> sampled_gt, sampled_ag;
    sampled_gt.reserve(10000); sampled_ag.reserve(10000);

    for (size_t ci = 0; ci < contigs.size(); ++ci) {
        const auto& fwd = contigs[ci].seq;
        const size_t L = fwd.size();
        if (L < 128) continue;
        for (int st = 0; st < 2; ++st) {
            const bool is_m = (st == 1);
            for (size_t i = 60; i + 68 <= L; i += step) {
                uint8_t b0 = is_m ? comp_base(fwd[L - 1 - i]) : fwd[i];
                uint8_t b1 = is_m ? comp_base(fwd[L - 2 - i]) : fwd[i + 1];
                uint8_t b2 = is_m ? comp_base(fwd[L - 3 - i]) : fwd[i + 2];
                if ((b0 == 2 && b1 == 3) || (b0 == 0 && b1 == 2) || (b0 == 0 && b1 == 3 && b2 == 2)) {
                    std::array<uint8_t, 128> loc{};
                    for (size_t k = 0; k < 128; ++k) {
                        size_t pos = i - 60 + k;
                        loc[k] = is_m ? comp_base(fwd[L - 1 - pos]) : fwd[pos];
                    }
                    if (b0 == 2 && b1 == 3) {
                        u1_sum += double(u1_duplex_affinity(loc.data(), 128, 60));
                        u1_n += 1.0;
                        if (sampled_gt.size() < 12000) sampled_gt.push_back(loc);
                    } else if (b0 == 0 && b1 == 2) {
                        auto ap = acceptor_physics(loc.data(), 128, 60);
                        ppt_sum += double(ap.ppt_frac);
                        ppt_n += 1.0;
                        if (sampled_ag.size() < 12000) sampled_ag.push_back(loc);
                    } else {
                        rbs_sum += double(rbs_asd_affinity(loc.data(), 128, 60));
                        rbs_n += 1.0;
                    }
                }
            }
        }
    }
    bnd.bg_u1_mean = (u1_n >= 30.0) ? float(u1_sum / u1_n) : 2.0f;
    bnd.bg_ppt_mean = (ppt_n >= 30.0) ? float(ppt_sum / ppt_n) : 0.50f;
    bnd.bg_rbs_mean = (rbs_n >= 30.0) ? float(rbs_sum / rbs_n) : 1.5f;

    std::vector<double> don_v, acc_v;
    don_v.reserve(sampled_gt.size()); acc_v.reserve(sampled_ag.size());
    for (const auto& loc : sampled_gt) {
        don_v.push_back(std::clamp(0.85 * double(u1_duplex_affinity(loc.data(), 128, 60) - bnd.bg_u1_mean), -8.0, 8.0));
    }
    for (const auto& loc : sampled_ag) {
        auto ap = acceptor_physics(loc.data(), 128, 60);
        double raw = 4.5 * double(ap.ppt_frac - bnd.bg_ppt_mean) + 1.8 * double(ap.ppt_run)
                   + 1.0 * double(ap.yag_score) + 0.35 * std::max(0.0, double(-ap.dg_u2));
        acc_v.push_back(std::clamp(raw, -8.0, 8.0));
    }
    auto calc_logz = [](const std::vector<double>& v) -> float {
        if (v.size() < 30) return 1.0f;
        double mx = *std::max_element(v.begin(), v.end());
        double s = 0.0;
        for (double x : v) s += std::exp(x - mx);
        return float(mx + std::log(s / double(v.size())));
    };
    bnd.bg_don_phy_logz = calc_logz(don_v);
    bnd.bg_acc_phy_logz = calc_logz(acc_v);
}

// ============================================================================
// Fit WAM + 2-Fold Spatially Cross-Fitted IRLS-Logistic Boundary Calibrators
//   NOTE: In intronless mode, allow_alt_starts is ALWAYS true (empirically learned
//   ATG/GTG/TTG priors work on both SD-rich and non-SD / high-GC prokaryotes!).
// ============================================================================
inline void fit_boundary_models_from_genes(
    const std::vector<ContigInput>& contigs,
    const std::vector<PredictedGene>& genes,
    BoundarySuite& bnd,
    bool enable_splicing,
    bool fit_irls,
    const GeneticCode& gcode = GeneticCode::from_table(1),
    double ub_w_start = 0.0,
    double ub_temp_s  = 1.0,
    const std::function<bool(size_t, bool, uint32_t, float&)>* ub_find_s = nullptr,
    double ub_w_donor = 0.0,
    double ub_temp_d  = 1.0,
    const std::function<bool(size_t, bool, uint32_t, float&)>* ub_find_d = nullptr,
    double ub_w_acc   = 0.0,
    double ub_temp_a  = 1.0,
    const std::function<bool(size_t, bool, uint32_t, float&)>* ub_find_a = nullptr
) {
    float saved_u1 = bnd.bg_u1_mean, saved_ppt = bnd.bg_ppt_mean, saved_rbs = bnd.bg_rbs_mean;
    float saved_dz = bnd.bg_don_phy_logz, saved_az = bnd.bg_acc_phy_logz;
    bnd.reset();
    bnd.bg_u1_mean = saved_u1; bnd.bg_ppt_mean = saved_ppt; bnd.bg_rbs_mean = saved_rbs;
    bnd.bg_don_phy_logz = saved_dz; bnd.bg_acc_phy_logz = saved_az;

    const size_t NC = contigs.size();
    std::unordered_map<std::string, size_t> name_to_idx;
    name_to_idx.reserve(NC * 2);
    for (size_t i = 0; i < NC; ++i) name_to_idx[contigs[i].name] = i;

    struct StartEx { uint32_t sp; uint8_t sub; uint32_t ex1_end; };
    struct IntBound { uint32_t dp, ap, ex_lo, ex_hi; };
    struct PosSets {
        std::vector<StartEx> starts;
        std::vector<uint32_t> stops;
        std::vector<uint32_t> multi_stops;
        std::vector<std::pair<uint32_t, uint8_t>> donors;
        std::vector<std::pair<uint32_t, uint8_t>> accs;
        std::vector<IntBound> intron_bounds;
        std::vector<std::pair<uint32_t, uint32_t>> int_wins;
        std::vector<std::pair<uint32_t, uint32_t>> gene_wins;
    };
    std::vector<std::array<PosSets, 2>> pos_sets(NC);
    std::vector<std::vector<size_t>> genes_by_ci(NC);
    for (size_t gi = 0; gi < genes.size(); ++gi) {
        auto nit = name_to_idx.find(genes[gi].chrom);
        if (nit != name_to_idx.end()) genes_by_ci[nit->second].push_back(gi);
    }

    double cnt_atg = 2.0, cnt_gtg = 0.2, cnt_ttg = 0.1;
    double bg_atg = 1.0, bg_gtg = 1.0, bg_ttg = 1.0;
    double cnt_gt = 2.0, cnt_gc = 0.03, cnt_atac = 0.005;
    double rbs_sig_sum = 0.0, rbs_sig_sq = 0.0, rbs_sig_n = 0.0;

    // Process one contig at a time (building transient RC for minus strand only when needed -> O(max_chr) RAM!)
    for (size_t ci = 0; ci < NC; ++ci) {
        if (genes_by_ci[ci].empty()) continue;
        const size_t L = contigs[ci].seq.size();
        bool need_minus = false;
        for (size_t gi : genes_by_ci[ci]) if (genes[gi].strand == '-') { need_minus = true; break; }
        std::vector<uint8_t> rc_ci;
        if (need_minus) rc_ci = revcomp_seq(contigs[ci].seq);

        for (size_t gi : genes_by_ci[ci]) {
            const auto& g = genes[gi];
            bool is_m = (g.strand == '-');
            const auto& seq = is_m ? rc_ci : contigs[ci].seq;
            auto& ps = pos_sets[ci][is_m ? 1 : 0];

            std::vector<std::pair<uint32_t, uint32_t>> sex;
            if (!is_m) {
                sex = g.exons;
            } else {
                sex.reserve(g.exons.size());
                for (auto rit = g.exons.rbegin(); rit != g.exons.rend(); ++rit) {
                    sex.push_back({uint32_t(L - rit->second), uint32_t(L - rit->first)});
                }
            }
            if (sex.empty()) continue;

            uint32_t wlo = (sex.front().first > 1024) ? (sex.front().first - 1000) : 24;
            uint32_t whi = uint32_t(std::min<size_t>(L > 24 ? L - 24 : 0, size_t(sex.back().second) + 1000));
            if (whi > wlo + 50) ps.gene_wins.push_back({wlo, whi});

            if (!g.partial_5p && sex[0].first + 3 <= L) {
                uint32_t sp = sex[0].first;
                uint8_t b0 = seq[sp], b1 = seq[sp + 1], b2 = seq[sp + 2];
                uint8_t sub = 0;
                if (b0 == 0 && b1 == 3 && b2 == 2) { cnt_atg += 1.0; sub = 0; }
                else if (b0 == 2 && b1 == 3 && b2 == 2) { cnt_gtg += 1.0; sub = 1; }
                else if (b0 == 3 && b1 == 3 && b2 == 2) { cnt_ttg += 1.0; sub = 2; }
                ps.starts.push_back({sp, sub, sex[0].second});
                if (sub == 0 || (!enable_splicing && (sub == 1 || sub == 2))) bnd.start_wam.add(seq.data(), L, sp, 1.0, true);
                if (!enable_splicing && sp >= 36) {
                    double rx = double(rbs_positional_excess(seq.data(), L, sp));
                    rbs_sig_sum += rx; rbs_sig_sq += rx * rx; rbs_sig_n += 1.0;

                }
            }
            if (!g.partial_3p && sex.back().second >= 3) {
                uint32_t ep = sex.back().second - 3;
                ps.stops.push_back(ep);
                bnd.stop_wam.add(seq.data(), L, ep, 1.0, true);
                if (enable_splicing && sex.size() >= 2) {
                    ps.multi_stops.push_back(ep);
                    bnd.stop_utr_wam.add(seq.data(), L, ep, 1.0, true);
                }
            }
            if (enable_splicing && sex.size() >= 2) {
                for (size_t e = 0; e + 1 < sex.size(); ++e) {
                    uint32_t dp = sex[e].second;
                    uint32_t ap = (sex[e + 1].first >= 2) ? (sex[e + 1].first - 2) : 0;
                    if (dp + 2 <= L && ap + 2 <= L && ap > dp + 10 && splice_wams_clean(seq.data(), L, dp, ap)) {
                        if (ap > dp + 24) ps.int_wins.push_back({dp + 9, ap - 12});
                        uint8_t d0 = seq[dp], d1 = seq[dp + 1], a0 = seq[ap], a1 = seq[ap + 1];
                        if (d0 == 2 && d1 == 3 && a0 == 0 && a1 == 2) {
                            cnt_gt += 1.0;
                            ps.donors.push_back({dp, 0});
                            ps.accs.push_back({ap, 0});
                            ps.intron_bounds.push_back({dp, ap, sex[e].first, sex[e + 1].second});
                            bnd.donor_wam.add(seq.data(), L, dp, 1.0, true);
                            bnd.donor_m1p5.add(seq.data(), L, dp, -1, 4, 1.0, true);
                            bnd.acc_wam.add(seq.data(), L, ap, 1.0, true);
                        } else if (d0 == 2 && d1 == 1 && a0 == 0 && a1 == 2) {
                            cnt_gc += 1.0;
                            ps.donors.push_back({dp, 1});
                            ps.accs.push_back({ap, 0});
                            bnd.acc_wam.add(seq.data(), L, ap, 1.0, true);
                        } else if (d0 == 0 && d1 == 3 && a0 == 0 && a1 == 1) {
                            cnt_atac += 1.0;
                            ps.donors.push_back({dp, 2});
                            ps.accs.push_back({ap, 1});
                        }
                    }
                }
            }
        }
    }

    // Merge local gene windows for matched-isochore negative sampling
    size_t total_local_bp = 0;
    const size_t total_acgt_cal = count_all_acgt(contigs);
    for (size_t ci = 0; ci < NC; ++ci) {
        for (int st = 0; st < 2; ++st) {
            auto& gw = pos_sets[ci][st].gene_wins;
            if (gw.empty()) continue;
            std::sort(gw.begin(), gw.end());
            std::vector<std::pair<uint32_t, uint32_t>> merged;
            for (const auto& iv : gw) {
                if (!merged.empty() && iv.first <= merged.back().second) {
                    merged.back().second = std::max(merged.back().second, iv.second);
                } else merged.push_back(iv);
            }
            gw = std::move(merged);
            for (const auto& iv : gw) total_local_bp += (iv.second - iv.first);
        }
    }
    const size_t glob_step = acgt_coprime_step(total_acgt_cal * 2, 20000, 1);
    const size_t loc_step  = (total_local_bp > 0) ? acgt_coprime_step(total_local_bp, 45000, 1) : 1;

    // Sample background WAM negatives (70% matched-isochore local + 30% global) using tiny local slices (ZERO full RC!)
    for (size_t ci = 0; ci < NC; ++ci) {
        const auto& fwd = contigs[ci].seq;
        const size_t L = fwd.size();
        if (L < 64) continue;
        for (int st = 0; st < 2; ++st) {
            const bool is_m = (st == 1);
            auto add_bg_at = [&](size_t i) {
                if (i < 40 || i + 40 >= L) return;
                uint8_t b0 = is_m ? comp_base(fwd[L - 1 - i]) : fwd[i];
                uint8_t b1 = is_m ? comp_base(fwd[L - 2 - i]) : fwd[i + 1];
                uint8_t b2 = is_m ? comp_base(fwd[L - 3 - i]) : fwd[i + 2];
                bool is_st_cand = (b1 == 3 && b2 == 2 && (b0 == 0 || b0 == 2 || b0 == 3));
                bool is_sp_cand = enable_splicing && ((b0 == 2 && b1 == 3) || (b0 == 0 && b1 == 2));
                bool is_stop_c  = is_stop_codon(b0, b1, b2, gcode);
                if (!is_st_cand && !is_sp_cand && !is_stop_c) return;

                uint8_t win[80];
                for (int k = 0; k < 80; ++k) {
                    size_t p = i - 40 + size_t(k);
                    win[k] = is_m ? comp_base(fwd[L - 1 - p]) : fwd[p];
                }
                if (is_st_cand) {
                    if (b0 == 0) { bnd.start_wam.add(win, 80, 40, 1.0, false); bg_atg += 1.0; }
                    else if (b0 == 2) { if (!enable_splicing) bnd.start_wam.add(win, 80, 40, 1.0, false); bg_gtg += 1.0; }
                    else if (b0 == 3) { if (!enable_splicing) bnd.start_wam.add(win, 80, 40, 1.0, false); bg_ttg += 1.0; }
                }
                if (is_stop_c) bnd.stop_wam.add(win, 80, 40, 1.0, false);
                if (enable_splicing) {
                    if (b0 == 2 && b1 == 3) {
                        bnd.donor_wam.add(win, 80, 40, 1.0, false);
                        bnd.donor_m1p5.add(win, 80, 40, -1, 4, 1.0, false);
                    }
                    else if (b0 == 0 && b1 == 2) bnd.acc_wam.add(win, 80, 40, 1.0, false);
                }
            };
            for (const auto& [wlo, whi] : pos_sets[ci][st].gene_wins) {
                for (size_t i = std::max<size_t>(40, wlo); i + 40 < whi && i + 40 < L; i += loc_step) add_bg_at(i);
            }
            for (size_t i = 40; i + 40 < L; i += glob_step) add_bg_at(i);
        }
    }
    bnd.donor_wam.finalize();
    bnd.donor_m1p5.finalize();
    bnd.acc_wam.finalize();
    bnd.start_wam.finalize();
    if (enable_splicing) {
        size_t tot_int_bp = 0;
        for (size_t ci = 0; ci < NC; ++ci)
            for (int st = 0; st < 2; ++st)
                for (const auto& [ilo, ihi] : pos_sets[ci][st].int_wins)
                    if (ihi > ilo) tot_int_bp += (ihi - ilo);
        const size_t int_bg_step = (tot_int_bp > 0) ? std::max<size_t>(1, tot_int_bp / 120000) : 3;
        for (size_t ci = 0; ci < NC; ++ci) {
            const auto& fwd = contigs[ci].seq;
            const size_t L = fwd.size();
            if (L < 80) continue;
            for (int st = 0; st < 2; ++st) {
                const bool is_m = (st == 1);
                for (const auto& [ilo, ihi] : pos_sets[ci][st].int_wins) {
                    for (size_t i = std::max<size_t>(12, ilo); i + 36 < L && i + 3 <= ihi; i += int_bg_step) {
                        uint8_t b0 = is_m ? comp_base(fwd[L - 1 - i]) : fwd[i];
                        uint8_t b1 = is_m ? comp_base(fwd[L - 2 - i]) : fwd[i + 1];
                        uint8_t b2 = is_m ? comp_base(fwd[L - 3 - i]) : fwd[i + 2];
                        if (is_stop_codon(b0, b1, b2, gcode)) {
                            uint8_t w42[42];
                            for (int k = 0; k < 42; ++k) {
                                size_t q = i - 9 + size_t(k);
                                w42[k] = is_m ? comp_base(fwd[L - 1 - q]) : fwd[q];
                            }
                            bnd.stop_utr_wam.add(w42, 42, 9, 1.0, false);
                        }
                    }
                }
            }
        }
    }
    bnd.stop_wam.finalize();
    bnd.stop_utr_wam.finalize();

    // Empirical Shine-Dalgarno RBS test
    double rbs_mean = (rbs_sig_n >= 15.0) ? (rbs_sig_sum / rbs_sig_n) : 0.0;
    double rbs_sd = (rbs_sig_n >= 15.0) ? std::sqrt(std::max(0.25, rbs_sig_sq / rbs_sig_n - rbs_mean * rbs_mean)) : 1.0;
    double rbs_z = (rbs_sig_n >= 15.0) ? (rbs_mean / (rbs_sd / std::sqrt(rbs_sig_n))) : 0.0;
    bnd.use_rbs = (!enable_splicing && rbs_mean > 0.15 && rbs_z >= 4.0);

    bnd.allow_alt_starts = !enable_splicing;

    // Exact Bayesian start-codon log-odds: log(P(c | start) / P_0(c | background))
    double tot_s = cnt_atg + cnt_gtg + cnt_ttg;
    double bg_s = bg_atg + bg_gtg + bg_ttg;
    double llr_atg = std::log((cnt_atg / tot_s) / std::max(1e-4, bg_atg / bg_s));
    double llr_gtg = std::log(std::max(1e-4, cnt_gtg / tot_s) / std::max(1e-4, bg_gtg / bg_s));
    double llr_ttg = std::log(std::max(1e-4, cnt_ttg / tot_s) / std::max(1e-4, bg_ttg / bg_s));
    bnd.log_prior_atg = float(std::log(cnt_atg / tot_s));
    bnd.log_prior_gtg = float(std::clamp(bnd.log_prior_atg + (llr_gtg - llr_atg), -5.0, -0.5));
    bnd.log_prior_ttg = float(std::clamp(bnd.log_prior_atg + (llr_ttg - llr_atg), -5.5, -1.0));

    double tot_d = cnt_gt + cnt_gc + cnt_atac;
    bnd.log_prior_gt = float(std::log(cnt_gt / tot_d));
    bnd.log_prior_gc = float(std::clamp(std::log(std::max(1e-4, cnt_gc / tot_d)), -5.8, -2.5));
    bnd.log_prior_atac = float(std::clamp(std::log(std::max(1e-5, cnt_atac / tot_d)), -8.0, -4.0));

    if (!fit_irls) return;

    // 2-Fold Spatially Cross-Fitted IRLS-Logistic Boundary Calibrators
    // (processes one contig at a time so ZERO full-genome RC or RNA array is ever kept!)
    constexpr size_t MAX_POS_CAL = 5000;
    constexpr size_t MAX_NEG_CAL = 30000;

    auto build_and_fit = [&](int mode) {
        const int win_len = (mode == 0) ? 9 : (mode == 1 ? 23 : 42);
        const int anchor  = (mode == 0) ? 3 : (mode == 1 ? 20 : 36);
        WAM wam_oof[2];
        wam_oof[0].init(win_len, anchor);
        wam_oof[1].init(win_len, anchor);
        PairTable16 pair_oof[2];
        if (mode == 0) { pair_oof[0].init(); pair_oof[1].init(); }

        size_t tot_pos = 0;
        for (size_t ci = 0; ci < NC; ++ci) {
            for (int st = 0; st < 2; ++st) {
                const auto& ps = pos_sets[ci][st];
                tot_pos += (mode == 0) ? ps.donors.size() : (mode == 1 ? ps.accs.size() : ps.starts.size());
            }
        }
        if (tot_pos < 40) return;

        size_t pos_stride = std::max<size_t>(1, tot_pos / MAX_POS_CAL);
        if (pos_stride % 3 == 0) ++pos_stride;
        const size_t neg_glob_step = acgt_coprime_step(total_acgt_cal * 2, MAX_NEG_CAL * 4 + 1, 13);
        const size_t neg_loc_step  = (total_local_bp > 0) ? acgt_coprime_step(total_local_bp, MAX_NEG_CAL * 10 + 1, 4) : 13;

        // Pass 1: Build out-of-fold WAMs per contig using tiny 48-bp slices (0 RAM!)
        for (size_t ci = 0; ci < NC; ++ci) {
            const auto& fwd = contigs[ci].seq;
            const size_t L = fwd.size();
            if (L < 64) continue;
            const size_t mid = L / 2;
            const size_t buf = std::min<size_t>(18000, L / 10);
            for (int st = 0; st < 2; ++st) {
                const bool is_m = (st == 1);
                const auto& ps = pos_sets[ci][st];
                auto add_pos = [&](size_t p, bool is_pos) {
                    if (p < 40 || p + 40 >= L) return;
                    uint8_t win[80];
                    for (int k = 0; k < 80; ++k) {
                        size_t q = p - 40 + size_t(k);
                        win[k] = is_m ? comp_base(fwd[L - 1 - q]) : fwd[q];
                    }
                    if (p + buf < mid)      { wam_oof[0].add(win, 80, 40, 1.0, is_pos); if (mode == 0) pair_oof[0].add(win, 80, 40, -1, 4, 1.0, is_pos); }
                    else if (p > mid + buf) { wam_oof[1].add(win, 80, 40, 1.0, is_pos); if (mode == 0) pair_oof[1].add(win, 80, 40, -1, 4, 1.0, is_pos); }
                };
                if (mode == 2) {
                    for (const auto& se : ps.starts) {
                        if (se.sub != 0 && enable_splicing) continue;
                        add_pos(se.sp, true);
                    }
                } else {
                    const auto& plist = (mode == 0) ? ps.donors : ps.accs;
                    for (const auto& [p, sub] : plist) {
                        if (sub != 0) continue;
                        add_pos(p, true);
                    }
                }
                auto check_bg = [&](size_t i) {
                    if (i < 40 || i + 40 >= L) return;
                    uint8_t b0 = is_m ? comp_base(fwd[L - 1 - i]) : fwd[i];
                    uint8_t b1 = is_m ? comp_base(fwd[L - 2 - i]) : fwd[i + 1];
                    uint8_t b2 = is_m ? comp_base(fwd[L - 3 - i]) : fwd[i + 2];
                    bool match = (mode == 0 && b0 == 2 && b1 == 3)
                              || (mode == 1 && b0 == 0 && b1 == 2)
                              || (mode == 2 && b1 == 3 && b2 == 2 && (b0 == 0 || (!enable_splicing && (b0 == 2 || b0 == 3))));
                    if (match) add_pos(i, false);
                };
                for (const auto& [wlo, whi] : ps.gene_wins) {
                    for (size_t i = std::max<size_t>(40, wlo); i + 40 < whi && i + 40 < L; i += loc_step) check_bg(i);
                }
                for (size_t i = 40; i + 40 < L; i += glob_step) check_bg(i);
            }
        }
        wam_oof[0].finalize();
        wam_oof[1].finalize();
        if (mode == 0) { pair_oof[0].finalize(); pair_oof[1].finalize(); }

        const int F_DIM = (mode == 0) ? BoundarySuite::DON_RAW_DIM : (mode == 1 ? BoundarySuite::ACC_RAW_DIM : BoundarySuite::STA_RAW_DIM);
        std::vector<float> X_flat, y_f, sw_f;
        X_flat.reserve((MAX_POS_CAL + MAX_NEG_CAL) * F_DIM);
        y_f.reserve(MAX_POS_CAL + MAX_NEG_CAL);
        sw_f.reserve(MAX_POS_CAL + MAX_NEG_CAL);

        // Pass 2: Extract IIR + physics features one contig at a time (transient RC + rasterized RNA freed immediately!)
        for (size_t ci = 0; ci < NC; ++ci) {
            const size_t L = contigs[ci].seq.size();
            if (L < 64) continue;
            const size_t mid = L / 2;
            const size_t buf = std::min<size_t>(18000, L / 10);
            bool has_any_pos = false;
            for (int st = 0; st < 2; ++st) {
                const auto& ps = pos_sets[ci][st];
                const bool ne = (mode == 0) ? !ps.donors.empty() : (mode == 1 ? !ps.accs.empty() : !ps.starts.empty());
                if (ne) has_any_pos = true;
            }
            if (!has_any_pos) continue;

            for (int st = 0; st < 2; ++st) {
                const bool is_m = (st == 1);
                const auto& ps = pos_sets[ci][st];
                const size_t pl_sz = (mode == 0) ? ps.donors.size() : (mode == 1 ? ps.accs.size() : ps.starts.size());
                if (pl_sz == 0 && ps.gene_wins.empty()) continue;

                std::vector<uint8_t> rc_tmp;
                const std::vector<uint8_t>& seq = is_m ? (rc_tmp = revcomp_seq(contigs[ci].seq)) : contigs[ci].seq;
                const auto& ev = is_m ? contigs[ci].ev_minus : contigs[ci].ev_plus;

                std::vector<uint8_t> pos_set(L, 0);
                std::vector<std::pair<uint32_t, uint8_t>> cand;
                for (size_t idx = 0; idx < pl_sz; ++idx) {
                    const uint32_t p = (mode == 2) ? ps.starts[idx].sp : ((mode == 0) ? ps.donors[idx].first : ps.accs[idx].first);
                    const uint8_t sub = (mode == 2) ? ps.starts[idx].sub : ((mode == 0) ? ps.donors[idx].second : ps.accs[idx].second);
                    if (p < L) pos_set[p] = 1;
                    const bool ok_sub = (mode == 2) ? (sub == 0 || !enable_splicing) : (sub == 0);
                    if (ok_sub && idx % pos_stride == 0) {
                        if (p >= 40 && p + 40 < L && (p + buf < mid || p > mid + buf)) {
                            cand.push_back({p, 1});
                        }
                    }
                }
                auto push_neg = [&](size_t i) {
                    if (pos_set[i]) return;
                    if (i + buf >= mid && i <= mid + buf) return;
                    uint8_t b0 = seq[i], b1 = seq[i + 1], b2 = seq[i + 2];
                    bool match = (mode == 0 && b0 == 2 && b1 == 3)
                              || (mode == 1 && b0 == 0 && b1 == 2)
                              || (mode == 2 && b1 == 3 && b2 == 2 && (b0 == 0 || (!enable_splicing && (b0 == 2 || b0 == 3))));
                    if (match) { pos_set[i] = 1; cand.push_back({uint32_t(i), 0}); }
                };
                for (const auto& [wlo, whi] : ps.gene_wins) {
                    for (size_t i = std::max<size_t>(40, wlo); i + 40 < whi && i + 40 < L; i += neg_loc_step) push_neg(i);
                }
                for (size_t i = 40; i + 40 < L; i += neg_glob_step) push_neg(i);
                // Competing in-ORF starts are fitted separately via factored Plackett-Luce (start_choice)
                // so start_cal retains its exact random-background Kraft normalization.
                if (cand.empty()) continue;

                std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                std::vector<uint32_t> pos_vec(cand.size());
                for (size_t k = 0; k < cand.size(); ++k) pos_vec[k] = cand[k].first;

                (void)ev;
                // Keep boundary-calibrator IIR DNA-only for exact target-decoy exchangeability
                // (shuffled decoys carry zero RNA coverage); RNA enters via calibrated splice junctions.
                std::vector<float> rcov_tmp;
                const std::vector<float>* rcov = rcov_tmp.empty() ? nullptr : &rcov_tmp;
                auto iir = compute_tiled_iir_at_events(seq, pos_vec, rcov);

                for (size_t k = 0; k < cand.size(); ++k) {
                    uint32_t p = cand[k].first;
                    const WAM& w_use = (p < mid) ? wam_oof[1] : wam_oof[0];
                    float wv = (mode == 0) ? w_use.score(seq.data(), L, p, 3, 4)
                             : (mode == 1 ? w_use.score(seq.data(), L, p, 20, 21)
                                          : w_use.score(seq.data(), L, p, 36, 37, 38));
                    std::vector<float> row(F_DIM, 0.0f);
                    const float* ir = &iir[k * IIR_FEAT_DIM];
                    if (mode == 0) {
                        const PairTable16& p_use = (p < mid) ? pair_oof[1] : pair_oof[0];
                        float pv = p_use.score(seq.data(), L, p, -1, 4);
                        bnd.donor_features(seq.data(), L, p, wv, pv, ir, row.data());
                    }
                    else if (mode == 1) bnd.acc_features(seq.data(), L, p, wv, ir, row.data());
                    else {
                        uint16_t nup = 0;
                        bool allow_alt = !enable_splicing;
                        for (size_t q = p; q >= 3 && p - q < 3000; q -= 3) {
                            size_t r = q - 3;
                            int c = codon_idx(seq.data(), r);
                            if (c < 0) { if (codon_hits_gap(seq.data(), L, r)) break; continue; }
                            if (is_stop_idx(c, gcode)) break;
                            if (c == 14 || (allow_alt && (c == 46 || c == 62))) {
                                if (++nup >= 255) break;
                            }
                        }
                        bnd.start_features(seq.data(), L, p, wv, std::log1p(float(nup)), ir, row.data());
                    }
                    X_flat.insert(X_flat.end(), row.begin(), row.end());
                    y_f.push_back(float(cand[k].second));
                    sw_f.push_back(1.0f);
                }
            }
        }

        const int iir_off = (mode == 0) ? 3 : (mode == 1 ? 6 : 5);
        std::vector<double> lam(F_DIM + 1, 30.0);
        std::vector<double> pmean(F_DIM + 1, 0.0);
        lam[0] = 1e-4;
        for (int j = 0; j < iir_off; ++j) lam[1 + j] = 4.0;
        pmean[1] = 0.85;
        pmean[2] = 0.35;
        for (int s = 0; s < IIR_SCALES; ++s) {
            double scale_lam = (s < 3) ? 30.0 : (s < 5 ? 80.0 : 250.0);
            for (int c = 0; c < IIR_CH; ++c) lam[1 + iir_off + s * IIR_CH + c] = scale_lam;
        }
        if (mode == 0) {
            bnd.donor_cal.fit(F_DIM, X_flat, y_f, sw_f, lam, pmean, 10.0f);
            if (bnd.donor_cal.fitted && ub_find_d != nullptr) {
                std::vector<std::array<float, DonorChoiceModel::PL_DIM>> pl_X, bg_pl_X;
                std::vector<double> pl_off;
                std::vector<size_t> grp_s, grp_m, grp_w;
                const float zero_iir[IIR_FEAT_DIM] = {};
                size_t n_neg_tot = 0;
                for (float yv : y_f) if (yv <= 0.5f) ++n_neg_tot;
                const size_t bg_stride = std::max<size_t>(1, n_neg_tot / 20000);
                size_t neg_seen = 0;
                for (size_t i = 0; i < y_f.size() && bg_pl_X.size() < 20000; ++i) {
                    if (y_f[i] > 0.5f) continue;
                    if (neg_seen++ % bg_stride == 0) {
                        std::array<float, DonorChoiceModel::PL_DIM> bx{};
                        for (int j = 0; j < DonorChoiceModel::PL_DIM; ++j) bx[j] = X_flat[i * F_DIM + j];
                        bg_pl_X.push_back(bx);
                    }
                }
                for (size_t ci = 0; ci < NC; ++ci) {
                    const size_t L = contigs[ci].seq.size();
                    if (L < 96) continue;
                    const size_t mid = L / 2;
                    for (int st = 0; st < 2; ++st) {
                        const bool is_m = (st == 1);
                        const auto& ib_list = pos_sets[ci][st].intron_bounds;
                        if (ib_list.empty()) continue;
                        std::vector<uint8_t> rc_tmp;
                        const std::vector<uint8_t>& seq = is_m ? (rc_tmp = revcomp_seq(contigs[ci].seq)) : contigs[ci].seq;
                        for (size_t idx = 0; idx < ib_list.size(); idx += pos_stride) {
                            const auto& ib = ib_list[idx];
                            if (ib.dp < 40 || ib.dp + 40 >= L) continue;
                            const size_t glo = std::max<size_t>({40, size_t(ib.ex_lo) + 6, (ib.dp > 42) ? (size_t(ib.dp) - 42) : 40});
                            const size_t ghi = std::min<size_t>({L - 40, (ib.ap > 12) ? (size_t(ib.ap) - 12) : 0, size_t(ib.dp) + 42});
                            if (ghi <= glo || ib.dp < glo || ib.dp > ghi) continue;
                            std::vector<size_t> grp;
                            size_t win_k = size_t(-1);
                            for (size_t q = glo; q <= ghi; ++q) {
                                if (q == size_t(ib.dp) || (seq[q] == 2 && seq[q + 1] == 3)) {
                                    if (q == size_t(ib.dp)) win_k = grp.size();
                                    grp.push_back(q);
                                }
                            }
                            if (grp.size() < 2 || win_k == size_t(-1)) continue;
                            grp_s.push_back(pl_X.size()); grp_m.push_back(grp.size()); grp_w.push_back(win_k);
                            const WAM& wu = (ib.dp < mid) ? wam_oof[1] : wam_oof[0];
                            const PairTable16& pu = (ib.dp < mid) ? pair_oof[1] : pair_oof[0];
                            for (size_t cp : grp) {
                                float wv = wu.score(seq.data(), L, cp, 3, 4);
                                float pv = pu.score(seq.data(), L, cp, -1, 4);
                                float feat[BoundarySuite::DON_RAW_DIM];
                                bnd.donor_features(seq.data(), L, cp, wv, pv, zero_iir, feat);
                                pl_X.push_back({feat[0], feat[1], feat[2]});
                                const double base_llr = double(bnd.donor_cal.score_llr(feat));
                                float nv_d = 0.0f;
                                if (ub_w_donor > 0.0 && ub_find_d != nullptr && (*ub_find_d)(ci, is_m, uint32_t(cp), nv_d)) {
                                    pl_off.push_back(ub_temp_d * ((1.0 - ub_w_donor) * base_llr + ub_w_donor * double(nv_d)));
                                } else {
                                    pl_off.push_back(base_llr);
                                }
                            }
                        }
                    }
                }
                const double sc_d = (ub_w_donor > 0.0 && ub_find_d != nullptr) ? (ub_temp_d * (1.0 - ub_w_donor)) : 1.0;
                if (grp_s.size() >= 60) bnd.donor_choice.fit(pl_X, pl_off, grp_s, grp_m, grp_w, bg_pl_X, 60.0, sc_d, true);
            }
        } else if (mode == 1) {
            bnd.acc_cal.fit(F_DIM, X_flat, y_f, sw_f, lam, pmean, 10.0f);
            if (bnd.acc_cal.fitted && ub_find_a != nullptr) {
                std::vector<std::array<float, AccChoiceModel::PL_DIM>> pl_X, bg_pl_X;
                std::vector<double> pl_off;
                std::vector<size_t> grp_s, grp_m, grp_w;
                const float zero_iir[IIR_FEAT_DIM] = {};
                for (size_t ci = 0; ci < NC && bg_pl_X.size() < 20000; ++ci) {
                    const size_t L = contigs[ci].seq.size();
                    if (L < 96) continue;
                    const size_t mid = L / 2;
                    for (int st = 0; st < 2 && bg_pl_X.size() < 20000; ++st) {
                        const bool is_m = (st == 1);
                        std::vector<uint8_t> rc_tmp;
                        const std::vector<uint8_t>& seq = is_m ? (rc_tmp = revcomp_seq(contigs[ci].seq)) : contigs[ci].seq;
                        for (size_t i = 40; i + 40 < L && bg_pl_X.size() < 20000; i += neg_glob_step) {
                            if (seq[i] == 0 && seq[i + 1] == 2) {
                                const WAM& wu = (i < mid) ? wam_oof[1] : wam_oof[0];
                                float wv = wu.score(seq.data(), L, i, 20, 21);
                                float feat[BoundarySuite::ACC_RAW_DIM];
                                bnd.acc_features(seq.data(), L, i, wv, zero_iir, feat);
                                int n_up_ag = 0;
                                for (size_t q = i - 30; q + 3 <= i; ++q) if (seq[q] == 0 && seq[q + 1] == 2) ++n_up_ag;
                                bg_pl_X.push_back({feat[0], feat[1], feat[2], feat[3], feat[4], feat[5], std::log1p(float(n_up_ag))});
                            }
                        }
                    }
                }
                for (size_t ci = 0; ci < NC; ++ci) {
                    const size_t L = contigs[ci].seq.size();
                    if (L < 96) continue;
                    const size_t mid = L / 2;
                    for (int st = 0; st < 2; ++st) {
                        const bool is_m = (st == 1);
                        const auto& ib_list = pos_sets[ci][st].intron_bounds;
                        if (ib_list.empty()) continue;
                        std::vector<uint8_t> rc_tmp;
                        const std::vector<uint8_t>& seq = is_m ? (rc_tmp = revcomp_seq(contigs[ci].seq)) : contigs[ci].seq;
                        for (size_t idx = 0; idx < ib_list.size(); idx += pos_stride) {
                            const auto& ib = ib_list[idx];
                            if (ib.ap < 40 || ib.ap + 40 >= L) continue;
                            const size_t glo = std::max<size_t>({40, size_t(ib.dp) + 12, (ib.ap > 42) ? (size_t(ib.ap) - 42) : 40});
                            const size_t ghi = std::min<size_t>({L - 40, (ib.ex_hi > 8) ? (size_t(ib.ex_hi) - 8) : 0, size_t(ib.ap) + 42});
                            if (ghi <= glo || ib.ap < glo || ib.ap > ghi) continue;
                            std::vector<size_t> grp;
                            size_t win_k = size_t(-1);
                            for (size_t q = glo; q <= ghi; ++q) {
                                if (q == size_t(ib.ap) || (seq[q] == 0 && seq[q + 1] == 2)) {
                                    if (q == size_t(ib.ap)) win_k = grp.size();
                                    grp.push_back(q);
                                }
                            }
                            if (grp.size() < 2 || win_k == size_t(-1)) continue;
                            grp_s.push_back(pl_X.size()); grp_m.push_back(grp.size()); grp_w.push_back(win_k);
                            const WAM& wu = (ib.ap < mid) ? wam_oof[1] : wam_oof[0];
                            for (size_t cp : grp) {
                                float wv = wu.score(seq.data(), L, cp, 20, 21);
                                float feat[BoundarySuite::ACC_RAW_DIM];
                                bnd.acc_features(seq.data(), L, cp, wv, zero_iir, feat);
                                int n_up_ag = 0;
                                for (size_t q = (cp >= 30 ? cp - 30 : 0); q + 3 <= cp; ++q) {
                                    if (seq[q] == 0 && seq[q + 1] == 2) ++n_up_ag;
                                }
                                pl_X.push_back({feat[0], feat[1], feat[2], feat[3], feat[4], feat[5], std::log1p(float(n_up_ag))});
                                const double base_llr = double(bnd.acc_cal.score_llr(feat));
                                float nv_a = 0.0f;
                                if (ub_w_acc > 0.0 && ub_find_a != nullptr && (*ub_find_a)(ci, is_m, uint32_t(cp), nv_a)) {
                                    pl_off.push_back(ub_temp_a * ((1.0 - ub_w_acc) * base_llr + ub_w_acc * double(nv_a)));
                                } else {
                                    pl_off.push_back(base_llr);
                                }
                            }
                        }
                    }
                }
                const double sc_a = (ub_w_acc > 0.0 && ub_find_a != nullptr) ? (ub_temp_a * (1.0 - ub_w_acc)) : 1.0;
                if (grp_s.size() >= 60) bnd.acc_choice.fit(pl_X, pl_off, grp_s, grp_m, grp_w, bg_pl_X, 60.0, sc_a, true);
            }
        } else {
            bnd.start_cal.fit(F_DIM, X_flat, y_f, sw_f, lam, pmean, 9.5f);
            // Fit factored conditional Plackett-Luce StartChoiceModel over competing in-ORF starts C_g (+-600 bp)
            // using local-feature start_cal + class_prior as offset (macro-IIR omitted, cancels inside C_g).
            if (bnd.start_cal.fitted) {
                std::vector<std::array<float, StartChoiceModel::PL_DIM>> pl_X, bg_pl_X;
                std::vector<double> pl_off;
                std::vector<size_t> grp_s, grp_m, grp_w;
                const bool allow_alt = !enable_splicing;
                const float zero_iir[IIR_FEAT_DIM] = {};
                // Collect evenly strided background local features across all contigs for Kraft centering
                size_t n_neg_tot = 0;
                for (float yv : y_f) if (yv <= 0.5f) ++n_neg_tot;
                size_t bg_stride = std::max<size_t>(1, n_neg_tot / 20000);
                size_t neg_seen = 0;
                for (size_t i = 0; i < y_f.size() && bg_pl_X.size() < 20000; ++i) {
                    if (y_f[i] > 0.5f) continue;
                    if (neg_seen++ % bg_stride != 0) continue;
                    std::array<float, StartChoiceModel::PL_DIM> lx{};
                    for (int j = 0; j < StartChoiceModel::PL_DIM; ++j) lx[j] = X_flat[i * F_DIM + j];
                    bg_pl_X.push_back(lx);
                }
                for (size_t ci = 0; ci < NC; ++ci) {
                    const size_t L = contigs[ci].seq.size();
                    if (L < 90) continue;
                    const size_t mid = L / 2;
                    for (int st = 0; st < 2; ++st) {
                        const auto& plist = pos_sets[ci][st].starts;
                        if (plist.empty()) continue;
                        const bool is_m = (st == 1);
                        std::vector<uint8_t> rc_tmp;
                        const auto& seq = is_m ? (rc_tmp = revcomp_seq(contigs[ci].seq)) : contigs[ci].seq;
                        for (size_t idx = 0; idx < plist.size(); idx += pos_stride) {
                            size_t sp = plist[idx].sp;
                            size_t ex1_end = std::min<size_t>(L, size_t(plist[idx].ex1_end));
                            if (sp < 40 || sp + 40 >= L || ex1_end <= sp + 3) continue;
                            std::vector<std::pair<size_t, uint8_t>> grp;
                            for (size_t q = sp; q >= 43 && sp - q < 600; q -= 3) {
                                size_t r = q - 3;
                                int c = codon_idx(seq.data(), r);
                                if (c < 0) { if (codon_hits_gap(seq.data(), L, r)) break; continue; }
                                if (is_stop_idx(c, gcode)) break;
                                if (c == 14 || (allow_alt && (c == 46 || c == 62))) {
                                    grp.push_back({r, uint8_t(c == 14 ? 0 : (c == 46 ? 1 : 2))});
                                }
                            }
                            std::reverse(grp.begin(), grp.end());
                            size_t win_k = grp.size();
                            grp.push_back({sp, plist[idx].sub});
                            for (size_t r = sp + 3; r + 15 <= ex1_end && r + 40 < L && r - sp <= 600; r += 3) {
                                int c = codon_idx(seq.data(), r);
                                if (c < 0) { if (codon_hits_gap(seq.data(), L, r)) break; continue; }
                                if (is_stop_idx(c, gcode)) break;
                                if (c == 14 || (allow_alt && (c == 46 || c == 62))) {
                                    grp.push_back({r, uint8_t(c == 14 ? 0 : (c == 46 ? 1 : 2))});
                                }
                            }
                            if (grp.size() < 2) continue;
                            grp_s.push_back(pl_X.size());
                            grp_m.push_back(grp.size());
                            grp_w.push_back(win_k);
                            const WAM& w_use = (sp < mid) ? wam_oof[1] : wam_oof[0];
                            // Count starts further upstream of grp[0]
                            uint16_t base_up = 0;
                            for (size_t q = grp[0].first; q >= 3 && grp[0].first - q < 3000; q -= 3) {
                                size_t r = q - 3;
                                int c = codon_idx(seq.data(), r);
                                if (c < 0) { if (codon_hits_gap(seq.data(), L, r)) break; continue; }
                                if (is_stop_idx(c, gcode)) break;
                                if (c == 14 || (allow_alt && (c == 46 || c == 62))) if (++base_up >= 255) break;
                            }
                            for (size_t k = 0; k < grp.size(); ++k) {
                                size_t cp = grp[k].first;
                                uint8_t csub = grp[k].second;
                                float wv = w_use.score(seq.data(), L, cp, 36, 37, 38);
                                float feat[BoundarySuite::STA_RAW_DIM];
                                uint8_t nup = uint8_t(std::min<size_t>(255, size_t(base_up) + k));
                                bnd.start_features(seq.data(), L, cp, wv, std::log1p(float(nup)), zero_iir, feat);
                                std::array<float, StartChoiceModel::PL_DIM> lx{};
                                for (int j = 0; j < StartChoiceModel::PL_DIM; ++j) lx[j] = feat[j];
                                pl_X.push_back(lx);
                                float cp_prior = (csub == 0) ? bnd.log_prior_atg : (csub == 1 ? bnd.log_prior_gtg : bnd.log_prior_ttg);
                                const double base_llr = double(bnd.start_cal.score_llr(feat));
                                float nv_s = 0.0f;
                                if (ub_w_start > 0.0 && ub_find_s != nullptr && (*ub_find_s)(ci, is_m, uint32_t(cp), nv_s)) {
                                    pl_off.push_back(double(cp_prior) + ub_temp_s * ((1.0 - ub_w_start) * base_llr + ub_w_start * double(nv_s)));
                                } else {
                                    pl_off.push_back(double(cp_prior) + base_llr);
                                }
                            }
                        }
                    }
                }
                const double sc_scale = (ub_w_start > 0.0 && ub_find_s != nullptr) ? (ub_temp_s * (1.0 - ub_w_start)) : 1.0;
                bnd.start_choice.fit(pl_X, pl_off, grp_s, grp_m, grp_w, bg_pl_X, 40.0, sc_scale);
            }
        }
    };

    if (enable_splicing) { build_and_fit(0); build_and_fit(1); }
    build_and_fit(2);
    if (enable_splicing) {
        size_t tot_ms = 0, tot_ibp = 0;
        for (size_t ci = 0; ci < NC; ++ci) {
            for (int st = 0; st < 2; ++st) {
                tot_ms += pos_sets[ci][st].multi_stops.size();
                for (const auto& [ilo, ihi] : pos_sets[ci][st].int_wins)
                    if (ihi > ilo) tot_ibp += (ihi - ilo);
            }
        }
        if (tot_ms >= 60 && tot_ibp >= 6000) {
            WAM sw_oof[2];
            sw_oof[0].init(42, 9); sw_oof[1].init(42, 9);
            const size_t ms_stride = std::max<size_t>(1, tot_ms / MAX_POS_CAL);
            const size_t ibg_step  = std::max<size_t>(1, tot_ibp / (MAX_NEG_CAL * 16 + 1));
            for (size_t ci = 0; ci < NC; ++ci) {
                const auto& fwd = contigs[ci].seq;
                const size_t L = fwd.size();
                if (L < 96) continue;
                const size_t mid = L / 2, buf = std::min<size_t>(18000, L / 10);
                for (int st = 0; st < 2; ++st) {
                    const bool is_m = (st == 1);
                    const auto& ps = pos_sets[ci][st];
                    auto add_sw = [&](size_t p, bool is_pos) {
                        if (p < 12 || p + 36 >= L) return;
                        uint8_t w42[42];
                        for (int k = 0; k < 42; ++k) {
                            size_t q = p - 9 + size_t(k);
                            w42[k] = is_m ? comp_base(fwd[L - 1 - q]) : fwd[q];
                        }
                        if (p + buf < mid) sw_oof[0].add(w42, 42, 9, 1.0, is_pos);
                        else if (p > mid + buf) sw_oof[1].add(w42, 42, 9, 1.0, is_pos);
                    };
                    for (uint32_t mp : ps.multi_stops) add_sw(mp, true);
                    for (const auto& [ilo, ihi] : ps.int_wins) {
                        for (size_t i = std::max<size_t>(12, ilo); i + 36 < L && i + 3 <= ihi; i += ibg_step) {
                            uint8_t b0 = is_m ? comp_base(fwd[L - 1 - i]) : fwd[i];
                            uint8_t b1 = is_m ? comp_base(fwd[L - 2 - i]) : fwd[i + 1];
                            uint8_t b2 = is_m ? comp_base(fwd[L - 3 - i]) : fwd[i + 2];
                            if (is_stop_codon(b0, b1, b2, gcode)) add_sw(i, false);
                        }
                    }
                }
            }
            sw_oof[0].finalize(); sw_oof[1].finalize();
            std::vector<float> X_st, y_st, sw_st;
            std::vector<uint8_t> fld_st;
            for (size_t ci = 0; ci < NC; ++ci) {
                const size_t L = contigs[ci].seq.size();
                if (L < 96) continue;
                const size_t mid = L / 2, buf = std::min<size_t>(18000, L / 10);
                for (int st = 0; st < 2; ++st) {
                    const bool is_m = (st == 1);
                    const auto& ps = pos_sets[ci][st];
                    if (ps.multi_stops.empty() && ps.int_wins.empty()) continue;
                    std::vector<uint8_t> rc_tmp;
                    const std::vector<uint8_t>& seq = is_m ? (rc_tmp = revcomp_seq(contigs[ci].seq)) : contigs[ci].seq;
                    std::vector<std::pair<uint32_t, uint8_t>> cand_s;
                    for (size_t idx = 0; idx < ps.multi_stops.size(); idx += ms_stride) {
                        uint32_t p = ps.multi_stops[idx];
                        if (p >= 40 && p + 40 < L && (p + buf < mid || p > mid + buf)) cand_s.push_back({p, 1});
                    }
                    for (const auto& [ilo, ihi] : ps.int_wins) {
                        for (size_t i = std::max<size_t>(40, ilo); i + 40 < L && i + 3 <= ihi; i += ibg_step) {
                            if (i + buf >= mid && i <= mid + buf) continue;
                            int c = codon_idx(seq.data(), i);
                            if (c >= 0 && is_stop_idx(c, gcode)) cand_s.push_back({uint32_t(i), 0});
                        }
                    }
                    if (cand_s.empty()) continue;
                    std::sort(cand_s.begin(), cand_s.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                    cand_s.erase(std::unique(cand_s.begin(), cand_s.end(), [](const auto& a, const auto& b) { return a.first == b.first; }), cand_s.end());
                    std::vector<uint32_t> pvec(cand_s.size());
                    for (size_t k = 0; k < cand_s.size(); ++k) pvec[k] = cand_s[k].first;
                    auto iir_s = compute_tiled_iir_at_events(seq, pvec, nullptr);
                    for (size_t k = 0; k < cand_s.size(); ++k) {
                        uint32_t p = cand_s[k].first;
                        const WAM& wu = (p < mid) ? sw_oof[1] : sw_oof[0];
                        float wv = wu.ready ? wu.score(seq.data(), L, p, 9, 10, 11) : 0.0f;
                        float row[BoundarySuite::STO_RAW_DIM];
                        bnd.stop_features(seq.data(), L, p, wv, &iir_s[k * IIR_FEAT_DIM], row);
                        X_st.insert(X_st.end(), row, row + BoundarySuite::STO_RAW_DIM);
                        y_st.push_back(float(cand_s[k].second));
                        sw_st.push_back(1.0f);
                        fld_st.push_back(uint8_t(p < mid ? 0 : 1));
                    }
                }
            }
            size_t np0 = 0, nn0 = 0, np1 = 0, nn1 = 0;
            for (size_t i = 0; i < y_st.size(); ++i) {
                if (fld_st[i] == 0) { if (y_st[i] > 0.5f) ++np0; else ++nn0; }
                else                { if (y_st[i] > 0.5f) ++np1; else ++nn1; }
            }
            if (np0 >= 20 && nn0 >= 50 && np1 >= 20 && nn1 >= 50) {
                std::vector<double> lam_s(BoundarySuite::STO_RAW_DIM + 1, 30.0);
                std::vector<double> pm_s(BoundarySuite::STO_RAW_DIM + 1, 0.0);
                lam_s[0] = 1e-4; lam_s[1] = 6.0; lam_s[2] = 6.0; lam_s[3] = 6.0;
                for (int s = 0; s < IIR_SCALES; ++s) {
                    double sl = (s < 3) ? 35.0 : (s < 5 ? 90.0 : 250.0);
                    for (int c = 0; c < IIR_CH; ++c) lam_s[4 + s * IIR_CH + c] = sl;
                }
                LogisticCalibrator cal0, cal1;
                std::vector<float> sw0(y_st.size(), 0.0f), sw1(y_st.size(), 0.0f);
                for (size_t i = 0; i < y_st.size(); ++i) {
                    if (fld_st[i] == 0) sw0[i] = 1.0f; else sw1[i] = 1.0f;
                }
                cal0.fit(BoundarySuite::STO_RAW_DIM, X_st, y_st, sw0, lam_s, pm_s, 6.0f);
                cal1.fit(BoundarySuite::STO_RAW_DIM, X_st, y_st, sw1, lam_s, pm_s, 6.0f);
                if (cal0.fitted && cal1.fitted) {
                    const double p_bar = double(np0 + np1) / double(y_st.size());
                    const double z_null = std::log(p_bar / (1.0 - p_bar));
                    double ll_null = 0.0, ll_mod = 0.0;
                    std::vector<float> pos_oof;
                    for (size_t i = 0; i < y_st.size(); ++i) {
                        const auto& cu = (fld_st[i] == 0) ? cal1 : cal0;
                        float lv = cu.score_llr(&X_st[i * BoundarySuite::STO_RAW_DIM]);
                        const double z = z_null + double(lv);
                        const double yv = double(y_st[i]);
                        ll_null -= (std::log1p(std::exp(z_null)) - yv * z_null);
                        ll_mod  -= (std::log1p(std::exp(std::clamp(z, -30.0, 30.0))) - yv * z);
                        if (y_st[i] > 0.5f) pos_oof.push_back(lv);
                    }
                    if (!pos_oof.empty() && (ll_mod - ll_null) > 0.5 * std::log(double(pos_oof.size()))) {
                        bnd.stop_cal.fit(BoundarySuite::STO_RAW_DIM, X_st, y_st, sw_st, lam_s, pm_s, 6.0f);
                        double pos_mean = 0.0;
                        for (float v : pos_oof) pos_mean += double(v);
                        bnd.stop_q15_shift = float(pos_mean / double(pos_oof.size()));
                    }
                }
            }
        }
    }
}

// O(E log E) Sweep-Line / Interval-Indexed Antisense Shadow Resolver (eliminates O(E_+ * E_-) blowup on wheat!)
inline std::vector<PredictedGene> resolve_antisense_shadows(std::vector<PredictedGene> genes) {
    if (genes.size() < 2) return genes;
    std::sort(genes.begin(), genes.end(), [](const PredictedGene& a, const PredictedGene& b) {
        if (a.score_nats != b.score_nats) return a.score_nats > b.score_nats;
        if (a.chrom != b.chrom) return a.chrom < b.chrom;
        if (a.exons != b.exons) return a.exons < b.exons;
        return a.strand < b.strand;
    });
    // Spatial bucket index (4 kb bins per chrom/strand) gives O(1) expected overlap lookup!
    constexpr uint32_t BIN_SHIFT = 12; // 4096 bp
    struct ExIv { uint32_t s, e; };
    std::unordered_map<std::string, std::unordered_map<uint32_t, std::vector<ExIv>>> bins_plus, bins_minus;
    std::vector<PredictedGene> kept;
    kept.reserve(genes.size());

    for (auto& g : genes) {
        auto& opp_bins = (g.strand == '+') ? bins_minus[g.chrom] : bins_plus[g.chrom];
        size_t cds_len = 0, ov_len = 0;
        for (const auto& [s, e] : g.exons) {
            cds_len += (e - s);
            uint32_t b_lo = s >> BIN_SHIFT;
            uint32_t b_hi = (e > 0 ? (e - 1) : 0) >> BIN_SHIFT;
            // Collect overlapping intervals in [b_lo..b_hi], merged to avoid double-counting multi-bin intervals
            std::vector<ExIv> hits;
            for (uint32_t b = b_lo; b <= b_hi; ++b) {
                auto it = opp_bins.find(b);
                if (it == opp_bins.end()) continue;
                for (const auto& iv : it->second) {
                    uint32_t lo = std::max(s, iv.s), hi = std::min(e, iv.e);
                    if (hi > lo) hits.push_back({lo, hi});
                }
            }
            if (!hits.empty()) {
                std::sort(hits.begin(), hits.end(), [](const ExIv& a, const ExIv& b) { return a.s < b.s; });
                uint32_t cs = hits[0].s, ce = hits[0].e;
                for (size_t k = 1; k < hits.size(); ++k) {
                    if (hits[k].s <= ce) ce = std::max(ce, hits[k].e);
                    else { ov_len += (ce - cs); cs = hits[k].s; ce = hits[k].e; }
                }
                ov_len += (ce - cs);
            }
        }
        bool shadowed = (cds_len > 0 && double(ov_len) > 0.55 * double(cds_len) && g.evidence_nats < 6.0);
        if (!shadowed) {
            auto& my_bins = (g.strand == '+') ? bins_plus[g.chrom] : bins_minus[g.chrom];
            for (const auto& [s, e] : g.exons) {
                uint32_t b_lo = s >> BIN_SHIFT;
                uint32_t b_hi = (e > 0 ? (e - 1) : 0) >> BIN_SHIFT;
                for (uint32_t b = b_lo; b <= b_hi; ++b) my_bins[b].push_back({s, e});
            }
            kept.push_back(std::move(g));
        }
    }
    return kept;
}

// Reconcile same-strand genes overlapping across tile seams (keep higher-scoring complete model)
inline std::vector<PredictedGene> deduplicate_seam_overlaps(std::vector<PredictedGene> genes) {
    if (genes.size() < 2) return genes;
    std::sort(genes.begin(), genes.end(), [](const PredictedGene& a, const PredictedGene& b) {
        if (a.chrom != b.chrom) return a.chrom < b.chrom;
        if (a.strand != b.strand) return a.strand < b.strand;
        if (a.score_nats != b.score_nats) return a.score_nats > b.score_nats;
        return a.exons < b.exons;
    });
    constexpr uint32_t BIN_SHIFT = 14; // 16 kb
    std::unordered_map<std::string, std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>>> idx_p, idx_m;
    std::vector<PredictedGene> out;
    out.reserve(genes.size());
    for (auto& g : genes) {
        if (g.exons.empty()) continue;
        auto& bmap = (g.strand == '+') ? idx_p[g.chrom] : idx_m[g.chrom];
        size_t cds = 0, ov = 0;
        for (const auto& [s, e] : g.exons) {
            cds += (e - s);
            std::vector<std::pair<uint32_t, uint32_t>> hits;
            for (uint32_t b = s >> BIN_SHIFT; b <= ((e > 0 ? e - 1 : 0) >> BIN_SHIFT); ++b) {
                auto it = bmap.find(b);
                if (it == bmap.end()) continue;
                for (const auto& [os, oe] : it->second) {
                    uint32_t lo = std::max(s, os), hi = std::min(e, oe);
                    if (hi > lo) hits.push_back({lo, hi});
                }
            }
            if (!hits.empty()) {
                std::sort(hits.begin(), hits.end());
                uint32_t cs = hits[0].first, ce = hits[0].second;
                for (size_t k = 1; k < hits.size(); ++k) {
                    if (hits[k].first <= ce) ce = std::max(ce, hits[k].second);
                    else { ov += (ce - cs); cs = hits[k].first; ce = hits[k].second; }
                }
                ov += (ce - cs);
            }
        }
        if (cds > 0 && double(ov) > 0.30 * double(cds)) continue;
        for (const auto& [s, e] : g.exons) {
            for (uint32_t b = s >> BIN_SHIFT; b <= ((e > 0 ? e - 1 : 0) >> BIN_SHIFT); ++b) {
                bmap[b].push_back({s, e});
            }
        }
        out.push_back(std::move(g));
    }
    return out;
}

// ============================================================================
// Main Unified SCANSION v1.3.0 Annotation Engine
//   - Persistent whole-genome RAM: 3.0 B/bp (seq + gc_bin + drep_plus) in ALL modes!
//   - Scale- & composition-invariant repeat counter (0% false mask up to 15 Gb wheat!)
//   - Auto genetic code detection (--gcode auto|1|4|6|11)
//   - Stratified EM on >80 Mb genomes + single streaming full-genome decode pass!
// ============================================================================

struct UniversalBundle {
    bool active = false;
    double w_donor = 0.0;
    double w_acceptor = 0.0;
    double w_start = 0.0;
    double site_temp_d = 1.0;
    double site_temp_a = 1.0;
    double site_temp_s = 1.0;
    double b1_stop = 0.0;
    double u0_stop = 0.0;
    double em_rel = 1.0;
    double l_cds = 0.0;
    double s_int = 0.0;
    double s_ig_bar = 0.0;
    double base_body_scale = 1.0;
    std::string neural_model_path;
    double quant_scale = 8.0;
    bool floor_off = false;
    double lut_uint[256]{};
    double lut_uex[256]{};
    struct Rec { uint32_t p; float s; };
    struct SiteIdx { uint64_t off; uint32_t ne; };
    struct BodyIdx { uint64_t off; uint32_t L; };

    struct PReadFile {
#ifdef _WIN32
        std::FILE* fp = nullptr;
        mutable std::mutex mu;
#else
        int fd = -1;
#endif
        PReadFile() = default;
        PReadFile(const PReadFile&) = delete;
        PReadFile& operator=(const PReadFile&) = delete;
    PReadFile& operator=(PReadFile&& o) noexcept {
        if (this != &o) {
            close();
#ifdef _WIN32
            fp = o.fp; o.fp = nullptr;
#else
            fd = o.fd; o.fd = -1;
#endif
        }
        return *this;
    }
        PReadFile(PReadFile&& o) noexcept {
#ifdef _WIN32
            fp = o.fp; o.fp = nullptr;
#else
            fd = o.fd; o.fd = -1;
#endif
        }
        ~PReadFile() { close(); }
        void close() noexcept {
#ifdef _WIN32
            if (fp) { std::fclose(fp); fp = nullptr; }
#else
            if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        }
        bool open(const std::string& path) noexcept {
            close();
#ifdef _WIN32
            fp = std::fopen(path.c_str(), "rb");
            return fp != nullptr;
#else
            fd = ::open(path.c_str(), O_RDONLY);
            return fd >= 0;
#endif
        }
        bool is_open() const noexcept {
#ifdef _WIN32
            return fp != nullptr;
#else
            return fd >= 0;
#endif
        }
        bool read_at(void* dst, size_t n, uint64_t off) const noexcept {
            if (n == 0) return true;
#ifdef _WIN32
            if (!fp) return false;
            std::lock_guard<std::mutex> lk(mu);
            if (_fseeki64(fp, static_cast<__int64>(off), SEEK_SET) != 0) return false;
            return std::fread(dst, 1, n, fp) == n;
#else
            if (fd < 0) return false;
            uint8_t* p = static_cast<uint8_t*>(dst);
            size_t done = 0;
            while (done < n) {
                ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (r == 0) return false;
                done += size_t(r);
            }
            return true;
#endif
        }
    };

    PReadFile sites_file;
    PReadFile body_file;
    PReadFile ibody_file;
    std::unordered_map<std::string, SiteIdx> site_idx;
    std::unordered_map<std::string, BodyIdx> body_idx;
    std::unordered_map<std::string, BodyIdx> ibody_idx;

    UniversalBundle() = default;
    UniversalBundle(const UniversalBundle&) = delete;
    UniversalBundle& operator=(const UniversalBundle&) = delete;
    UniversalBundle(UniversalBundle&&) noexcept = default;
    UniversalBundle& operator=(UniversalBundle&&) noexcept = default;

    static UniversalBundle load(const std::string& dir) {
        UniversalBundle ub;
        if (dir.empty()) return ub;
        {
            std::FILE* pf = std::fopen((dir + "/params.txt").c_str(), "r");
            if (!pf) throw std::runtime_error("UniversalBundle: missing params.txt in " + dir);
            char line[2048];
            while (std::fgets(line, sizeof(line), pf)) {
                if (std::strncmp(line, "neural_model_path=", 18) == 0) {
                    std::string mp_s(line + 18);
                    while (!mp_s.empty() && (mp_s.back() == '\n' || mp_s.back() == '\r' || mp_s.back() == ' ')) mp_s.pop_back();
                    ub.neural_model_path = std::move(mp_s);
                    continue;
                }
                char key[64]; double val = 0.0;
                if (std::sscanf(line, "%63[^=]=%lf", key, &val) == 2) {
                    std::string k(key);
                    if (k == "w_donor") ub.w_donor = val;
                    else if (k == "w_acceptor") ub.w_acceptor = val;
                    else if (k == "w_splice") { ub.w_donor = val; ub.w_acceptor = val; }
                    else if (k == "w_start") ub.w_start = val;
                    else if (k == "site_temp_d") ub.site_temp_d = std::clamp(val, 0.0, 1.0);
                    else if (k == "site_temp_a") ub.site_temp_a = std::clamp(val, 0.0, 1.0);
                    else if (k == "site_temp_s") ub.site_temp_s = std::clamp(val, 0.0, 1.0);
                    else if (k == "b1_stop") ub.b1_stop = std::clamp(val, 0.0, 4.0);
                    else if (k == "u0_stop") ub.u0_stop = std::clamp(val, -25.0, 25.0);
                    else if (k == "em_rel") ub.em_rel = std::clamp(val, 0.0, 1.0);
                    else if (k == "l_cds") ub.l_cds = val;
                    else if (k == "base_body_scale") ub.base_body_scale = std::clamp(val, 0.0, 1.0);
                    else if (k == "quant_scale") ub.quant_scale = std::max(1.0, val);
                    else if (k == "floor_off") ub.floor_off = (val != 0.0);
                    else if (k == "s_int") ub.s_int = std::max(0.0, val);
                    else if (k == "s_ig_bar") ub.s_ig_bar = std::max(0.0, val);
                }
            }
            std::fclose(pf);
        }
        if (ub.s_int > 0.0 || ub.s_ig_bar > 0.0) {
            for (int qi = -128; qi <= 127; ++qi) {
                const uint8_t idx = static_cast<uint8_t>(static_cast<int8_t>(qi));
                const double lv = double(qi) / ub.quant_scale;
                const double z_ig = -lv;
                const double neg_sp = -((z_ig > 25.0) ? z_ig : ((z_ig < -30.0) ? 0.0 : std::log1p(std::exp(z_ig))));
                ub.lut_uint[idx] = ub.s_int * lv + ub.s_ig_bar * neg_sp;
                const double sp = (lv > 25.0) ? lv : ((lv < -30.0) ? 0.0 : std::log1p(std::exp(lv)));
                ub.lut_uex[idx] = ub.s_int * sp;
            }
        }
        if (ub.w_donor > 0.0 || ub.w_acceptor > 0.0 || ub.w_start > 0.0 || ub.b1_stop > 0.0) {
            const std::string sp = dir + "/net_sites.bin";
            if (!ub.sites_file.open(sp)) {
                throw std::runtime_error("UniversalBundle: failed to open " + sp);
            }
            uint32_t nb = 0; uint64_t off = 0;
            if (!ub.sites_file.read_at(&nb, 4, off)) {
                throw std::runtime_error("UniversalBundle: truncated header in " + sp);
            }
            off += 4;
            for (uint32_t i = 0; i < nb; ++i) {
                uint32_t kl = 0;
                if (!ub.sites_file.read_at(&kl, 4, off)) throw std::runtime_error("UniversalBundle: truncated key len in " + sp);
                off += 4;
                std::string k(kl, '\0');
                if (!ub.sites_file.read_at(k.data(), kl, off)) throw std::runtime_error("UniversalBundle: truncated key in " + sp);
                off += kl;
                uint32_t ne = 0;
                if (!ub.sites_file.read_at(&ne, 4, off)) throw std::runtime_error("UniversalBundle: truncated count in " + sp);
                off += 4;
                ub.site_idx.emplace(std::move(k), SiteIdx{off, ne});
                if (ne > 0) {
                    Rec probe{0, 0.0f};
                    if (!ub.sites_file.read_at(&probe, sizeof(Rec), off + uint64_t(ne - 1) * sizeof(Rec))) {
                        throw std::runtime_error("UniversalBundle: truncated site payload in " + sp);
                    }
                }
                off += uint64_t(ne) * sizeof(Rec);
            }
        }
        if (ub.l_cds != 0.0) {
            const std::string bp = dir + "/net_fbody.bin";
            if (!ub.body_file.open(bp)) {
                throw std::runtime_error("UniversalBundle: failed to open " + bp);
            }
            uint32_t nb = 0; uint64_t off = 0;
            if (!ub.body_file.read_at(&nb, 4, off)) {
                throw std::runtime_error("UniversalBundle: truncated header in " + bp);
            }
            off += 4;
            for (uint32_t i = 0; i < nb; ++i) {
                uint32_t kl = 0;
                if (!ub.body_file.read_at(&kl, 4, off)) throw std::runtime_error("UniversalBundle: truncated key len in " + bp);
                off += 4;
                std::string k(kl, '\0');
                if (!ub.body_file.read_at(k.data(), kl, off)) throw std::runtime_error("UniversalBundle: truncated key in " + bp);
                off += kl;
                uint32_t L = 0;
                if (!ub.body_file.read_at(&L, 4, off)) throw std::runtime_error("UniversalBundle: truncated length in " + bp);
                off += 4;
                ub.body_idx.emplace(std::move(k), BodyIdx{off, L});
                if (L > 0) {
                    int8_t tail = 0;
                    if (!ub.body_file.read_at(&tail, 1, off + 3ULL * uint64_t(L) - 1ULL)) {
                        throw std::runtime_error("UniversalBundle: truncated body payload in " + bp);
                    }
                }
                off += 3ULL * uint64_t(L);
            }
        }
        if (ub.s_int > 0.0 || ub.s_ig_bar > 0.0) {
            const std::string ip = dir + "/net_ibody.bin";
            if (!ub.ibody_file.open(ip)) {
                if (ub.s_int > 0.0) throw std::runtime_error("UniversalBundle: failed to open " + ip);
                ub.s_ig_bar = 0.0;
            } else {
                uint32_t nb = 0; uint64_t off = 0;
                if (!ub.ibody_file.read_at(&nb, 4, off)) {
                    throw std::runtime_error("UniversalBundle: truncated header in " + ip);
                }
                off += 4;
                for (uint32_t i = 0; i < nb; ++i) {
                    uint32_t kl = 0;
                    if (!ub.ibody_file.read_at(&kl, 4, off)) throw std::runtime_error("UniversalBundle: truncated key len in " + ip);
                    off += 4;
                    std::string k(kl, char(0));
                    if (!ub.ibody_file.read_at(k.data(), kl, off)) throw std::runtime_error("UniversalBundle: truncated key in " + ip);
                    off += kl;
                    uint32_t L = 0;
                    if (!ub.ibody_file.read_at(&L, 4, off)) throw std::runtime_error("UniversalBundle: truncated length in " + ip);
                    off += 4;
                    ub.ibody_idx.emplace(std::move(k), BodyIdx{off, L});
                    if (L > 0) {
                        int8_t tail = 0;
                        if (!ub.ibody_file.read_at(&tail, 1, off + uint64_t(L) - 1ULL)) {
                            throw std::runtime_error("UniversalBundle: truncated ibody payload in " + ip);
                        }
                    }
                    off += uint64_t(L);
                }
            }
        }
        ub.active = true;
        return ub;
    }

    std::vector<Rec> load_site_window(const std::string& k, uint32_t lo, uint32_t hi) const {
        if (!sites_file.is_open()) throw std::runtime_error("UniversalBundle: net_sites.bin not open for " + k);
        auto it = site_idx.find(k);
        if (it == site_idx.end()) {
            throw std::runtime_error("UniversalBundle: missing expected site track " + k);
        }
        std::vector<Rec> out;
        const uint64_t base_off = it->second.off;
        const uint32_t ne = it->second.ne;
        if (ne == 0) return out;
        auto bsearch_ge = [&](uint32_t target) -> uint32_t {
            uint32_t l = 0, r = ne;
            while (l < r) {
                uint32_t mid = l + (r - l) / 2;
                Rec tmp{0, 0.0f};
                if (!sites_file.read_at(&tmp, sizeof(Rec), base_off + uint64_t(mid) * sizeof(Rec))) {
                    throw std::runtime_error("UniversalBundle: short read during site bsearch for " + k);
                }
                if (tmp.p < target) l = mid + 1;
                else r = mid;
            }
            return l;
        };
        uint32_t i0 = bsearch_ge(lo);
        uint32_t i1 = bsearch_ge(hi);
        if (i1 > i0) {
            out.resize(i1 - i0);
            if (!sites_file.read_at(out.data(), size_t(i1 - i0) * sizeof(Rec), base_off + uint64_t(i0) * sizeof(Rec))) {
                throw std::runtime_error("UniversalBundle: short read in load_site_window for " + k);
            }
        }
        return out;
    }

    // O(W) local ACGT completeness phi^2(i) over +-8192 bp receptive field (empty when 0 N-bases exist -> 1.0 everywhere).
    static std::vector<float> build_acgt_phi2(const std::vector<uint8_t>* seq_ptr, size_t W) {
        std::vector<float> phi2;
        if (seq_ptr == nullptr || seq_ptr->size() < W || W == 0) return phi2;
        bool any_n = false;
        for (size_t i = 0; i < W; ++i) { if ((*seq_ptr)[i] >= 4) { any_n = true; break; } }
        if (!any_n) return phi2;
        std::vector<uint32_t> ps(W + 1, 0);
        for (size_t i = 0; i < W; ++i) ps[i + 1] = ps[i] + ((*seq_ptr)[i] < 4 ? 1u : 0u);
        phi2.resize(W);
        constexpr size_t H_LOC = 1024;
        constexpr size_t H_RF  = 8192;
        for (size_t i = 0; i < W; ++i) {
            const size_t lo1 = (i > H_LOC) ? (i - H_LOC) : 0, hi1 = std::min(W, i + H_LOC + 1);
            const size_t lo2 = (i > H_RF)  ? (i - H_RF)  : 0, hi2 = std::min(W, i + H_RF  + 1);
            const float f1 = float(ps[hi1] - ps[lo1]) / float(hi1 - lo1);
            const float f2 = float(ps[hi2] - ps[lo2]) / float(hi2 - lo2);
            const float f = std::min(f1, f2);
            phi2[i] = f * f;
        }
        return phi2;
    }

    void apply_to_events(const std::string& id_prefix, char st_ch, size_t win_lo, size_t win_hi, size_t full_len,
                         std::vector<SparseEvent>& events, const std::vector<uint8_t>* seq_ptr = nullptr) const {
        if (!active || full_len < 200 || (w_donor == 0.0 && w_acceptor == 0.0 && w_start == 0.0 && b1_stop == 0.0)) return;
        const uint32_t u_lo = uint32_t(win_lo), u_hi = uint32_t(win_hi);
        const size_t W = (win_hi > win_lo) ? (win_hi - win_lo) : 0;
        const auto phi2 = build_acgt_phi2(seq_ptr, W);
        std::vector<Rec> sv_d = (w_donor > 0.0) ? load_site_window(id_prefix + "|D" + st_ch, u_lo, u_hi) : std::vector<Rec>{};
        std::vector<Rec> sv_a = (w_acceptor > 0.0) ? load_site_window(id_prefix + "|A" + st_ch, u_lo, u_hi) : std::vector<Rec>{};
        std::vector<Rec> sv_s = (w_start > 0.0) ? load_site_window(id_prefix + "|S" + st_ch, u_lo, u_hi) : std::vector<Rec>{};
        std::vector<Rec> sv_e = (b1_stop > 0.0 && site_idx.count(id_prefix + "|E" + st_ch) > 0)
            ? load_site_window(id_prefix + "|E" + st_ch, u_lo, u_hi) : std::vector<Rec>{};
        auto find_sc = [&](const std::vector<Rec>& sv, uint32_t gp, float& out_sc) -> bool {
            if (sv.empty()) return false;
            auto it = std::lower_bound(sv.begin(), sv.end(), gp, [](const Rec& r, uint32_t p) { return r.p < p; });
            if (it == sv.end() || it->p != gp) return false;
            out_sc = it->s;
            return true;
        };
        for (auto& ev : events) {
            uint32_t gp = u_lo + ev.pos;
            const double ph = (!phi2.empty() && ev.pos < phi2.size()) ? double(phi2[ev.pos]) : 1.0;
            float nv = 0.0f;
            if (ev.kind == EV_DONOR && find_sc(sv_d, gp, nv)) {
                const double w = w_donor * ph;
                ev.bnd_score = float(site_temp_d * ((1.0 - w) * double(ev.bnd_score) + w * double(nv)));
            } else if (ev.kind == EV_ACCEPTOR && find_sc(sv_a, gp, nv)) {
                const double w = w_acceptor * ph;
                ev.bnd_score = float(site_temp_a * ((1.0 - w) * double(ev.bnd_score) + w * double(nv)));
            } else if (ev.kind == EV_START && find_sc(sv_s, gp, nv)) {
                const double w = w_start * ph;
                ev.bnd_score = float(site_temp_s * ((1.0 - w) * double(ev.bnd_score) + w * double(nv)));
            } else if (ev.kind == EV_STOP && b1_stop > 0.0 && find_sc(sv_e, gp, nv)) {
                const double d_stop = std::clamp(b1_stop * (double(nv) - u0_stop), -4.5, 0.0);
                ev.bnd_score = float(std::clamp(double(ev.bnd_score) + ph * d_stop, -4.5, 2.5));
            }
        }
    }

    void apply_to_body(const std::string& id_prefix, char st_ch, size_t win_lo, size_t Wlen, size_t full_len,
                       CodingModel::FramePrefixSums& pref,
                       const std::vector<uint8_t>* seq_ptr = nullptr,
                       const std::vector<uint8_t>* dispersed_rep_mask = nullptr,
                       const std::array<std::vector<float>, 3>* prot_ll = nullptr,
                       bool base_pref_unscaled = false,
                       double repeat_weight = 1.0,
                       const std::vector<uint8_t>* user_masked = nullptr) const {
        if (!active || full_len < 200 || l_cds == 0.0) return;
        const std::string bkey = id_prefix + "|" + st_ch;
        if (!body_file.is_open()) throw std::runtime_error("UniversalBundle: net_fbody.bin not open for " + bkey);
        auto it = body_idx.find(bkey);
        if (it == body_idx.end()) throw std::runtime_error("UniversalBundle: missing expected body track " + bkey);
        const uint64_t base_off = it->second.off;
        const size_t L = it->second.L;
        if (L != full_len) throw std::runtime_error("UniversalBundle: body track length mismatch for " + bkey);
        if (win_lo >= L) return;
        const size_t rlen = std::min(Wlen, L - win_lo);
        const double sc_c = l_cds / quant_scale;
        const bool has_seq = (seq_ptr != nullptr && seq_ptr->size() >= rlen);
        const bool has_drep = (dispersed_rep_mask != nullptr && dispersed_rep_mask->size() >= rlen);
        const bool has_prot = (prot_ll != nullptr && (*prot_ll)[0].size() >= rlen);
        const auto phi2 = build_acgt_phi2(seq_ptr, rlen);
        if (rlen >= 3) {
            std::vector<int8_t> f0(rlen), f1(rlen), f2(rlen);
            if (!body_file.read_at(f0.data(), rlen, base_off + uint64_t(win_lo)) ||
                !body_file.read_at(f1.data(), rlen, base_off + uint64_t(L) + uint64_t(win_lo)) ||
                !body_file.read_at(f2.data(), rlen, base_off + 2ULL * uint64_t(L) + uint64_t(win_lo))) {
                throw std::runtime_error("UniversalBundle: short read in apply_to_body for " + bkey);
            }
            for (int f = 0; f < 3; ++f) {
                const size_t nc = (Wlen >= size_t(f) + 3) ? (Wlen - size_t(f)) / 3 : 0;
                double prev_base = 0.0;
                double acc = 0.0;
                for (size_t k = 0; k < nc && (k + 1) < pref.pref[f].size(); ++k) {
                    const double cur_base = pref.pref[f][k + 1];
                    const double base_step = cur_base - prev_base;
                    prev_base = cur_base;
                    const size_t lp = size_t(f) + 3 * k;
                    double step = base_step;
                    if (lp + 2 < rlen) {
                        const bool acgt_ok = !has_seq || ((*seq_ptr)[lp] < 4 && (*seq_ptr)[lp + 1] < 4 && (*seq_ptr)[lp + 2] < 4);
                        if (acgt_ok) {
                            const double ph = (!phi2.empty()) ? double(phi2[lp]) : 1.0;
                            const double prot_cod = has_prot ? double((*prot_ll)[f][lp]) : 0.0;
                            const double b_w = base_pref_unscaled ? ((1.0 - ph) + ph * base_body_scale) : 1.0;
                            const double net_cod = ph * sc_c * (double(f0[lp]) + double(f1[lp + 1]) + double(f2[lp + 2]));
                            double fused = b_w * (base_step - prot_cod) + net_cod;
                            if (has_drep) {
                                double wh_sum = 0.0;
                                for (size_t q = 0; q < 3; ++q) {
                                    const uint8_t mv = (*dispersed_rep_mask)[lp + q];
                                    if (mv & 1u) {
                                        const double h2 = (double((mv >> 1) & 15u) / 15.0) * (double(mv >> 5) / 7.0);
                                        wh_sum += h2 * h2 * ((user_masked && (*user_masked)[lp + q]) ? 1.0 : repeat_weight);
                                    }
                                }
                                if (wh_sum > 0.0) {
                                    const double we = wh_sum / 3.0;
                                    fused = std::min(fused, (1.0 - we) * fused - 0.05 * we);
                                }
                            }
                            step = fused + prot_cod;
                        }
                    }
                    acc += step;
                    pref.pref[f][k + 1] = acc;
                }
            }
        }
    }

    void apply_to_intron(const std::string& id_prefix, char st_ch, size_t win_lo, size_t Wlen, size_t full_len,
                         CodingModel::FramePrefixSums& pref, std::vector<SparseEvent>& events,
                         std::vector<double>& out_intron_pref,
                         const std::vector<uint8_t>* seq_ptr = nullptr,
                         bool update_events = true) const {
        out_intron_pref.clear();
        if (!active || full_len < 200 || (s_int <= 0.0 && s_ig_bar <= 0.0) || !ibody_file.is_open()) return;
        const std::string bkey = id_prefix + "|" + st_ch;
        if (!ibody_file.is_open()) throw std::runtime_error("UniversalBundle: net_ibody.bin not open for " + bkey);
        auto it = ibody_idx.find(bkey);
        if (it == ibody_idx.end()) throw std::runtime_error("UniversalBundle: missing expected ibody track " + bkey);
        const uint64_t base_off = it->second.off;
        const size_t L = it->second.L;
        if (L != full_len) throw std::runtime_error("UniversalBundle: ibody track length mismatch for " + bkey);
        if (win_lo >= L) return;
        const size_t rlen = std::min(Wlen, L - win_lo);
        const bool has_seq = (seq_ptr != nullptr && seq_ptr->size() >= rlen);
        const auto phi2 = build_acgt_phi2(seq_ptr, rlen);
        std::vector<int8_t> ib(rlen);
        if (rlen > 0 && !ibody_file.read_at(ib.data(), rlen, base_off + uint64_t(win_lo))) {
            throw std::runtime_error("UniversalBundle: short read in apply_to_intron for " + bkey);
        }
        out_intron_pref.assign(Wlen + 1, 0.0);
        double iacc = 0.0;
        for (size_t p = 0; p < Wlen; ++p) {
            if (p < rlen && (!has_seq || (*seq_ptr)[p] < 4)) {
                const double ph = (!phi2.empty()) ? double(phi2[p]) : 1.0;
                iacc += ph * lut_uint[static_cast<uint8_t>(ib[p])];
            }
            out_intron_pref[p + 1] = iacc;
        }
        if (rlen >= 3) {
            for (int f = 0; f < 3; ++f) {
                pref.uex_pref[f].assign(pref.pref[f].size(), 0.0);
                const size_t nc = (Wlen >= size_t(f) + 3) ? (Wlen - size_t(f)) / 3 : 0;
                double eacc = 0.0;
                for (size_t k = 0; k < nc && (k + 1) < pref.pref[f].size(); ++k) {
                    const size_t lp = size_t(f) + 3 * k;
                    if (lp + 2 < rlen && (!has_seq || ((*seq_ptr)[lp] < 4 && (*seq_ptr)[lp + 1] < 4 && (*seq_ptr)[lp + 2] < 4))) {
                        const double ph = (!phi2.empty()) ? double(phi2[lp]) : 1.0;
                        eacc += ph * (lut_uex[static_cast<uint8_t>(ib[lp])]
                                    + lut_uex[static_cast<uint8_t>(ib[lp + 1])]
                                    + lut_uex[static_cast<uint8_t>(ib[lp + 2])]);
                    }
                    pref.pref[f][k + 1] += eacc;
                    pref.uex_pref[f][k + 1] = eacc;
                }
            }
            if (update_events) for (auto& ev : events) {
                if (ev.kind == EV_STOP && size_t(ev.pos) + 2 < rlen &&
                    (!has_seq || ((*seq_ptr)[ev.pos] < 4 && (*seq_ptr)[ev.pos + 1] < 4 && (*seq_ptr)[ev.pos + 2] < 4))) {
                    const double ph = (!phi2.empty()) ? double(phi2[ev.pos]) : 1.0;
                    const double stop_u = ph * (lut_uex[static_cast<uint8_t>(ib[ev.pos])]
                                              + lut_uex[static_cast<uint8_t>(ib[ev.pos + 1])]
                                              + lut_uex[static_cast<uint8_t>(ib[ev.pos + 2])]);
                    ev.bnd_score = float(double(ev.bnd_score) + stop_u);
                }
            }
        }
    }
};

inline AnnotateOutput run_scansion(std::vector<ContigInput>& contigs, const EngineConfig& cfg) {
    auto t0 = std::chrono::steady_clock::now();
    AnnotateOutput out;
    UniversalBundle ub;
    ScansionNeuralModel net_model;
    if (!cfg.neural_model_path.empty()) {
        net_model = ScansionNeuralModel::load(cfg.neural_model_path);
    }
    const std::string plan_dir = !cfg.universal_hook_dir.empty() ? cfg.universal_hook_dir : cfg.universal_plan_dir;

    // Exact Strand-Orientation & Contig-Order Canonicalization (v1.4.5):
    //   1. Bring each contig to canonical orientation min_lex(seq, revcomp(seq)), swapping ev_plus <-> ev_minus
    //      (ev_minus is already in reverse-complement strand space, so swap is exact for all evidence tracks).
    //   2. Sort contigs by strict content-only total order (length DESC, 128-bit FNV-1a ASC, bytes ASC, name ASC)
    //      so neither contig order nor reverse-complementation can change any internal stage or tie-break.
    //   3. Restore original contig orientation/order and map predicted genes back to input coordinates on return.
    auto reverse_softmask_bits = [](std::vector<uint8_t>& bits, size_t L) {
        if (bits.empty() || L <= 1) return;
        for (size_t p = 0, q = L - 1; p < q; ++p, --q) {
            uint8_t bp = uint8_t((bits[p >> 3] >> (p & 7)) & 1u);
            uint8_t bq = uint8_t((bits[q >> 3] >> (q & 7)) & 1u);
            if (bp != bq) {
                bits[p >> 3] ^= uint8_t(1u << (p & 7));
                bits[q >> 3] ^= uint8_t(1u << (q & 7));
            }
        }
    };
    struct CanonState {
        std::vector<ContigInput>& ref;
        std::vector<size_t> orig_idx;   // canon_pos -> original index
        std::vector<bool> flipped;      // canon_pos -> whether contig was reverse-complemented
        std::unordered_map<std::string, std::pair<bool, size_t>> name_flip_len;
        bool active = false;
        void restore_contigs() {
            if (!active) return;
            const size_t n = ref.size();
            for (size_t i = 0; i < n; ++i) {
                if (flipped[i]) {
                    const size_t L = ref[i].seq.size();
                    ref[i].seq = revcomp_seq(ref[i].seq);
                    std::swap(ref[i].ev_plus, ref[i].ev_minus);
                    if (!ref[i].softmask_bits.empty() && L > 1) {
                        for (size_t p = 0, q = L - 1; p < q; ++p, --q) {
                            uint8_t bp = uint8_t((ref[i].softmask_bits[p >> 3] >> (p & 7)) & 1u);
                            uint8_t bq = uint8_t((ref[i].softmask_bits[q >> 3] >> (q & 7)) & 1u);
                            if (bp != bq) {
                                ref[i].softmask_bits[p >> 3] ^= uint8_t(1u << (p & 7));
                                ref[i].softmask_bits[q >> 3] ^= uint8_t(1u << (q & 7));
                            }
                        }
                    }
                }
            }
            std::vector<ContigInput> orig(n);
            for (size_t i = 0; i < n; ++i) orig[orig_idx[i]] = std::move(ref[i]);
            ref = std::move(orig);
            active = false;
        }
        void unmap_genes(std::vector<PredictedGene>& genes) const {
            for (auto& g : genes) {
                auto it = name_flip_len.find(g.chrom);
                if (it == name_flip_len.end() || !it->second.first) continue;
                const uint32_t L = uint32_t(it->second.second);
                g.strand = (g.strand == '+') ? '-' : '+';
                std::reverse(g.exons.begin(), g.exons.end());
                for (auto& ex : g.exons) {
                    uint32_t ns = L - ex.second;
                    uint32_t ne = L - ex.first;
                    ex.first = ns;
                    ex.second = ne;
                }
                for (auto& iso : g.alt_isoforms) {
                    std::reverse(iso.exons.begin(), iso.exons.end());
                    for (auto& ex : iso.exons) {
                        uint32_t ns = L - ex.second;
                        uint32_t ne = L - ex.first;
                        ex.first = ns;
                        ex.second = ne;
                    }
                }
            }
        }
        ~CanonState() { restore_contigs(); }
    } canon{contigs, {}, {}, {}, false};

    if (!contigs.empty()) {
        const size_t n = contigs.size();
        struct CKey { size_t idx; size_t len; uint64_t h0; uint64_t h1; bool flip; bool has_acgt; };
        std::vector<CKey> keys(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& s = contigs[i].seq;
            const size_t L = s.size();
            bool flip = false;
            bool decided = false;
            for (size_t p = 0; p < L; ++p) {
                uint8_t f = s[p];
                uint8_t r = comp_base(s[L - 1 - p]);
                if (r != f) { flip = (r < f); decided = true; break; }
            }
            if (!decided && !contigs[i].softmask_bits.empty()) {
                const auto& sm = contigs[i].softmask_bits;
                for (size_t p = 0; p < L; ++p) {
                    uint8_t fb = uint8_t((sm[p >> 3] >> (p & 7)) & 1u);
                    size_t q = L - 1 - p;
                    uint8_t rb = uint8_t((sm[q >> 3] >> (q & 7)) & 1u);
                    if (rb != fb) { flip = (rb < fb); break; }
                }
            }
            if (flip) {
                contigs[i].seq = revcomp_seq(contigs[i].seq);
                std::swap(contigs[i].ev_plus, contigs[i].ev_minus);
                reverse_softmask_bits(contigs[i].softmask_bits, L);
            }
            // Dual independent 64-bit FNV-1a content hashes (seq + softmask) for O(1) deterministic ordering
            uint64_t h0 = 14695981039346656037ULL, h1 = 1099511628211ULL ^ 0x9e3779b97f4a7c15ULL;
            bool has_acgt = false;
            const auto& sm_h = contigs[i].softmask_bits;
            for (size_t p = 0; p < L; ++p) {
                uint8_t b = contigs[i].seq[p];
                if (b < 4) has_acgt = true;
                uint8_t sm_b = sm_h.empty() ? 0u : uint8_t((sm_h[p >> 3] >> (p & 7)) & 1u);
                uint64_t sym = uint64_t(b) | (uint64_t(sm_b) << 4);
                h0 = (h0 ^ sym) * 1099511628211ULL;
                h1 = (h1 ^ (sym + 17u)) * 6364136223846793005ULL + 1442695040888963407ULL;
            }
            keys[i] = {i, L, h0, h1, flip, has_acgt};
        }
        std::sort(keys.begin(), keys.end(), [&](const CKey& a, const CKey& b) {
            if (a.has_acgt != b.has_acgt) return a.has_acgt;
            if (a.len != b.len) return a.len > b.len;
            if (a.h0 != b.h0) return a.h0 < b.h0;
            if (a.h1 != b.h1) return a.h1 < b.h1;
            if (contigs[a.idx].seq != contigs[b.idx].seq) return contigs[a.idx].seq < contigs[b.idx].seq;
            return contigs[a.idx].name < contigs[b.idx].name;
        });
        std::vector<ContigInput> sorted_c(n);
        canon.orig_idx.resize(n);
        canon.flipped.resize(n);
        for (size_t i = 0; i < n; ++i) {
            canon.orig_idx[i] = keys[i].idx;
            canon.flipped[i]  = keys[i].flip;
            canon.name_flip_len[contigs[keys[i].idx].name] = {keys[i].flip, keys[i].len};
            sorted_c[i] = std::move(contigs[keys[i].idx]);
        }
        contigs = std::move(sorted_c);
        canon.active = true;
    }
    auto& diag = out.diag;

    if (cfg.threads > 0) {
        #ifdef _OPENMP
        omp_set_num_threads(cfg.threads);
        #endif
    }

    const size_t NC = contigs.size();
    size_t total_bp = 0, total_gc = 0, total_acgt = 0;
    for (size_t i = 0; i < NC; ++i) {
        total_bp += contigs[i].seq.size();
        for (uint8_t b : contigs[i].seq) {
            if (b < 4) { ++total_acgt; if (b == 1 || b == 2) ++total_gc; }
        }
    }
    diag.total_bp = total_bp;
    diag.mean_gc = (total_acgt > 0) ? (double(total_gc) / double(total_acgt)) : 0.5;
    if (total_acgt < 150) { diag.termination_reason = "short_input"; return out; }

    // 0. Global Two-Group Empirical-Bayes RNA Junction Calibration (calibrated once globally)
    bool any_rna = false, any_prot = false;
    size_t max_evid_intron = 0;
    {
        std::vector<float> can_rna_cnts, all_rna_cnts;
        size_t n_can = 0, n_noncan = 0;
        for (size_t i = 0; i < NC; ++i) {
            const auto& fwd = contigs[i].seq;
            const size_t L = fwd.size();
            auto scan_ev = [&](const StrandEvidence& ev, bool is_m) {
                if (ev.has_rna()) any_rna = true;
                if (ev.has_prot()) any_prot = true;
                for (const auto& j : ev.rna_juncs) {
                    if (!(j.count > 0.0f)) continue;
                    if (j.acceptor > j.donor + 10 && j.acceptor + 2 <= L) {
                        all_rna_cnts.push_back(j.count);
                        max_evid_intron = std::max<size_t>(max_evid_intron, j.acceptor + 2 - j.donor);
                        uint8_t d0 = is_m ? comp_base(fwd[L - 1 - j.donor]) : fwd[j.donor];
                        uint8_t d1 = is_m ? comp_base(fwd[L - 2 - j.donor]) : fwd[j.donor + 1];
                        uint8_t a0 = is_m ? comp_base(fwd[L - 1 - j.acceptor]) : fwd[j.acceptor];
                        uint8_t a1 = is_m ? comp_base(fwd[L - 2 - j.acceptor]) : fwd[j.acceptor + 1];
                        bool can = ((d0 == 2 && (d1 == 3 || d1 == 1) && a0 == 0 && a1 == 2)
                                 || (d0 == 0 && d1 == 3 && a0 == 0 && a1 == 1));
                        if (can) { ++n_can; can_rna_cnts.push_back(j.count); }
                        else ++n_noncan;
                    }
                }
                for (const auto& p : ev.prot_introns) {
                    if (p.acceptor > p.donor + 10 && p.acceptor + 2 <= L) {
                        max_evid_intron = std::max<size_t>(max_evid_intron, p.acceptor + 2 - p.donor);
                    }
                }
            };
            scan_ev(contigs[i].ev_plus, false);
            scan_ev(contigs[i].ev_minus, true);
        }
        auto& ref_cnts = !can_rna_cnts.empty() ? can_rna_cnts : all_rna_cnts;
        float med = 2.0f;
        if (!ref_cnts.empty()) {
            std::nth_element(ref_cnts.begin(), ref_cnts.begin() + ref_cnts.size() / 2, ref_cnts.end());
            med = std::max(1.0f, ref_cnts[ref_cnts.size() / 2]);
        }
        const float r_nc = float(n_noncan) / float(n_can + n_noncan + 1);
        const float eps_rna = std::clamp(0.005f + r_nc, 0.005f, 0.25f);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) if(NC >= 4)
#endif
        for (size_t i = 0; i < NC; ++i) {
            const size_t L = contigs[i].seq.size();
            contigs[i].ev_plus.apply_global_rna_calibration(L, med, eps_rna);
            contigs[i].ev_minus.apply_global_rna_calibration(L, med, eps_rna);
        }
    }

    // 1. Scale- & Composition-Invariant Dispersed-Repeat Mask (384 MB transient -> freed immediately! Only 1 B/bp drep_plus kept!)
    std::vector<const std::vector<uint8_t>*> seq_ptrs(NC);
    for (size_t i = 0; i < NC; ++i) seq_ptrs[i] = &contigs[i].seq;

    std::vector<std::vector<uint8_t>> drep_plus(NC);
    {
        AdaptiveRepeatCounter rep_counter(total_acgt);
        for (size_t i = 0; i < NC; ++i) rep_counter.add_sequence(contigs[i].seq);
        rep_counter.finalize_threshold(seq_ptrs);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) if(NC >= 4)
#endif
        for (size_t i = 0; i < NC; ++i) {
            drep_plus[i] = rep_counter.build_repeat_code(contigs[i].seq);
            if (!contigs[i].softmask_bits.empty()) {
                const auto& sm = contigs[i].softmask_bits;
                const auto& sq = contigs[i].seq;
                const size_t L = sq.size();
                auto& dr = drep_plus[i];
                // Canonical exact-RC-symmetric O(L) soft-mask integration:
                //   - h2_sm (bits 1..4): dinucleotide Shannon entropy H2 / log(16) strictly over
                //     soft-masked dinucleotides (sm_at(j) && sm_at(j+1)) in the centered 65-bp
                //     window [p-32, p+32] (bijective under reverse complement; unmasked flanking
                //     coding DNA never inflates the entropy of a short masked micro-tract).
                //   - sm_q  (bits 5..7): continuous ORF-scale soft-mask fraction over centered 301-bp
                //     window [p-150, p+150] (bijective under reverse complement).
                // Selected as a coupled (h2, cf) pair against the de novo k-mer rep_code (skipping
                // negligible sm_q == 0 touches so short masked runs never flip bit 0 or cross-breed
                // entropy and copy-number fields across sources).
                auto apply_sm_chunk = [&](size_t c_lo, size_t c_hi) {
                    constexpr size_t H_RAD = 32;   // 65-bp window -> 64 dinucleotides
                    constexpr size_t S_RAD = 150;  // 301-bp ORF-scale window -> 100 codons
                    constexpr double INV_LN16 = 0.36067376022224085; // 1 / ln(16)
                    double xlnx[65];
                    xlnx[0] = 0.0;
                    for (int k = 1; k <= 64; ++k) xlnx[k] = double(k) * std::log(double(k));
                    auto sm_at = [&](size_t idx) -> int {
                        return int((sm[idx >> 3] >> (idx & 7)) & 1u);
                    };
                    // Initialize centered sliding soft-masked dinucleotide counts for p = c_lo.
                    int dcnt[16] = {0};
                    int d_tot = 0;
                    size_t d_lo = (c_lo > H_RAD) ? (c_lo - H_RAD) : 0;
                    size_t d_hi = std::min(L > 0 ? L - 1 : 0, c_lo + H_RAD);
                    for (size_t j = d_lo; j < d_hi; ++j) {
                        if (sm_at(j) && sm_at(j + 1)) {
                            uint8_t a = sq[j], b = sq[j + 1];
                            if (a < 4 && b < 4) { ++dcnt[(a << 2) | b]; ++d_tot; }
                        }
                    }
                    // Initialize centered sliding soft-mask base count for p = c_lo: bases j in [s_lo, s_hi).
                    int s_cnt = 0;
                    size_t s_lo = (c_lo > S_RAD) ? (c_lo - S_RAD) : 0;
                    size_t s_hi = std::min(L, c_lo + S_RAD + 1);
                    for (size_t j = s_lo; j < s_hi; ++j) s_cnt += sm_at(j);

                    for (size_t p = c_lo; p < c_hi; ++p) {
                        if (p > c_lo) {
                            size_t nd_lo = (p > H_RAD) ? (p - H_RAD) : 0;
                            size_t nd_hi = std::min(L > 0 ? L - 1 : 0, p + H_RAD);
                            while (d_lo < nd_lo) {
                                if (sm_at(d_lo) && sm_at(d_lo + 1)) {
                                    uint8_t a = sq[d_lo], b = sq[d_lo + 1];
                                    if (a < 4 && b < 4) { --dcnt[(a << 2) | b]; --d_tot; }
                                }
                                ++d_lo;
                            }
                            while (d_hi < nd_hi) {
                                if (sm_at(d_hi) && sm_at(d_hi + 1)) {
                                    uint8_t a = sq[d_hi], b = sq[d_hi + 1];
                                    if (a < 4 && b < 4) { ++dcnt[(a << 2) | b]; ++d_tot; }
                                }
                                ++d_hi;
                            }
                            size_t ns_lo = (p > S_RAD) ? (p - S_RAD) : 0;
                            size_t ns_hi = std::min(L, p + S_RAD + 1);
                            while (s_lo < ns_lo) { s_cnt -= sm_at(s_lo); ++s_lo; }
                            while (s_hi < ns_hi) { s_cnt += sm_at(s_hi); ++s_hi; }
                        }
                        if (sm_at(p)) {
                            const size_t wlen = (s_hi > s_lo) ? (s_hi - s_lo) : 1;
                            const double sf = double(s_cnt) / double(wlen);
                            const uint8_t sm_q = uint8_t(std::clamp(int(std::lround(sf * 7.0)), 0, 7));
                            if (sm_q == 0u) continue;
                            uint8_t h2_sm = 0u;
                            if (d_tot >= 2) {
                                double sum_c = 0.0;
                                for (int k = 0; k < 16; ++k) sum_c += xlnx[dcnt[k]];
                                double H = (xlnx[d_tot] - sum_c) / double(d_tot);
                                double h2 = std::clamp(H * INV_LN16, 0.0, 1.0);
                                h2_sm = uint8_t(std::clamp(int(std::lround(h2 * 15.0)), 0, 15));
                            }
                            const uint8_t old_v = dr[p];
                            if (!(old_v & 1u)) {
                                dr[p] = uint8_t(1u | (h2_sm << 1) | (sm_q << 5));
                            } else {
                                const uint8_t old_h2 = uint8_t((old_v >> 1) & 15u);
                                const uint8_t old_cf = uint8_t((old_v >> 5) & 7u);
                                const uint32_t w_sm  = uint32_t(h2_sm) * uint32_t(h2_sm) * uint32_t(sm_q);
                                const uint32_t w_old = uint32_t(old_h2) * uint32_t(old_h2) * uint32_t(old_cf);
                                if (w_sm > w_old || (w_sm == w_old && h2_sm > old_h2)) {
                                    dr[p] = uint8_t(1u | (h2_sm << 1) | (sm_q << 5));
                                }
                            }
                        }
                    }
                };
                constexpr size_t SM_CHUNK = 2097152;
                if (L < 2 * SM_CHUNK || NC >= 4) {
                    apply_sm_chunk(0, L);
                } else {
                    const size_t nch = (L + SM_CHUNK - 1) / SM_CHUNK;
#ifdef _OPENMP
                    #pragma omp parallel for schedule(dynamic, 1)
#endif
                    for (size_t ci_sm = 0; ci_sm < nch; ++ci_sm) {
                        const size_t clo = ci_sm * SM_CHUNK;
                        const size_t chi = std::min(L, clo + SM_CHUNK);
                        apply_sm_chunk(clo, chi);
                    }
                }
            }
        }
    } // 384 MB AdaptiveRepeatCounter freed immediately!
    release_os_heap();

    // O(1)-RAM Local GC Binning (only 1 B/bp gc_plus[i].gc_bin kept; ZERO gc_smooth, ZERO gc_minus!)
    std::vector<LocalGCField> gc_plus;
    assign_global_gc_bins(seq_ptrs, gc_plus);
    int n_gc_bins = gc_plus.empty() ? 1 : gc_plus[0].n_bins;
    diag.gc_bins = n_gc_bins;

    BoundarySuite bnd;
    bnd.reset();
    calibrate_physics_baselines(contigs, bnd);

    // 2. Stage 0 + Automatic Genetic Code Selection (Table 1/11 vs Table 4 vs Table 6 via OOF Coding Gain!)
    // Overlap-free, contig-order-invariant 2-fold out-of-fold coding gain:
    // Greedy longest-first interval deduplication across both strands per contig prevents nested
    // or overlapping exon/ORF seeds (e.g. a shared acceptor paired with adjacent donors) from
    // leaking identical codons across train and test folds when alternating fold assignment.
    auto eval_oof_for_seeds = [&](
        const std::vector<ContigInput>& ctgs,
        const std::vector<LocalGCField>& gcf,
        const std::vector<SeedSegment>& sds,
        const BackgroundModel& bg_cand,
        const GeneticCode& gc_cand
    ) -> double {
        if (sds.size() < 2) return 0.0;
        struct SeedIv { size_t ci; uint32_t fs, fe; size_t idx; };
        std::vector<SeedIv> items;
        items.reserve(sds.size());
        for (size_t i = 0; i < sds.size(); ++i) {
            const auto& sd = sds[i];
            const size_t L = ctgs[sd.contig_idx].seq.size();
            if (sd.end <= sd.start || sd.end > L) continue;
            uint32_t fs = sd.is_minus ? uint32_t(L - sd.end) : sd.start;
            uint32_t fe = sd.is_minus ? uint32_t(L - sd.start) : sd.end;
            items.push_back({sd.contig_idx, fs, fe, i});
        }
        std::sort(items.begin(), items.end(), [&](const SeedIv& a, const SeedIv& b) {
            if (a.ci != b.ci) return a.ci < b.ci;
            uint32_t la = a.fe - a.fs, lb = b.fe - b.fs;
            if (la != lb) return la > lb;
            if (a.fs != b.fs) return a.fs < b.fs;
            return sds[a.idx].is_minus < sds[b.idx].is_minus;
        });
        std::vector<SeedIv> kept;
        kept.reserve(items.size());
        size_t cur_ci = SIZE_MAX;
        std::set<std::pair<uint32_t, uint32_t>> used;
        for (const auto& it : items) {
            if (it.ci != cur_ci) { cur_ci = it.ci; used.clear(); }
            auto ub = used.lower_bound({it.fs, 0});
            bool ov = (ub != used.end() && ub->first < it.fe);
            if (!ov && ub != used.begin() && std::prev(ub)->second > it.fs) ov = true;
            if (!ov) { used.insert({it.fs, it.fe}); kept.push_back(it); }
        }
        if (kept.size() < 2) return 0.0;
        std::sort(kept.begin(), kept.end(), [&](const SeedIv& a, const SeedIv& b) {
            if (ctgs[a.ci].name != ctgs[b.ci].name) return ctgs[a.ci].name < ctgs[b.ci].name;
            if (a.fs != b.fs) return a.fs < b.fs;
            if (a.fe != b.fe) return a.fe < b.fe;
            if (sds[a.idx].is_minus != sds[b.idx].is_minus) return sds[a.idx].is_minus < sds[b.idx].is_minus;
            return a.ci < b.ci;
        });
        CodingModel fold_cm[2];
        fold_cm[0].reset(n_gc_bins); fold_cm[1].reset(n_gc_bins);
        for (size_t r = 0; r < kept.size(); ++r) {
            const auto& sd = sds[kept[r].idx];
            auto sl = slice_strand_seq(ctgs[sd.contig_idx].seq, sd.is_minus, sd.start, sd.end);
            auto gb = slice_strand_gc_bin(gcf[sd.contig_idx], sd.is_minus, sd.start, sd.end);
            if (sl.size() >= 6) fold_cm[r & 1].add_coding_segment(sl.data(), gb.data(), 0, sl.size(), sd.weight, gc_cand);
        }
        fold_cm[0].finalize(bg_cand, gc_cand);
        fold_cm[1].finalize(bg_cand, gc_cand);
        double gain = 0.0;
        for (size_t r = 0; r < kept.size(); ++r) {
            const auto& sd = sds[kept[r].idx];
            int opp = 1 - int(r & 1);
            if (!fold_cm[opp].trained) continue;
            auto sl = slice_strand_seq(ctgs[sd.contig_idx].seq, sd.is_minus, sd.start, sd.end);
            auto gb = slice_strand_gc_bin(gcf[sd.contig_idx], sd.is_minus, sd.start, sd.end);
            double sc = 0.0; int prev_c = -1;
            for (size_t p = 0; p + 3 <= sl.size(); p += 3) {
                int c = codon_idx(sl.data(), p);
                if (c < 0 || is_stop_idx(c, gc_cand)) { prev_c = -1; continue; }
                int g = std::min<int>(gb[p], n_gc_bins - 1);
                int pb = (p > 0 && sl[p - 1] < 4) ? int(sl[p - 1]) : (c & 3);
                double l_cds_c = (prev_c >= 0) ? double(fold_cm[opp].log_p_cds[g][prev_c * 64 + c]) : double(fold_cm[opp].log_p_cds_marg[g][c]);
                sc += double(fold_cm[opp].neg_log_surv[g][pb]) + l_cds_c - double(fold_cm[opp].log_p0_sense[g][pb][c]);
                prev_c = c;
            }
            gain += sc;
        }
        return gain;
    };

    // Kraft bound on a genome-wide coding claim: twice the log of (2 strands * genome length / fwer_alpha)
    const double global_kraft_bound = 2.0 * (std::log(std::max(1000.0, 2.0 * double(total_acgt))) + std::log(1.0 / std::max(1e-6, cfg.fwer_alpha)));
    GeneticCode gcode = GeneticCode::from_table(cfg.gcode_table > 0 ? cfg.gcode_table : 1);
    if (cfg.gcode_table == 0) {
        // Uniform stratified 4 Mb sample for genetic-code comparison (same ORF-only protocol for Tables 1, 4, 6;
        // zero genome-size cap, zero protein veto, so auto == forced once a table is selected!)
        constexpr size_t GC_PROBE_CAP = 4000000;
        constexpr size_t GC_BLK = 250000;
        struct ProbeBlk { size_t ci, off, len; };
        std::vector<ProbeBlk> p_avail, p_pick;
        size_t p_acgt = 0;
        for (size_t ci = 0; ci < NC; ++ci) {
            const auto& sq = contigs[ci].seq;
            for (size_t off = 0; off < sq.size(); off += GC_BLK) {
                size_t len = std::min(GC_BLK, sq.size() - off);
                if (len < 1000) continue;
                size_t nn = 0;
                for (size_t q = off; q < off + len; q += 64) if (sq[q] < 4) ++nn;
                if (nn * 64 * 4 >= len) p_avail.push_back({ci, off, len});
            }
        }
        size_t avail_bp = 0;
        for (const auto& pb : p_avail) avail_bp += pb.len;
        if (avail_bp <= GC_PROBE_CAP) {
            p_pick = p_avail;
        } else if (!p_avail.empty()) {
            // Evenly sample blocks across the whole assembly until picked bases reach GC_PROBE_CAP (4 Mb)!
            double keep_frac = double(GC_PROBE_CAP) / double(avail_bp);
            double acc = 0.0;
            size_t picked_bp = 0;
            for (const auto& pb : p_avail) {
                acc += keep_frac * double(pb.len);
                if (acc >= double(pb.len) * 0.5 || picked_bp == 0) {
                    p_pick.push_back(pb);
                    picked_bp += pb.len;
                    acc -= double(pb.len);
                    if (picked_bp >= GC_PROBE_CAP) break;
                }
            }
        }
        std::vector<ContigInput> p_contigs;
        std::vector<const std::vector<uint8_t>*> p_ptrs;
        std::vector<LocalGCField> p_gc;
        std::vector<std::vector<uint8_t>> p_drep;
        p_contigs.reserve(p_pick.size());
        p_gc.reserve(p_pick.size());
        p_drep.reserve(p_pick.size());
        for (const auto& pb : p_pick) {
            ContigInput c;
            c.name = contigs[pb.ci].name;
            c.seq.assign(contigs[pb.ci].seq.begin() + pb.off, contigs[pb.ci].seq.begin() + pb.off + pb.len);
            for (uint8_t b : c.seq) if (b < 4) ++p_acgt;
            LocalGCField lg;
            lg.n_bins = n_gc_bins;
            lg.gc_bin.assign(gc_plus[pb.ci].gc_bin.begin() + pb.off, gc_plus[pb.ci].gc_bin.begin() + pb.off + pb.len);
            std::vector<uint8_t> dm(drep_plus[pb.ci].begin() + pb.off, drep_plus[pb.ci].begin() + pb.off + pb.len);
            p_contigs.push_back(std::move(c));
            p_gc.push_back(std::move(lg));
            p_drep.push_back(std::move(dm));
        }
        for (const auto& c : p_contigs) p_ptrs.push_back(&c.seq);

        if (p_acgt >= 20000) {
            auto score_probe_code = [&](int tid) -> std::pair<double, double> {
                GeneticCode gcand = GeneticCode::from_table(tid);
                BackgroundModel bcand;
                bcand.fit(p_ptrs, p_gc, n_gc_bins, gcand);
                auto [psds, _nex] = extract_stage0_seeds(p_contigs, p_gc, bcand, p_drep, bnd, p_acgt, gcand, 0.05, false);
                (void)_nex;
                if (psds.size() < 4) return {0.0, 0.0};
                size_t tot_cod = 0, reass_cod = 0;
                for (size_t r = 0; r < psds.size(); ++r) {
                    const auto& sd = psds[r];
                    auto sl = slice_strand_seq(p_contigs[sd.contig_idx].seq, sd.is_minus, sd.start, sd.end);
                    for (size_t p = 0; p + 3 <= sl.size(); p += 3) {
                        int c = codon_idx(sl.data(), p);
                        if (c < 0 || is_stop_idx(c, gcand)) continue;
                        ++tot_cod;
                        if ((tid == 4 && c == 56) || (tid == 6 && (c == 48 || c == 50))) ++reass_cod;
                    }
                }
                double gain = eval_oof_for_seeds(p_contigs, p_gc, psds, bcand, gcand);
                double reass_frac = (tot_cod > 0) ? (double(reass_cod) / double(tot_cod)) : 0.0;
                return {gain, reass_frac};
            };
            auto [g1, _f1] = score_probe_code(1);
            (void)_f1;
            double best_gain = g1;
            int best_tid = 1;
            for (int alt_tid : {4, 6}) {
                auto [g_alt, r_frac] = score_probe_code(alt_tid);
                double min_frac = (alt_tid == 6) ? 0.015 : 0.005;
                if (r_frac >= min_frac && g_alt >= std::max(1.0, g1) * 1.35 && g_alt > g1 + global_kraft_bound && g_alt > best_gain) {
                    best_gain = g_alt;
                    best_tid = alt_tid;
                }
            }
            gcode = GeneticCode::from_table(best_tid);
        }
    }

    BackgroundModel bg;
    bg.fit(seq_ptrs, gc_plus, n_gc_bins, gcode);
    auto [seeds, n_exon_seeds] = extract_stage0_seeds(contigs, gc_plus, bg, drep_plus, bnd, total_acgt, gcode, 0.05, true);
    double oof_coding_gain = eval_oof_for_seeds(contigs, gc_plus, seeds, bg, gcode);
    diag.genetic_code = gcode.table_id;
    diag.n_stage0_seeds = seeds.size();
    diag.n_stage0_exon_seeds = n_exon_seeds;

    // Subtract Stage-0 Z_3 selection bias measured on a stratified 12 Mb dinucleotide-shuffled control
    double oof_null_gain = 0.0;
    if (seeds.size() >= 2 && oof_coding_gain > 0.0) {
        constexpr size_t NULL_OOF_CAP = 12000000;
        constexpr size_t BLK_SZ = 500000;
        struct OofBlk { size_t ci, off, len, acgt; };
        std::vector<OofBlk> avail_blks;
        for (size_t ci = 0; ci < NC; ++ci) {
            const auto& sq = contigs[ci].seq;
            const size_t L = sq.size();
            for (size_t off = 0; off < L; off += BLK_SZ) {
                size_t len = std::min(BLK_SZ, L - off);
                if (len < 500) continue;
                size_t acgt = 0;
                for (size_t p = off; p < off + len; ++p) if (sq[p] < 4) ++acgt;
                if (acgt >= 500) avail_blks.push_back({ci, off, len, acgt});
            }
        }
        std::vector<OofBlk> pick_blks;
        size_t n_acgt_tot = 0;
        pick_blks = sample_blocks_proportional(avail_blks, NULL_OOF_CAP, [](const OofBlk& b) { return b.acgt; });
        for (const auto& b : pick_blks) n_acgt_tot += b.acgt;
        for (uint64_t rep = 0; rep < 3; ++rep) {
            std::vector<ContigInput> n_contigs;
            for (size_t bi = 0; bi < pick_blks.size(); ++bi) {
                const auto& b = pick_blks[bi];
                std::vector<uint8_t> sl(contigs[b.ci].seq.begin() + b.off, contigs[b.ci].seq.begin() + b.off + b.len);
                n_contigs.push_back({contigs[b.ci].name, euler_dinuc_shuffle(sl, (777777ULL ^ cfg.seed) + rep * 104729ULL + bi * 997ULL, 2000), {}, {}});
            }
            if (!n_contigs.empty() && n_acgt_tot > 0) {
                size_t NNC = n_contigs.size();
                std::vector<LocalGCField> n_gp(NNC);
                std::vector<std::vector<uint8_t>> n_drep_p(NNC);
                for (size_t i = 0; i < NNC; ++i) {
                    n_gp[i] = compute_local_gc_bins_from_edges(n_contigs[i].seq, gc_plus[0].bin_edges, n_gc_bins);
                    n_drep_p[i].assign(n_contigs[i].seq.size(), 0);
                }
                auto [n_seeds, _nex] = extract_stage0_seeds(n_contigs, n_gp, bg, n_drep_p, bnd, total_acgt, gcode, 0.05);
                (void)_nex;
                if (n_seeds.size() >= 2) {
                    double raw_null = eval_oof_for_seeds(n_contigs, n_gp, n_seeds, bg, gcode);
                    if (raw_null > 0.0) {
                        double scaled = raw_null * std::max(1.0, double(total_acgt) / double(n_acgt_tot));
                        if (scaled > oof_null_gain) oof_null_gain = scaled;
                    }
                }
            }
        }
    }
    oof_coding_gain -= 1.5 * oof_null_gain;
    // Without evidence or a network, a genome with no measurable codon bias has nothing to call genes from
    if (oof_coding_gain < global_kraft_bound && !any_rna && !any_prot && cfg.universal_hook_dir.empty()) {
        diag.fdr_score_threshold = -1.0;
        diag.termination_reason = "below_stage0_oof_kraft";
        diag.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return out;
    }

    {
        size_t s0_bp = 0;
        for (const auto& sd : seeds) s0_bp += (sd.end > sd.start) ? (sd.end - sd.start) : 0;
        double est_nc_f = std::clamp((double(total_acgt) - 0.65 * double(s0_bp)) / std::max(1.0, double(total_acgt)), 0.0, 1.0);
        bg.update_w5(est_nc_f, gcode);
    }
    bool has_global_coding = (oof_coding_gain >= global_kraft_bound);
    CodingModel cod_model;
    cod_model.reset(n_gc_bins);
    if (has_global_coding) {
        for (const auto& sd : seeds) {
            auto sl = slice_strand_seq(contigs[sd.contig_idx].seq, sd.is_minus, sd.start, sd.end);
            auto gb = slice_strand_gc_bin(gc_plus[sd.contig_idx], sd.is_minus, sd.start, sd.end);
            if (sl.size() >= 6) cod_model.add_coding_segment(sl.data(), gb.data(), 0, sl.size(), sd.weight, gcode);
        }
    }
    cod_model.finalize(bg, gcode);

    // Bootstrap start/stop WAMs from ORF seeds
    bool majority_exon_seeds = (n_exon_seeds * 2 > seeds.size());
    if (has_global_coding) for (const auto& sd : seeds) {
        if (sd.is_internal_exon) continue;
        const size_t L = contigs[sd.contig_idx].seq.size();
        if (sd.has_start_codon && sd.start >= 40 && sd.start + 40 < L) {
            auto sl = slice_strand_seq(contigs[sd.contig_idx].seq, sd.is_minus, sd.start - 40, sd.start + 40);
            bnd.start_wam.add(sl.data(), 80, 40, sd.weight, true);
        }
        if (sd.end >= 24 && sd.end + 24 < L) {
            auto sl = slice_strand_seq(contigs[sd.contig_idx].seq, sd.is_minus, sd.end - 24, sd.end + 24);
            bnd.stop_wam.add(sl.data(), 48, 24, sd.weight, true);
        }
    }
    {
        const size_t bg_step = acgt_coprime_step(total_acgt * 2, 50000, 1);
        for (size_t ci = 0; ci < NC; ++ci) {
            const auto& fwd = contigs[ci].seq;
            const size_t L = fwd.size();
            if (L < 64) continue;
            for (int st = 0; st < 2; ++st) {
                const bool is_m = (st == 1);
                for (size_t i = 24; i + 24 < L; i += bg_step) {
                    uint8_t b0 = is_m ? comp_base(fwd[L - 1 - i]) : fwd[i];
                    uint8_t b1 = is_m ? comp_base(fwd[L - 2 - i]) : fwd[i + 1];
                    uint8_t b2 = is_m ? comp_base(fwd[L - 3 - i]) : fwd[i + 2];
                    if (i >= 40 && i + 40 < L && b1 == 3 && b2 == 2 && (b0 == 0 || (!majority_exon_seeds && (b0 == 2 || b0 == 3)))) {
                        auto sl = slice_strand_seq(fwd, is_m, i - 40, i + 40);
                        bnd.start_wam.add(sl.data(), 80, 40, 1.0, false);
                    } else if (is_stop_codon(b0, b1, b2, gcode)) {
                        auto sl = slice_strand_seq(fwd, is_m, i - 24, i + 24);
                        bnd.stop_wam.add(sl.data(), 48, 24, 1.0, false);
                    }
                }
            }
        }
    }
    bnd.start_wam.finalize();
    bnd.stop_wam.finalize();
    bnd.allow_alt_starts = !majority_exon_seeds;

    struct DecodeTask {
        size_t ci;
        bool is_minus;
        size_t win_lo, win_hi;
        size_t keep_lo, keep_hi;
        bool streamed = false;              // zero-seam streamed decode of strand range [win_lo, win_hi)
        const StrandEvidence* ev = nullptr; // evidence restricted to the range (nullptr: the whole strand's)
    };

    double repeat_weight = 1.0; // set by repeat_null_weight() before each decode

    // Unified zero-overhead tiled decoder: slices seq/gc/drep, computes local tandem, rasterizes RNA & protein per tile!
    auto decode_tasks = [&](
        const std::vector<DecodeTask>& tasks,
        const CodingModel& cm,
        const BoundarySuite& bs,
        const IntronModel& im_use,
        bool allow_ov,
        bool use_iir,
        bool use_mea = false,
        bool apply_univ = false
    ) -> std::pair<std::vector<PredictedGene>, double> {
        SOEIntronKernel kn_shared;
        const SOEIntronKernel* kn_ptr = nullptr;
        if (use_mea && im_use.enabled && bs.donor_cal.fitted && bs.acc_cal.fitted) {
            kn_shared.init(im_use);
            kn_ptr = &kn_shared;
        }

        // In a full-genome MEA pass, every strand that would be cut into several tiles becomes ONE zero-seam
        // streamed decode of the whole strand.
        std::vector<DecodeTask> run_tasks;
        if (kn_ptr != nullptr) {
            std::unordered_map<size_t, size_t> n_tiles_of;
            for (const auto& tk : tasks) if (!tk.streamed) ++n_tiles_of[2 * tk.ci + size_t(tk.is_minus)];
            for (const auto& tk : tasks) {
                auto& nt = n_tiles_of[2 * tk.ci + size_t(tk.is_minus)];
                if (tk.streamed || nt == 1) {
                    run_tasks.push_back(tk);
                } else if (nt > 1) {
                    const size_t full_L = contigs[tk.ci].seq.size();
                    run_tasks.push_back({tk.ci, tk.is_minus, 0, full_L, 0, full_L, true, nullptr});
                    nt = 0;
                }
            }
        } else {
            run_tasks = tasks;
        }
        std::vector<std::vector<PredictedGene>> per_task(run_tasks.size());
        std::vector<double> per_sc(run_tasks.size(), 0.0);

        auto map_exons_to_fwd = [](const std::vector<std::pair<uint32_t, uint32_t>>& in_ex, bool is_m, size_t win_lo, size_t full_L) {
            std::vector<std::pair<uint32_t, uint32_t>> out_ex;
            out_ex.reserve(in_ex.size());
            if (!is_m) {
                for (const auto& ex : in_ex) out_ex.push_back({ex.first + uint32_t(win_lo), ex.second + uint32_t(win_lo)});
            } else {
                for (auto rit = in_ex.rbegin(); rit != in_ex.rend(); ++rit) {
                    uint32_t ss = uint32_t(win_lo) + rit->first;
                    uint32_t se = uint32_t(win_lo) + rit->second;
                    out_ex.push_back({uint32_t(full_L - se), uint32_t(full_L - ss)});
                }
            }
            return out_ex;
        };

        constexpr size_t STREAM_TILE = 524288ULL; // 524 kb exact zero-seam streaming (<1.25 GiB Peak RSS, >10 Mb introns exact!)
        StreamOptions stream_opt;
#ifdef _OPENMP
        size_t n_multi = 0;
        for (const auto& tk : run_tasks) {
            if (tk.streamed && tk.win_hi - tk.win_lo > STREAM_TILE) ++n_multi;
        }
        n_multi = std::max<size_t>(1, n_multi);
        stream_opt.resident = std::clamp<size_t>((size_t(omp_get_max_threads()) + n_multi - 1) / n_multi, 2, 4);
#endif

        constexpr size_t GIANT_BP = 24000000ULL;
        auto is_giant = [&](const DecodeTask& tk) { return tk.streamed && tk.win_hi - tk.win_lo >= GIANT_BP; };
        const size_t n_giant = size_t(std::count_if(run_tasks.begin(), run_tasks.end(), is_giant));
#ifdef _OPENMP
        const int req_thr = std::max(1, (cfg.threads > 0) ? cfg.threads : omp_get_max_threads());
#else
        const int req_thr = 1;
#endif
        const StreamSlots giant_slots = plan_stream_slots(n_giant, size_t(req_thr), (n_giant > 0) ? avail_ram_bytes() : 0);

        std::string task_err;
        auto run_task = [&](size_t ti) {
            try {
            const auto& tk = run_tasks[ti];
            const size_t full_L = contigs[tk.ci].seq.size();
            const auto& full_ev = tk.ev ? *tk.ev : (tk.is_minus ? contigs[tk.ci].ev_minus : contigs[tk.ci].ev_plus);

            // Everything the decoder reads on strand window [wlo, whi). `wev` receives the evidence introns inside the
            // window; with `mark_crossing` an intron leaving the window also marks its inside splice site, by a
            // stand-in partner at 0 or W - 2, where extract_sparse_events() never emits a splice site.
            auto build_window_bundle = [&](size_t wlo, size_t whi, StreamTileBundle& tb, StrandEvidence& wev, bool mark_crossing) {
                const size_t W = whi - wlo;
                tb.pad_lo = wlo;
                tb.pad_hi = whi;
                tb.seq = slice_strand_seq(contigs[tk.ci].seq, tk.is_minus, wlo, whi);
                auto window_sites = [&](uint32_t d, uint32_t a, uint32_t& wd, uint32_t& wa) -> bool {
                    const bool din = (d >= wlo && d < whi), ain = (a >= wlo && size_t(a) + 2 <= whi);
                    wd = din ? uint32_t(d - wlo) : 0u;
                    wa = ain ? uint32_t(a - wlo) : uint32_t(W - 2);
                    return (din && ain) || (mark_crossing && (din || ain));
                };
                uint32_t wd = 0, wa = 0;
                for (const auto& j : full_ev.rna_juncs) {
                    if (window_sites(j.donor, j.acceptor, wd, wa)) wev.rna_juncs.push_back({wd, wa, j.count, j.log_bf});
                }
                for (const auto& p : full_ev.prot_introns) {
                    if (window_sites(p.donor, p.acceptor, wd, wa)) wev.prot_introns.push_back({wd, wa, p.phase, p.log_bf});
                }
                wev.index_introns(W);

                LocalGCField wgc;
                wgc.n_bins = n_gc_bins;
                wgc.gc_bin = slice_strand_gc_bin(gc_plus[tk.ci], tk.is_minus, wlo, whi);
                std::vector<uint8_t> wdm = slice_strand_mask(drep_plus[tk.ci], tk.is_minus, wlo, whi);
                std::vector<uint8_t> wum; // user soft-mask, needed only while copy-number repeats are discounted
                const auto& smb = contigs[tk.ci].softmask_bits;
                if (repeat_weight < 1.0 && !smb.empty()) {
                    wum.resize(W);
                    for (size_t p = 0; p < W; ++p) {
                        const size_t fp = tk.is_minus ? (full_L - 1 - (wlo + p)) : (wlo + p);
                        wum[p] = uint8_t((smb[fp >> 3] >> (fp & 7)) & 1u);
                    }
                }
                const std::vector<uint8_t>* um_ptr = wum.empty() ? nullptr : &wum;
                std::vector<float> wbpm(size_t(n_gc_bins), 0.25f);
                for (int g = 0; g < n_gc_bins; ++g) {
                    const auto& p0g = bg.p0[size_t(std::min(g, int(bg.p0.size()) - 1))];
                    wbpm[size_t(g)] = float(std::clamp(p0g[0]*p0g[0] + p0g[1]*p0g[1] + p0g[2]*p0g[2] + p0g[3]*p0g[3], 0.25, 0.90));
                }
                std::vector<float> wtan = compute_tandem_logp(tb.seq, &wgc.gc_bin, &wbpm);
                auto wpll = full_ev.rasterize_prot_codon_ll(wlo, whi);
                const std::array<std::vector<float>, 3>* pll_ptr = (!wpll[0].empty()) ? &wpll : nullptr;

                bool has_n_win = false;
                if (apply_univ && ub.active && ub.l_cds > 0.0) {
                    for (uint8_t b : tb.seq) { if (b >= 4) { has_n_win = true; break; } }
                }
                const double bbs_u = (apply_univ && ub.active && ub.l_cds > 0.0 && !has_n_win) ? ub.base_body_scale : 1.0;
                tb.pref = cm.build_prefix_sums(tb.seq, wgc, bg, wtan, pll_ptr, &wdm, gcode, bbs_u, repeat_weight, um_ptr);
                const bool need_ev = !tb.has_cached_events;
                if (need_ev) {
                    tb.events = extract_sparse_events(tb.seq, bs, wev, im_use.enabled, bs.allow_alt_starts, use_iir, gcode);
                }
                if (apply_univ && ub.active) {
                    const std::string cid = "C" + std::to_string(tk.ci);
                    const char st_ch = tk.is_minus ? '-' : '+';
                    if (need_ev) {
                        ub.apply_to_events(cid, st_ch, wlo, whi, full_L, tb.events, &tb.seq);
                    }
                    ub.apply_to_body(cid, st_ch, wlo, tb.seq.size(), full_L, tb.pref, &tb.seq, &wdm, pll_ptr, has_n_win, repeat_weight, um_ptr);
                    if (kn_ptr != nullptr) {
                        ub.apply_to_intron(cid, st_ch, wlo, tb.seq.size(), full_L, tb.pref, tb.events, tb.intron_pref, &tb.seq, need_ev);
                    }
                }
                tb.gc_bin = std::move(wgc.gc_bin);
            };

            const bool floor_off = (apply_univ && ub.active && ub.floor_off);
            DecodeResult dres;
            if (tk.streamed) {
                StreamOptions opt = stream_opt;
                if (is_giant(tk)) opt.resident = giant_slots.resident;
                opt.range_lo = tk.win_lo;
                opt.range_hi = tk.win_hi;
                dres = decode_strand_fb_mea_streamed(
                    contigs[tk.ci].name, '+', full_L, im_use, full_ev,
                    cfg.allow_partial, cfg.allow_partial, gcode, &bg.neg_log_p0_ag,
                    kn_ptr, floor_off, STREAM_TILE,
                    [&](size_t plo, size_t phi, StreamTileBundle& tb) {
                        StrandEvidence wev;
                        build_window_bundle(plo, phi, tb, wev, true);
                    },
                    nullptr, nullptr, opt
                );
                if (full_L >= 24000000ULL) release_os_heap();
            } else {
                StreamTileBundle tb;
                StrandEvidence wev;
                build_window_bundle(tk.win_lo, tk.win_hi, tb, wev, false);
                bool p5 = cfg.allow_partial && (tk.win_lo == 0);
                bool p3 = cfg.allow_partial && (tk.win_hi == full_L);
                dres = (kn_ptr != nullptr)
                    ? decode_strand_fb_mea(
                        contigs[tk.ci].name, '+', tb.seq, tb.pref, im_use, wev, tb.events, p5, p3, gcode,
                        tb.gc_bin.data(), &bg.neg_log_p0_ag, kn_ptr, nullptr, nullptr,
                        floor_off,
                        tb.intron_pref.empty() ? nullptr : tb.intron_pref.data()
                    )
                    : decode_strand_exact(
                        contigs[tk.ci].name, '+', tb.seq, tb.pref, bs, im_use, wev, tb.events, allow_ov, p5, p3, gcode,
                        tb.gc_bin.data(), &bg.neg_log_p0_ag
                    );
            }
            const size_t off = tk.streamed ? 0 : tk.win_lo; // a streamed decode already reports strand coordinates
            if (apply_univ && ub.active && net_model.loaded && net_model.has_pt) {
                NeuralWorkspace pt_ws;
                StreamTileBundle loc_tb;
                size_t cache_lo = 1, cache_hi = 0;
                const size_t lim_lo = tk.win_lo, lim_hi = tk.win_hi;
                std::vector<std::pair<size_t, size_t>> orig_strand_spans(dres.genes.size(), {0u, 0u});
                for (size_t gi_s = 0; gi_s < dres.genes.size(); ++gi_s) {
                    if (!dres.genes[gi_s].exons.empty()) {
                        orig_strand_spans[gi_s] = {
                            off + size_t(dres.genes[gi_s].exons.front().first),
                            off + size_t(dres.genes[gi_s].exons.back().second)
                        };
                    }
                }
                for (size_t gi_idx = 0; gi_idx < dres.genes.size(); ++gi_idx) {
                    auto& g = dres.genes[gi_idx];
                    if (g.exons.empty()) continue;
                    float pto0[2] = {0.0f, 0.0f};
                    net_model.score_transcript_from_fwd(contigs[tk.ci].seq, tk.is_minus, off, g.exons, g.init_phase, gcode.table_id, pt_ws, pto0);
                    double best_pto0 = double(pto0[0]);
                    const double base_comb = double(pto0[0]) + double(pto0[1]);

                    // Exon-1 N-terminal start resolution only on complete, single-isoform, unguided loci (preserves .t2+ sync!)
                    if (!bs.use_rbs && !g.partial_5p && !g.partial_3p && g.alt_isoforms.empty() && g.evidence_nats <= 0.0 &&
                        g.exons[0].second > g.exons[0].first + 18u) {
                        const uint32_t s0 = g.exons[0].first;
                        const uint32_t e0 = g.exons[0].second;
                        size_t tot_cds = 0;
                        for (const auto& [xs, xe] : g.exons) tot_cds += (xe - xs);
                        const size_t g_s0 = off + size_t(s0);
                        const size_t g_e0 = off + size_t(e0);
                        size_t min_g_s0 = std::max<size_t>(lim_lo, off);
                        for (size_t oj = 0; oj < orig_strand_spans.size(); ++oj) {
                            if (oj == gi_idx || orig_strand_spans[oj].second <= orig_strand_spans[oj].first) continue;
                            if (orig_strand_spans[oj].first <= g_s0 && orig_strand_spans[oj].first < g_e0) {
                                min_g_s0 = std::max(min_g_s0, std::min(g_s0, orig_strand_spans[oj].second));
                            }
                        }
                        const size_t raw_need_lo = (g_s0 > lim_lo + 240u) ? (g_s0 - 240u) : lim_lo;
                        const size_t need_lo = std::max(raw_need_lo, min_g_s0);
                        const size_t need_hi = std::min<size_t>(lim_hi, std::min<size_t>(g_e0, g_s0 + 360u) + 48u);
                        if (need_hi > need_lo + 30u) {
                            if (cache_lo > cache_hi || need_lo < cache_lo + 1026u || need_hi + 1026u > cache_hi) {
                                const size_t raw_lo = (need_lo > lim_lo + 2049u) ? (need_lo - 2049u) : lim_lo;
                                cache_lo = (raw_lo / 3u) * 3u;
                                cache_hi = std::min<size_t>(lim_hi, std::max<size_t>(need_hi + 2049u, cache_lo + 524288u));
                                StrandEvidence loc_ev;
                                build_window_bundle(cache_lo, cache_hi, loc_tb, loc_ev, false);
                            }
                            if (g_s0 >= cache_lo && g_s0 < cache_hi) {
                                const uint32_t s0_r = uint32_t(g_s0 - cache_lo);
                                const uint32_t e0_r = uint32_t(std::min<size_t>(cache_hi - cache_lo, g_e0 - cache_lo));
                                const int fr = int(s0_r % 3u);
                                const size_t k0 = size_t(s0_r - uint32_t(fr)) / 3u;
                                float bnd_s0 = 0.0f;
                                bool found_s0 = false;
                                auto s0_it = std::lower_bound(loc_tb.events.begin(), loc_tb.events.end(), s0_r, [](const SparseEvent& a, uint32_t p) { return a.pos < p; });
                                for (auto eit = s0_it; eit != loc_tb.events.end() && eit->pos == s0_r; ++eit) {
                                    if (eit->kind == EV_START) { bnd_s0 = eit->bnd_score; found_s0 = true; break; }
                                }
                                if (found_s0 && k0 < loc_tb.pref.pref[fr].size() && k0 < loc_tb.pref.stops[fr].size()) {
                                    struct CandS { uint32_t p_loc; double d_gen; };
                                    std::vector<CandS> cands;
                                    const uint32_t min_s0_r = (min_g_s0 > cache_lo)
                                        ? uint32_t(std::min<size_t>(cache_hi - cache_lo, min_g_s0 - cache_lo))
                                        : 0u;
                                    const uint32_t scan_lo_r = std::max<uint32_t>(min_s0_r, (s0_r > 240u) ? (s0_r - 240u) : 0u);
                                    const uint32_t scan_hi_r = std::min<uint32_t>(e0_r, std::min<uint32_t>(uint32_t(cache_hi - cache_lo), s0_r + 408u));
                                    auto ev_it0 = std::lower_bound(loc_tb.events.begin(), loc_tb.events.end(), scan_lo_r, [](const SparseEvent& a, uint32_t p) { return a.pos < p; });
                                    for (auto eit = ev_it0; eit != loc_tb.events.end() && eit->pos < scan_hi_r; ++eit) {
                                        const auto& ev = *eit;
                                        if (ev.kind != EV_START || ev.pos == s0_r || int(ev.pos % 3u) != fr || ev.pos >= e0_r) continue;
                                        if (cache_lo + size_t(ev.pos) < min_g_s0) continue;
                                        const uint32_t p_loc = uint32_t(cache_lo + size_t(ev.pos) - off);
                                        if (p_loc + 18u > e0) continue;
                                        const int64_t new_tot = int64_t(tot_cds) + int64_t(s0) - int64_t(p_loc);
                                        if (new_tot < 75) continue;
                                        const size_t kc = size_t(ev.pos - uint32_t(fr)) / 3u;
                                        if (kc >= loc_tb.pref.pref[fr].size() || kc >= loc_tb.pref.stops[fr].size()) continue;
                                        if (loc_tb.pref.stops[fr][std::max(kc, k0)] != loc_tb.pref.stops[fr][std::min(kc, k0)]) continue;
                                        const double d_gen = double(ev.bnd_score - bnd_s0) + (loc_tb.pref.pref[fr][k0] - loc_tb.pref.pref[fr][kc]);
                                        if (d_gen > -2.2) cands.push_back({p_loc, d_gen});
                                    }
                                    if (!cands.empty()) {
                                        std::sort(cands.begin(), cands.end(), [](const CandS& a, const CandS& b) { return a.d_gen > b.d_gen; });
                                        if (cands.size() > 4u) cands.resize(4u);
                                        double best_gain = 0.30, best_dgen = 0.0;
                                        uint32_t best_ploc = s0;
                                        auto tmp_ex = g.exons;
                                        for (const auto& cs : cands) {
                                            tmp_ex[0].first = cs.p_loc;
                                            float ptc[2] = {0.0f, 0.0f};
                                            net_model.score_transcript_from_fwd(contigs[tk.ci].seq, tk.is_minus, off, tmp_ex, g.init_phase, gcode.table_id, pt_ws, ptc);
                                            const double j_gain = cs.d_gen + 0.55 * ((double(ptc[0]) + double(ptc[1])) - base_comb);
                                            if (j_gain > best_gain) {
                                                best_gain = j_gain; best_ploc = cs.p_loc; best_dgen = cs.d_gen; best_pto0 = double(ptc[0]);
                                            }
                                        }
                                        if (best_ploc != s0) {
                                            g.exons[0].first = best_ploc;
                                            g.score_nats += best_dgen;
                                            orig_strand_spans[gi_idx].first = off + size_t(best_ploc);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    g.score_nats += 0.35 * std::clamp(best_pto0, -6.0, 3.0);
                    for (auto& iso : g.alt_isoforms) {
                        if (iso.exons.empty()) continue;
                        float pt_iso[2] = {0.0f, 0.0f};
                        net_model.score_transcript_from_fwd(contigs[tk.ci].seq, tk.is_minus, off, iso.exons, iso.init_phase, gcode.table_id, pt_ws, pt_iso);
                        iso.score_nats += 0.35 * std::clamp(double(pt_iso[0]), -6.0, 3.0);
                    }
                }
            }
            per_sc[ti] = dres.total_score_nats;
            const bool is_full = tk.streamed || (tk.win_lo == 0 && tk.win_hi == full_L);
            for (auto& g : dres.genes) {
                if (!is_full) {
                    size_t mid = tk.win_lo + (g.exons.front().first + g.exons.back().second) / 2;
                    if (mid < tk.keep_lo || mid >= tk.keep_hi) continue;
                }
                g.strand = tk.is_minus ? '-' : '+';
                g.exons = map_exons_to_fwd(g.exons, tk.is_minus, off, full_L);
                for (auto& iso : g.alt_isoforms) {
                    iso.exons = map_exons_to_fwd(iso.exons, tk.is_minus, off, full_L);
                }
                per_task[ti].push_back(std::move(g));
            }
            } catch (const std::exception& ex) {
#ifdef _OPENMP
                #pragma omp critical
#endif
                { if (task_err.empty()) task_err = ex.what(); }
            }
        };
        size_t max_nonstream_w = 0;
        for (const auto& tk : run_tasks) if (!tk.streamed) max_nonstream_w = std::max(max_nonstream_w, tk.win_hi - tk.win_lo);
#ifdef _OPENMP
        #pragma omp parallel num_threads(req_thr)
        #pragma omp single
#endif
        {
            char big_slots[3] = {};
            std::vector<char> giant_slot(giant_slots.strands, 0);
            std::vector<size_t> giant_bp(giant_slots.strands, 0); // each giant strand joins the slot with the fewest bases so far
            (void)big_slots;
            for (size_t ti = 0; ti < run_tasks.size(); ++ti) {
                const auto& tk_i = run_tasks[ti];
                if (is_giant(tk_i)) {
                    const size_t gs = size_t(std::min_element(giant_bp.begin(), giant_bp.end()) - giant_bp.begin());
                    giant_bp[gs] += tk_i.win_hi - tk_i.win_lo;
                    [[maybe_unused]] char* sl_g = &giant_slot[gs];
#ifdef _OPENMP
                    #pragma omp task default(shared) firstprivate(ti) depend(inout: *sl_g)
#endif
                    run_task(ti);
                } else if (!tk_i.streamed && max_nonstream_w >= 1200000ULL) {
#ifdef _OPENMP
                    char* sl_p = &big_slots[ti % 3];
                    #pragma omp task default(shared) firstprivate(ti) depend(inout: *sl_p)
#endif
                    run_task(ti);
                } else {
#ifdef _OPENMP
                    #pragma omp task default(shared) firstprivate(ti)
#endif
                    run_task(ti);
                }
            }
        }
        if (!task_err.empty()) throw std::runtime_error(task_err);
        std::vector<PredictedGene> all_g;
        double tot_s = 0.0;
        for (size_t ti = 0; ti < run_tasks.size(); ++ti) {
            tot_s += per_sc[ti];
            for (auto& g : per_task[ti]) all_g.push_back(std::move(g));
        }
        return {std::move(all_g), tot_s};
    };

    // Data-sized overlap OV = clamp(max(400 kb, max_evid_intron + 50 kb), 400 kb, 1.2 Mb)
    const size_t DATA_OV = std::clamp<size_t>(std::max<size_t>(393216, max_evid_intron + 50000), 393216, 1200000);
    auto build_all_tasks = [&]() {
        std::vector<DecodeTask> tasks;
        constexpr size_t CHUNK = 2097152;
        for (size_t ci = 0; ci < NC; ++ci) {
            const auto& fwd = contigs[ci].seq;
            const size_t L = fwd.size();
            if (L <= CHUNK + DATA_OV) {
                bool has_acgt = false;
                for (size_t q = 0; q < L; ++q) if (fwd[q] < 4) { has_acgt = true; break; }
                if (has_acgt) {
                    tasks.push_back({ci, false, 0, L, 0, L});
                    tasks.push_back({ci, true,  0, L, 0, L});
                }
            } else {
                const size_t n_tiles = (L + CHUNK - 1) / CHUNK;
                for (size_t ti = 0; ti < n_tiles; ++ti) {
                    size_t core_lo = (ti * L) / n_tiles;
                    size_t core_hi = ((ti + 1) * L) / n_tiles;
                    size_t wlo = (core_lo > DATA_OV) ? (core_lo - DATA_OV) : 0;
                    size_t whi = std::min(L, core_hi + DATA_OV);
                    bool has_acgt = false;
                    for (size_t q = wlo; q < whi; ++q) if (fwd[q] < 4) { has_acgt = true; break; }
                    if (has_acgt) {
                        // Push + and mirrored - strand mates adjacent so stratified EM always pairs opposite strands!
                        tasks.push_back({ci, false, wlo, whi, core_lo, core_hi});
                        tasks.push_back({ci, true, L - whi, L - wlo, L - core_hi, L - core_lo});
                    }
                }
            }
        }
        return tasks;
    };

    auto build_probe_folds = [&]() -> std::pair<std::vector<DecodeTask>, std::vector<DecodeTask>> {
        std::vector<DecodeTask> fa, fb;
        constexpr size_t SLICE_LEN = 500000;
        constexpr size_t MAX_SLICES = 16;
        struct SliceInfo { size_t ci, lo, hi, acgt; };
        auto count_acgt_span = [&](size_t ci, size_t lo, size_t hi) -> size_t {
            const auto& sq = contigs[ci].seq;
            size_t n = 0;
            for (size_t q = lo; q < hi; ++q) if (sq[q] < 4) ++n;
            return n;
        };
        std::vector<SliceInfo> slices;
        if (total_acgt <= SLICE_LEN * MAX_SLICES) {
            for (size_t ci = 0; ci < NC; ++ci) {
                size_t L = contigs[ci].seq.size();
                if (L < 500) continue;
                size_t half = L / 2;
                if (L <= SLICE_LEN) {
                    size_t a0 = count_acgt_span(ci, 0, half);
                    size_t a1 = count_acgt_span(ci, half, L);
                    if (a0 >= 250 && a1 >= 250) {
                        slices.push_back({ci, 0, half, a0});
                        slices.push_back({ci, half, L, a1});
                    }
                } else {
                    const size_t ns = (L + SLICE_LEN - 1) / SLICE_LEN;
                    for (size_t si = 0; si < ns; ++si) {
                        size_t off = (si * L) / ns;
                        size_t hi  = ((si + 1) * L) / ns;
                        if (hi - off < 500) continue;
                        size_t a = count_acgt_span(ci, off, hi);
                        if (a >= 500) slices.push_back({ci, off, hi, a});
                    }
                }
            }
        } else {
            std::vector<SliceInfo> avail;
            for (size_t ci = 0; ci < NC; ++ci) {
                size_t L = contigs[ci].seq.size();
                const size_t ns = std::max<size_t>(1, (L + SLICE_LEN - 1) / SLICE_LEN);
                for (size_t si = 0; si < ns; ++si) {
                    size_t off = (si * L) / ns;
                    size_t hi  = ((si + 1) * L) / ns;
                    if (hi - off < 2000) continue;
                    size_t a = count_acgt_span(ci, off, hi);
                    if (a >= 2000) avail.push_back({ci, off, hi, a});
                }
            }
            slices = sample_blocks_proportional(avail, SLICE_LEN * MAX_SLICES, [](const SliceInfo& s) { return s.acgt; });
        }
        for (size_t k = 0; k < slices.size(); ++k) {
            const auto& sl = slices[k];
            size_t L = contigs[sl.ci].seq.size();
            auto& dst = ((k & 1) == 0) ? fa : fb;
            dst.push_back({sl.ci, false, sl.lo, sl.hi, sl.lo, sl.hi});
            dst.push_back({sl.ci, true, L - sl.hi, L - sl.lo, L - sl.hi, L - sl.lo});
        }
        return {std::move(fa), std::move(fb)};
    };

    std::unordered_map<std::string, size_t> ctg_idx_map;
    ctg_idx_map.reserve(NC * 2);
    for (size_t ci = 0; ci < NC; ++ci) ctg_idx_map[contigs[ci].name] = ci;
    // How strongly a repeated position counts against coding. A repeat is either a gene family or a mobile element; at
    // coding density pi the prior odds that it is non-coding are (1 - pi) / pi, capped at certainty. pi is measured on
    // single-copy sequence, which the repeat null does not touch, so the weight cannot feed back on itself. Sparse
    // genomes, and genomes with no genes called yet, keep the full repeat null; families in gene-dense genomes survive.
    auto repeat_null_weight = [&](const std::vector<PredictedGene>& gs, const std::vector<DecodeTask>& decoded) -> double {
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> cds(NC);
        for (const auto& g : gs) for (const auto& ex : g.exons) cds[ctg_idx_map.at(g.chrom)].push_back(ex);
        for (auto& v : cds) std::sort(v.begin(), v.end());
        size_t n_cod = 0, n_all = 0;
        for (const auto& tk : decoded) {
            if (tk.is_minus) continue;
            const auto& sq = contigs[tk.ci].seq;
            const auto& dr = drep_plus[tk.ci];
            const auto& v = cds[tk.ci];
            size_t vi = 0;
            uint32_t end = 0; // end of the coding interval covering or preceding p
            for (size_t p = tk.keep_lo; p < std::min(tk.keep_hi, sq.size()); ++p) {
                while (vi < v.size() && v[vi].first <= p) end = std::max(end, v[vi++].second);
                if (sq[p] >= 4 || (dr[p] & 1u)) continue;
                ++n_all;
                n_cod += (p < end);
            }
        }
        return (n_cod > 0) ? std::min(1.0, double(n_all - n_cod) / double(n_cod)) : 1.0;
    };

    // 3. Stage 1: Two-fold out-of-fold splicing regime selection
    IntronModel im;
    im.enabled = false;
    size_t seed_bp = 0;
    for (const auto& sd : seeds) seed_bp += (sd.end > sd.start) ? (sd.end - sd.start) : 0;
    double est_nc_bp = std::max(0.08 * double(total_acgt), double(total_acgt) - 0.65 * double(seed_bp));
    double est_init_rate = std::clamp(double(seeds.size() + 10) / std::max(1.0, 2.0 * est_nc_bp), 1e-6, 0.02);
    im.log_gene_init = std::clamp(std::log(est_init_rate) + 4.1589, -8.5, -1.2);
    im.log_overlap_prior = -1.8;
    im.init_operon_prior();

    IntronModel im_spliced = im;
    im_spliced.enabled = true;
    im_spliced.l_min = 25;
    im_spliced.lam_k = {0.035, 0.0005};
    im_spliced.w_k = {0.40, 0.30};
    im_spliced.w_poly = 0.30;
    im_spliced.alpha = 1.35;
    im_spliced.gamma = 5e-6;
    im_spliced.l0 = 40.0;
    im_spliced.log_intron_open = -2.8;
    im_spliced.update_norm();

    std::vector<std::pair<int, double>> evid_intron_lens;
    for (size_t ci = 0; ci < NC; ++ci) {
        for (const auto& j : contigs[ci].ev_plus.rna_juncs) evid_intron_lens.push_back({int(j.acceptor + 2 - j.donor), 1.0});
        for (const auto& j : contigs[ci].ev_minus.rna_juncs) evid_intron_lens.push_back({int(j.acceptor + 2 - j.donor), 1.0});
        for (const auto& p : contigs[ci].ev_plus.prot_introns) evid_intron_lens.push_back({int(p.acceptor + 2 - p.donor), 1.0});
        for (const auto& p : contigs[ci].ev_minus.prot_introns) evid_intron_lens.push_back({int(p.acceptor + 2 - p.donor), 1.0});
    }
    if (evid_intron_lens.size() >= 10) im_spliced.fit_from_lengths(evid_intron_lens);

    bool splicing_on = false;
    {
        auto [fold_a, fold_b] = build_probe_folds();
        if (!fold_a.empty() && !fold_b.empty()) {
            BoundarySuite bnd0 = bnd;
            bnd0.allow_alt_starts = false;
            bnd0.use_rbs = false;
            auto [g0_a, s0_a] = decode_tasks(fold_a, cod_model, bnd0, im, false, false);
            auto [g0_b, s0_b] = decode_tasks(fold_b, cod_model, bnd0, im, false, false);
            BoundarySuite bnd0_from_a = bnd0, bnd0_from_b = bnd0;
            fit_boundary_models_from_genes(contigs, g0_a, bnd0_from_a, false, false, gcode);
            fit_boundary_models_from_genes(contigs, g0_b, bnd0_from_b, false, false, gcode);
            size_t probe_bp = 0, probe_cds = 0;
            for (const auto& tk : fold_a) { const auto& sq = contigs[tk.ci].seq; size_t fL = sq.size(); size_t q0 = tk.is_minus ? (fL - tk.win_hi) : tk.win_lo; size_t q1 = tk.is_minus ? (fL - tk.win_lo) : tk.win_hi; for (size_t q = q0; q < q1; ++q) if (sq[q] < 4) ++probe_bp; }
            for (const auto& g : g0_a) for (const auto& [s, e] : g.exons) probe_cds += (e - s);
            for (const auto& g : g0_b) for (const auto& [s, e] : g.exons) probe_cds += (e - s);
            double probe_nc = std::max(0.08 * double(probe_bp), double(probe_bp) - 0.5 * double(probe_cds));
            IntronModel im0_oof = im;
            double m0_rate = std::clamp(double(g0_a.size() + g0_b.size() + 4) / std::max(1.0, 2.0 * probe_nc), 1e-6, 0.025);
            im0_oof.log_gene_init = std::clamp(std::log(m0_rate) + 4.1589, -8.5, -1.0);
            im_spliced.log_gene_init = im0_oof.log_gene_init;
            auto [g0_b_oof, s0_b_oof] = decode_tasks(fold_b, cod_model, bnd0_from_a, im0_oof, false, false);
            auto [g0_a_oof, s0_a_oof] = decode_tasks(fold_a, cod_model, bnd0_from_b, im0_oof, false, false);
            double oof_s0 = s0_a_oof + s0_b_oof;

            IntronModel im_exp = im_spliced;
            im_exp.log_intron_open = -1.6;
            BoundarySuite bnd1_init = bnd;
            bnd1_init.allow_alt_starts = false;
            bnd1_init.use_rbs = false;
            auto [g1_a, s1_a_in] = decode_tasks(fold_a, cod_model, bnd1_init, im_exp, false, false);
            auto [g1_b, s1_b_in] = decode_tasks(fold_b, cod_model, bnd1_init, im_exp, false, false);

            auto fit_fold_splice = [&](const std::vector<PredictedGene>& fg, BoundarySuite& fbnd, IntronModel& fim) {
                std::vector<PredictedGene> clean;
                std::vector<std::pair<int, double>> il;
                for (const auto& g : fg) {
                    if (g.score_nats < 8.0) continue;
                    clean.push_back(g);
                    auto nit_c = ctg_idx_map.find(g.chrom);
                    for (size_t e = 0; e + 1 < g.exons.size(); ++e) {
                        int d = int(g.exons[e + 1].first) - int(g.exons[e].second);
                        if (d >= 20) {
                            if (nit_c != ctg_idx_map.end() && !gene_intron_wams_clean(contigs[nit_c->second].seq, g.strand == '-', g.exons[e].second, g.exons[e + 1].first)) continue;
                            il.push_back({d, 1.0});
                        }
                    }
                }
                fbnd = bnd1_init;
                fit_boundary_models_from_genes(contigs, clean, fbnd, true, false, gcode);
                fim = im_spliced;
                if (il.size() >= 10) fim.fit_from_lengths(il);
                fim.log_intron_open = -2.6;
            };

            BoundarySuite bnd1_from_a, bnd1_from_b;
            IntronModel im1_from_a, im1_from_b;
            fit_fold_splice(g1_a, bnd1_from_a, im1_from_a);
            fit_fold_splice(g1_b, bnd1_from_b, im1_from_b);

            auto [g1_b_oof, s1_b_oof] = decode_tasks(fold_b, cod_model, bnd1_from_a, im1_from_a, false, false);
            auto [g1_a_oof, s1_a_oof] = decode_tasks(fold_a, cod_model, bnd1_from_b, im1_from_b, false, false);
            double oof_s1 = s1_a_oof + s1_b_oof;

            double oof_kl = 0.5 * ((bnd1_from_a.donor_wam.kl_nats(3, 4) + bnd1_from_a.acc_wam.kl_nats(20, 21))
                                 + (bnd1_from_b.donor_wam.kl_nats(3, 4) + bnd1_from_b.acc_wam.kl_nats(20, 21)));
            // Out-of-fold splicing decision: requires >100 nats OOF likelihood gain and >=1.2 nats Miller-Madow splice KL
            if (oof_s1 > oof_s0 + 100.0 && oof_kl >= 1.2) {
                splicing_on = true;
            }
            (void)s0_a; (void)s0_b; (void)s1_a_in; (void)s1_b_in;
            (void)g0_b_oof; (void)g0_a_oof; (void)g1_b_oof; (void)g1_a_oof;
        }
    }

    diag.splicing_enabled = splicing_on;
    if (splicing_on) {
        im = im_spliced;
        bnd.allow_alt_starts = false;
        bnd.use_rbs = false;
    } else {
        im.enabled = false;
        im.log_overlap_prior = -1.8;
        bnd.allow_alt_starts = true;
        if (cfg.gcode_table == 0 && gcode.table_id == 1) { // same codons as Table 1; ATG, GTG and TTG all initiate with Met
            gcode = GeneticCode::from_table(11);
            diag.genetic_code = 11;
        }
    }
    const bool operon_ov = !splicing_on;

    // 4. Stage 2: Self-Stopping EM Loop
    //    On genomes > 150 Mb (3.1 Gb human, 15 Gb wheat), run EM on a stratified 64 Mb subset of tiles
    //    spread evenly across all chromosomes, then run ONE full-genome final decode pass!
    auto all_tasks = build_all_tasks();
    std::vector<DecodeTask> em_tasks = all_tasks;
    bool stratified_em = false;
    size_t em_bp_tot = total_acgt;
    constexpr size_t EM_STRAT_TRIGGER = 24000000; // 24 Mb (fast, fragmentation-invariant 16-Mb stratified EM!)
    constexpr size_t EM_TARGET_BP = 16000000;     // 16 Mb total ACGT across evenly-spaced (+/-) task pairs
    if (total_acgt > EM_STRAT_TRIGGER) {
        size_t n_pairs = all_tasks.size() / 2;
        std::vector<size_t> pair_acgt(n_pairs, 0);
        size_t tot_avail = 0;
        for (size_t p = 0; p < n_pairs; ++p) {
            const auto& t = all_tasks[2 * p];
            const auto& sq = contigs[t.ci].seq;
            size_t ac = 0;
            for (size_t q = t.keep_lo; q < t.keep_hi; ++q) if (sq[q] < 4) ++ac;
            pair_acgt[p] = ac;
            tot_avail += ac;
        }
        if (tot_avail > EM_TARGET_BP && n_pairs > 0) {
            stratified_em = true;
            em_tasks.clear();
            em_bp_tot = 0;
            const double avg_bp = double(tot_avail) / double(n_pairs);
            size_t keep_pairs = std::min(n_pairs, std::max<size_t>(1, size_t(std::ceil(double(EM_TARGET_BP) / std::max(1.0, avg_bp)))));
            std::vector<uint8_t> picked(n_pairs, 0);
            for (size_t k = 0; k < keep_pairs; ++k) {
                size_t pi = ((2 * k + 1) * n_pairs) / (2 * keep_pairs);
                if (!picked[pi]) {
                    picked[pi] = 1;
                    em_bp_tot += pair_acgt[pi];
                    em_tasks.push_back(all_tasks[pi * 2]);
                    if (pi * 2 + 1 < all_tasks.size()) em_tasks.push_back(all_tasks[pi * 2 + 1]);
                }
            }
            for (size_t pi = 0; pi < n_pairs && em_bp_tot < EM_TARGET_BP; ++pi) {
                if (!picked[pi] && pair_acgt[pi] > 0) {
                    picked[pi] = 1;
                    em_bp_tot += pair_acgt[pi];
                    em_tasks.push_back(all_tasks[pi * 2]);
                    if (pi * 2 + 1 < all_tasks.size()) em_tasks.push_back(all_tasks[pi * 2 + 1]);
                }
            }
        }
    }

    std::vector<PredictedGene> cur_genes;
    double prev_tot_score = NEG_INF;
    std::unordered_map<std::string, size_t> name_to_idx;
    for (size_t i = 0; i < NC; ++i) name_to_idx[contigs[i].name] = i;

    bool ran_final_mea = false;
    bool stopped_low_train = false;
    bool stopped_em_oof = false;
    for (int it = 0; it < cfg.max_em_iters; ++it) {
        bool use_iir_now = (it >= 2);
        bool mea_now = (!stratified_em && splicing_on && it == cfg.max_em_iters - 1 && bnd.donor_cal.fitted && bnd.acc_cal.fitted);
        repeat_weight = repeat_null_weight(cur_genes, em_tasks);
        auto [genes_it, tot_sc] = decode_tasks(em_tasks, cod_model, bnd, im, operon_ov, use_iir_now, mea_now);
        if (mea_now) ran_final_mea = true;
        diag.em_iters_run = it + 1;

        auto clean_it = resolve_antisense_shadows(deduplicate_seam_overlaps(std::move(genes_it)));
        if (mea_now) { cur_genes = std::move(clean_it); break; }

        // Uniform stratified decoy M-step purity calibration (up to 4 Mb, wired to cfg.fdr_q)
        double mstep_tau = 6.0;
        {
            struct MSlice { size_t ci; size_t off; size_t len; size_t acgt; };
            std::vector<MSlice> mslices;
            size_t m_dec_bp = 0;
            constexpr size_t SLEN = 262144;
            constexpr size_t N_STRATA = 16;
            if (total_acgt <= SLEN * N_STRATA) {
                for (size_t ci = 0; ci < NC; ++ci) {
                    const auto& sq = contigs[ci].seq;
                    if (sq.size() < 2000) continue;
                    size_t a = 0;
                    for (uint8_t b : sq) if (b < 4) ++a;
                    if (a < 1000) continue;
                    mslices.push_back({ci, 0, sq.size(), a});
                    m_dec_bp += a;
                }
            } else {
                std::vector<MSlice> avail;
                for (size_t ci = 0; ci < NC; ++ci) {
                    const auto& sq = contigs[ci].seq;
                    size_t L = sq.size();
                    for (size_t off = 0; off < L; off += SLEN) {
                        size_t len = std::min(SLEN, L - off);
                        if (len < 2000) continue;
                        size_t a = 0;
                        for (size_t q = off; q < off + len; ++q) if (sq[q] < 4) ++a;
                        if (a >= 1000) avail.push_back({ci, off, len, a});
                    }
                }
                mslices = sample_blocks_proportional(avail, SLEN * N_STRATA, [](const MSlice& m) { return m.acgt; });
                for (const auto& m : mslices) m_dec_bp += m.acgt;
            }
            if (!mslices.empty() && m_dec_bp > 0 && !clean_it.empty()) {
                std::vector<std::vector<double>> per_md(mslices.size() * 2);
#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic, 1)
#endif
                for (size_t ti = 0; ti < mslices.size() * 2; ++ti) {
                    size_t si = ti / 2;
                    bool is_m = (ti % 2 == 1);
                    const auto& ms = mslices[si];
                    std::vector<uint8_t> sl(contigs[ms.ci].seq.begin() + ms.off, contigs[ms.ci].seq.begin() + ms.off + ms.len);
                    auto shuf = euler_dinuc_shuffle(sl, (99991ULL ^ cfg.seed) + si * 131ULL + it * 17ULL, 2000);
                    auto dseq = is_m ? revcomp_seq(shuf) : std::move(shuf);
                    auto dgc = compute_local_gc_bins_from_edges(dseq, gc_plus[0].bin_edges, n_gc_bins);
                    std::vector<float> mbpm(size_t(n_gc_bins), 0.25f);
            for (int g = 0; g < n_gc_bins; ++g) { const auto& p0g = bg.p0[size_t(std::min(g, int(bg.p0.size()) - 1))]; mbpm[size_t(g)] = float(std::clamp(p0g[0]*p0g[0] + p0g[1]*p0g[1] + p0g[2]*p0g[2] + p0g[3]*p0g[3], 0.25, 0.90)); }
                    auto dtan = compute_tandem_logp(dseq, &dgc.gc_bin, &mbpm);
                    StrandEvidence eev;
                    auto dpref = cod_model.build_prefix_sums(dseq, dgc, bg, dtan, nullptr, nullptr, gcode);
                    auto dev = extract_sparse_events(dseq, bnd, eev, im.enabled, bnd.allow_alt_starts, use_iir_now, gcode);
                    auto dr = decode_strand_exact("mdec", is_m ? '-' : '+', dseq, dpref, bnd, im, eev, dev, operon_ov, cfg.allow_partial, cfg.allow_partial, gcode, dgc.gc_bin.data(), &bg.neg_log_p0_ag);
                    for (const auto& dg : dr.genes) per_md[ti].push_back(dg.score_nats);
                }
                std::vector<double> m_dec_sc;
                for (const auto& v : per_md) m_dec_sc.insert(m_dec_sc.end(), v.begin(), v.end());
                if (!m_dec_sc.empty()) {
                    std::sort(m_dec_sc.begin(), m_dec_sc.end(), std::greater<double>());
                    std::vector<double> rsc;
                    rsc.reserve(clean_it.size());
                    for (const auto& g : clean_it) rsc.push_back(g.score_nats);
                    std::sort(rsc.begin(), rsc.end(), std::greater<double>());
                    double mscale = std::max(1.0, double(em_bp_tot) / double(m_dec_bp));
                    size_t dp = 0;
                    double cand_tau = 8.0;
                    double best_fdp = 1e9;
                    for (size_t r = 0; r < rsc.size(); ++r) {
                        while (dp < m_dec_sc.size() && m_dec_sc[dp] >= rsc[r]) ++dp;
                        double fdp = (mscale * (1.0 + double(dp))) / double(r + 1);
                        if (r >= 15 && fdp <= 0.05) { cand_tau = rsc[r]; best_fdp = 0.0; }
                        else if (best_fdp > 0.05 && r >= 15 && fdp < best_fdp) { best_fdp = fdp; cand_tau = rsc[r]; }
                    }
                    mstep_tau = std::max(8.0, cand_tau);
                }
            }
        }

        std::vector<PredictedGene> train_genes;
        train_genes.reserve(clean_it.size());
        std::vector<std::pair<int, double>> intron_lens = evid_intron_lens;
        std::vector<int> internal_ex_lens;
        size_t n_introns = 0;
        for (const auto& g : clean_it) {
            if (g.score_nats < mstep_tau) continue;
            auto nit = name_to_idx.find(g.chrom);
            if (nit != name_to_idx.end() && g.exons.size() == 1 && g.evidence_nats <= 0.0) {
                float rf = AdaptiveRepeatCounter::repeat_fraction_mask(drep_plus[nit->second], g.exons[0].first, g.exons[0].second);
                if (rf > 0.30f) continue;
            }
            train_genes.push_back(g);
            auto nit_s2 = ctg_idx_map.find(g.chrom);
            for (size_t e = 0; e + 1 < g.exons.size(); ++e) {
                int il = int(g.exons[e + 1].first) - int(g.exons[e].second);
                if (il >= 20) {
                    if (nit_s2 == ctg_idx_map.end() || gene_intron_wams_clean(contigs[nit_s2->second].seq, g.strand == '-', g.exons[e].second, g.exons[e + 1].first)) {
                        intron_lens.push_back({il, 1.0}); ++n_introns;
                    }
                }
                if (e > 0) {
                    int el = int(g.exons[e].second) - int(g.exons[e].first);
                    if (el >= 12) internal_ex_lens.push_back(el);
                }
            }
        }
        cur_genes = std::move(clean_it);

        if (it >= 2 && std::abs(tot_sc - prev_tot_score) < 0.002 * std::max(1.0, std::abs(prev_tot_score))) {
            break;
        }
        prev_tot_score = tot_sc;
        if (train_genes.size() < 10) { stopped_low_train = true; break; }
        {
            std::vector<SeedSegment> train_segs;
            train_segs.reserve(train_genes.size() * 2);
            for (const auto& g : train_genes) {
                auto nit = name_to_idx.find(g.chrom);
                if (nit == name_to_idx.end()) continue;
                const size_t ci = nit->second;
                const size_t L = contigs[ci].seq.size();
                const bool is_m = (g.strand == '-');
                size_t cum = 0;
                if (!is_m) {
                    for (const auto& [s, e] : g.exons) {
                        uint32_t rem = uint32_t((3 - (cum % 3)) % 3);
                        if (e > s + rem + 3) train_segs.push_back({ci, false, s + rem, e, 1.0, false, false});
                        cum += (e - s);
                    }
                } else {
                    for (auto rit = g.exons.rbegin(); rit != g.exons.rend(); ++rit) {
                        uint32_t s = uint32_t(L - rit->second), e = uint32_t(L - rit->first);
                        uint32_t rem = uint32_t((3 - (cum % 3)) % 3);
                        if (e > s + rem + 3) train_segs.push_back({ci, true, s + rem, e, 1.0, false, false});
                        cum += (e - s);
                    }
                }
            }
            const double em_oof_g = eval_oof_for_seeds(contigs, gc_plus, train_segs, bg, gcode);
            if (em_oof_g < global_kraft_bound) {
                has_global_coding = false;
                stopped_em_oof = true;
                break;
            } else if (!has_global_coding && train_genes.size() >= 20) {
                has_global_coding = true;
            }
        }

        // M-step 0: Update BackgroundModel on non-coding bases using 1-bit packed mask (0.125 B/bp!).
        // When stratified_em is active, mark bases outside em_tasks core windows as masked so un-decoded
        // chromosomes never contaminate the non-coding background model!
        size_t nc_bp_mstep = 0;
        {
            std::vector<std::vector<uint64_t>> cmask_bits(NC);
            if (!stratified_em) {
                for (size_t ci = 0; ci < NC; ++ci) cmask_bits[ci].assign((contigs[ci].seq.size() + 63) >> 6, 0ULL);
            } else {
                // Start with all bits = 1 (excluded), then clear bits inside decoded em_tasks core slices!
                for (size_t ci = 0; ci < NC; ++ci) cmask_bits[ci].assign((contigs[ci].seq.size() + 63) >> 6, ~0ULL);
                for (const auto& tk : em_tasks) {
                    if (tk.is_minus) continue;
                    auto& mb = cmask_bits[tk.ci];
                    size_t hi = std::min(tk.keep_hi, contigs[tk.ci].seq.size());
                    for (size_t p = tk.keep_lo; p < hi; ++p) mb[p >> 6] &= ~(1ULL << (p & 63));
                }
            }
            for (const auto& g : train_genes) {
                auto nit = name_to_idx.find(g.chrom);
                if (nit == name_to_idx.end()) continue;
                auto& mb = cmask_bits[nit->second];
                size_t L = contigs[nit->second].seq.size();
                for (const auto& [s, e] : g.exons) {
                    uint32_t hi = std::min<uint32_t>(e, uint32_t(L));
                    for (uint32_t p = s; p < hi; ++p) mb[p >> 6] |= (1ULL << (p & 63));
                }
            }
            for (size_t ci = 0; ci < NC; ++ci) {
                const auto& sq = contigs[ci].seq;
                const auto& mb = cmask_bits[ci];
                for (size_t p = 0; p < sq.size(); ++p) {
                    if (sq[p] < 4 && !((mb[p >> 6] >> (p & 63)) & 1ULL)) ++nc_bp_mstep;
                }
            }
            bg.fit_noncoding(seq_ptrs, gc_plus, cmask_bits, n_gc_bins, gcode, stratified_em ? double(em_bp_tot) : 0.0);
        }

        // M-step 1: Update CodingModel (zero full RC -> slices each exon directly!)
        CodingModel next_cod;
        next_cod.reset(n_gc_bins);
        std::vector<std::array<double, 64>> gene_hists;
        gene_hists.reserve(train_genes.size());
        for (const auto& g : train_genes) {
            auto nit = name_to_idx.find(g.chrom);
            if (nit == name_to_idx.end()) continue;
            size_t ci = nit->second;
            size_t L = contigs[ci].seq.size();
            bool is_m = (g.strand == '-');
            std::vector<std::pair<uint32_t, uint32_t>> sex;
            if (!is_m) sex = g.exons;
            else {
                for (auto rit = g.exons.rbegin(); rit != g.exons.rend(); ++rit)
                    sex.push_back({uint32_t(L - rit->second), uint32_t(L - rit->first)});
            }
            size_t cum = 0;
            std::array<double, 64> gh{};
            for (const auto& [s, e] : sex) {
                int rem = (3 - int(cum % 3)) % 3;
                if (e > s + rem + 3) {
                    auto sl = slice_strand_seq(contigs[ci].seq, is_m, s + rem, e);
                    auto gb = slice_strand_gc_bin(gc_plus[ci], is_m, s + rem, e);
                    next_cod.add_coding_segment(sl.data(), gb.data(), 0, sl.size(), 1.0, gcode);
                    for (size_t q = 0; q + 3 <= sl.size(); q += 3) {
                        int c = codon_idx(sl.data(), q);
                        if (c >= 0 && !is_stop_idx(c, gcode)) gh[c] += 1.0;
                    }
                }
                cum += (e - s);
            }
            gene_hists.push_back(gh);
        }
        auto r_alt = next_cod.fit_atypical_component(gene_hists, gcode);
        if (!r_alt.empty() && r_alt.size() == train_genes.size()) {
            std::vector<double> alt_dc_cnt(64 * 64, 0.0);
            for (size_t gi = 0; gi < train_genes.size(); ++gi) {
                double rw = r_alt[gi];
                if (rw <= 0.01) continue;
                const auto& g = train_genes[gi];
                auto nit = name_to_idx.find(g.chrom);
                if (nit == name_to_idx.end()) continue;
                size_t ci = nit->second, L = contigs[ci].seq.size();
                bool is_m = (g.strand == '-');
                std::vector<std::pair<uint32_t, uint32_t>> sex;
                if (!is_m) sex = g.exons;
                else for (auto rit = g.exons.rbegin(); rit != g.exons.rend(); ++rit)
                    sex.push_back({uint32_t(L - rit->second), uint32_t(L - rit->first)});
                size_t cum = 0;
                int prev_c = -1;
                for (const auto& [s, e] : sex) {
                    int rem = (3 - int(cum % 3)) % 3;
                    if (e > s + rem + 3) {
                        auto sl = slice_strand_seq(contigs[ci].seq, is_m, s + rem, e);
                        for (size_t q = 0; q + 3 <= sl.size(); q += 3) {
                            int c = codon_idx(sl.data(), q);
                            if (c < 0 || is_stop_idx(c, gcode)) { prev_c = -1; continue; }
                            if (prev_c >= 0) alt_dc_cnt[prev_c * 64 + c] += rw;
                            prev_c = c;
                        }
                    }
                    cum += (e - s);
                }
            }
            next_cod.finalize_alt_dicodon(alt_dc_cnt, gcode);
        }
        next_cod.finalize(bg, gcode);
        if (next_cod.trained) cod_model = std::move(next_cod);

        // M-step 2: Update BoundarySuite (2-fold IRLS)
        fit_boundary_models_from_genes(contigs, train_genes, bnd, splicing_on, (it >= 1), gcode);

        // M-step 3: Update IntronModel & priors
        double train_cds_bp = 0.0;
        for (const auto& g : train_genes) for (const auto& [s, e] : g.exons) train_cds_bp += double(e - s);
        double eff_nc = stratified_em
            ? std::max(0.08 * double(em_bp_tot), double(em_bp_tot) - train_cds_bp)
            : std::max(0.08 * double(total_acgt), double(nc_bp_mstep));
        double emp_gene_rate = std::clamp(double(train_genes.size()) / std::max(1.0, 2.0 * eff_nc), 1e-6, 0.02);
        im.log_gene_init = std::clamp(std::log(emp_gene_rate) + 4.1589, -9.0, -1.2);
        if (!splicing_on && train_genes.size() >= 50) {
            std::unordered_map<std::string, std::array<std::vector<std::pair<uint32_t, uint32_t>>, 2>> by_cs;
            for (const auto& g : train_genes) {
                if (g.exons.empty()) continue;
                auto nit = name_to_idx.find(g.chrom);
                if (nit == name_to_idx.end()) continue;
                size_t L = contigs[nit->second].seq.size();
                if (g.strand == '+') {
                    by_cs[g.chrom][0].push_back({g.exons.front().first, g.exons.back().second});
                } else {
                    by_cs[g.chrom][1].push_back({uint32_t(L - g.exons.back().second), uint32_t(L - g.exons.front().first)});
                }
            }
            std::array<double, IntronModel::OP_MAX - IntronModel::OP_MIN + 1> cnt{};
            double bg_cnt = 0.0;
            for (auto& [ch, arr] : by_cs) {
                for (int st = 0; st < 2; ++st) {
                    auto& v = arr[st];
                    if (v.size() < 2) continue;
                    std::sort(v.begin(), v.end());
                    for (size_t i = 0; i + 1 < v.size(); ++i) {
                        int delta = int(v[i + 1].first) - int(v[i].second);
                        if (delta >= IntronModel::OP_MIN && delta <= IntronModel::OP_MAX) {
                            cnt[delta - IntronModel::OP_MIN] += 1.0;
                        } else if (delta > 30 && delta <= 120) {
                            bg_cnt += 1.0;
                        }
                    }
                }
            }
            double mu_bg = std::max(0.5, bg_cnt / 90.0);
            for (int d = IntronModel::OP_MIN; d <= IntronModel::OP_MAX; ++d) {
                double prior_mult = (d < 0) ? std::exp(im.log_overlap_prior) : 1.0;
                double num = cnt[d - IntronModel::OP_MIN] + 2.0 * prior_mult * mu_bg;
                double den = 3.0 * mu_bg;
                im.operon_log_prior[d - IntronModel::OP_MIN] = std::clamp(std::log(num / den), -4.0, 3.5);
            }
            im.operon_prior_fitted = true;
        }
        if (splicing_on && internal_ex_lens.size() >= 20) im.fit_exon_lengths(internal_ex_lens);
        if (splicing_on && intron_lens.size() >= 10) {
            im.fit_from_lengths(intron_lens);
            size_t n_cds_gt = 0;
            for (const auto& g : train_genes) {
                auto nit = name_to_idx.find(g.chrom);
                if (nit == name_to_idx.end()) continue;
                const auto& fwd = contigs[nit->second].seq;
                const size_t L = fwd.size();
                bool is_m = (g.strand == '-');
                for (const auto& [s, e] : g.exons) {
                    if (e <= s + 1 || e > L) continue;
                    for (uint32_t p = s; p + 1 < e; ++p) {
                        if (!is_m ? (fwd[p] == 2 && fwd[p + 1] == 3) : (fwd[p] == 0 && fwd[p + 1] == 1)) ++n_cds_gt;
                    }
                }
            }
            double emp_gt_rate = double(n_introns) / std::max<double>(1.0, double(n_cds_gt));
            im.log_intron_open = std::clamp(std::log(std::clamp(emp_gt_rate, 1e-4, 0.08)), -6.5, -2.6);
            std::vector<int> ilv;
            ilv.reserve(intron_lens.size());
            for (const auto& p : intron_lens) ilv.push_back(p.first);
            std::sort(ilv.begin(), ilv.end());
            diag.intron_median_bp = double(ilv[ilv.size() / 2]);
        }
    }

    repeat_weight = repeat_null_weight(cur_genes, em_tasks);
    const bool univ_pending = (!cfg.universal_hook_dir.empty() || !cfg.universal_apply_dir.empty());
    if (!univ_pending) {
        if (stratified_em || (splicing_on && !ran_final_mea && bnd.donor_cal.fitted && bnd.acc_cal.fitted)) {
            auto [full_genes, _fsc] = decode_tasks(all_tasks, cod_model, bnd, im, operon_ov, true, splicing_on, false);
            cur_genes = resolve_antisense_shadows(deduplicate_seam_overlaps(std::move(full_genes)));
            (void)_fsc;
        }
    } else if (splicing_on && !ran_final_mea && bnd.donor_cal.fitted && bnd.acc_cal.fitted) {
        auto [em_mea_g, _fsc] = decode_tasks(em_tasks, cod_model, bnd, im, operon_ov, true, true, false);
        cur_genes = resolve_antisense_shadows(deduplicate_seam_overlaps(std::move(em_mea_g)));
        (void)_fsc;
    }
    release_os_heap();

    diag.rbs_enabled = bnd.use_rbs;
    diag.alt_starts_enabled = bnd.allow_alt_starts;
    diag.operon_overlap_enabled = operon_ov;

    // 5. Stage 3: Continuous Spatial Barber-Candès Target-Decoy FDR (K <= 2, fresh density per pass)
    constexpr size_t MAX_DECOY_BP = 10000000;
    constexpr size_t DCHUNK = 524288;
    constexpr size_t DENS_HALF_W = 500000;
    struct DecSlice { size_t ci, off, len, acgt; uint32_t rep; double ht_w; };
    struct DecHit { double sc; double w; size_t ci; uint32_t mid; };
    size_t decoy_bp = 0;

    auto build_mids = [&](const std::vector<PredictedGene>& gs) {
        std::vector<std::vector<uint32_t>> mids(NC);
        for (const auto& g : gs) {
            auto it = name_to_idx.find(g.chrom);
            if (it != name_to_idx.end() && !g.exons.empty()) {
                mids[it->second].push_back((g.exons.front().first + g.exons.back().second) / 2);
            }
        }
        for (auto& v : mids) std::sort(v.begin(), v.end());
        return mids;
    };
    auto calc_u_from = [&](const std::vector<std::vector<uint32_t>>& mids, size_t ci, uint32_t pos, bool loo) -> double {
        const size_t L = contigs[ci].seq.size();
        uint32_t lo = (pos > uint32_t(DENS_HALF_W)) ? (pos - uint32_t(DENS_HALF_W)) : 0;
        uint32_t hi = uint32_t(std::min<size_t>(L, size_t(pos) + size_t(DENS_HALF_W)));
        const auto& v = mids[ci];
        double cnt = double(std::upper_bound(v.begin(), v.end(), hi) - std::lower_bound(v.begin(), v.end(), lo));
        if (loo && cnt > 0.0) cnt -= 1.0;
        return std::log((cnt + 0.5) / (double(hi - lo) + DENS_HALF_W));
    };

    const auto mids_stage2 = build_mids(cur_genes);
    std::vector<DecSlice> dslices;
    if (total_acgt >= 2000) {
        struct AvTile { size_t ci, off, len, acgt, n_cand; };
        std::vector<AvTile> avail;
        size_t tot_av_acgt = 0, tot_av_cand = 0;
        for (size_t ci = 0; ci < NC; ++ci) {
            const auto& sq = contigs[ci].seq;
            const size_t L = sq.size();
            for (size_t off = 0; off < L; off += DCHUNK) {
                size_t len = std::min(DCHUNK, L - off);
                if (len < 1000) continue;
                size_t acgt = 0;
                for (size_t q = off; q < off + len; ++q) if (sq[q] < 4) ++acgt;
                if (acgt < 500) continue;
                const auto& v = mids_stage2[ci];
                size_t nc = size_t(std::lower_bound(v.begin(), v.end(), uint32_t(off + len))
                                 - std::lower_bound(v.begin(), v.end(), uint32_t(off)));
                avail.push_back({ci, off, len, acgt, nc});
                tot_av_acgt += acgt; tot_av_cand += nc;
            }
        }
        if (!avail.empty() && tot_av_acgt > 0) {
            if (tot_av_acgt < MAX_DECOY_BP) {
                const uint32_t K = (tot_av_acgt * 2 <= MAX_DECOY_BP) ? 2u : 1u;
                const double w = 1.0 / double(K);
                for (const auto& t : avail) {
                    for (uint32_t rep = 0; rep < K; ++rep) {
                        dslices.push_back({t.ci, t.off, t.len, t.acgt, rep, w});
                        decoy_bp += t.acgt;
                    }
                }
            } else {
                double acc = 0.0;
                for (const auto& t : avail) {
                    double alloc_cand = (tot_av_cand > 0) ? (0.5 * double(MAX_DECOY_BP) * double(t.n_cand) / double(tot_av_cand)) : 0.0;
                    double alloc_acgt = ((tot_av_cand > 0) ? 0.5 : 1.0) * double(MAX_DECOY_BP) * double(t.acgt) / double(tot_av_acgt);
                    double pi_t = (alloc_cand + alloc_acgt) / double(t.acgt);
                    if (pi_t >= 1.0) {
                        const uint32_t K = uint32_t(std::clamp<int>(int(std::ceil(pi_t)), 1, 4));
                        const double w = 1.0 / double(K);
                        for (uint32_t rep = 0; rep < K; ++rep) {
                            dslices.push_back({t.ci, t.off, t.len, t.acgt, rep, w});
                            decoy_bp += t.acgt;
                        }
                    } else {
                        acc += pi_t;
                        if (acc >= 0.5) {
                            dslices.push_back({t.ci, t.off, t.len, t.acgt, 0, 1.0 / std::max(1e-6, pi_t)});
                            decoy_bp += t.acgt;
                            acc -= 1.0;
                        }
                    }
                }
                if (dslices.empty()) {
                    const auto& t = avail[avail.size() / 2];
                    dslices.push_back({t.ci, t.off, t.len, t.acgt, 0, double(tot_av_acgt) / double(t.acgt)});
                    decoy_bp += t.acgt;
                }
            }
        }
    }

    if (!plan_dir.empty() && !dslices.empty()) {
        const std::string dfp = plan_dir + "/decoy_slices.fa";
        std::FILE* df = std::fopen(dfp.c_str(), "wb");
        if (!df) throw std::runtime_error("Universal plan: failed to open " + dfp);
        static const char B2C[5] = {'A', 'C', 'G', 'T', 'N'};
        for (size_t di = 0; di < dslices.size(); ++di) {
            const auto& ds = dslices[di];
            std::vector<uint8_t> sl(contigs[ds.ci].seq.begin() + ds.off, contigs[ds.ci].seq.begin() + ds.off + ds.len);
            auto shuf = euler_dinuc_shuffle(sl, (20261215ULL ^ cfg.seed) + ds.ci * 1337ULL + ds.off + uint64_t(ds.rep) * 104729ULL, 2000);
            if (std::fprintf(df, ">D%zu\n", di) < 0) { std::fclose(df); throw std::runtime_error("Universal plan: write failed for " + dfp); }
            std::string s_out(shuf.size(), 'N');
            for (size_t q = 0; q < shuf.size(); ++q) s_out[q] = B2C[shuf[q] < 4 ? shuf[q] : 4];
            if (std::fwrite(s_out.data(), 1, s_out.size(), df) != s_out.size() || std::fputc('\n', df) == EOF) {
                std::fclose(df); throw std::runtime_error("Universal plan: write failed for " + dfp);
            }
        }
        if (std::fclose(df) != 0) throw std::runtime_error("Universal plan: close failed for " + dfp);
    }

    auto score_decoys = [&](const UniversalBundle& ub_d) -> std::vector<DecHit> {
        std::vector<DecHit> hits;
        if (dslices.empty()) return hits;
        std::vector<std::vector<DecHit>> per_dec(dslices.size() * 2);
        SOEIntronKernel kn_dec;
        const SOEIntronKernel* kn_dec_ptr = nullptr;
        if (splicing_on && bnd.donor_cal.fitted && bnd.acc_cal.fitted) {
            kn_dec.init(im);
            kn_dec_ptr = &kn_dec;
        }
        std::string dec_err;
#ifdef _OPENMP
        const int dec_thr = std::min(4, std::max(1, (cfg.threads > 0) ? cfg.threads : omp_get_max_threads()));
        #pragma omp parallel for schedule(dynamic, 1) num_threads(dec_thr)
#endif
        for (size_t ti = 0; ti < dslices.size() * 2; ++ti) {
            try {
                const size_t di = ti / 2;
                const auto& ds = dslices[di];
                bool is_m = (ti % 2 == 1);
                std::vector<uint8_t> sl(contigs[ds.ci].seq.begin() + ds.off, contigs[ds.ci].seq.begin() + ds.off + ds.len);
                auto shuf = euler_dinuc_shuffle(sl, (20261215ULL ^ cfg.seed) + ds.ci * 1337ULL + ds.off + uint64_t(ds.rep) * 104729ULL, 2000);
                auto dseq = is_m ? revcomp_seq(shuf) : std::move(shuf);
                auto dgc = compute_local_gc_bins_from_edges(dseq, gc_plus[0].bin_edges, n_gc_bins);
                std::vector<float> dbpm(size_t(n_gc_bins), 0.25f);
                for (int g = 0; g < n_gc_bins; ++g) {
                    const auto& p0g = bg.p0[size_t(std::min(g, int(bg.p0.size()) - 1))];
                    dbpm[size_t(g)] = float(std::clamp(p0g[0]*p0g[0] + p0g[1]*p0g[1] + p0g[2]*p0g[2] + p0g[3]*p0g[3], 0.25, 0.90));
                }
                auto dtand = compute_tandem_logp(dseq, &dgc.gc_bin, &dbpm);
                StrandEvidence empty_ev;
                bool d_has_n = false;
                if (ub_d.active && ub_d.l_cds > 0.0) {
                    for (uint8_t b : dseq) { if (b >= 4) { d_has_n = true; break; } }
                }
                const double dbbs_u = (ub_d.active && ub_d.l_cds > 0.0 && !d_has_n) ? ub_d.base_body_scale : 1.0;
                auto dpref = cod_model.build_prefix_sums(dseq, dgc, bg, dtand, nullptr, nullptr, gcode, dbbs_u);
                auto devents = extract_sparse_events(dseq, bnd, empty_ev, im.enabled, bnd.allow_alt_starts, true, gcode);
                std::vector<double> dint_pref;
                if (ub_d.active) {
                    const std::string did = "D" + std::to_string(di);
                    const char st_ch = is_m ? '-' : '+';
                    ub_d.apply_to_events(did, st_ch, 0, dseq.size(), dseq.size(), devents, &dseq);
                    ub_d.apply_to_body(did, st_ch, 0, dseq.size(), dseq.size(), dpref, &dseq, nullptr, nullptr, d_has_n);
                    if (kn_dec_ptr != nullptr) {
                        ub_d.apply_to_intron(did, st_ch, 0, dseq.size(), dseq.size(), dpref, devents, dint_pref, &dseq);
                    }
                }
                auto dres = (kn_dec_ptr != nullptr)
                    ? decode_strand_fb_mea("decoy", is_m ? '-' : '+', dseq, dpref, im, empty_ev, devents, cfg.allow_partial, cfg.allow_partial, gcode, dgc.gc_bin.data(), &bg.neg_log_p0_ag, kn_dec_ptr, nullptr, nullptr, (ub_d.active && ub_d.floor_off), dint_pref.empty() ? nullptr : dint_pref.data())
                    : decode_strand_exact("decoy", is_m ? '-' : '+', dseq, dpref, bnd, im, empty_ev, devents, operon_ov, cfg.allow_partial, cfg.allow_partial, gcode, dgc.gc_bin.data(), &bg.neg_log_p0_ag);
                const uint32_t dmid = uint32_t(ds.off + ds.len / 2);
                NeuralWorkspace d_pt_ws;
                const size_t Wd = dseq.size();
                std::vector<std::pair<uint32_t, uint32_t>> dec_strand_spans(dres.genes.size(), {0u, 0u});
                for (size_t dgi = 0; dgi < dres.genes.size(); ++dgi) {
                    const auto& dg = dres.genes[dgi];
                    if (dg.exons.empty()) continue;
                    if (!is_m) {
                        dec_strand_spans[dgi] = {dg.exons.front().first, dg.exons.back().second};
                    } else {
                        dec_strand_spans[dgi] = {uint32_t(Wd) - dg.exons.back().second, uint32_t(Wd) - dg.exons.front().first};
                    }
                }
                for (size_t dg_idx = 0; dg_idx < dres.genes.size(); ++dg_idx) {
                    auto& g = dres.genes[dg_idx];
                    if (ub_d.active && net_model.loaded && net_model.has_pt && !g.exons.empty()) {
                        std::vector<std::pair<uint32_t, uint32_t>> st_ex;
                        st_ex.reserve(g.exons.size());
                        if (!is_m) {
                            for (const auto& [s, e] : g.exons) st_ex.emplace_back(s, e);
                        } else {
                            for (auto it = g.exons.rbegin(); it != g.exons.rend(); ++it) st_ex.emplace_back(uint32_t(Wd) - it->second, uint32_t(Wd) - it->first);
                        }
                        float pto0[2] = {0.0f, 0.0f};
                        net_model.score_transcript_from_fwd(dseq, false, 0, st_ex, g.init_phase, gcode.table_id, d_pt_ws, pto0);
                        double best_pto0 = double(pto0[0]);
                        const double base_comb = double(pto0[0]) + double(pto0[1]);
                        if (!bnd.use_rbs && !g.partial_5p && !g.partial_3p && st_ex[0].second > st_ex[0].first + 18u) {
                            const uint32_t s0 = st_ex[0].first, e0 = st_ex[0].second;
                            uint32_t min_d_s0 = 0u;
                            for (size_t oj = 0; oj < dec_strand_spans.size(); ++oj) {
                                if (oj == dg_idx || dec_strand_spans[oj].second <= dec_strand_spans[oj].first) continue;
                                if (dec_strand_spans[oj].first <= s0 && dec_strand_spans[oj].first < e0) {
                                    min_d_s0 = std::max(min_d_s0, std::min(s0, dec_strand_spans[oj].second));
                                }
                            }
                            size_t tot_cds = 0;
                            for (const auto& [xs, xe] : st_ex) tot_cds += (xe - xs);
                            const int fr = int(s0 % 3u);
                            const size_t k0 = size_t(s0 - uint32_t(fr)) / 3u;
                            float bnd_s0 = 0.0f; bool found_s0 = false;
                            for (const auto& ev : devents) {
                                if (ev.kind == EV_START && ev.pos == s0) { bnd_s0 = ev.bnd_score; found_s0 = true; break; }
                            }
                            if (found_s0 && k0 < dpref.pref[fr].size() && k0 < dpref.stops[fr].size()) {
                                struct CandD { uint32_t p; double d_gen; };
                                std::vector<CandD> cands;
                                for (const auto& ev : devents) {
                                    if (ev.kind != EV_START || ev.pos == s0 || int(ev.pos % 3u) != fr) continue;
                                    if (ev.pos < min_d_s0 || ev.pos + 18u > e0 || (ev.pos + 240u < s0) || (ev.pos > s0 + 408u)) continue;
                                    const int64_t new_tot = int64_t(tot_cds) + int64_t(s0) - int64_t(ev.pos);
                                    if (new_tot < 75) continue;
                                    const size_t kc = size_t(ev.pos - uint32_t(fr)) / 3u;
                                    if (kc >= dpref.pref[fr].size() || kc >= dpref.stops[fr].size()) continue;
                                    if (dpref.stops[fr][std::max(kc, k0)] != dpref.stops[fr][std::min(kc, k0)]) continue;
                                    const double d_gen = double(ev.bnd_score - bnd_s0) + (dpref.pref[fr][k0] - dpref.pref[fr][kc]);
                                    if (d_gen > -2.2) cands.push_back({ev.pos, d_gen});
                                }
                                if (!cands.empty()) {
                                    std::sort(cands.begin(), cands.end(), [](const CandD& a, const CandD& b) { return a.d_gen > b.d_gen; });
                                    if (cands.size() > 4u) cands.resize(4u);
                                    double best_gain = 0.30, best_dgen = 0.0; uint32_t best_p = s0;
                                    auto tmp_ex = st_ex;
                                    for (const auto& cs : cands) {
                                        tmp_ex[0].first = cs.p;
                                        float ptc[2] = {0.0f, 0.0f};
                                        net_model.score_transcript_from_fwd(dseq, false, 0, tmp_ex, g.init_phase, gcode.table_id, d_pt_ws, ptc);
                                        const double j_gain = cs.d_gen + 0.55 * ((double(ptc[0]) + double(ptc[1])) - base_comb);
                                        if (j_gain > best_gain) { best_gain = j_gain; best_p = cs.p; best_dgen = cs.d_gen; best_pto0 = double(ptc[0]); }
                                    }
                                    if (best_p != s0) {
                                        g.score_nats += best_dgen;
                                        dec_strand_spans[dg_idx].first = best_p;
                                    }
                                }
                            }
                        }
                        g.score_nats += 0.35 * std::clamp(best_pto0, -6.0, 3.0);
                    }
                    per_dec[ti].push_back({g.score_nats, ds.ht_w, ds.ci, dmid});
                }
            } catch (const std::exception& ex) {
#ifdef _OPENMP
                #pragma omp critical
#endif
                { if (dec_err.empty()) dec_err = ex.what(); }
            }
        }
        if (!dec_err.empty()) throw std::runtime_error(dec_err);
        for (const auto& v : per_dec) hits.insert(hits.end(), v.begin(), v.end());
        return hits;
    };

    // Stage-3 null of one raw gene set: spatial Barber-Candès target-decoy weights in gene-density space, with density
    // mids built fresh from that set. One law scores primary genes, alternative isoforms and intron-nested genes.
    constexpr int NB = 32;
    constexpr double SIG_U = 0.60;
    struct SpatialNull {
        std::vector<std::vector<uint32_t>> mids;
        double u_min = 1e9, span = 1e-6;
        std::array<double, NB> w_pseudo{};
        std::vector<double> g_u, r_sc, r_u, d_sc, d_u, d_w; // r_* and d_*: genes and decoys by descending score
        std::vector<size_t> r_ord;
        std::array<std::vector<double>, NB> r_cum, d_cum;  // kernel weight of the first i genes / decoys, seen from bin b
        int bin_of(double u) const { return std::clamp(int(std::llround((u - u_min) / span * double(NB - 1))), 0, NB - 1); }
        double center(int b) const { return u_min + (span * double(b)) / double(NB - 1); }
        void fill_bin(int b) {
            if (!r_cum[b].empty()) return;
            r_cum[b].assign(1, 0.0);
            d_cum[b].assign(1, 0.0);
            for (double u : r_u) {
                const double du = (u - center(b)) / SIG_U;
                r_cum[b].push_back(r_cum[b].back() + std::exp(-0.5 * du * du));
            }
            for (size_t i = 0; i < d_u.size(); ++i) {
                const double du = (d_u[i] - center(b)) / SIG_U;
                d_cum[b].push_back(d_cum[b].back() + d_w[i] * std::exp(-0.5 * du * du));
            }
        }
    };
    auto fdr_score = [&](double score_nats, double rna_nats) { return has_global_coding ? (score_nats - rna_nats) : score_nats; };
    auto spatial_null = [&](const std::vector<PredictedGene>& genes_in, const std::vector<DecHit>& decs_in) -> SpatialNull {
        SpatialNull sn;
        const size_t NG = genes_in.size(), ND = decs_in.size();
        sn.mids = build_mids(genes_in);
        std::vector<double> g_sc(NG), du_raw(ND);
        sn.g_u.resize(NG);
        double u_max = -1e9;
        for (size_t i = 0; i < NG; ++i) {
            const auto& g = genes_in[i];
            g_sc[i] = fdr_score(g.score_nats, g.rna_evidence_nats);
            auto it = name_to_idx.find(g.chrom);
            const uint32_t mid = (g.exons.front().first + g.exons.back().second) / 2;
            sn.g_u[i] = (it != name_to_idx.end()) ? calc_u_from(sn.mids, it->second, mid, true) : -14.0;
            sn.u_min = std::min(sn.u_min, sn.g_u[i]); u_max = std::max(u_max, sn.g_u[i]);
        }
        for (size_t i = 0; i < ND; ++i) {
            du_raw[i] = calc_u_from(sn.mids, decs_in[i].ci, decs_in[i].mid, false);
            sn.u_min = std::min(sn.u_min, du_raw[i]); u_max = std::max(u_max, du_raw[i]);
        }
        sn.span = std::max(1e-6, u_max - sn.u_min);
        std::vector<double> ds_u(dslices.size());
        for (size_t di = 0; di < dslices.size(); ++di) {
            ds_u[di] = calc_u_from(sn.mids, dslices[di].ci, uint32_t(dslices[di].off + dslices[di].len / 2), false);
        }
        for (int b = 0; b < NB; ++b) {
            double num = 0.0, den = 0.0;
            for (size_t di = 0; di < dslices.size(); ++di) {
                const auto& ds = dslices[di];
                double du = (ds_u[di] - sn.center(b)) / SIG_U;
                double k = std::exp(-0.5 * du * du) * double(ds.acgt);
                num += k * ds.ht_w; den += k;
            }
            sn.w_pseudo[b] = (den > 1e-12) ? (num / den) : 1.0;
        }
        sn.r_ord.resize(NG);
        std::vector<size_t> d_ord(ND);
        std::iota(sn.r_ord.begin(), sn.r_ord.end(), 0);
        std::iota(d_ord.begin(), d_ord.end(), 0);
        std::sort(sn.r_ord.begin(), sn.r_ord.end(), [&](size_t a, size_t b) { return g_sc[a] > g_sc[b]; });
        std::sort(d_ord.begin(), d_ord.end(), [&](size_t a, size_t b) { return decs_in[a].sc > decs_in[b].sc; });
        for (size_t i : sn.r_ord) { sn.r_sc.push_back(g_sc[i]); sn.r_u.push_back(sn.g_u[i]); }
        for (size_t i : d_ord) { sn.d_sc.push_back(decs_in[i].sc); sn.d_u.push_back(du_raw[i]); sn.d_w.push_back(decs_in[i].w); }
        return sn;
    };
    // Estimated false-discovery proportion among everything scoring at least `sc`, seen from bin b:
    // Preserves the exact Foygel-Barber-Candès Horvitz-Thompson martingale pseudocount `w_pseudo[b]` unshrunk
    // whenever empirical decoy hits exist, falling back to the genome-wide Kraft bound only when 0 decoys occur.
    auto fdp_at = [&](const SpatialNull& sn, int b, double sc, double r_acc) -> double {
        if (sc < 2.5 || r_acc <= 1e-9) return 1.0;
        const bool uncal_neural = (ub.active && ub.em_rel < 0.05);
        const double eff_pseudo = (sn.d_sc.empty() || !uncal_neural)
            ? std::min(sn.w_pseudo[b], 2.0 * double(total_acgt) * std::exp(-sc))
            : sn.w_pseudo[b];
        const size_t nd = size_t(std::upper_bound(sn.d_sc.begin(), sn.d_sc.end(), sc, std::greater<double>()) - sn.d_sc.begin());
        return std::min(1.0, (eff_pseudo + sn.d_cum[b][nd]) / r_acc);
    };
    // q-value of a structure outside the primary set, scored as if it were one more gene of that set at (chrom, mid)
    auto candidate_q = [&](SpatialNull& sn, const std::string& chrom, uint32_t mid, bool in_set, double sc) -> double {
        auto it = name_to_idx.find(chrom);
        const double u = (it != name_to_idx.end()) ? calc_u_from(sn.mids, it->second, mid, in_set) : -14.0;
        const int b = sn.bin_of(u);
        sn.fill_bin(b);
        const size_t nr = size_t(std::upper_bound(sn.r_sc.begin(), sn.r_sc.end(), sc, std::greater<double>()) - sn.r_sc.begin());
        const double du = (u - sn.center(b)) / SIG_U;
        return fdp_at(sn, b, sc, sn.r_cum[b][nr] + std::exp(-0.5 * du * du));
    };
    const double min_ev_floor = std::log(std::max(1000.0, 2.0 * double(total_acgt))) + std::log(1.0 / std::max(1e-6, cfg.fwer_alpha));
    auto has_support = [&](double coding, double evidence, double score) -> bool {
        if (coding < 4.0) return false;
        return has_global_coding || ((any_rna || any_prot) && evidence >= 6.0 && score >= min_ev_floor);
    };

    auto filter_spatial_fdr = [&](const std::vector<PredictedGene>& genes_in, const std::vector<DecHit>& decs_in,
                                  std::vector<PredictedGene>& dst_genes, double& out_tau, double fdr_q_use) {
        const size_t NG = genes_in.size();
        diag.n_genes_raw = NG;
        diag.n_genes_decoy = decs_in.size();
        out_tau = 1e9;
        dst_genes.clear();
        if (NG == 0) { diag.fdr_score_threshold = -1.0; return; }
        SpatialNull sn = spatial_null(genes_in, decs_in);
        std::vector<double> qvals(NG, 1.0), sc_q(NG);
        std::array<bool, NB> used{};
        for (double u : sn.g_u) used[size_t(sn.bin_of(u))] = true;
        for (int b = 0; b < NB; ++b) {
            if (!used[size_t(b)]) continue;
            sn.fill_bin(b);
            for (size_t ri = 0; ri < NG; ++ri) sc_q[ri] = fdp_at(sn, b, sn.r_sc[ri], sn.r_cum[b][ri + 1]);
            for (size_t ri = NG - 1; ri > 0; --ri) if (sc_q[ri] < sc_q[ri - 1]) sc_q[ri - 1] = sc_q[ri];
            for (size_t ri = 0; ri < NG; ++ri) if (sn.bin_of(sn.r_u[ri]) == b) qvals[sn.r_ord[ri]] = sc_q[ri];
        }

        // An alternative isoform shares most of its score with .t1, so its complete score says little about the
        // alternative event itself. Two tests must both pass: the complete transcript against the decoy null, and the
        // event against sequencing noise. exp(alt_rna_nats) is a likelihood ratio, hence an e-value, for the weakest
        // junction .t1 does not use; the e-BH rule over all candidate isoforms controls the false share of events at
        // the same level q under any dependence. The candidate set does not depend on q, so stricter q nests.
        std::vector<double> ev_nats;
        for (const auto& g : genes_in) {
            for (const auto& iso : g.alt_isoforms) {
                if (has_support(iso.coding_nats, iso.evidence_nats, iso.score_nats)) ev_nats.push_back(iso.alt_rna_nats);
            }
        }
        std::sort(ev_nats.begin(), ev_nats.end(), std::greater<double>());
        double min_event_nats = std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < ev_nats.size(); ++k) {
            if (ev_nats[k] >= std::log(double(ev_nats.size()) / (double(k + 1) * std::max(1e-300, fdr_q_use)))) min_event_nats = ev_nats[k];
        }

        for (size_t i = 0; i < NG; ++i) {
            const auto& g = genes_in[i];
            if (qvals[i] > fdr_q_use || !has_support(g.coding_nats, g.evidence_nats, g.score_nats)) continue;
            out_tau = std::min(out_tau, fdr_score(g.score_nats, g.rna_evidence_nats));
            dst_genes.push_back(g);
            auto& isos = dst_genes.back().alt_isoforms;
            const uint32_t mid = (g.exons.front().first + g.exons.back().second) / 2;
            std::erase_if(isos, [&](const PredictedIsoform& iso) {
                return iso.alt_rna_nats < min_event_nats || !has_support(iso.coding_nats, iso.evidence_nats, iso.score_nats)
                    || candidate_q(sn, g.chrom, mid, true, fdr_score(iso.score_nats, iso.rna_evidence_nats)) > fdr_q_use;
            });
        }
        diag.fdr_score_threshold = (out_tau > 1e8) ? -1.0 : out_tau;
    };

    // Same-strand genes nested inside long introns. The primary decode is one non-overlapping path, so a
    // gene inside another gene's intron is invisible to it. Each > 10 kb intron of a called gene is decoded on its own as
    // intergenic sequence, read in its real chromosomal context, and a gene found there must pass the same Stage-3 null
    // as every primary gene. It is dropped if it overlaps an exon of any host isoform, if an RNA junction ties it to
    // sequence outside itself (it is then a host exon), or if a stronger antisense gene shadows it. The pass only adds genes.
    auto nested_intron_genes = [&](const std::vector<PredictedGene>& raw_genes, const std::vector<PredictedGene>& called,
                                   const std::vector<DecHit>& decs_in, double fdr_q_use) -> std::vector<PredictedGene> {
        constexpr uint32_t NEST_MIN_INTRON = 10000;
        std::vector<PredictedGene> nested;
        if (!splicing_on || !im.enabled || !bnd.donor_cal.fitted || !bnd.acc_cal.fitted) return nested;
        using GeneKey = std::tuple<std::string, char, std::vector<std::pair<uint32_t, uint32_t>>>;
        auto key_of = [](const PredictedGene& g) { return GeneKey{g.chrom, g.strand, g.exons}; };
        std::set<GeneKey> called_keys;
        for (const auto& g : called) called_keys.insert(key_of(g));

        struct Interior { size_t ci; bool is_m; uint32_t lo, hi; const PredictedGene* host; StrandEvidence ev; std::vector<uint32_t> crossing; };
        std::vector<Interior> ivs; // strand coordinates
        for (const auto& g : raw_genes) {
            if (g.exons.size() < 2 || !called_keys.count(key_of(g))) continue;
            const size_t ci = name_to_idx.at(g.chrom);
            const uint32_t L = uint32_t(contigs[ci].seq.size());
            const bool is_m = (g.strand == '-');
            for (size_t k = 0; k + 1 < g.exons.size(); ++k) {
                const uint32_t a = g.exons[k].second, b = g.exons[k + 1].first;
                if (b <= a + NEST_MIN_INTRON) continue;
                // Whole codons only; the last stop codon that can start before `hi` still ends inside the intron
                const uint32_t lo = ((is_m ? L - b : a) + 2) / 3 * 3, hi = ((is_m ? L - a : b) - 2) / 3 * 3;
                ivs.push_back({ci, is_m, lo, hi, &g, {}, {}});
            }
        }
        if (ivs.empty()) return nested;
        std::sort(ivs.begin(), ivs.end(), [](const Interior& x, const Interior& y) {
            return std::tie(x.ci, x.is_m, x.lo) < std::tie(y.ci, y.is_m, y.lo);
        });
        auto interior_at = [&](size_t ci, bool is_m, uint32_t p) -> Interior* {
            auto it = std::upper_bound(ivs.begin(), ivs.end(), std::make_tuple(ci, is_m, p),
                [](const auto& k, const Interior& x) { return k < std::make_tuple(x.ci, x.is_m, x.lo); });
            if (it == ivs.begin()) return nullptr;
            --it;
            return (it->ci == ci && it->is_m == is_m && p < it->hi) ? &*it : nullptr;
        };
        // Hand every interior its own evidence, and remember where junctions leave it
        for (size_t ci = 0; ci < NC; ++ci) {
            for (int m = 0; m < 2; ++m) {
                const auto& fev = m ? contigs[ci].ev_minus : contigs[ci].ev_plus;
                for (const auto& j : fev.rna_juncs) {
                    Interior* d = interior_at(ci, m == 1, j.donor);
                    Interior* a = interior_at(ci, m == 1, j.acceptor + 2);
                    if (d && d == a) { d->ev.rna_juncs.push_back(j); continue; }
                    if (d) d->crossing.push_back(j.donor);
                    if (a) a->crossing.push_back(j.acceptor + 2);
                }
                for (const auto& p : fev.prot_introns) {
                    Interior* d = interior_at(ci, m == 1, p.donor);
                    if (d && d == interior_at(ci, m == 1, p.acceptor + 2)) d->ev.prot_introns.push_back(p);
                }
                for (const auto& b : fev.prot_blocks) {
                    for (uint32_t p = b.start; p < b.end; ) { // a block may touch several interiors
                        auto it = std::upper_bound(ivs.begin(), ivs.end(), std::make_tuple(ci, m == 1, p),
                            [](const auto& k, const Interior& x) { return k < std::make_tuple(x.ci, x.is_m, x.hi); });
                        if (it == ivs.end() || it->ci != ci || it->is_m != (m == 1) || it->lo >= b.end) break;
                        it->ev.prot_blocks.push_back(b);
                        p = it->hi;
                    }
                }
            }
        }
        std::vector<DecodeTask> tasks;
        for (auto& iv : ivs) {
            iv.ev.index_introns(contigs[iv.ci].seq.size());
            tasks.push_back({iv.ci, iv.is_m, iv.lo, iv.hi, iv.lo, iv.hi, true, &iv.ev});
        }
        auto [cands, _nsc] = decode_tasks(tasks, cod_model, bnd, im, operon_ov, true, true, ub.active);
        (void)_nsc;
        SpatialNull sn = spatial_null(raw_genes, decs_in);
        std::vector<PredictedGene> pool = raw_genes;
        std::set<GeneKey> cand_keys;
        for (auto& g : cands) {
            const size_t ci = name_to_idx.at(g.chrom);
            const uint32_t L = uint32_t(contigs[ci].seq.size());
            const uint32_t gs = g.exons.front().first, ge = g.exons.back().second;
            const bool is_m = (g.strand == '-');
            const uint32_t ss = is_m ? L - ge : gs, se = is_m ? L - gs : ge;
            const Interior* iv = interior_at(ci, is_m, ss);
            if (!iv || !has_support(g.coding_nats, g.evidence_nats, g.score_nats)) continue;
            bool host_part = false;
            for (uint32_t p : iv->crossing) host_part = host_part || (p >= ss && p <= se);
            for (const auto& iso : iv->host->alt_isoforms) {
                for (const auto& [a1, a2] : iso.exons) {
                    for (const auto& [b1, b2] : g.exons) host_part = host_part || (std::min(a2, b2) > std::max(a1, b1));
                }
            }
            if (host_part || candidate_q(sn, g.chrom, (gs + ge) / 2, false, fdr_score(g.score_nats, g.rna_evidence_nats)) > fdr_q_use) continue;
            g.alt_isoforms.clear();
            cand_keys.insert(key_of(g));
            pool.push_back(std::move(g));
        }
        for (auto& g : resolve_antisense_shadows(std::move(pool))) if (cand_keys.count(key_of(g))) nested.push_back(std::move(g));
        return nested;
    };

    double tau_decoy = 1e9;
    std::vector<PredictedGene> plan_genes;
    std::vector<DecHit> decoy_hits;
    auto run_universal_stage3 = [&](const std::string& u_dir) {
        std::vector<PredictedGene>().swap(cur_genes);
        std::vector<PredictedGene>().swap(out.genes);
        release_os_heap();
        ub = UniversalBundle::load(u_dir);
        if (!net_model.loaded && !ub.neural_model_path.empty()) {
            net_model = ScansionNeuralModel::load(ub.neural_model_path);
        }
        if (ub.em_rel < 0.05 && !any_rna && !any_prot) has_global_coding = false;

        // Single-Pass Stratified Stage-3 Neural-Posterior EM Parameter Adaptation on `em_tasks` (24 Mb subset, fast & exact!):
        if (ub.active && has_global_coding && ub.em_rel >= 0.25) {
            for (int u_it = 0; u_it < 1; ++u_it) {
                auto [em_genes_3a, _fsc_3a] = decode_tasks(em_tasks, cod_model, bnd, im, operon_ov, true, splicing_on, ub.active);
                (void)_fsc_3a;
                auto cur_3a = resolve_antisense_shadows(deduplicate_seam_overlaps(std::move(em_genes_3a)));
                if (cur_3a.size() < 40) break;
                std::vector<PredictedGene> cand_3a;
                double tau_3a = 1e9;
                {
                    auto dec_3a = score_decoys(ub);
                    filter_spatial_fdr(cur_3a, dec_3a, cand_3a, tau_3a, (u_it == 0) ? 0.02 : 0.04);
                }
                std::vector<PredictedGene>().swap(cur_3a);
                std::vector<PredictedGene> train_3a;
                train_3a.reserve(cand_3a.size());
                std::vector<std::pair<int, double>> int_lens_3a = evid_intron_lens;
                std::vector<int> int_ex_3a;
                size_t n_int_3a = 0;
                for (const auto& g : cand_3a) {
                    auto nit = name_to_idx.find(g.chrom);
                    if (nit != name_to_idx.end() && g.exons.size() == 1 && g.evidence_nats <= 0.0 && repeat_weight >= 0.5) {
                        const float rf = AdaptiveRepeatCounter::repeat_fraction_mask(drep_plus[nit->second], g.exons[0].first, g.exons[0].second);
                        if (rf > 0.30f) continue;
                    }
                    train_3a.push_back(g);
                    for (size_t e = 0; e + 1 < g.exons.size(); ++e) {
                        const int il = int(g.exons[e + 1].first) - int(g.exons[e].second);
                        if (il >= 20 && (nit == name_to_idx.end() || gene_intron_wams_clean(contigs[nit->second].seq, g.strand == '-', g.exons[e].second, g.exons[e + 1].first))) {
                            int_lens_3a.push_back({il, 1.0});
                            ++n_int_3a;
                        }
                        if (e > 0) {
                            const int el = int(g.exons[e].second) - int(g.exons[e].first);
                            if (el >= 12) int_ex_3a.push_back(el);
                        }
                    }
                }
                std::vector<PredictedGene>().swap(cand_3a);
                if (train_3a.size() < 40) break;
                repeat_weight = repeat_null_weight(train_3a, em_tasks);
                {
                    std::vector<std::vector<uint64_t>> cmask_3a(NC);
                    if (!stratified_em) {
                        for (size_t ci = 0; ci < NC; ++ci) cmask_3a[ci].assign((contigs[ci].seq.size() + 63) >> 6, 0ULL);
                    } else {
                        for (size_t ci = 0; ci < NC; ++ci) cmask_3a[ci].assign((contigs[ci].seq.size() + 63) >> 6, ~0ULL);
                        for (const auto& tk : em_tasks) {
                            if (tk.is_minus) continue;
                            auto& mb = cmask_3a[tk.ci];
                            const size_t Lc = contigs[tk.ci].seq.size();
                            const size_t hi = std::min(tk.keep_hi, Lc);
                            for (size_t p = tk.keep_lo; p < hi; ++p) mb[p >> 6] &= ~(1ULL << (p & 63));
                        }
                    }
                    for (const auto& g : train_3a) {
                        auto nit = name_to_idx.find(g.chrom);
                        if (nit == name_to_idx.end()) continue;
                        auto& mb = cmask_3a[nit->second];
                        const size_t Lc = contigs[nit->second].seq.size();
                        for (const auto& [s, e] : g.exons) {
                            const uint32_t hi = std::min<uint32_t>(e, uint32_t(Lc));
                            for (uint32_t p = s; p < hi; ++p) mb[p >> 6] |= (1ULL << (p & 63));
                        }
                    }
                    bg.fit_noncoding(seq_ptrs, gc_plus, cmask_3a, n_gc_bins, gcode, 0.0);
                }
                {
                    CodingModel next_cod;
                    next_cod.reset(n_gc_bins);
                    std::vector<std::array<double, 64>> ghists;
                    ghists.reserve(train_3a.size());
                    for (const auto& g : train_3a) {
                        auto nit = name_to_idx.find(g.chrom);
                        if (nit == name_to_idx.end()) continue;
                        const size_t ci = nit->second, Lc = contigs[ci].seq.size();
                        const bool is_m = (g.strand == '-');
                        std::vector<std::pair<uint32_t, uint32_t>> sex;
                        if (!is_m) sex = g.exons;
                        else for (auto rit = g.exons.rbegin(); rit != g.exons.rend(); ++rit) sex.push_back({uint32_t(Lc - rit->second), uint32_t(Lc - rit->first)});
                        size_t cum = 0;
                        std::array<double, 64> gh{};
                        for (const auto& [s, e] : sex) {
                            const int rem = (3 - int(cum % 3)) % 3;
                            if (e > s + uint32_t(rem) + 3u) {
                                auto sl = slice_strand_seq(contigs[ci].seq, is_m, s + uint32_t(rem), e);
                                auto gb = slice_strand_gc_bin(gc_plus[ci], is_m, s + uint32_t(rem), e);
                                next_cod.add_coding_segment(sl.data(), gb.data(), 0, sl.size(), 1.0, gcode);
                                for (size_t q = 0; q + 3 <= sl.size(); q += 3) {
                                    const int c = codon_idx(sl.data(), q);
                                    if (c >= 0 && !is_stop_idx(c, gcode)) gh[size_t(c)] += 1.0;
                                }
                            }
                            cum += (e - s);
                        }
                        ghists.push_back(gh);
                    }
                    auto r_alt = next_cod.fit_atypical_component(ghists, gcode);
                    if (!r_alt.empty() && r_alt.size() == train_3a.size()) {
                        std::vector<double> alt_dc(64 * 64, 0.0);
                        for (size_t gi = 0; gi < train_3a.size(); ++gi) {
                            const double rw = r_alt[gi];
                            if (rw <= 0.01) continue;
                            const auto& g = train_3a[gi];
                            auto nit = name_to_idx.find(g.chrom);
                            if (nit == name_to_idx.end()) continue;
                            const size_t ci = nit->second, Lc = contigs[ci].seq.size();
                            const bool is_m = (g.strand == '-');
                            std::vector<std::pair<uint32_t, uint32_t>> sex;
                            if (!is_m) sex = g.exons;
                            else for (auto rit = g.exons.rbegin(); rit != g.exons.rend(); ++rit) sex.push_back({uint32_t(Lc - rit->second), uint32_t(Lc - rit->first)});
                            size_t cum = 0; int prev_c = -1;
                            for (const auto& [s, e] : sex) {
                                const int rem = (3 - int(cum % 3)) % 3;
                                if (e > s + uint32_t(rem) + 3u) {
                                    auto sl = slice_strand_seq(contigs[ci].seq, is_m, s + uint32_t(rem), e);
                                    for (size_t q = 0; q + 3 <= sl.size(); q += 3) {
                                        const int c = codon_idx(sl.data(), q);
                                        if (c < 0 || is_stop_idx(c, gcode)) { prev_c = -1; continue; }
                                        if (prev_c >= 0) alt_dc[size_t(prev_c * 64 + c)] += rw;
                                        prev_c = c;
                                    }
                                }
                                cum += (e - s);
                            }
                        }
                        next_cod.finalize_alt_dicodon(alt_dc, gcode);
                    }
                    next_cod.finalize(bg, gcode);
                    if (next_cod.trained) cod_model = std::move(next_cod);
                }
                auto make_lru_finder = [&](char cat_ch, size_t& l_ci, bool& l_m, std::vector<UniversalBundle::Rec>& l_vec) {
                    return [&, cat_ch](size_t ci, bool is_m, uint32_t pos, float& out_nv) -> bool {
                        if (ci != l_ci || is_m != l_m) {
                            l_ci = ci; l_m = is_m;
                            const uint32_t Lc = uint32_t(contigs[ci].seq.size());
                            const std::string tk = "C" + std::to_string(ci) + "|" + cat_ch + (is_m ? '-' : '+');
                            l_vec = (Lc >= 200u && ub.site_idx.count(tk) > 0) ? ub.load_site_window(tk, 0u, Lc) : std::vector<UniversalBundle::Rec>{};
                        }
                        auto it = std::lower_bound(l_vec.begin(), l_vec.end(), pos, [](const UniversalBundle::Rec& r, uint32_t p) { return r.p < p; });
                        if (it != l_vec.end() && it->p == pos) { out_nv = it->s; return true; }
                        return false;
                    };
                };
                size_t lci_s = size_t(-1), lci_d = size_t(-1), lci_a = size_t(-1);
                bool lm_s = false, lm_d = false, lm_a = false;
                std::vector<UniversalBundle::Rec> lsv_s, lsv_d, lsv_a;
                std::function<bool(size_t, bool, uint32_t, float&)> fn_s = make_lru_finder('S', lci_s, lm_s, lsv_s);
                std::function<bool(size_t, bool, uint32_t, float&)> fn_d = make_lru_finder('D', lci_d, lm_d, lsv_d);
                std::function<bool(size_t, bool, uint32_t, float&)> fn_a = make_lru_finder('A', lci_a, lm_a, lsv_a);
                const auto* ps_ptr = (ub.w_start > 0.0 && ub.w_start < 0.98) ? &fn_s : nullptr;
                const auto* pd_ptr = (splicing_on && ub.w_donor > 0.0 && ub.w_donor < 0.98) ? &fn_d : nullptr;
                const auto* pa_ptr = (splicing_on && ub.w_acceptor > 0.0 && ub.w_acceptor < 0.98) ? &fn_a : nullptr;
                fit_boundary_models_from_genes(
                    contigs, train_3a, bnd, splicing_on, true, gcode,
                    ub.w_start, ub.site_temp_s, ps_ptr,
                    ub.w_donor, ub.site_temp_d, pd_ptr,
                    ub.w_acceptor, ub.site_temp_a, pa_ptr
                );
                std::vector<UniversalBundle::Rec>().swap(lsv_s);
                std::vector<UniversalBundle::Rec>().swap(lsv_d);
                std::vector<UniversalBundle::Rec>().swap(lsv_a);
                double train_3a_bp = 0.0;
                for (const auto& g : train_3a) for (const auto& [s, e] : g.exons) train_3a_bp += double(e - s);
                const double eff_nc_3a = stratified_em
                    ? std::max(0.08 * double(em_bp_tot), double(em_bp_tot) - train_3a_bp)
                    : std::max(0.08 * double(total_acgt), double(total_acgt) - train_3a_bp);
                const double emp_gr_3a = std::clamp(double(train_3a.size()) / std::max(1.0, 2.0 * eff_nc_3a), 1e-6, 0.02);
                im.log_gene_init = std::clamp(std::log(emp_gr_3a) + 4.1589, -9.0, -1.2);
                if (!splicing_on && train_3a.size() >= 50) {
                    std::unordered_map<std::string, std::array<std::vector<std::pair<uint32_t, uint32_t>>, 2>> by_cs;
                    for (const auto& g : train_3a) {
                        if (g.exons.empty()) continue;
                        auto nit = name_to_idx.find(g.chrom);
                        if (nit == name_to_idx.end()) continue;
                        const size_t Lc = contigs[nit->second].seq.size();
                        if (g.strand == '+') by_cs[g.chrom][0].push_back({g.exons.front().first, g.exons.back().second});
                        else by_cs[g.chrom][1].push_back({uint32_t(Lc - g.exons.back().second), uint32_t(Lc - g.exons.front().first)});
                    }
                    std::array<double, IntronModel::OP_MAX - IntronModel::OP_MIN + 1> cnt{};
                    double bg_cnt = 0.0;
                    for (auto& [ch_n, arr] : by_cs) {
                        (void)ch_n;
                        for (int st = 0; st < 2; ++st) {
                            auto& v = arr[size_t(st)];
                            if (v.size() < 2) continue;
                            std::sort(v.begin(), v.end());
                            for (size_t i = 0; i + 1 < v.size(); ++i) {
                                const int delta = int(v[i + 1].first) - int(v[i].second);
                                if (delta >= IntronModel::OP_MIN && delta <= IntronModel::OP_MAX) cnt[size_t(delta - IntronModel::OP_MIN)] += 1.0;
                                else if (delta > 30 && delta <= 120) bg_cnt += 1.0;
                            }
                        }
                    }
                    const double mu_bg = std::max(0.5, bg_cnt / 90.0);
                    for (int d = IntronModel::OP_MIN; d <= IntronModel::OP_MAX; ++d) {
                        const double pm = (d < 0) ? std::exp(im.log_overlap_prior) : 1.0;
                        im.operon_log_prior[size_t(d - IntronModel::OP_MIN)] = std::clamp(std::log((cnt[size_t(d - IntronModel::OP_MIN)] + 2.0 * pm * mu_bg) / (3.0 * mu_bg)), -4.0, 3.5);
                    }
                    im.operon_prior_fitted = true;
                }
                if (splicing_on && !any_rna && !any_prot && train_3a.size() >= 200 && n_int_3a * 200 < train_3a.size()) {
                    splicing_on = false;
                    im.enabled = false;
                    diag.splicing_enabled = false;
                    diag.intron_median_bp = 0.0;
                }
                if (splicing_on && n_int_3a >= 20 && n_int_3a * 25 >= train_3a.size() && int_ex_3a.size() >= 20) im.fit_exon_lengths(int_ex_3a);
                if (splicing_on && n_int_3a >= 20 && n_int_3a * 25 >= train_3a.size() && int_lens_3a.size() >= 10) {
                    im.fit_from_lengths(int_lens_3a);
                    size_t n_cds_gt = 0;
                    for (const auto& g : train_3a) {
                        auto nit = name_to_idx.find(g.chrom);
                        if (nit == name_to_idx.end()) continue;
                        const auto& fwd = contigs[nit->second].seq;
                        const size_t Lc = fwd.size();
                        const bool is_m = (g.strand == '-');
                        for (const auto& [s, e] : g.exons) {
                            if (e <= s + 1 || e > Lc) continue;
                            for (uint32_t p = s; p + 1 < e; ++p) {
                                if (!is_m ? (fwd[p] == 2 && fwd[p + 1] == 3) : (fwd[p] == 0 && fwd[p + 1] == 1)) ++n_cds_gt;
                            }
                        }
                    }
                    const double emp_gt_rate = double(n_int_3a) / std::max<double>(1.0, double(n_cds_gt));
                    im.log_intron_open = std::clamp(std::log(std::clamp(emp_gt_rate, 1e-4, 0.08)), -6.5, -2.6);
                    std::vector<int> ilv; ilv.reserve(int_lens_3a.size());
                    for (const auto& p : int_lens_3a) ilv.push_back(p.first);
                    std::sort(ilv.begin(), ilv.end());
                    diag.intron_median_bp = double(ilv[ilv.size() / 2]);
                }
                std::vector<PredictedGene>().swap(train_3a);
                release_os_heap();
            }
        }

        release_os_heap();
        auto [full_genes_u, _fsc_u] = decode_tasks(all_tasks, cod_model, bnd, im, operon_ov, true, splicing_on, ub.active);
        (void)_fsc_u;
        auto cur_u = resolve_antisense_shadows(deduplicate_seam_overlaps(std::move(full_genes_u)));

        double tau_u = 1e9;
        decoy_hits = score_decoys(ub);
        if (!has_global_coding) {
            double net_gain = 0.0;
            for (const auto& g : cur_u) net_gain += g.score_nats - g.evidence_nats;
            for (const auto& d : decoy_hits) net_gain -= 1.5 * d.w * d.sc;
            has_global_coding = (net_gain >= min_ev_floor);
        }
        filter_spatial_fdr(cur_u, decoy_hits, out.genes, tau_u, cfg.fdr_q);
        cur_genes = std::move(cur_u);
        tau_decoy = tau_u;
    };

    if (!cfg.universal_apply_dir.empty()) {
        run_universal_stage3(cfg.universal_apply_dir);
    } else {
        decoy_hits = score_decoys(ub);
        if (!plan_dir.empty()) {
            double tau_plan = 1e9;
            filter_spatial_fdr(cur_genes, decoy_hits, plan_genes, tau_plan, 0.05);
        }
        filter_spatial_fdr(cur_genes, decoy_hits, out.genes, tau_decoy, cfg.fdr_q);
    }

    if (!plan_dir.empty()) {
        auto must_write = [](std::FILE* f, const void* buf, size_t sz, size_t n, const std::string& p) {
            if (n > 0 && std::fwrite(buf, sz, n, f) != n) {
                std::fclose(f);
                throw std::runtime_error("Universal plan: write failed for " + p);
            }
        };
        {
            const std::string mp = plan_dir + "/canon_meta.json";
            std::FILE* mf = std::fopen(mp.c_str(), "wb");
            if (!mf) throw std::runtime_error("Universal plan: failed to open " + mp);
            if (std::fprintf(mf, "{\n  \"gcode\": %d,\n  \"splicing_on\": %s,\n  \"rbs_on\": %s,\n  \"any_rna\": %s,\n  \"any_prot\": %s,\n  \"has_global_coding\": %s,\n  \"n_genes_final\": %zu,\n  \"contigs\": [\n",
                             gcode.table_id, splicing_on ? "true" : "false", bnd.use_rbs ? "true" : "false",
                             any_rna ? "true" : "false", any_prot ? "true" : "false",
                             has_global_coding ? "true" : "false", plan_genes.size()) < 0) {
                std::fclose(mf); throw std::runtime_error("Universal plan: write failed for " + mp);
            }
            for (size_t ci = 0; ci < NC; ++ci) {
                if (std::fprintf(mf, "    {\"ci\": %zu, \"orig_idx\": %zu, \"len\": %zu, \"flipped\": %s}%s\n",
                                 ci, canon.orig_idx[ci], contigs[ci].seq.size(),
                                 canon.flipped[ci] ? "true" : "false", (ci + 1 < NC) ? "," : "") < 0) {
                    std::fclose(mf); throw std::runtime_error("Universal plan: write failed for " + mp);
                }
            }
            if (std::fprintf(mf, "  ]\n}\n") < 0 || std::fclose(mf) != 0) {
                throw std::runtime_error("Universal plan: close failed for " + mp);
            }
        }
        {
            const std::string gp = plan_dir + "/canon_base_genes.tsv";
            std::FILE* gf = std::fopen(gp.c_str(), "wb");
            if (!gf) throw std::runtime_error("Universal plan: failed to open " + gp);
            std::unordered_map<std::string, size_t> c2i;
            for (size_t ci = 0; ci < NC; ++ci) c2i[contigs[ci].name] = ci;
            for (const auto& g : plan_genes) {
                auto it = c2i.find(g.chrom);
                if (it == c2i.end()) continue;
                if (std::fprintf(gf, "%zu\t%c\t", it->second, g.strand) < 0) { std::fclose(gf); throw std::runtime_error("Universal plan: write failed for " + gp); }
                for (size_t ei = 0; ei < g.exons.size(); ++ei) {
                    if (std::fprintf(gf, "%u-%u%s", g.exons[ei].first, g.exons[ei].second, (ei + 1 < g.exons.size()) ? "," : "") < 0) {
                        std::fclose(gf); throw std::runtime_error("Universal plan: write failed for " + gp);
                    }
                }
                if (std::fputc('\n', gf) == EOF) { std::fclose(gf); throw std::runtime_error("Universal plan: write failed for " + gp); }
            }
            if (std::fclose(gf) != 0) throw std::runtime_error("Universal plan: close failed for " + gp);
        }
        if (has_global_coding && !plan_genes.empty()) {
            struct BCalRec { uint32_t ci; uint8_t si; uint8_t fr; uint8_t y; uint8_t pad; uint32_t pos; uint32_t n_cod; float base_llr; };
            std::vector<BCalRec> bcal;
            std::unordered_map<std::string, size_t> c2idx;
            for (size_t ci = 0; ci < NC; ++ci) c2idx[contigs[ci].name] = ci;
            std::vector<std::vector<const PredictedGene*>> g_by_cs(NC * 2);
            for (const auto& g : plan_genes) {
                auto itc = c2idx.find(g.chrom);
                if (itc != c2idx.end() && !g.exons.empty())
                    g_by_cs[itc->second * 2 + (g.strand == '-' ? 1 : 0)].push_back(&g);
            }
            const size_t g_stride = std::max<size_t>(1, plan_genes.size() / 2000);
            size_t g_seen = 0;
            for (size_t ci = 0; ci < NC; ++ci) {
                const size_t L = contigs[ci].seq.size();
                if (L < 400) continue;
                std::vector<std::pair<uint32_t, uint32_t>> raw_all_fwd;
                raw_all_fwd.reserve(g_by_cs[ci * 2].size() + g_by_cs[ci * 2 + 1].size());
                for (int s_all = 0; s_all < 2; ++s_all) {
                    for (const PredictedGene* gp : g_by_cs[ci * 2 + s_all]) {
                        if (!gp->exons.empty()) raw_all_fwd.push_back({gp->exons.front().first, gp->exons.back().second});
                    }
                }
                std::sort(raw_all_fwd.begin(), raw_all_fwd.end());
                std::vector<std::pair<uint32_t, uint32_t>> merged_fwd;
                merged_fwd.reserve(raw_all_fwd.size());
                for (const auto& iv : raw_all_fwd) {
                    if (!merged_fwd.empty() && iv.first <= merged_fwd.back().second) merged_fwd.back().second = std::max(merged_fwd.back().second, iv.second);
                    else merged_fwd.push_back(iv);
                }
                for (int si = 0; si < 2; ++si) {
                    const auto& glist = g_by_cs[ci * 2 + si];
                    if (glist.empty()) continue;
                    const bool is_m = (si == 1);
                    std::vector<std::pair<uint32_t, uint32_t>> merged_st;
                    merged_st.reserve(merged_fwd.size());
                    if (!is_m) merged_st = merged_fwd;
                    else for (auto rit = merged_fwd.rbegin(); rit != merged_fwd.rend(); ++rit) merged_st.push_back({uint32_t(L - rit->second), uint32_t(L - rit->first)});
                    std::vector<const PredictedGene*> picked;
                    for (const PredictedGene* gp : glist) {
                        if ((g_seen++ % g_stride) == 0) picked.push_back(gp);
                    }
                    if (picked.empty()) continue;
                    struct GSpan { uint32_t lo; uint32_t hi; const PredictedGene* g; };
                    std::vector<GSpan> gsp;
                    for (const PredictedGene* gp : picked) {
                        uint32_t s0 = is_m ? uint32_t(L - gp->exons.back().second) : uint32_t(gp->exons.front().first);
                        uint32_t e0 = is_m ? uint32_t(L - gp->exons.front().first) : uint32_t(gp->exons.back().second);
                        gsp.push_back({s0, e0, gp});
                    }
                    std::sort(gsp.begin(), gsp.end(), [](const GSpan& a, const GSpan& b){ return a.lo < b.lo; });
                    size_t idx_g = 0;
                    while (idx_g < gsp.size()) {
                        const size_t wlo = (gsp[idx_g].lo > 4096) ? (gsp[idx_g].lo - 4096) : 0;
                        const size_t whi = std::min(L, wlo + 524288);
                        std::vector<uint8_t> wseq = slice_strand_seq(contigs[ci].seq, is_m, wlo, whi);
                        auto wgc = compute_local_gc_bins_from_edges(wseq, gc_plus[0].bin_edges, n_gc_bins);
                        std::vector<float> wbpm(size_t(n_gc_bins), 0.25f);
            for (int g = 0; g < n_gc_bins; ++g) { const auto& p0g = bg.p0[size_t(std::min(g, int(bg.p0.size()) - 1))]; wbpm[size_t(g)] = float(std::clamp(p0g[0]*p0g[0] + p0g[1]*p0g[1] + p0g[2]*p0g[2] + p0g[3]*p0g[3], 0.25, 0.90)); }
                        auto wtand = compute_tandem_logp(wseq, &wgc.gc_bin, &wbpm);
                        std::vector<uint8_t> wrep = drep_plus[ci].empty() ? std::vector<uint8_t>{} : slice_strand_mask(drep_plus[ci], is_m, wlo, whi);
                        const std::vector<uint8_t>* wrp = wrep.empty() ? nullptr : &wrep;
                        auto wpref = cod_model.build_prefix_sums(wseq, wgc, bg, wtand, nullptr, wrp, gcode);
                        auto eval_span = [&](size_t gpos, int f, size_t ncod) -> float {
                            if (ncod == 0 || gpos < wlo || gpos + ncod * 3 > whi) return 0.0f;
                            const size_t lp = gpos - wlo;
                            if (lp < size_t(f)) return 0.0f;
                            const size_t k0 = (lp - size_t(f)) / 3;
                            const size_t k1 = k0 + ncod;
                            if (k1 >= wpref.pref[f].size()) return 0.0f;
                            return float((wpref.pref[f][k1] - wpref.pref[f][k0]) / double(ncod));
                        };
                        auto max_stop_free_codons = [&](size_t gpos, size_t max_cod) -> size_t {
                            if (gpos < wlo || gpos + 3 > whi) return 0;
                            const size_t lp = gpos - wlo;
                            size_t c = 0;
                            while (c < max_cod && lp + (c + 1) * 3 <= (whi - wlo)) {
                                uint8_t a = wseq[lp + c * 3], b = wseq[lp + c * 3 + 1], d = wseq[lp + c * 3 + 2];
                                if (a >= 4 || b >= 4 || d >= 4 || is_stop_idx((a << 4) | (b << 2) | d, gcode)) break;
                                ++c;
                            }
                            return c;
                        };
                        while (idx_g < gsp.size() && gsp[idx_g].hi + 600 <= whi) {
                            const PredictedGene* gp = gsp[idx_g].g;
                            uint32_t best_a = 0, best_b = 0, best_f = 0;
                            uint32_t f_acc = 0;
                            if (!is_m) {
                                for (const auto& ex : gp->exons) {
                                    uint32_t len = uint32_t(ex.second - ex.first);
                                    if (len > best_b - best_a) { best_a = uint32_t(ex.first); best_b = uint32_t(ex.second); best_f = (best_a - (f_acc % 3) + 3) % 3; }
                                    f_acc += len;
                                }
                            } else {
                                for (auto it_e = gp->exons.rbegin(); it_e != gp->exons.rend(); ++it_e) {
                                    uint32_t sa = uint32_t(L - it_e->second), sb = uint32_t(L - it_e->first);
                                    uint32_t len = sb - sa;
                                    if (len > best_b - best_a) { best_a = sa; best_b = sb; best_f = (best_a - (f_acc % 3) + 3) % 3; }
                                    f_acc += len;
                                }
                            }
                            // Align to exact whole interior codons of the gene's own biological longest exon (ZERO magic window length!)
                            size_t ea = best_a;
                            while (ea % 3 != best_f && ea < best_b) ++ea;
                            size_t eb = best_b;
                            if (eb > ea + 3) eb -= 3;  // exclude terminal stop codon if final exon
                            size_t ncod_ex = (eb > ea) ? ((eb - ea) / 3) : 0;
                            if (ncod_ex >= 3 && ea >= wlo && ea + ncod_ex * 3 <= whi) {
                                size_t sf_ex = max_stop_free_codons(ea, ncod_ex);
                                if (sf_ex >= 3) {
                                    int f_true = int((ea - wlo) % 3);
                                    bcal.push_back({uint32_t(ci), uint8_t(si), 0, 1, 0, uint32_t(ea), uint32_t(sf_ex), eval_span(ea, f_true, sf_ex)});
                                    // Wrong frames (+1, +2) inside the exact same exon (longest stop-free prefix, >= 3 codons)
                                    size_t sf1 = max_stop_free_codons(ea + 1, sf_ex);
                                    if (sf1 >= 3)
                                        bcal.push_back({uint32_t(ci), uint8_t(si), 1, 0, 0, uint32_t(ea), uint32_t(sf1), eval_span(ea + 1, (f_true + 1) % 3, sf1)});
                                    size_t sf2 = max_stop_free_codons(ea + 2, sf_ex);
                                    if (sf2 >= 3)
                                        bcal.push_back({uint32_t(ci), uint8_t(si), 2, 0, 0, uint32_t(ea), uint32_t(sf2), eval_span(ea + 2, (f_true + 2) % 3, sf2)});
                                    // Adjacent upstream intergenic stop-free span right outside the gene (ZERO 180-bp magic offset!)
                                    size_t target_c = sf_ex;
                                    auto it_iv = std::upper_bound(merged_st.begin(), merged_st.end(), gsp[idx_g].lo,
                                        [](uint32_t pos, const std::pair<uint32_t, uint32_t>& iv) { return pos < iv.first; });
                                    size_t ig_hi = gsp[idx_g].lo, prev_hi = 0;
                                    if (it_iv != merged_st.begin()) {
                                        --it_iv;
                                        if (it_iv->first <= gsp[idx_g].lo && gsp[idx_g].lo < it_iv->second) {
                                            ig_hi = it_iv->first;
                                            prev_hi = (it_iv != merged_st.begin()) ? std::prev(it_iv)->second : 0;
                                        } else prev_hi = it_iv->second;
                                    }
                                    size_t scan_lo = std::max(wlo, prev_hi);
                                    if (ig_hi > scan_lo + 9) {
                                        size_t cur_p = ig_hi;
                                        int n_ig = 0;
                                        while (cur_p >= scan_lo + 9 && n_ig < 1) {
                                            size_t try_lo = (cur_p > scan_lo + target_c * 3) ? (cur_p - target_c * 3) : scan_lo;
                                            size_t sf_ig = max_stop_free_codons(try_lo, std::min(target_c, (cur_p - try_lo) / 3));
                                            if (sf_ig >= 3 && try_lo + sf_ig * 3 <= ig_hi) {
                                                int ff = int((try_lo - wlo) % 3);
                                                bcal.push_back({uint32_t(ci), uint8_t(si), 0, 0, 0, uint32_t(try_lo), uint32_t(sf_ig), eval_span(try_lo, ff, sf_ig)});
                                                ++n_ig;
                                            }
                                            if (try_lo <= scan_lo) break;
                                            cur_p = try_lo;
                                        }
                                    }
                                }
                            }
                            ++idx_g;
                        }
                        if (idx_g < gsp.size() && gsp[idx_g].lo < whi && gsp[idx_g].hi + 600 > whi) ++idx_g;
                    }
                }
            }
            const std::string bcp = plan_dir + "/base_body_cal.bin";
            std::FILE* bf = std::fopen(bcp.c_str(), "wb");
            if (!bf) throw std::runtime_error("Universal plan: failed to open " + bcp);
            uint32_t nbc = uint32_t(bcal.size());
            must_write(bf, &nbc, 4, 1, bcp);
            if (!bcal.empty()) must_write(bf, bcal.data(), sizeof(BCalRec), bcal.size(), bcp);
            if (std::fclose(bf) != 0) throw std::runtime_error("Universal plan: close failed for " + bcp);
        }
        if ((has_global_coding && !plan_genes.empty()) || total_acgt <= 25000000ULL) {
            struct Rec { uint32_t p; float s; };
            const std::string sp = plan_dir + "/base_sites.bin";
            const std::string sp_tmp[4] = {sp + ".d", sp + ".a", sp + ".s", sp + ".e"};
            const char kc_arr[4] = {'D', 'A', 'S', 'E'};
            std::FILE* sf = std::fopen(sp.c_str(), "wb");
            if (!sf) throw std::runtime_error("Universal plan: failed to open " + sp);
            uint32_t nb = 0;
            must_write(sf, &nb, 4, 1, sp);
            constexpr size_t BCHUNK = 524288;
            constexpr size_t BOV = 65536;
            for (size_t ci = 0; ci < NC; ++ci) {
                const size_t L = contigs[ci].seq.size();
                if (L < 200) continue;
                const std::string pfx = "C" + std::to_string(ci);
                const size_t nt = (L + BCHUNK - 1) / BCHUNK;
                for (int si = 0; si < 2; ++si) {
                    const bool is_m = (si == 1);
                    const char st_ch = is_m ? '-' : '+';
                    const auto& full_ev = is_m ? contigs[ci].ev_minus : contigs[ci].ev_plus;
                    std::FILE* tf[4] = {nullptr, nullptr, nullptr, nullptr};
                    size_t tot_c[4] = {0, 0, 0, 0};
                    for (int c = 0; c < 4; ++c) {
                        tf[c] = std::fopen(sp_tmp[c].c_str(), "wb");
                        if (!tf[c]) throw std::runtime_error("Universal plan: failed to open " + sp_tmp[c]);
                    }
                    constexpr size_t BBATCH = 8;
                    for (size_t t0_b = 0; t0_b < nt; t0_b += BBATCH) {
                        const size_t bcnt = std::min(BBATCH, nt - t0_b);
                        std::vector<std::array<std::vector<Rec>, 4>> bvec(bcnt);
#ifdef _OPENMP
                        #pragma omp parallel for schedule(dynamic, 1) if(bcnt > 1)
#endif
                        for (size_t j = 0; j < bcnt; ++j) {
                            const size_t ti = t0_b + j;
                            const size_t klo = ti * BCHUNK;
                            const size_t khi = std::min(L, klo + BCHUNK);
                            const size_t wlo = (klo > BOV) ? (klo - BOV) : 0;
                            const size_t whi = std::min(L, khi + BOV);
                            std::vector<uint8_t> wseq = slice_strand_seq(contigs[ci].seq, is_m, wlo, whi);
                            StrandEvidence wev;
                            for (const auto& j_ev : full_ev.rna_juncs) {
                                if (j_ev.donor >= wlo && j_ev.acceptor + 2 <= whi)
                                    wev.rna_juncs.push_back({uint32_t(j_ev.donor - wlo), uint32_t(j_ev.acceptor - wlo), j_ev.count, j_ev.log_bf});
                            }
                            for (const auto& p_ev : full_ev.prot_introns) {
                                if (p_ev.donor >= wlo && p_ev.acceptor + 2 <= whi)
                                    wev.prot_introns.push_back({uint32_t(p_ev.donor - wlo), uint32_t(p_ev.acceptor - wlo), p_ev.phase, p_ev.log_bf});
                            }
                            wev.index_introns(wseq.size());
                            auto evs = extract_sparse_events(wseq, bnd, wev, im.enabled, bnd.allow_alt_starts, true, gcode);
                            for (const auto& e : evs) {
                                const size_t gp = wlo + e.pos;
                                if (gp < klo || gp >= khi) continue;
                                if (e.kind == EV_DONOR) bvec[j][0].push_back({uint32_t(gp), e.bnd_score});
                                else if (e.kind == EV_ACCEPTOR) bvec[j][1].push_back({uint32_t(gp), e.bnd_score});
                                else if (e.kind == EV_START) bvec[j][2].push_back({uint32_t(gp), e.bnd_score});
                                else if (e.kind == EV_STOP) bvec[j][3].push_back({uint32_t(gp), e.bnd_score});
                            }
                        }
                        for (size_t j = 0; j < bcnt; ++j) {
                            for (int c = 0; c < 4; ++c) {
                                if (!bvec[j][c].empty()) {
                                    must_write(tf[c], bvec[j][c].data(), sizeof(Rec), bvec[j][c].size(), sp_tmp[c]);
                                    tot_c[c] += bvec[j][c].size();
                                }
                            }
                        }
                    }
                    for (int c = 0; c < 4; ++c) {
                        std::fclose(tf[c]);
                        if (tot_c[c] > 0) {
                            std::string k = pfx + "|" + kc_arr[c] + st_ch;
                            uint32_t kl = uint32_t(k.size()), ne = uint32_t(tot_c[c]);
                            must_write(sf, &kl, 4, 1, sp); must_write(sf, k.data(), 1, kl, sp);
                            must_write(sf, &ne, 4, 1, sp);
                            std::FILE* rf = std::fopen(sp_tmp[c].c_str(), "rb");
                            if (!rf) throw std::runtime_error("Universal plan: failed to reopen " + sp_tmp[c]);
                            std::vector<uint8_t> cbuf(262144);
                            size_t nr = 0;
                            while ((nr = std::fread(cbuf.data(), 1, cbuf.size(), rf)) > 0) must_write(sf, cbuf.data(), 1, nr, sp);
                            std::fclose(rf);
                            ++nb;
                        }
                        std::remove(sp_tmp[c].c_str());
                    }
                    if (L >= 24000000ULL) release_os_heap();
                }
            }
            if (std::fseek(sf, 0, SEEK_SET) != 0) { std::fclose(sf); throw std::runtime_error("Universal plan: seek failed for " + sp); }
            must_write(sf, &nb, 4, 1, sp);
            if (std::fclose(sf) != 0) throw std::runtime_error("Universal plan: close failed for " + sp);
        }
    }
    if (!cfg.universal_hook_dir.empty()) {
        seeds.clear(); seeds.shrink_to_fit();
        std::vector<PredictedGene>().swap(plan_genes);
        release_os_heap();
#ifdef _OPENMP
        const int n_omp_h = std::max(1, (cfg.threads > 0) ? cfg.threads : omp_get_max_threads());
#else
        const int n_omp_h = 1;
#endif
        std::fprintf(stdout, "UNIVERSAL_PLAN_READY\n");
        std::fflush(stdout);
        std::unordered_map<std::string, size_t> name_to_idx;
        for (size_t ci = 0; ci < NC; ++ci) name_to_idx[contigs[ci].name] = ci;

        char cmd_buf[4096] = {0};
        while (std::fgets(cmd_buf, sizeof(cmd_buf), stdin)) {
            if (std::strncmp(cmd_buf, "SCORE_BATCH ", 12) == 0) {
                char in_p[1536] = {0}, out_p[1536] = {0};
                int need_ib_i = 0;
                if (std::sscanf(cmd_buf + 12, "%1535s %1535s %d", in_p, out_p, &need_ib_i) != 3) {
                    throw std::runtime_error("SCORE_BATCH bad args");
                }
                if (!net_model.loaded || !net_model.fine_net.loaded) {
                    throw std::runtime_error("SCORE_BATCH called without Fine1bpNet --neural-model");
                }
                const bool need_ib = (need_ib_i != 0);
                std::FILE* fin = std::fopen(in_p, "rb");
                if (!fin) throw std::runtime_error(std::string("SCORE_BATCH open in failed: ") + in_p);
                uint32_t n_it = 0;
                if (std::fread(&n_it, 4, 1, fin) != 1) { std::fclose(fin); throw std::runtime_error("SCORE_BATCH read n_it"); }
                std::vector<std::vector<uint8_t>> b_seqs(n_it);
                std::vector<std::vector<std::pair<uint32_t, uint32_t>>> b_spans(n_it);
                for (uint32_t bi = 0; bi < n_it; ++bi) {
                    uint32_t li = 0;
                    if (std::fread(&li, 4, 1, fin) != 1) { std::fclose(fin); throw std::runtime_error("SCORE_BATCH read li"); }
                    b_seqs[bi].resize(li);
                    if (li > 0 && std::fread(b_seqs[bi].data(), 1, li, fin) != li) { std::fclose(fin); throw std::runtime_error("SCORE_BATCH read seq"); }
                    uint32_t nsp = 0;
                    if (std::fread(&nsp, 4, 1, fin) != 1) { std::fclose(fin); throw std::runtime_error("SCORE_BATCH read nsp"); }
                    b_spans[bi].resize(nsp);
                    if (nsp > 0 && std::fread(b_spans[bi].data(), sizeof(std::pair<uint32_t, uint32_t>), nsp, fin) != nsp) {
                        std::fclose(fin); throw std::runtime_error("SCORE_BATCH read spans");
                    }
                }
                std::fclose(fin);
                std::remove(in_p);

                constexpr int FULL_T       = 130944;
                constexpr int CORE_S       = 98304;
                constexpr int MAR_S        = 16320;
                constexpr int SCOUT_BYPASS = 131072;
                constexpr int FINE_CORE    = 98304;
                constexpr int FINE_HALO    = 8192;  // >= 8,188 exact 10-block half-RF & multiple of 96/64 (0.0 seam drift!)
                constexpr float QS         = 8.0f;

                struct SJob { uint32_t bi; size_t off; size_t clen; };
                std::vector<SJob> sjobs;
                std::vector<std::vector<float>> scout_tr(n_it);
                for (uint32_t bi = 0; bi < n_it; ++bi) {
                    const size_t W = b_seqs[bi].size();
                    if (W <= size_t(SCOUT_BYPASS)) continue;
                    scout_tr[bi].assign((W + 11) / 12, -10.0f);
                    for (size_t off = 0; off < W; off += size_t(CORE_S)) {
                        sjobs.push_back({bi, off, std::min<size_t>(size_t(CORE_S), W - off)});
                    }
                }
                if (!sjobs.empty()) {
                    std::vector<NeuralWorkspace> s_ws(static_cast<size_t>(n_omp_h));
#ifdef _OPENMP
                    #pragma omp parallel num_threads(n_omp_h)
#endif
                    {
#ifdef _OPENMP
                        const int tid = omp_get_thread_num();
#else
                        const int tid = 0;
#endif
                        NeuralWorkspace& ws = s_ws[size_t(tid)];
                        std::vector<uint8_t> tbuf;
                        std::vector<float> sbuf;
#ifdef _OPENMP
                        #pragma omp for schedule(dynamic, 2)
#endif
                        for (size_t ji = 0; ji < sjobs.size(); ++ji) {
                            const auto& jb = sjobs[ji];
                            const auto& wseq = b_seqs[jb.bi];
                            const size_t W = wseq.size();
                            tbuf.assign(FULL_T, 4);
                            const int64_t ss = int64_t(jb.off) - MAR_S, se = ss + FULL_T;
                            const int64_t cs = std::max<int64_t>(0, ss), ce = std::min<int64_t>(int64_t(W), se);
                            if (ce > cs) std::memcpy(tbuf.data() + (cs - ss), wseq.data() + cs, size_t(ce - cs));
                            sbuf.resize(size_t(FULL_T / 12));
                            net_model.forward_scout(tbuf.data(), FULL_T, gcode.table_id, ws, sbuf.data());
                            const size_t u_off = jb.off / 12;
                            const size_t nb = (jb.clen + 11) / 12;
                            const size_t u_base = size_t(MAR_S / 12);
                            for (size_t u = 0; u < nb && (u_off + u) < scout_tr[jb.bi].size(); ++u) {
                                scout_tr[jb.bi][u_off + u] = sbuf[u_base + u];
                            }
                        }
                    }
                }

                std::vector<std::vector<std::pair<uint32_t, uint32_t>>> f_ivs(n_it);
                for (uint32_t bi = 0; bi < n_it; ++bi) {
                    const uint32_t W = uint32_t(b_seqs[bi].size());
                    if (W == 0) continue;
                    if (W <= uint32_t(SCOUT_BYPASS)) {
                        f_ivs[bi].emplace_back(0u, W);
                        continue;
                    }
                    std::vector<std::pair<uint32_t, uint32_t>> raw;
                    for (const auto& [gs, ge] : b_spans[bi]) {
                        if (ge > gs && gs < W) raw.emplace_back(gs, std::min(W, ge));
                    }
                    const auto& st = scout_tr[bi];
                    for (size_t u = 0; u < st.size(); ++u) {
                        if (st[u] >= -1.25f) {
                            const uint32_t p = uint32_t(u * 12);
                            const uint32_t a = (p > 8192u) ? (p - 8192u) : 0u;
                            const uint32_t b = std::min(W, p + 8204u);
                            if (b > a) raw.emplace_back(a, b);
                        }
                    }
                    if (!raw.empty()) {
                        std::sort(raw.begin(), raw.end());
                        auto& mg = f_ivs[bi];
                        mg.push_back(raw[0]);
                        for (size_t k = 1; k < raw.size(); ++k) {
                            if (raw[k].first <= mg.back().second + 16384u) {
                                mg.back().second = std::max(mg.back().second, raw[k].second);
                            } else {
                                mg.push_back(raw[k]);
                            }
                        }
                    }
                }
                std::vector<std::vector<float>>().swap(scout_tr);

                // Initialize barren desert to negative coding/intron log-odds (-3.0 nats/bp = -24 quantized; 0 on N-bases)
                // so SCOUT-skipped desert never receives a neutral 0-LLR plateau above scored non-coding DNA!
                constexpr int8_t DESERT_Q = -24;
                std::vector<std::vector<int8_t>> o_bf0(n_it), o_bf1(n_it), o_bf2(n_it), o_ib0(n_it);
                std::vector<std::vector<float>> o_sd(n_it), o_sa(n_it), o_ss(n_it), o_se(n_it);
                std::vector<std::vector<uint32_t>> o_pd(n_it), o_pa(n_it), o_ps(n_it), o_pe(n_it);
                struct FJob { uint32_t bi; uint32_t c0; uint32_t c1; };
                std::vector<FJob> fjobs;

                for (uint32_t bi = 0; bi < n_it; ++bi) {
                    const auto& wseq = b_seqs[bi];
                    const size_t W = wseq.size();
                    o_bf0[bi].assign(W, DESERT_Q);
                    o_bf1[bi].assign(W, DESERT_Q);
                    o_bf2[bi].assign(W, DESERT_Q);
                    if (need_ib) o_ib0[bi].assign(W, 0);
                    for (size_t gp = 0; gp < W; ++gp) {
                        if (wseq[gp] >= 4) {
                            o_bf0[bi][gp] = 0; o_bf1[bi][gp] = 0; o_bf2[bi][gp] = 0;
                            if (need_ib) o_ib0[bi][gp] = 0;
                        }
                    }
                    for (const auto& [ia, ib] : f_ivs[bi]) {
                        const size_t hi = (W >= 3u) ? std::min<size_t>(size_t(ib), W - 2u) : 0u;
                        for (size_t i = size_t(ia); i < hi; ++i) {
                            const uint8_t b0 = wseq[i], b1 = wseq[i + 1], b2 = wseq[i + 2];
                            if ((b0 | b1) >= 4) continue;
                            if ((b0 == 2 && (b1 == 3 || b1 == 1)) || (b0 == 0 && b1 == 3)) o_pd[bi].push_back(uint32_t(i));
                            if (b0 == 0 && (b1 == 2 || b1 == 1)) o_pa[bi].push_back(uint32_t(i));
                            if (b2 < 4 && (b0 == 0 || b0 == 2 || b0 == 3) && b1 == 3 && b2 == 2) o_ps[bi].push_back(uint32_t(i));
                            if (b0 == 3 && b2 < 4 && is_stop_codon(b0, b1, b2, gcode)) o_pe[bi].push_back(uint32_t(i));
                        }
                        for (uint32_t c0 = ia; c0 < ib; c0 += uint32_t(FINE_CORE)) {
                            fjobs.push_back({bi, c0, std::min<uint32_t>(ib, c0 + uint32_t(FINE_CORE))});
                        }
                    }
                    o_sd[bi].assign(o_pd[bi].size(), -10.0f);
                    o_sa[bi].assign(o_pa[bi].size(), -10.0f);
                    o_ss[bi].assign(o_ps[bi].size(), -10.0f);
                    o_se[bi].assign(o_pe[bi].size(), 0.0f);
                }

                if (!fjobs.empty()) {
                    constexpr size_t WS_BYTES = size_t(FINE_CORE + 2 * FINE_HALO) * (2 * 112 + 8) * sizeof(float);
                    const int n_fn_nt = plan_network_workers(size_t(n_omp_h), fjobs.size(), avail_ram_bytes(), WS_BYTES);
                    std::vector<Fine1bpWorkspace> fn_ws(static_cast<size_t>(n_fn_nt));
#ifdef _OPENMP
                    #pragma omp parallel num_threads(n_fn_nt)
#endif
                    {
#ifdef _OPENMP
                        const int tid = omp_get_thread_num();
#else
                        const int tid = 0;
#endif
                        Fine1bpWorkspace& fws = fn_ws[size_t(tid)];
                        std::vector<uint8_t> fseq;
                        std::vector<float> out8;
#ifdef _OPENMP
                        #pragma omp for schedule(dynamic, 1)
#endif
                        for (size_t fi = 0; fi < fjobs.size(); ++fi) {
                            const auto& fj = fjobs[fi];
                            const uint32_t bi = fj.bi;
                            const auto& wseq = b_seqs[bi];
                            const int64_t W = int64_t(wseq.size());
                            const int clen = int(fj.c1 - fj.c0);
                            const int eff_L = (((clen + 2 * FINE_HALO) + 63) / 64) * 64;
                            fseq.assign(size_t(eff_L), 4);
                            const int64_t ss = int64_t(fj.c0) - FINE_HALO, se = ss + eff_L;
                            const int64_t cs = std::max<int64_t>(0, ss), ce = std::min<int64_t>(W, se);
                            if (ce > cs) std::memcpy(fseq.data() + (cs - ss), wseq.data() + cs, size_t(ce - cs));
                            out8.resize(size_t(eff_L) * 8u);
                            net_model.fine_net.forward(fseq.data(), eff_L, gcode.table_id, fws, out8.data());

                            const float* fn_c = out8.data() + size_t(FINE_HALO) * 8u;
                            const size_t o0 = size_t(fj.c0), o1 = size_t(fj.c1);
                            for (int i = 0; i < clen; ++i) {
                                const size_t gp = o0 + size_t(i);
                                if (wseq[gp] >= 4) {
                                    o_bf0[bi][gp] = 0; o_bf1[bi][gp] = 0; o_bf2[bi][gp] = 0;
                                    if (need_ib) o_ib0[bi][gp] = 0;
                                } else {
                                    const float* fn = fn_c + size_t(i) * 8u;
                                    o_bf0[bi][gp] = int8_t(std::clamp<int>(int(std::lrintf(fn[0] * QS)), -127, 127));
                                    o_bf1[bi][gp] = int8_t(std::clamp<int>(int(std::lrintf(fn[1] * QS)), -127, 127));
                                    o_bf2[bi][gp] = int8_t(std::clamp<int>(int(std::lrintf(fn[2] * QS)), -127, 127));
                                    if (need_ib) {
                                        o_ib0[bi][gp] = int8_t(std::clamp<int>(int(std::lrintf(fn[3] * QS)), -127, 127));
                                    }
                                }
                            }
                            auto fill_s = [&](const std::vector<uint32_t>& pvec, std::vector<float>& svec, int fch) {
                                auto it0 = std::lower_bound(pvec.begin(), pvec.end(), uint32_t(o0));
                                auto it1 = std::lower_bound(pvec.begin(), pvec.end(), uint32_t(o1));
                                for (auto it = it0; it != it1; ++it) {
                                    const size_t idx = size_t(it - pvec.begin());
                                    const size_t rel = size_t(*it) - o0;
                                    svec[idx] = std::clamp(fn_c[rel * 8u + size_t(fch)], -15.0f, 15.0f);
                                }
                            };
                            fill_s(o_pd[bi], o_sd[bi], 4);
                            fill_s(o_pa[bi], o_sa[bi], 5);
                            fill_s(o_ps[bi], o_ss[bi], 6);
                            fill_s(o_pe[bi], o_se[bi], 7);
                        }
                    }
                }
                release_os_heap();
                std::FILE* fout = std::fopen(out_p, "wb");
                if (!fout) throw std::runtime_error(std::string("SCORE_BATCH open out failed: ") + out_p);
                std::fwrite(&n_it, 4, 1, fout);
                for (uint32_t bi = 0; bi < n_it; ++bi) {
                    const uint32_t li = uint32_t(b_seqs[bi].size());
                    std::fwrite(&li, 4, 1, fout);
                    if (li > 0) {
                        std::fwrite(o_bf0[bi].data(), 1, li, fout);
                        std::fwrite(o_bf1[bi].data(), 1, li, fout);
                        std::fwrite(o_bf2[bi].data(), 1, li, fout);
                        if (need_ib) std::fwrite(o_ib0[bi].data(), 1, li, fout);
                    }
                    auto w_sv = [&](const std::vector<uint32_t>& pv, const std::vector<float>& sv) {
                        const uint32_t ns = uint32_t(pv.size());
                        std::fwrite(&ns, 4, 1, fout);
                        if (ns > 0) {
                            std::fwrite(pv.data(), 4, ns, fout);
                            std::fwrite(sv.data(), 4, ns, fout);
                        }
                    };
                    w_sv(o_pd[bi], o_sd[bi]);
                    w_sv(o_pa[bi], o_sa[bi]);
                    w_sv(o_ps[bi], o_ss[bi]);
                    w_sv(o_pe[bi], o_se[bi]);
                }
                std::fclose(fout);
                release_os_heap();
                std::fprintf(stdout, "SCORED_OK\n");
                std::fflush(stdout);
            } else if (std::strncmp(cmd_buf, "APPLY", 5) == 0) {
                run_universal_stage3(cfg.universal_hook_dir);
                break;
            } else if (std::strncmp(cmd_buf, "ABSTAIN", 7) == 0) {
                if (stratified_em) {
                    auto [full_ab_g, _fsc] = decode_tasks(all_tasks, cod_model, bnd, im, operon_ov, true, splicing_on, false);
                    cur_genes = resolve_antisense_shadows(deduplicate_seam_overlaps(std::move(full_ab_g)));
                    (void)_fsc;
                    filter_spatial_fdr(cur_genes, decoy_hits, out.genes, tau_decoy, cfg.fdr_q);
                }
                break;
            }
        }
    }
    for (auto& g : nested_intron_genes(cur_genes, out.genes, decoy_hits, cfg.fdr_q)) out.genes.push_back(std::move(g));
    canon.unmap_genes(out.genes);
    canon.restore_contigs();
    std::sort(out.genes.begin(), out.genes.end(), [](const PredictedGene& a, const PredictedGene& b) {
        if (a.chrom != b.chrom) return a.chrom < b.chrom;
        if (a.exons.front().first != b.exons.front().first) return a.exons.front().first < b.exons.front().first;
        if (a.exons.back().second != b.exons.back().second) return a.exons.back().second < b.exons.back().second;
        return a.strand < b.strand;
    });

    diag.n_genes_final = out.genes.size();
    if (!out.genes.empty()) diag.termination_reason = "ok";
    else if (stopped_em_oof) diag.termination_reason = "em_oof_below_kraft";
    else if (stopped_low_train && cur_genes.empty()) diag.termination_reason = "insufficient_train_genes";
    else if (cur_genes.empty()) diag.termination_reason = "no_raw_genes";
    else if (!has_global_coding) diag.termination_reason = "below_stage0_oof_kraft";
    else if (tau_decoy > 1e8) diag.termination_reason = "fdr_threshold_unmet";
    else diag.termination_reason = "filtered_below_fdr_or_coding";
    diag.wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

} // namespace scansion
