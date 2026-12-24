"""Regression tests for the 2-component gene-level coding mixture and Watson-Crick shadow absorber."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

import scansion

STOPS = {"TAA", "TAG", "TGA"}
BASES = "ACGT"
CODONS = [a + b + c for a in BASES for b in BASES for c in BASES]
SENSE_CODONS = [c for c in CODONS if c not in STOPS]
CODON_GC = np.array([(c.count("G") + c.count("C")) / 3.0 for c in SENSE_CODONS], dtype=np.float64)
RC_TABLE = str.maketrans("ACGTacgt", "TGCAtgca")


def _revcomp(seq: str) -> str:
    return seq.translate(RC_TABLE)[::-1]


def _make_codon_dist(
    target_gc: float,
    rng: np.random.Generator,
    bias_scale: float = 0.70,
    pair_scale: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    gc1_bias = 0.35 * (target_gc - 0.5)
    gc3_bias = 1.60 * (target_gc - 0.5)
    base_logits = np.zeros(len(SENSE_CODONS), dtype=np.float64)
    for i, c in enumerate(SENSE_CODONS):
        v = (0.45 if c[0] in "AG" else -0.45) + (gc1_bias if c[0] in "GC" else -gc1_bias)
        v += 0.25 if c[1] in "AT" else -0.25
        v += gc3_bias if c[2] in "GC" else -gc3_bias
        base_logits[i] = v
    logits = base_logits + rng.normal(0.0, bias_scale, size=len(SENSE_CODONS))
    lo, hi = -15.0, 15.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        w = logits + mid * CODON_GC
        w -= w.max()
        p = np.exp(w)
        p /= p.sum()
        if float(p @ CODON_GC) < target_gc:
            lo = mid
        else:
            hi = mid
    log_p = np.log(np.maximum(p, 1e-12))
    pair_noise = rng.normal(0.0, pair_scale, size=(len(SENSE_CODONS), len(SENSE_CODONS)))
    trans = np.zeros_like(pair_noise)
    for i in range(len(SENSE_CODONS)):
        row = log_p + pair_noise[i]
        row -= row.max()
        r = np.exp(row)
        trans[i] = r / r.sum()
    return p, trans


def _gen_prok_replicon(
    target_bp: int,
    ig_gc: float,
    p_cod: np.ndarray,
    trans: np.ndarray,
    rng: np.random.Generator,
) -> tuple[str, list[tuple[int, int, str]]]:
    p_at = 0.5 * (1.0 - ig_gc)
    p_gc = 0.5 * ig_gc
    ig_probs = [p_at, p_gc, p_gc, p_at]

    def rand_ig(n: int) -> str:
        return "".join(rng.choice(list(BASES), size=n, p=ig_probs))

    parts = [rand_ig(160)]
    truth: list[tuple[int, int, str]] = []
    cur = 160
    n_s = len(SENSE_CODONS)
    while cur < target_bp:
        ncod = int(rng.integers(160, 380))
        c_idx = int(rng.choice(n_s, p=p_cod))
        cods = ["ATG"]
        for _ in range(ncod - 2):
            c_idx = int(rng.choice(n_s, p=trans[c_idx]))
            cods.append(SENSE_CODONS[c_idx])
        cods.append("TAA")
        orf = "".join(cods)
        strand = "+" if rng.random() < 0.5 else "-"
        sp = int(rng.integers(60, 140))
        if strand == "+":
            ig = rand_ig(max(20, sp - 14)) + "AGGAGG" + rand_ig(8)
            parts.append(ig)
            cur += len(ig)
            truth.append((cur + 1, cur + len(orf), "+"))
            parts.append(orf)
            cur += len(orf)
        else:
            ig = rand_ig(sp)
            parts.append(ig)
            cur += len(ig)
            rc_orf = _revcomp(orf)
            truth.append((cur + 1, cur + len(rc_orf), "-"))
            parts.append(rc_orf)
            cur += len(rc_orf)
            tail = rand_ig(8) + "CCTCCT" + rand_ig(20)
            parts.append(tail)
            cur += len(tail)
    parts.append(rand_ig(200))
    return "".join(parts), truth


def _write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for name, seq in records:
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                fh.write(seq[i : i + 80] + "\n")


def _stop_key(chrom: str, start: int, end: int, strand: str) -> tuple[str, str, int]:
    return (chrom, strand, end if strand == "+" else start)


def _gene_set(res, lens: dict[str, int], flipped: set[str] | None = None) -> set:
    flipped = flipped or set()
    out = set()
    for g in res.genes:
        if g.chrom not in flipped:
            out.add((g.chrom, g.strand, tuple((s, e) for s, e in g.exons)))
        else:
            L = lens[g.chrom]
            nst = "-" if g.strand == "+" else "+"
            exs = tuple((L - e + 1, L - s + 1) for s, e in reversed(g.exons))
            out.add((g.chrom, nst, exs))
    return out


def _compile_cpp(cpp_code: str, td: Path, require_asan: bool = True) -> Path:
    core_dir = Path(__file__).resolve().parent.parent / "src" / "scansion" / "_core"
    cxx = shutil.which("x86_64-conda-linux-gnu-g++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("No C++ compiler in PATH")
    src = td / "probe.cpp"
    exe = td / "probe"
    src.write_text(cpp_code, encoding="utf-8")
    cmd = [cxx, "-std=c++20"]
    if require_asan:
        cmd += ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    else:
        cmd += ["-O2"]
    cmd += [f"-I{core_dir}", str(src), "-o", str(exe), "-lm"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, (
        f"C++ probe compilation failed (require_asan={require_asan}, cxx={cxx}):\n{p.stderr}"
    )
    return exe


def _compile_and_run_cpp(cpp_code: str, require_asan: bool = True) -> str:
    with tempfile.TemporaryDirectory() as td:
        exe = _compile_cpp(cpp_code, Path(td), require_asan=require_asan)
        out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, f"C++ probe exited {out.returncode}:\n{out.stderr}"
        assert out.stderr == "", f"Unexpected C++ probe stderr:\n{out.stderr}"
        return out.stdout


def test_cpp_sanitizer_catches_oob():
    """Negative-control self-checks via the shared compile path proving BOTH ASan and UBSan
    actively trap a deliberate heap out-of-bounds read and signed integer overflow."""
    oob_cpp = r"""
#include <vector>
int main() {
    std::vector<int> v(4, 7);
    volatile int* p = v.data();
    volatile int leak = p[4];
    return leak == 123456 ? 1 : 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        exe = _compile_cpp(oob_cpp, Path(td), require_asan=True)
        out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        assert out.returncode != 0, "Expected ASan to abort on deliberate heap OOB read, but probe exited 0!"
        assert "heap-buffer-overflow" in out.stderr, (
            f"Expected ASan heap-buffer-overflow diagnostic in stderr, got:\n{out.stderr}"
        )

    ub_cpp = r"""
#include <climits>
int main() {
    volatile int x = INT_MAX;
    volatile int y = x + 1;
    return y == 0 ? 1 : 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        exe = _compile_cpp(ub_cpp, Path(td), require_asan=True)
        out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        assert out.returncode != 0, "Expected UBSan to abort on deliberate signed integer overflow, but probe exited 0!"
        assert "signed integer overflow" in out.stderr, (
            f"Expected UBSan signed integer overflow diagnostic in stderr, got:\n{out.stderr}"
        )


def test_minority_replicon_recovery_and_decoy_specificity(tmp_path: Path):
    """Gene-level coding mixture recovers a 40%-GC minority replicon co-assembled with a 52%-GC host."""
    rng_h = np.random.default_rng(20261221)
    p_h, t_h = _make_codon_dist(0.52, rng_h, 0.70, 0.45)
    host_seq, _ = _gen_prok_replicon(1_800_000, 0.43, p_h, t_h, rng_h)

    rng_m = np.random.default_rng(20261521)
    p_m, t_m = _make_codon_dist(0.40, rng_m, 0.70, 0.45)
    min_seq, min_truth = _gen_prok_replicon(80_000, 0.34, p_m, t_m, rng_m)

    dec_bases = list(min_seq)
    rng_m.shuffle(dec_bases)
    dec_seq = "".join(dec_bases)

    fa = tmp_path / "multi_replicon.fa"
    _write_fasta(fa, [("host", host_seq), ("minority", min_seq), ("decoy", dec_seq)])

    res = scansion.annotate(fa, tmp_path / "out.gff3", threads=4, model="ab-initio")
    pred_stops = {_stop_key(g.chrom, g.start, g.end, g.strand) for g in res.genes}
    hits = sum(
        any(("minority", st, (e if st == "+" else s) + d) in pred_stops for d in (-3, 0, 3))
        for s, e, st in min_truth
    )
    decoy_fp = sum(1 for g in res.genes if g.chrom == "decoy")
    assert hits >= int(0.80 * len(min_truth)), f"Expected >=80% minority replicon recovery, got {hits}/{len(min_truth)}"
    assert decoy_fp <= 1, f"Expected <=1 decoy FP on shuffled minority replicon, got {decoy_fp}"


def test_high_gc_antisense_shadow_immunity_and_33pct_gc_replicon(tmp_path: Path):
    """Watson-Crick shadow absorber preserves a >=66%-GC host AND recovers a ~33%-GC replicon
    whose TTA/CTA/TCA sense codons reverse-complement to stop codons."""
    rng = np.random.default_rng(20261222)
    p_h, t_h = _make_codon_dist(0.67, rng, 0.70, 0.45)
    host_seq, host_truth = _gen_prok_replicon(900_000, 0.60, p_h, t_h, rng)

    # Low-GC (~33% GC) replicon with realistic AT-rich TTA/CTA/TCA codon usage
    p_m, t_m = _make_codon_dist(0.33, rng, 0.55, 0.40)
    plas_seq, plas_truth = _gen_prok_replicon(100_000, 0.28, p_m, t_m, rng)

    fa = tmp_path / "high_gc_plus_33pct_replicon.fa"
    _write_fasta(fa, [("host_hgc", host_seq), ("replicon_33", plas_seq)])

    res = scansion.annotate(fa, tmp_path / "out.gff3", threads=4, model="ab-initio")
    pred_stops = {_stop_key(g.chrom, g.start, g.end, g.strand) for g in res.genes}
    host_hits = sum(
        any(("host_hgc", st, (e if st == "+" else s) + d) in pred_stops for d in (-3, 0, 3))
        for s, e, st in host_truth
    )
    plas_hits = sum(
        any(("replicon_33", st, (e if st == "+" else s) + d) in pred_stops for d in (-3, 0, 3))
        for s, e, st in plas_truth
    )
    host_preds = [g for g in res.genes if g.chrom == "host_hgc"]
    host_truth_stops = {("host_hgc", st, e if st == "+" else s) for s, e, st in host_truth}
    host_fp = sum(
        1
        for g in host_preds
        if not any(("host_hgc", g.strand, (g.end if g.strand == "+" else g.start) + d) in host_truth_stops for d in (-3, 0, 3))
    )
    assert host_hits >= int(0.92 * len(host_truth)), f"High-GC host recall collapsed: {host_hits}/{len(host_truth)}"
    assert host_fp <= max(10, int(0.04 * len(host_truth))), f"Too many high-GC host FPs (possible shadows): {host_fp}"
    assert plas_hits >= int(0.80 * len(plas_truth)), f"33%-GC replicon recall too low: {plas_hits}/{len(plas_truth)}"


def test_shadow_guard_continuous_attenuation_and_monotonicity():
    """Verify smoothed p_rc (RC_SMOOTH = 0.03) + uniform-likelihood shadow-init guard + alt_att = exp(-s^3) * r_gc
    (cubic exponent 3, upper bound 0.35, 1e-12 numerical zero cutoff with no upward floor) + rem_pi blend:
    (1) a ~33%-GC replicon inside a ~67%-GC host stays active (effective_alt_pi() >= 0.05, mean r_alt >= 0.95),
        and a 25% foreign replicon exceeds 0.12;
    (2) exact and 5%/10%-overhang antisense shadows are absorbed into r_rc without hijacking alt;
    (3) a convex host/shadow drift (0.70*p_host + 0.30*p_rc) retains alt_pi > 0.05 while attenuating
        below 1e-3, finalize() blends rem_pi = max(0, alt_pi - eff_pi) into Component 0 so
        log_p_cds_mrg_only matches log_p_cds_marg, and strongly attenuated hosts (alt_pi * alt_att < 1e-12)
        return effective_alt_pi() == 0.0 and skip Component 1 completely (num_comps() == 1);
    (4) adding increasing counts {0, 20, 40, 60, 87, 120} of 50%-GC foreign genes to a ~67%-GC host+drift
        keeps alt_att non-decreasing (within 1e-12), activates effective_alt_pi() by k=60/87/120 with strict
        ordering eff(0) < eff(87) < eff(120), while effective_alt_pi() is non-increasing on a fixed-fraction
        shadow-drift grid and non-decreasing on the {160, 240, 400, 600} high-GC grid in (5);
    (5) adding {160, 240, 400, 600} high-GC genes to a ~43%-GC host keeps alt active with non-decreasing
        effective_alt_pi() (within 1e-12) across all four counts;
    (6) separating two clusters into distinct GC bins (K=2) cleanly attenuates r_gc relative to a shared bin (K=1);
    (7) a small set of 40 high-GC (~67%-GC) genes inside a 33%-GC host is assigned to alt (mean r_alt >= 0.85,
        mean r_rc <= 0.15) rather than captured by the smoothed shadow absorber p_rc."""
    cpp_code = r"""
#include "coding.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace scansion;

static std::array<double, 64> sample_gene(const std::array<double, 64>& p, int ncod, std::mt19937_64& rng) {
    std::discrete_distribution<int> dd(p.begin(), p.end());
    std::array<double, 64> h{};
    for (int i = 0; i < ncod; ++i) h[dd(rng)] += 1.0;
    return h;
}

static std::array<double, 64> make_gc_dist(double gc1, double gc2, double gc3, const GeneticCode& gcode) {
    auto gp = [](int b, double pgc) { return (b == 1 || b == 2) ? (0.5 * pgc) : (0.5 * (1.0 - pgc)); };
    std::array<double, 64> p{};
    double s = 0.0;
    for (int c = 0; c < 64; ++c) {
        if (is_stop_idx(c, gcode)) continue;
        p[c] = gp((c >> 4) & 3, gc1) * gp((c >> 2) & 3, gc2) * gp(c & 3, gc3);
        s += p[c];
    }
    for (int c = 0; c < 64; ++c) p[c] /= s;
    return p;
}

int main() {
    const GeneticCode gcode = GeneticCode::from_table(11);
    std::array<int, 64> rc_idx{};
    for (int c = 0; c < 64; ++c) {
        int b0 = (c >> 4) & 3, b1 = (c >> 2) & 3, b2 = c & 3;
        rc_idx[c] = ((3 - b2) << 4) | ((3 - b1) << 2) | (3 - b0);
    }

    auto p_host = make_gc_dist(0.65, 0.46, 0.88, gcode); // ~67% GC (P. aeruginosa-like)
    auto p_low  = make_gc_dist(0.43, 0.33, 0.22, gcode); // ~33% GC (S. aureus-like)
    std::array<double, 64> p_rc{};
    double src = 0.0;
    for (int c = 0; c < 64; ++c) if (!is_stop_idx(c, gcode)) { p_rc[c] = p_host[rc_idx[c]]; src += p_rc[c]; }
    for (int c = 0; c < 64; ++c) p_rc[c] /= src;

    // 1. 67%-GC host + 10% and 25% 33%-GC replicon: active and uncapped above 0.12
    {
        std::mt19937_64 rng(12345);
        std::vector<std::array<double, 64>> hists;
        for (int i = 0; i < 900; ++i) hists.push_back(sample_gene(p_host, 250, rng));
        for (int i = 0; i < 100; ++i) hists.push_back(sample_gene(p_low, 250, rng));
        CodingModel cm; cm.reset(1);
        std::vector<double> r_rc;
        auto r_alt = cm.fit_atypical_component(hists, gcode, &r_rc);
        double eff_pi = cm.effective_alt_pi();
        if (r_alt.size() != hists.size() || !std::isfinite(eff_pi) || !std::isfinite(cm.alt_att)
            || cm.alt_pi < 0.05 || cm.alt_att < 0.65 || eff_pi < 0.05) {
            std::cerr << "False attenuation of genuine 33%-GC replicon: alt_pi=" << cm.alt_pi
                      << " att=" << cm.alt_att << " eff_pi=" << eff_pi << "\n";
            return 1;
        }
        double mean_low_r = 0.0;
        for (size_t i = 900; i < 1000; ++i) mean_low_r += r_alt[i] / 100.0;
        if (!std::isfinite(mean_low_r) || mean_low_r < 0.95) {
            std::cerr << "Low responsibility on 33%-GC replicon: " << mean_low_r << "\n";
            return 2;
        }
        // High-fraction (25%) minority replicon must NOT be clipped at 0.12
        std::vector<std::array<double, 64>> h25;
        for (int i = 0; i < 750; ++i) h25.push_back(sample_gene(p_host, 250, rng));
        for (int i = 0; i < 250; ++i) h25.push_back(sample_gene(p_low, 250, rng));
        CodingModel cm25; cm25.reset(1);
        std::vector<double> r_rc25;
        auto r25 = cm25.fit_atypical_component(h25, gcode, &r_rc25);
        double eff25 = cm25.effective_alt_pi();
        if (r25.size() != h25.size() || !std::isfinite(eff25) || eff25 <= 0.12) {
            std::cerr << "Unexpected cap on 25% foreign replicon: alt_pi=" << cm25.alt_pi
                      << " att=" << cm25.alt_att << " eff_pi=" << eff25 << "\n";
            return 12;
        }
    }

    // 2. Pure >=66%-GC host + 15% exact, 5%-, or 10%-overhang antisense shadows:
    //    smoothed p_rc must absorb shadows into r_rc without hijacking alt.
    for (double noise : {0.0, 0.05, 0.10}) {
        std::array<double, 64> p_sh{};
        double sn = 0.0;
        for (int c = 0; c < 64; ++c) if (!is_stop_idx(c, gcode)) { p_sh[c] = (1.0 - noise) * p_rc[c] + noise / double(gcode.n_sense); sn += p_sh[c]; }
        for (int c = 0; c < 64; ++c) p_sh[c] /= sn;
        std::mt19937_64 rng(54321);
        std::vector<std::array<double, 64>> hists;
        for (int i = 0; i < 850; ++i) hists.push_back(sample_gene(p_host, 250, rng));
        for (int i = 0; i < 150; ++i) hists.push_back(sample_gene(p_sh, 200, rng));
        CodingModel cm; cm.reset(1);
        std::vector<double> r_rc;
        auto r_alt = cm.fit_atypical_component(hists, gcode, &r_rc);
        if (r_rc.size() != hists.size()) {
            std::cerr << "Unexpected r_rc size (noise=" << noise << "): " << r_rc.size() << "\n";
            return 3;
        }
        double mean_rc = 0.0;
        for (size_t i = 850; i < 1000; ++i) mean_rc += r_rc[i] / 150.0;
        if (!std::isfinite(mean_rc) || mean_rc < 0.90) {
            std::cerr << "Smoothed p_rc failed to absorb shadows (noise=" << noise << "): mean_rc=" << mean_rc << "\n";
            return 4;
        }
        double eff_pi = cm.effective_alt_pi();
        if (!std::isfinite(cm.alt_pi) || !std::isfinite(cm.alt_att) || !std::isfinite(eff_pi)
            || !r_alt.empty() || cm.alt_pi != 0.0 || eff_pi != 0.0) {
            std::cerr << "Antisense shadows (noise=" << noise << ") hijacked alt: alt_pi=" << cm.alt_pi
                      << " eff_pi=" << eff_pi << "\n";
            return 5;
        }
    }

    // 3. Convex host/shadow drift (0.70*p_host + 0.30*p_rc):
    //    retains alt_pi > 0.05 while attenuating below 1e-3 (no upward 1e-6 floor),
    //    finalize() blends rem_pi = max(0, alt_pi - eff_pi) into Component 0 so log_p_cds_mrg_only
    //    matches log_p_cds_marg, and strong attenuation (alt_pi * alt_att < 1e-12) skips Component 1.
    std::array<double, 64> p_drift{};
    {
        double sd = 0.0;
        for (int c = 0; c < 64; ++c) if (!is_stop_idx(c, gcode)) { p_drift[c] = 0.70 * p_host[c] + 0.30 * p_rc[c]; sd += p_drift[c]; }
        for (int c = 0; c < 64; ++c) p_drift[c] /= sd;
        std::mt19937_64 rng(77777);
        std::vector<std::array<double, 64>> hists;
        for (int i = 0; i < 750; ++i) hists.push_back(sample_gene(p_host, 250, rng));
        for (int i = 0; i < 250; ++i) hists.push_back(sample_gene(p_drift, 250, rng));
        CodingModel cm; cm.reset(1);
        std::vector<double> r_rc;
        auto r_alt = cm.fit_atypical_component(hists, gcode, &r_rc);
        double eff_pi = cm.effective_alt_pi();
        if (r_alt.size() != hists.size() || !std::isfinite(cm.alt_pi) || !std::isfinite(cm.alt_att)
            || !std::isfinite(eff_pi) || !(cm.alt_pi > 0.05) || !(cm.alt_att < 1e-3)
            || !(eff_pi >= 0.0 && eff_pi < 1e-3)) {
            std::cerr << "Convex shadow-drift was not attenuated below 1e-3: alt_pi=" << cm.alt_pi
                      << " att=" << cm.alt_att << " eff_pi=" << eff_pi << "\n";
            return 6;
        }
        // Populate coding counts & finalize: verify rem_pi blend aligns log_p_cds_mrg_only with log_p_cds_marg
        std::vector<uint8_t> seq;
        seq.reserve(900);
        for (int i = 0; i < 300; ++i) { seq.push_back(2); seq.push_back(1); seq.push_back(2); } // GCG (GC-rich)
        LocalGCField gc; gc.gc_bin.assign(seq.size(), 0);
        BackgroundModel bg;
        std::vector<const std::vector<uint8_t>*> sptrs{&seq};
        std::vector<LocalGCField> gcs{gc};
        bg.fit(sptrs, gcs, 1, gcode);
        cm.add_coding_segment(seq.data(), gc.gc_bin.data(), 0, seq.size(), 1.0, gcode);
        cm.finalize(bg, gcode);
        double max_prob_diff = 0.0;
        for (int c = 0; c < 64; ++c) {
            if (is_stop_idx(c, gcode)) continue;
            double p_c0 = std::exp(double(cm.log_p_cds_mrg_only[0][c]));
            double p_full = std::exp(double(cm.log_p_cds_marg[0][c]));
            if (!std::isfinite(p_c0) || !std::isfinite(p_full)) return 7;
            double d = std::abs(p_c0 - p_full);
            if (d > max_prob_diff) max_prob_diff = d;
        }
        if (!std::isfinite(max_prob_diff) || max_prob_diff > 1e-4) {
            std::cerr << "Expected rem_pi blend to align Component 0 with per-codon blend, got max_prob_diff=" << max_prob_diff << "\n";
            return 7;
        }
        std::vector<float> tan(seq.size(), -10.0f);
        auto pf = cm.build_prefix_sums(seq, gc, bg, tan, nullptr, nullptr, gcode, PrefixOptions{.base_body_scale = 1.0, .gene_level_mix = true});
        if (!pf.extra_diff.empty()) {
            std::cerr << "Expected 0 B/bp extra_diff in build_prefix_sums, got non-empty extra_diff\n";
            return 11;
        }
        if (eff_pi == 0.0 && (pf.num_comps() != 1 || pf.has_stream_diff())) {
            std::cerr << "Expected fully attenuated host to skip Component 1, got num_comps=" << pf.num_comps() << "\n";
            return 11;
        }
        // Explicitly confirm sub-1e-12 attenuation returns eff_pi == 0.0 and skips Component 1
        cm.alt_att = 1e-16;
        cm.finalize(bg, gcode);
        auto pf0 = cm.build_prefix_sums(seq, gc, bg, tan, nullptr, nullptr, gcode, PrefixOptions{.base_body_scale = 1.0, .gene_level_mix = true});
        if (cm.effective_alt_pi() != 0.0 || pf0.num_comps() != 1 || pf0.has_stream_diff() || !pf0.extra_diff.empty()) {
            std::cerr << "Expected alt_att=1e-16 to return eff_pi=0 and skip Component 1, got eff="
                      << cm.effective_alt_pi() << " num_comps=" << pf0.num_comps() << "\n";
            return 11;
        }
    }

    // 4. Transition as 50%-GC foreign genes are added to a high-GC host with shadow-drift tail:
    //    alt_att is non-decreasing across k in {0, 20, 40, 60, 87, 120}, staying below 1e-4 at k=0,
    //    activating by k=60/87/120 with full foreign responsibility and strict ordering eff(0) < eff(87) < eff(120).
    //    Also verify a fixed-fraction shadow-drift sweep has non-increasing effective_alt_pi().
    {
        auto p_mid = make_gc_dist(0.56, 0.41, 0.54, gcode); // ~50% GC (E. coli-like)
        std::mt19937_64 rng(88888);
        std::vector<std::array<double, 64>> base_hists;
        for (int i = 0; i < 1600; ++i) base_hists.push_back(sample_gene(p_host, 250, rng));
        for (int i = 0; i < 400; ++i) base_hists.push_back(sample_gene(p_drift, 250, rng));
        std::vector<std::array<double, 64>> mid_pool;
        for (int i = 0; i < 120; ++i) mid_pool.push_back(sample_gene(p_mid, 250, rng));
        double prev_att = -1.0;
        double eff_0 = -1.0, eff_87 = -1.0, eff_120 = -1.0;
        for (int k : {0, 20, 40, 60, 87, 120}) {
            auto hists = base_hists;
            for (int i = 0; i < k; ++i) hists.push_back(mid_pool[i]);
            CodingModel cm; cm.reset(1);
            std::vector<double> r_rc;
            auto r_alt = cm.fit_atypical_component(hists, gcode, &r_rc);
            double eff = cm.effective_alt_pi();
            if (r_alt.size() != hists.size() || !std::isfinite(cm.alt_att) || !std::isfinite(eff)
                || cm.alt_att + 1e-12 < prev_att) {
                std::cerr << "Non-monotone alt_att ramp at k=" << k << ": prev=" << prev_att
                          << " cur=" << cm.alt_att << " eff=" << eff << "\n";
                return 8;
            }
            if (k == 0) {
                eff_0 = eff;
                if (!(eff >= 0.0 && eff < 1e-4)) {
                    std::cerr << "Expected strongly attenuated host+drift at k=0: att=" << cm.alt_att << " eff=" << eff << "\n";
                    return 9;
                }
            }
            if (k >= 60) {
                double mean_mid_r = 0.0;
                for (size_t i = base_hists.size(); i < hists.size(); ++i) mean_mid_r += r_alt[i] / double(k);
                const double min_eff = (k == 60) ? 0.02 : 0.03;
                if (!std::isfinite(mean_mid_r) || mean_mid_r < 0.95 || cm.alt_att < 0.90 || eff < min_eff) {
                    std::cerr << "Expected active foreign replicon at k=" << k << ": att=" << cm.alt_att
                              << " eff=" << eff << " mean_mid_r=" << mean_mid_r << "\n";
                    return 9;
                }
            }
            if (k == 87) eff_87 = eff;
            if (k == 120) eff_120 = eff;
            prev_att = cm.alt_att;
        }
        if (!(eff_0 < eff_87 && eff_87 < eff_120)) {
            std::cerr << "Expected effective_alt_pi() ordering eff(0) < eff(87) < eff(120): "
                      << eff_0 << ", " << eff_87 << ", " << eff_120 << "\n";
            return 9;
        }
        // Fixed-fraction shadow-drift sweep: final effective_alt_pi() must be non-increasing as
        // a 20% cluster transitions from pure 50%-GC foreign toward pure host+shadow drift.
        double prev_sweep_eff = 1.0;
        for (double frac : {0.0, 0.35, 0.65, 0.85, 1.0}) {
            std::array<double, 64> p_mix{};
            double sm = 0.0;
            for (int c = 0; c < 64; ++c) {
                if (is_stop_idx(c, gcode)) continue;
                p_mix[c] = (1.0 - frac) * p_mid[c] + frac * p_drift[c];
                sm += p_mix[c];
            }
            for (int c = 0; c < 64; ++c) p_mix[c] /= sm;
            std::mt19937_64 srng(77111);
            std::vector<std::array<double, 64>> sh;
            for (int i = 0; i < 800; ++i) sh.push_back(sample_gene(p_host, 250, srng));
            for (int i = 0; i < 200; ++i) sh.push_back(sample_gene(p_mix, 250, srng));
            CodingModel cm; cm.reset(1);
            std::vector<double> r_rc;
            cm.fit_atypical_component(sh, gcode, &r_rc);
            double eff = cm.effective_alt_pi();
            if (!std::isfinite(eff) || eff > prev_sweep_eff + 1e-12) {
                std::cerr << "Non-monotone effective_alt_pi() shadow sweep at frac=" << frac
                          << ": prev=" << prev_sweep_eff << " cur=" << eff << "\n";
                return 14;
            }
            prev_sweep_eff = eff;
        }
        if (!(prev_sweep_eff >= 0.0 && prev_sweep_eff < 1e-3)) {
            std::cerr << "Shadow sweep did not reach attenuated (<1e-3) regime at frac=1.0: eff=" << prev_sweep_eff << "\n";
            return 15;
        }
    }

    // 5. Low-GC (~43%) host + {160, 240, 400, 600} high-GC (~67%) foreign genes:
    //    must remain active with monotonically rising effective_alt_pi() across all four counts.
    {
        auto p_bs = make_gc_dist(0.51, 0.37, 0.42, gcode); // ~43% GC (B. subtilis-like)
        std::mt19937_64 rng(99999);
        std::vector<std::array<double, 64>> bs_base;
        for (int i = 0; i < 4000; ++i) bs_base.push_back(sample_gene(p_bs, 250, rng));
        std::vector<std::array<double, 64>> pa_pool;
        for (int i = 0; i < 600; ++i) pa_pool.push_back(sample_gene(p_host, 250, rng));
        double prev_eff = -1.0;
        for (int k : {160, 240, 400, 600}) {
            auto hists = bs_base;
            for (int i = 0; i < k; ++i) hists.push_back(pa_pool[i]);
            CodingModel cm; cm.reset(1);
            std::vector<double> r_rc;
            auto r_alt = cm.fit_atypical_component(hists, gcode, &r_rc);
            double eff = cm.effective_alt_pi();
            if (r_alt.size() != hists.size() || !std::isfinite(eff) || !std::isfinite(cm.alt_att)
                || cm.alt_pi < 0.02 || eff < 0.02 || eff + 1e-12 < prev_eff) {
                std::cerr << "Unexpected attenuation/non-monotonicity on low-GC + " << k << " high-GC genes: "
                          << "alt_pi=" << cm.alt_pi << " att=" << cm.alt_att << " eff=" << eff << " prev=" << prev_eff << "\n";
                return 10;
            }
            prev_eff = eff;
        }
    }

    // 6. Residual GC-binned KL weighting r_gc: separating two clusters into distinct GC bins (K=2)
    //    must cleanly attenuate effective_alt_pi() relative to a single shared GC bin (K=1).
    {
        std::mt19937_64 rng(13579);
        std::vector<std::array<double, 64>> hists;
        std::vector<int> bins_sep, bins_same;
        for (int i = 0; i < 800; ++i) { hists.push_back(sample_gene(p_host, 250, rng)); bins_sep.push_back(1); bins_same.push_back(0); }
        for (int i = 0; i < 200; ++i) { hists.push_back(sample_gene(p_low, 250, rng));  bins_sep.push_back(0); bins_same.push_back(0); }
        CodingModel cm_same, cm_sep;
        cm_same.reset(1); cm_sep.reset(2);
        std::vector<double> rc1, rc2;
        cm_same.fit_atypical_component(hists, gcode, &rc1, &bins_same, 1);
        cm_sep.fit_atypical_component(hists, gcode, &rc2, &bins_sep, 2);
        if (!(cm_sep.alt_att < 0.1 * cm_same.alt_att && cm_sep.effective_alt_pi() < 0.1 * cm_same.effective_alt_pi())) {
            std::cerr << "r_gc failed to attenuate GC-bin-explained split: same_eff=" << cm_same.effective_alt_pi()
                      << " sep_eff=" << cm_sep.effective_alt_pi() << "\n";
            return 13;
        }
    }

    // 7. Small high-GC gene set (40 ~67%-GC genes) inside a low-GC (~33%-GC) host:
    //    RC_SMOOTH = 0.03 + uniform-likelihood shadow-init guard must assign the foreign genes to alt
    //    rather than capturing them in p_rc.
    {
        std::mt19937_64 rng(24680);
        std::vector<std::array<double, 64>> hists;
        for (int i = 0; i < 2000; ++i) hists.push_back(sample_gene(p_low, 250, rng));
        for (int i = 0; i < 40; ++i) hists.push_back(sample_gene(p_host, 250, rng));
        CodingModel cm; cm.reset(1);
        std::vector<double> r_rc;
        auto r_alt = cm.fit_atypical_component(hists, gcode, &r_rc);
        if (r_alt.size() != hists.size() || r_rc.size() != hists.size()) {
            std::cerr << "Unexpected responsibility vector lengths on low-GC + 40 high-GC check: "
                      << r_alt.size() << ", " << r_rc.size() << "\n";
            return 16;
        }
        double mr_alt = 0.0, mr_rc = 0.0;
        for (size_t i = 2000; i < 2040; ++i) {
            mr_alt += r_alt[i] / 40.0;
            mr_rc += r_rc[i] / 40.0;
        }
        if (!std::isfinite(mr_alt) || !std::isfinite(mr_rc) || mr_alt < 0.85 || mr_rc > 0.15) {
            std::cerr << "Low-GC host + 40 high-GC genes captured by p_rc: mean_r_alt=" << mr_alt
                      << " mean_r_rc=" << mr_rc << " eff=" << cm.effective_alt_pi() << "\n";
            return 16;
        }
    }

    std::cout << "OK continuous shadow attenuation\n";
    return 0;
}
"""
    out = _compile_and_run_cpp(cpp_code, require_asan=True)
    assert "OK continuous shadow attenuation" in out


def test_gene_level_mixture_exact_rc_and_contig_order_symmetry(tmp_path: Path):
    """2-component gene-level mixture normalized exon-coordinate sets match under reverse-complement,
    contig-order reversal, and mixed selective-RC + permutation."""
    rng = np.random.default_rng(20261223)
    p_h, t_h = _make_codon_dist(0.56, rng, 0.70, 0.45)
    host_seq, _ = _gen_prok_replicon(450_000, 0.48, p_h, t_h, rng)
    p_m, t_m = _make_codon_dist(0.41, rng, 0.70, 0.45)
    plas_seq, _ = _gen_prok_replicon(60_000, 0.36, p_m, t_m, rng)

    recs = [("host", host_seq), ("plasmid", plas_seq)]
    lens = {name: len(seq) for name, seq in recs}

    fa_fwd = tmp_path / "fwd.fa"
    fa_rc = tmp_path / "rc.fa"
    fa_rev = tmp_path / "rev.fa"
    fa_mix = tmp_path / "mix.fa"
    _write_fasta(fa_fwd, recs)
    _write_fasta(fa_rc, [(n, _revcomp(s)) for n, s in recs])
    _write_fasta(fa_rev, list(reversed(recs)))
    _write_fasta(fa_mix, [("plasmid", _revcomp(plas_seq)), ("host", host_seq)])

    r_fwd = scansion.annotate(fa_fwd, tmp_path / "o_fwd.gff3", threads=4, model="ab-initio")
    r_rc = scansion.annotate(fa_rc, tmp_path / "o_rc.gff3", threads=4, model="ab-initio")
    r_rev = scansion.annotate(fa_rev, tmp_path / "o_rev.gff3", threads=4, model="ab-initio")
    r_mix = scansion.annotate(fa_mix, tmp_path / "o_mix.gff3", threads=4, model="ab-initio")

    sf = _gene_set(r_fwd, lens)
    sr = _gene_set(r_rc, lens, flipped={"host", "plasmid"})
    so = _gene_set(r_rev, lens)
    sm = _gene_set(r_mix, lens, flipped={"plasmid"})

    assert len(sf) >= 400
    assert sf == sr, f"RC mismatch: {len(sf ^ sr)} differing genes"
    assert sf == so, f"Contig-order mismatch: {len(sf ^ so)} differing genes"
    assert sf == sm, f"Mixed selective-RC + reorder mismatch: {len(sf ^ sm)} differing genes"


def test_contig_end_stop_with_overlapping_start_in_bounds():
    """Verify best_marginalized clamps codon indices at contig right edge when a stop codon
    ends on the last 1-2 bases and an overlapping start in another frame wins (no OOB read)."""
    cpp_code = r"""
#include "intron_dp.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
using namespace scansion;

int main() {
    const GeneticCode gcode = GeneticCode::from_table(1);
    std::string base(30, 'C');
    base += "ATG";
    for (int i = 0; i < 86; ++i) base += "GCC"; // len = 291
    // Case 0 (L=300): frame-0 stop TAA at 297..299 (last base of contig) + overlapping frame-1 ATG at 292..294
    //   -> first_codon_ge(1, 300) = 100 == pref[1].size()!
    // Case 1 (L=301): frame-0 stop TAA at 297..299 (second-to-last base) + overlapping frame-2 ATG at 293..295
    //   -> first_codon_ge(2, 300) = 100 == pref[2].size()!
    std::string seqs[2] = {
        base + "CATGCCTAA",
        base + "CCATGCTAA" + "C",
    };
    for (int tc = 0; tc < 2; ++tc) {
        const std::string& d = seqs[tc];
        std::vector<uint8_t> seq(d.size(), 0);
        for (size_t i = 0; i < d.size(); ++i)
            seq[i] = (d[i] == 'A') ? 0 : (d[i] == 'C') ? 1 : (d[i] == 'G') ? 2 : 3;
        CodingModel::FramePrefixSums pref;
        pref.L = seq.size();
        pref.comp_log_pi = {std::log(0.7), std::log(0.3)};
        pref.extra_diff.resize(1);
        for (int f = 0; f < 3; ++f) {
            size_t nc = (seq.size() > size_t(f) + 2) ? ((seq.size() - f) / 3) : 0;
            pref.pref[f].assign(nc + 1, 0.0);
            pref.extra_diff[0][f].assign(nc + 1, 0u);
            pref.stops[f].assign(nc + 1, 0);
            double a0 = 0.0;
            uint32_t dacc = 0u;
            uint32_t st = 0;
            for (size_t k = 0; k < nc; ++k) {
                size_t p = 3 * k + f;
                int c = codon_idx(seq.data(), p);
                if (is_stop_idx(c, gcode)) { ++st; }
                else { a0 += 0.30; dacc += CodingModel::FramePrefixSums::quantize_diff(0.05); }
                pref.pref[f][k + 1] = a0;
                pref.extra_diff[0][f][k + 1] = dacc;
                pref.stops[f][k + 1] = st;
            }
        }
        BoundarySuite bnd;
        bnd.allow_alt_starts = true;
        bnd.use_rbs = false;
        IntronModel im;
        im.enabled = false;
        im.log_gene_init = -2.0;
        im.log_edge_partial = -0.5;
        StrandEvidence ev;
        auto events = extract_sparse_events(seq, bnd, ev, false, true, false, gcode);
        auto res = decode_strand_exact("t", '+', seq, pref, bnd, im, ev, events, true, true, true, gcode);
        if (res.genes.empty()) {
            std::cerr << "Expected at least 1 decoded gene for tc=" << tc << "\n";
            return 1 + tc;
        }
    }
    std::cout << "OK contig-end\n";
    return 0;
}
"""
    out = _compile_and_run_cpp(cpp_code, require_asan=True)
    assert "OK contig-end" in out


def test_exact_marginal_score_consistency_and_untrained_drep_clamp():
    """Verify score_nats uses per-component best-start logsumexp marginalization (within ln 2 ~ 0.69 nats
    of full start-and-component marginalization) matching coding_nats to <1e-9 even when components prefer
    different start codons, untrained dispersed_rep_mask clamps uniformly, and streaming DiffCursor
    matches direct span evaluation exactly on integer modular differentials (including ring-buffer lag-15
    and fallback lag-16 backtracks, dispersed_rep_mask overrides, and base_body_scale tempering within tolerance)."""
    cpp_code = r"""
#include "intron_dp.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace scansion;

int main() {
    const GeneticCode gcode = GeneticCode::from_table(1);
    // Construct a 300-bp stop-free ORF in frame 0 with TWO competing in-frame ATGs (pos 30 and pos 60):
    // Comp 0 prefers pos 30 (21.723 > 19.223), comp 1 prefers pos 60 (21.936 > 21.436).
    // Per-component best-start marginalization favors pos 30 (22.283 > 21.999) with zero gap between score_nats and coding_nats.
    std::string dna(30, 'A');
    dna += "ATG";
    for (int i = 0; i < 9; ++i) dna += "GCC";
    dna += "ATG";
    for (int i = 0; i < 88; ++i) dna += "GCC";
    dna += "TAA";
    dna += std::string(30, 'T');

    std::vector<uint8_t> seq(dna.size(), 0);
    for (size_t i = 0; i < dna.size(); ++i) {
        char c = dna[i];
        seq[i] = (c == 'A') ? 0 : (c == 'C') ? 1 : (c == 'G') ? 2 : 3;
    }

    CodingModel::FramePrefixSums pref;
    pref.L = seq.size();
    pref.comp_log_pi = {std::log(0.7), std::log(0.3)};
    pref.extra_diff.resize(1);
    for (int f = 0; f < 3; ++f) {
        size_t nc = (seq.size() > size_t(f) + 2) ? ((seq.size() - f) / 3) : 0;
        pref.pref[f].assign(nc + 1, 0.0);
        pref.extra_diff[0][f].assign(nc + 1, 0u);
        pref.stops[f].assign(nc + 1, 0);
        double a0 = 0.0;
        uint32_t dacc = 0u;
        uint32_t st = 0;
        for (size_t k = 0; k < nc; ++k) {
            size_t p = 3 * k + f;
            int c = codon_idx(seq.data(), p);
            double d0 = 0.0, d1 = 0.0;
            if (is_stop_idx(c, gcode)) {
                ++st;
            } else if (f == 0 && p >= 30 && p < 60) {
                d0 = 0.25;
                d1 = -0.05;
            } else if (f == 0 && p >= 60 && p < 327) {
                d0 = 0.22;
                d1 = 0.26;
            } else {
                d0 = -0.1;
                d1 = -0.1;
            }
            a0 += d0;
            dacc += CodingModel::FramePrefixSums::quantize_diff(d1 - d0);
            pref.pref[f][k + 1] = a0;
            pref.extra_diff[0][f][k + 1] = dacc;
            pref.stops[f][k + 1] = st;
        }
    }

    BoundarySuite bnd;
    bnd.allow_alt_starts = false;
    bnd.use_rbs = false;
    IntronModel im;
    im.enabled = false;
    im.log_gene_init = -3.0;
    StrandEvidence ev;
    auto events = extract_sparse_events(seq, bnd, ev, false, false, false, gcode);
    auto res = decode_strand_exact("t", '+', seq, pref, bnd, im, ev, events, false, false, false, gcode);
    if (res.genes.size() != 1) {
        std::cerr << "Expected 1 gene, got " << res.genes.size() << "\n";
        return 1;
    }
    const auto& g = res.genes[0];
    if (g.exons.empty() || g.exons[0].first != 30) {
        std::cerr << "Expected marginalized start at 30\n";
        return 5;
    }
    double start_bnd = 0.0, stop_bnd = 0.0;
    for (const auto& e : events) {
        if (e.kind == EV_START && e.pos == g.exons[0].first) start_bnd = double(e.bnd_score);
        if (e.kind == EV_STOP && e.pos + 3 == g.exons[0].second) stop_bnd = double(e.bnd_score);
    }
    double expected_score = im.log_gene_init + start_bnd + stop_bnd + g.coding_nats;
    double err = std::abs(g.score_nats - expected_score);
    if (!(err <= 1e-9)) {
        std::cerr << "score_nats vs coding_nats mismatch: score=" << g.score_nats
                  << " expected=" << expected_score << " err=" << err << "\n";
        return 2;
    }
    double c0 = pref.comp_log_pi[0] + pref.query_comp(0, 0, g.exons[0].first, g.exons[0].second);
    double c1 = pref.comp_log_pi[1] + pref.query_comp(1, 0, g.exons[0].first, g.exons[0].second);
    if (!(g.coding_nats > std::max(c0, c1) + 0.45)) {
        std::cerr << "Expected logsumexp marginalization > max + 0.45, got "
                  << g.coding_nats << " vs max " << std::max(c0, c1) << "\n";
        return 3;
    }

    // Verify untrained dispersed_rep_mask clamps all channels uniformly
    CodingModel cm;
    cm.reset(1);
    LocalGCField gc;
    gc.gc_bin.assign(seq.size(), 0);
    BackgroundModel bg;
    std::vector<const std::vector<uint8_t>*> sptrs{&seq};
    std::vector<LocalGCField> gcs{gc};
    bg.fit(sptrs, gcs, 1, gcode);
    cm.finalize(bg, gcode); // sets trained = false while populating neg_log_surv
    std::vector<float> tan(seq.size(), -10.0f);
    std::vector<uint8_t> drep(seq.size(), 1u);
    auto upref = cm.build_prefix_sums(seq, gc, bg, tan, nullptr, &drep, gcode, PrefixOptions{.base_body_scale = 1.0, .gene_level_mix = true});
    for (int f = 0; f < 3; ++f) {
        for (size_t k = 1; k < upref.pref[f].size(); ++k) {
            if (upref.pref[f][k] > upref.pref[f][k - 1] + 1e-12) {
                std::cerr << "Untrained dispersed_rep_mask failed to clamp channel 0\n";
                return 4;
            }
        }
    }

    // Verify PrefixOptions::base_body_scale scales BOTH Component 0 and Component 1 identically (with
    // mix_temp tempering), 0 B/bp streaming DiffCursor matches direct per-codon diffs (including drep overrides),
    // and modular uint32_t differentials are bitwise shift-invariant across >20 kb.
    {
        CodingModel cm2;
        cm2.reset(1);
        std::vector<uint8_t> long_seq;
        long_seq.reserve(24000);
        // Deterministic >20 kb stop-free coding pattern across >6,000 codons (crossing 4096-codon boundary)
        static const uint8_t pat[4][3] = {{2, 1, 2}, {0, 0, 2}, {1, 3, 2}, {2, 0, 1}}; // GCG, AAG, CTG, GAC
        for (size_t i = 0; i < 8000; ++i) {
            const auto& tri = pat[(i * 7 + (i / 13)) & 3];
            long_seq.push_back(tri[0]); long_seq.push_back(tri[1]); long_seq.push_back(tri[2]);
        }
        LocalGCField lgc; lgc.gc_bin.assign(long_seq.size(), 0);
        BackgroundModel lbg;
        std::vector<const std::vector<uint8_t>*> lsptrs{&long_seq};
        std::vector<LocalGCField> lgcs{lgc};
        lbg.fit(lsptrs, lgcs, 1, gcode);
        cm2.add_coding_segment(long_seq.data(), lgc.gc_bin.data(), 0, long_seq.size(), 1.0, gcode);
        cm2.alt_pi = 0.15;
        cm2.alt_att = 1.0;
        for (int c = 0; c < 64; ++c)
            cm2.alt_codon_p[c] = is_stop_idx(c, gcode) ? 0.0 : (1.0 / double(gcode.n_sense));
        cm2.finalize(lbg, gcode);
        std::vector<float> ltan(long_seq.size(), -10.0f);

        auto pf1 = cm2.build_prefix_sums(long_seq, lgc, lbg, ltan, nullptr, nullptr, gcode, PrefixOptions{.base_body_scale = 1.0, .gene_level_mix = true});
        auto pfs = cm2.build_prefix_sums(long_seq, lgc, lbg, ltan, nullptr, nullptr, gcode, PrefixOptions{.base_body_scale = 0.45, .gene_level_mix = true});
        if (pf1.num_comps() != 2 || pfs.num_comps() != 2 || !pf1.extra_diff.empty() || !pfs.extra_diff.empty()
            || !pf1.has_stream_diff() || !pfs.has_stream_diff() || !(std::abs(pfs.mix_temp - 0.45) <= 1e-12)) {
            std::cerr << "Expected 2-component 0 B/bp streaming prefix with mix_temp=0.45\n";
            return 6;
        }
        for (size_t c = 0; c < 2; ++c) {
            double s1 = pf1.comp_span(c, 0, 100, 500, long_seq.data(), long_seq.size(), lgc.gc_bin.data(), gcode);
            double ss = pfs.comp_span(c, 0, 100, 500, long_seq.data(), long_seq.size(), lgc.gc_bin.data(), gcode);
            if (!(std::abs(ss - 0.45 * s1) <= 1e-2)) {
                std::cerr << "base_body_scale mismatch on comp " << c << ": scaled=" << ss
                          << " expected=" << (0.45 * s1) << "\n";
                return 6;
            }
            if (!(std::abs(pfs.comp_log_pi[c] - 0.45 * pf1.comp_log_pi[c]) <= 1e-12)) {
                std::cerr << "Tempered comp_log_pi mismatch on comp " << c << "\n";
                return 6;
            }
        }
        // Shift invariance across >12 kb (crossing the 4096-codon mark): prepend 12,345 bp of 'N' padding
        // and verify streaming modular uint32_t span is BITWISE identical (exact 0 difference)!
        const size_t pad = 12345; // multiple of 3 -> preserves frame 0
        std::vector<uint8_t> sh_seq(pad, 4u);
        sh_seq.insert(sh_seq.end(), long_seq.begin(), long_seq.end());
        LocalGCField sgc; sgc.gc_bin.assign(sh_seq.size(), 0);
        std::vector<float> stan(sh_seq.size(), -10.0f);
        auto pf_sh = cm2.build_prefix_sums(sh_seq, sgc, lbg, stan, nullptr, nullptr, gcode, PrefixOptions{.base_body_scale = 1.0, .gene_level_mix = true});
        const size_t kshift = pad / 3;
        CodingModel::FramePrefixSums::DiffCursor cur1, cur_sh;
        cur1.init(pf1, 0, long_seq, lgc.gc_bin.data(), gcode);
        cur_sh.init(pf_sh, 0, sh_seq, sgc.gc_bin.data(), gcode);
        for (size_t k0 : {size_t(10), size_t(1500), size_t(4090), size_t(5200)}) {
            size_t k1 = k0 + 400;
            uint32_t c0 = cur1.at(k0);
            uint32_t c1 = cur1.at(k1);
            uint32_t d_orig = c1 - c0;
            uint32_t d_eval = pf1.eval_diff_span_q(0, k0, k1, long_seq.data(), long_seq.size(), lgc.gc_bin.data(), gcode);
            uint32_t s0 = cur_sh.at(k0 + kshift);
            uint32_t s1 = cur_sh.at(k1 + kshift);
            uint32_t d_sh   = s1 - s0;
            if (d_orig != d_eval || d_orig != d_sh) {
                std::cerr << "Streaming modular uint32_t shift/cursor mismatch at k0=" << k0
                          << ": cur=" << d_orig << " eval=" << d_eval << " shifted=" << d_sh << "\n";
                return 7;
            }
        }
        // Explicitly exercise DiffCursor backward lookup at lag 15 (ring-buffer hit) and lag 16 (fallback recompute)
        {
            const size_t k_hi = 5600;
            uint32_t hi_val = cur1.at(k_hi);
            uint32_t lag15_val = cur1.at(k_hi - 15);
            uint32_t lag16_val = cur1.at(k_hi - 16);
            uint32_t ref15 = pf1.eval_diff_span_q(0, k_hi - 15, k_hi, long_seq.data(), long_seq.size(), lgc.gc_bin.data(), gcode);
            uint32_t ref16 = pf1.eval_diff_span_q(0, k_hi - 16, k_hi, long_seq.data(), long_seq.size(), lgc.gc_bin.data(), gcode);
            if ((hi_val - lag15_val) != ref15 || (hi_val - lag16_val) != ref16) {
                std::cerr << "DiffCursor lag-15/lag-16 backtrack mismatch\n";
                return 7;
            }
        }
        // Dispersed-repeat mask override parity: verify DiffCursor matches eval_diff_span_q identically
        // on modular uint32_t spans when drep_diff_ov is populated on repeat-masked codons.
        std::vector<uint8_t> ldrep(long_seq.size(), 0u);
        for (size_t p = 600; p < 1800; ++p) ldrep[p] = uint8_t((120u << 1) | 1u);
        auto pf_dr = cm2.build_prefix_sums(long_seq, lgc, lbg, ltan, nullptr, &ldrep, gcode, PrefixOptions{.base_body_scale = 1.0, .gene_level_mix = true});
        if (!pf_dr.extra_diff.empty() || pf_dr.drep_diff_ov[0].empty()) {
            std::cerr << "Expected empty dense extra_diff with populated sparse drep_diff_ov\n";
            return 9;
        }
        CodingModel::FramePrefixSums::DiffCursor cur_dr;
        cur_dr.init(pf_dr, 0, long_seq, lgc.gc_bin.data(), gcode);
        for (size_t k0 : {size_t(150), size_t(250), size_t(500), size_t(700)}) {
            size_t k1 = k0 + 250;
            uint32_t d0 = cur_dr.at(k0);
            uint32_t d1 = cur_dr.at(k1);
            uint32_t dc = d1 - d0;
            uint32_t de = pf_dr.eval_diff_span_q(0, k0, k1, long_seq.data(), long_seq.size(), lgc.gc_bin.data(), gcode);
            if (dc != de) {
                std::cerr << "drep_diff_ov DiffCursor vs eval_diff_span_q mismatch at k0=" << k0 << "\n";
                return 9;
            }
        }
        // Modular uint32_t accuracy across >20,000 codons (exact quantized sum vs double reference)
        const size_t N = 20500;
        std::vector<uint32_t> u(N, 0u);
        std::vector<double> ref(N, 0.0);
        double acc = 0.0;
        uint32_t uacc = 0u;
        for (size_t k = 1; k < N; ++k) {
            double d = (k % 3 == 0 ? 0.37 : -0.11) + 0.02 * std::sin(double(k) * 0.1);
            acc += d;
            uacc += CodingModel::FramePrefixSums::quantize_diff(d);
            ref[k] = acc;
            u[k] = uacc;
        }
        double max_span_err = 0.0;
        for (size_t k0 = 0; k0 + 500 < N; k0 += 137) {
            double du = double(static_cast<int32_t>(u[k0 + 499] - u[k0])) * CodingModel::FramePrefixSums::DIFF_INV_SCALE;
            double se = std::abs(du - (ref[k0 + 499] - ref[k0]));
            if (!std::isfinite(se)) return 8;
            if (se > max_span_err) max_span_err = se;
        }
        double full_err = std::abs(
            double(static_cast<int32_t>(u[N - 1] - u[100])) * CodingModel::FramePrefixSums::DIFF_INV_SCALE
            - (ref[N - 1] - ref[100])
        );
        if (!std::isfinite(full_err) || max_span_err > 5e-3 || full_err > 2e-2) {
            std::cerr << "Modular uint32_t prefix error too large: span=" << max_span_err << " full=" << full_err << "\n";
            return 8;
        }
    }
    std::cout << "OK err=" << err << " coding_nats=" << g.coding_nats << " start=" << g.exons[0].first << "\n";
    return 0;
}
"""
    out = _compile_and_run_cpp(cpp_code, require_asan=True)
    assert "OK err=" in out


def test_universal_hook_prokaryote_plan_apply_byte_parity(tmp_path: Path):
    """Verify v1.6.0 single-pass --universal-hook wires gene_level_mix on prokaryotes and
    matches legacy --universal-plan + --universal-apply byte-for-byte (GFF3 and non-timing diag JSON)
    under convex base_body_scale."""
    import json
    import struct
    import threading
    from scansion.api import _locate_core_binary

    rng = np.random.default_rng(20261601)
    p_host, t_host = _make_codon_dist(0.72, rng, 0.70, 0.45)
    p_min, t_min = _make_codon_dist(0.40, rng, 0.70, 0.45)
    host_seq, _ = _gen_prok_replicon(260_000, 0.72, p_host, t_host, rng)
    min_seq, _ = _gen_prok_replicon(55_000, 0.36, p_min, t_min, rng)
    fa = tmp_path / "prok_hook.fa"
    fa.write_text(f">host\n{host_seq}\n>minority\n{min_seq}\n")

    cb = _locate_core_binary()
    ud_plan = tmp_path / "ud_plan"; ud_plan.mkdir()
    subprocess.run(
        [str(cb), "-i", str(fa), "-o", str(tmp_path / "p.gff3"), "--diag", str(tmp_path / "p.json"),
         "--gcode", "11", "--universal-plan", str(ud_plan), "-t", "2"],
        check=True, capture_output=True, timeout=120,
    )
    cmeta = json.loads((ud_plan / "canon_meta.json").read_text())

    def _write_bundle(ud: Path, body_val: int, bs: float, l_cds: float) -> None:
        (ud / "params.txt").write_text(
            f"w_donor=0.0\nw_acceptor=0.0\nw_start=0.0\nl_cds={l_cds}\nbase_body_scale={bs}\nquant_scale=8.0\nfloor_off=1\n"
        )
        d_lens = []
        df = ud / "decoy_slices.fa"
        if df.is_file():
            cur, ln_c = None, 0
            for line in df.read_text().splitlines():
                if line.startswith(">"):
                    if cur is not None:
                        d_lens.append((cur, ln_c))
                    cur, ln_c = line[1:].strip().split()[0], 0
                else:
                    ln_c += len(line.strip())
            if cur is not None:
                d_lens.append((cur, ln_c))
        tracks = [(f"C{ci}", int(c["len"])) for ci, c in enumerate(cmeta["contigs"])] + d_lens
        with open(ud / "net_fbody.bin", "wb") as bf, open(ud / "net_sites.bin", "wb") as sf:
            bf.write(struct.pack("<I", len(tracks) * 2))
            sf.write(struct.pack("<I", len(tracks) * 6))
            for tid, L in tracks:
                for st in ("+", "-"):
                    kb = f"{tid}|{st}".encode("ascii")
                    bf.write(struct.pack("<I", len(kb))); bf.write(kb)
                    bf.write(struct.pack("<I", L))
                    arr = np.full(L, body_val, dtype=np.int8).tobytes()
                    bf.write(arr); bf.write(arr); bf.write(arr)
                    for kc in ("D", "A", "S"):
                        sk = f"{tid}|{kc}{st}".encode("ascii")
                        sf.write(struct.pack("<I", len(sk))); sf.write(sk)
                        sf.write(struct.pack("<I", 0))

    _write_bundle(ud_plan, body_val=16, bs=0.5, l_cds=0.04)
    g_ap, d_ap = tmp_path / "apply.gff3", tmp_path / "apply.json"
    subprocess.run(
        [str(cb), "-i", str(fa), "-o", str(g_ap), "--diag", str(d_ap),
         "--gcode", "11", "--universal-apply", str(ud_plan), "-t", "2"],
        check=True, capture_output=True, timeout=120,
    )

    ud_hk = tmp_path / "ud_hk"; ud_hk.mkdir()
    g_hk, d_hk = tmp_path / "hook.gff3", tmp_path / "hook.json"
    err_log = tmp_path / "hook.stderr"
    with open(err_log, "wb") as ef:
        proc = subprocess.Popen(
            [str(cb), "-i", str(fa), "-o", str(g_hk), "--diag", str(d_hk),
             "--gcode", "11", "--universal-hook", str(ud_hk), "-t", "2"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=ef, text=True,
        )
        try:
            assert proc.stdout is not None
            ready_box: list[str] = []
            reader = threading.Thread(target=lambda: ready_box.append(proc.stdout.readline().strip()), daemon=True)
            reader.start()
            reader.join(timeout=120.0)
            ready_line = ready_box[0] if ready_box else ""
            assert ready_line == "UNIVERSAL_PLAN_READY", (
                f"Did not receive UNIVERSAL_PLAN_READY (rc={proc.poll()}): {err_log.read_text(errors='replace')}"
            )
            _write_bundle(ud_hk, body_val=16, bs=0.5, l_cds=0.04)
            proc.communicate(input="APPLY\n", timeout=120)
            assert proc.returncode == 0, err_log.read_text(errors="replace")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)

    assert g_ap.read_bytes() == g_hk.read_bytes(), "Prokaryotic --universal-hook GFF3 bytes drifted from --universal-plan + --universal-apply!"
    diag_ap = {k: v for k, v in json.loads(d_ap.read_text()).items() if "sec" not in k and "time" not in k}
    diag_hk = {k: v for k, v in json.loads(d_hk.read_text()).items() if "sec" not in k and "time" not in k}
    assert diag_ap == diag_hk, f"Prokaryotic --universal-hook diagnostics drifted: {diag_ap} vs {diag_hk}"


def test_universal_mode_prokaryote_minority_recovery_and_rc_symmetry(tmp_path: Path):
    """Verify full universal mode on a multi-replicon prokaryote recovers the minority replicon
    and preserves exact gene-count, reverse-complement, and contig-order invariance."""
    pytest.importorskip("onnxruntime")
    rng = np.random.default_rng(20261601)
    p_host, t_host = _make_codon_dist(0.72, rng, 0.70, 0.45)
    p_min, t_min = _make_codon_dist(0.40, rng, 0.70, 0.45)
    host_seq, _ = _gen_prok_replicon(260_000, 0.72, p_host, t_host, rng)
    min_seq, _ = _gen_prok_replicon(55_000, 0.36, p_min, t_min, rng)
    fa = tmp_path / "prok_u.fa"
    fa.write_text(f">host\n{host_seq}\n>minority\n{min_seq}\n")

    r_hook = scansion.annotate(fa, tmp_path / "hook_full.gff3", threads=2, genetic_code=11, model="universal")
    assert len(r_hook.genes) > 100
    min_calls = [g for g in r_hook.genes if g.chrom == "minority"]
    assert len(min_calls) >= 25, f"Expected minority replicon recovery under universal mode, got {len(min_calls)}"

    rc_t = str.maketrans("ACGT", "TGCA")
    fa_rc = tmp_path / "prok_u_rc.fa"
    fa_rc.write_text(f">minority\n{min_seq.translate(rc_t)[::-1]}\n>host\n{host_seq.translate(rc_t)[::-1]}\n")
    r_rc = scansion.annotate(fa_rc, tmp_path / "hook_rc.gff3", threads=2, genetic_code=11, model="universal")
    lens = {"host": len(host_seq), "minority": len(min_seq)}
    assert len(r_hook.genes) == len(r_rc.genes)
    assert _gene_set(r_hook, lens) == _gene_set(r_rc, lens, flipped={"host", "minority"}), (
        "Universal-mode prokaryote predictions broke RC/order symmetry!"
    )
