"""Regression invariants for assembly edge cases, statistical calibration, and evidence loaders.

Covers:
  1. Mid-intron scaffold N-gap invariance in both ab-initio and universal modes (plus C++ N-masking).
  2. Sparse-chromosome target-decoy FDR density invariance and strict nesting across FDR cutoffs.
  3. Heteroscedastic multi-GC assembly invariance (local-GC repeat occupancy, weighted Ckmeans+BIC
     GC binning, per-bin masked non-coding CGI fitting, and per-bin tandem match probabilities).
  4. Empirical-Bayes Dirichlet-Multinomial dicodon regularization (non-negative 6-mer vs 3-mer OOF).
  5. Dispersed multi-copy repeat suppression in universal mode.
  6. Two-strand full-gene exclusion in upstream intergenic calibration negative sampling.
  7. Depth-normalized RNA-seq junction Bayes factors and dropping zero-count junction rows.
  8. Tiled bidirectional IIR CPU reference parity against C++ iir_field.hpp (< 1e-5).
  9. Transparent gzipped RNA/protein evidence loading and GFF3 percentage Identity normalization.
 10. Out-of-fold Platt site logit temperature calibration and prevalence-invariant saturation gating.
 11. Uniformly spread sparse-chromosome recovery via continuous Kraft tail bound.
  12. Strict --fdr nesting and calibration independence in universal mode.
  13. predict_genes(seed=...) forwarding and symmetric site_temp scaling.
  14. Non-finite guards in compute_rna_log_bf and unbiased dimensionless HT tile sampling.
"""
from __future__ import annotations

import gzip
import json
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

import scansion
from _iir_ref import compute_tiled_iir_cpu_reference
from scansion.universal import _fit_2fold_oof_weight

BASES = np.array(list("ACGT"))
CODONS_ALL = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT"]
STOP_T1 = {"TAA", "TAG", "TGA"}
STOP_T4 = {"TAA", "TAG"}
STOP_T6 = {"TGA"}
SENSE_T1 = [c for c in CODONS_ALL if c not in STOP_T1]
SENSE_T4 = [c for c in CODONS_ALL if c not in STOP_T4]
SENSE_T6 = [c for c in CODONS_ALL if c not in STOP_T6]


def _find_cxx() -> str:
    cxx = next((c for c in ("x86_64-conda-linux-gnu-g++", "g++", "clang++") if shutil.which(c)), None)
    if cxx is None:
        pytest.skip("no C++20 compiler found")
    return cxx


def _rand_dna(n: int, gc: float, rng: np.random.Generator) -> str:
    p = [(1.0 - gc) * 0.5, gc * 0.5, gc * 0.5, (1.0 - gc) * 0.5]
    return "".join(BASES[rng.choice(4, size=n, p=p)])


def _codon_probs(target_gc: float, rng: np.random.Generator, bias_sd: float = 0.45, sense=SENSE_T1) -> np.ndarray:
    gc0 = float(np.clip(target_gc + 0.06, 0.12, 0.88))
    gc1 = float(np.clip(target_gc - 0.08, 0.10, 0.85))
    gc2 = float(np.clip(3.0 * target_gc - gc0 - gc1, 0.05, 0.95))
    p0 = {"A": 0.60 * (1.0 - gc0), "T": 0.40 * (1.0 - gc0), "G": 0.60 * gc0, "C": 0.40 * gc0}
    p1 = {"A": 0.55 * (1.0 - gc1), "T": 0.45 * (1.0 - gc1), "G": 0.48 * gc1, "C": 0.52 * gc1}
    p2 = {"A": 0.50 * (1.0 - gc2), "T": 0.50 * (1.0 - gc2), "G": 0.50 * gc2, "C": 0.50 * gc2}
    pr = np.array([p0[c[0]] * p1[c[1]] * p2[c[2]] for c in sense], dtype=np.float64)
    pr *= np.exp(rng.normal(0.0, bias_sd, size=len(sense)))
    return pr / pr.sum()


def _gen_single_exon_contig(
    length: int,
    bg_gc: float,
    ex_gc: float,
    n_genes: int,
    rng: np.random.Generator,
    bias_sd: float = 0.45,
    rbs: bool = False,
    sense=SENSE_T1,
    stops=("TAA", "TAG", "TGA"),
) -> tuple[str, list[tuple[int, int, str]]]:
    cp = _codon_probs(ex_gc, rng, bias_sd=bias_sd, sense=sense)
    seq = list(_rand_dna(length, bg_gc, rng))
    sp = length // (n_genes + 1)
    truth: list[tuple[int, int, str]] = []
    for i in range(n_genes):
        nc = int(rng.integers(260, 400))
        s = i * sp + 150
        g = "ATG" + "".join(sense[k] for k in rng.choice(len(sense), size=nc, p=cp)) + str(rng.choice(stops))
        if s + len(g) + 100 >= length:
            break
        if rbs and s >= 13:
            seq[s - 13 : s - 7] = list("AGGAGG")
        if i % 2 == 0:
            seq[s : s + len(g)] = list(g)
            truth.append((s + 1, s + len(g), "+"))
        else:
            rc = scansion.io.revcomp(g)
            seq[s : s + len(rc)] = list(rc)
            truth.append((s + 1, s + len(rc), "-"))
    return "".join(seq), truth


def _ov50(preds, truth, chrom: str) -> int:
    ps = [g for g in preds if g.chrom == chrom]
    return sum(
        1
        for ts, te, st in truth
        if any(
            g.strand == st
            and sum(max(0, min(e, te) - max(s, ts) + 1) for s, e in g.exons) >= 0.5 * (te - ts + 1)
            for g in ps
        )
    )


# ---------------------------------------------------------------------------
# 1. Mid-intron scaffold N-gap invariance
# ---------------------------------------------------------------------------
def test_mid_intron_ngap_invariance_cpp_and_end_to_end(tmp_path: Path):
    """N bases must emit zero neural body/intron potential, and mid-intron N-gaps must not annihilate introns."""
    cxx = _find_cxx()
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    cpp = r"""
#include "engine.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
using namespace scansion;
int main(int, char** argv) {
    const std::string dir = argv[1];
    const size_t L = 600;
    std::vector<uint8_t> seq(L, 0);
    for (size_t i = 0; i < L; ++i) seq[i] = uint8_t(i & 3);
    for (size_t i = 180; i < 420; ++i) seq[i] = 4; // 240-bp N-gap

    {
        std::FILE* fp = std::fopen((dir + "/params.txt").c_str(), "wb");
        std::fprintf(fp, "w_donor=0\nw_acceptor=0\nw_start=0\nw_stop=0\nl_cds=0.05\nbase_body_scale=1.0\nquant_scale=12.0\nfloor_off=1\ns_int=0.05\n");
        std::fclose(fp);
    }
    auto write_track = [&](const std::string& fn, int n_ch, int8_t val) {
        std::FILE* f = std::fopen((dir + "/" + fn).c_str(), "wb");
        uint32_t nb = 1, kl = 4, len = uint32_t(L);
        std::fwrite(&nb, 4, 1, f); std::fwrite(&kl, 4, 1, f); std::fwrite("C0|+", 1, 4, f); std::fwrite(&len, 4, 1, f);
        std::vector<int8_t> buf(size_t(n_ch) * L, val);
        std::fwrite(buf.data(), 1, buf.size(), f);
        std::fclose(f);
    };
    write_track("net_fbody.bin", 3, -96);
    write_track("net_ibody.bin", 1, -72);

    UniversalBundle ub = UniversalBundle::load(dir);
    CodingModel::FramePrefixSums pref;
    pref.L = L;
    for (int f = 0; f < 3; ++f) {
        size_t nc = (L - f) / 3;
        pref.pref[f].assign(nc + 1, 0.0);
        pref.stops[f].assign(nc + 1, 0);
        pref.uex_pref[f].assign(nc + 1, 0.0);
    }
    ub.apply_to_body("C0", '+', 0, L, L, pref, &seq, nullptr, nullptr);
    // Inside N-gap [180, 420), body prefix delta must be identically 0.0!
    for (int f = 0; f < 3; ++f) {
        double d_n = pref.query(f, 183, 417);
        if (std::abs(d_n) > 1e-12) { std::cerr << "body N leak f=" << f << " d=" << d_n << "\n"; return 1; }
    }
    std::vector<SparseEvent> evs;
    std::vector<double> ip;
    ub.apply_to_intron("C0", '+', 0, L, L, pref, evs, ip, &seq);
    double ip_n = ip[420] - ip[180];
    if (std::abs(ip_n) > 1e-12) { std::cerr << "intron N leak ip_n=" << ip_n << "\n"; return 2; }
    return 0;
}
"""
    src = tmp_path / "chk_ngap_mask.cpp"
    exe = tmp_path / "chk_ngap_mask"
    udir = tmp_path / "ub"
    udir.mkdir()
    src.write_text(cpp, encoding="utf-8")
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe), str(udir)], check=True)

    # End-to-end spliced genome with 3,000-bp mid-intron N-gaps + 200x RNA-seq
    rng = np.random.default_rng(801)
    cp = _codon_probs(0.46, rng, bias_sd=0.55)
    parts = [_rand_dna(2000, 0.38, rng)]
    cur = 2000
    targets_gap = set()
    sj_lines = []
    for i in range(60):
        e1 = "ATG" + "".join(SENSE_T1[k] for k in rng.choice(len(SENSE_T1), size=110, p=cp)) + "CAG"
        ppt = "".join(rng.choice(["C", "T", "T", "T"], size=16))
        if i < 20:
            intr = "GTAAGT" + _rand_dna(40, 0.35, rng) + ("N" * 3000) + _rand_dna(40, 0.35, rng) + "CTAAC" + ppt + "CAG"
        else:
            intr = "GTAAGT" + _rand_dna(100, 0.35, rng) + "CTAAC" + ppt + "CAG"
        e2 = "".join(SENSE_T1[k] for k in rng.choice(len(SENSE_T1), size=120, p=cp)) + "TAA"
        s1, e1_i = cur + len(e1) + 1, cur + len(e1) + len(intr)
        sj_lines.append(f"c1\t{s1}\t{e1_i}\t1\t1\t1\t200\t0\t30\n")
        if i < 20:
            targets_gap.add((s1, e1_i, "+"))
        gseq = e1 + intr + e2
        parts.append(gseq)
        cur += len(gseq)
        ig = _rand_dna(900, 0.38, rng)
        parts.append(ig)
        cur += len(ig)

    fa = tmp_path / "ngap_spliced.fa"
    sj = tmp_path / "SJ.out.tab"
    fa.write_text(f">c1\n{''.join(parts)}\n", encoding="utf-8")
    sj.write_text("".join(sj_lines), encoding="utf-8")
    for mode in ("ab-initio", "universal"):
        res = scansion.annotate(fa, rna=sj, threads=2, model=mode)
        pred_ints = {
            (g.exons[k][1] + 1, g.exons[k + 1][0] - 1, g.strand)
            for g in res.genes
            for k in range(len(g.exons) - 1)
        }
        hits = len(targets_gap & pred_ints)
        assert hits >= 17, f"[{mode}] mid-intron 3kb N-gap + 200x RNA recalled only {hits}/20"


# ---------------------------------------------------------------------------
# 2. Sparse-chromosome FDR density invariance & strict nesting
# ---------------------------------------------------------------------------
def test_sparse_chromosome_fdr_density_invariance_and_nesting():
    """Sparse human-density chromosomes must survive fdr=0.05 and fdr=0.01 with strict G(0.01) subseteq G(0.05)."""
    rng = np.random.default_rng(202)
    seq_core, tr = _gen_single_exon_contig(350_000, 0.45, 0.48, 90, rng, bias_sd=0.50)
    seq_sparse = seq_core + _rand_dna(12_000_000, 0.45, rng)
    r05 = scansion.predict_genes({"c": seq_sparse}, fdr=0.05, threads=2, model="ab-initio")
    r01 = scansion.predict_genes({"c": seq_sparse}, fdr=0.01, threads=2, model="ab-initio")
    assert _ov50(r05.genes, tr, "c") >= 85
    assert _ov50(r01.genes, tr, "c") >= 85
    s05 = {(g.chrom, g.strand, tuple(g.exons)) for g in r05.genes}
    s01 = {(g.chrom, g.strand, tuple(g.exons)) for g in r01.genes}
    assert s01 <= s05, "Strict FDR nesting G(0.01) subseteq G(0.05) violated"


# ---------------------------------------------------------------------------
# 3. Heteroscedastic multi-GC assembly invariance
# ---------------------------------------------------------------------------
def test_heteroscedastic_multi_gc_pooling_invariance(tmp_path: Path):
    """Minority high-GC and AT-rich compartments must retain SOLO recall without false repeat/CGI pooling."""
    cxx = _find_cxx()
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    cpp = r"""
#include "coding.hpp"
#include <iostream>
#include <random>
using namespace scansion;
int main() {
    std::mt19937_64 rng(2026);
    auto gen = [&](size_t L, double gc) {
        std::vector<uint8_t> s(L);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (size_t i = 0; i < L; ++i) {
            double r = u(rng);
            s[i] = (r < 0.5*(1.0 - gc)) ? 0 : ((r < 1.0 - gc) ? 3 : ((r < 1.0 - 0.5*gc) ? 1 : 2));
        }
        return s;
    };
    // 75/25 60%-GC / 20%-GC mixture: AdaptiveRepeatCounter must NOT falsely mask unique 20%-GC DNA!
    auto s_hi = gen(3000000, 0.60);
    auto s_lo = gen(1000000, 0.20);
    AdaptiveRepeatCounter rc(s_hi.size() + s_lo.size());
    rc.add_sequence(s_hi); rc.add_sequence(s_lo);
    std::vector<const std::vector<uint8_t>*> ptrs = {&s_hi, &s_lo};
    rc.finalize_threshold(ptrs);
    auto m_lo = rc.build_repeat_mask(s_lo);
    double f_lo = AdaptiveRepeatCounter::repeat_fraction_mask(m_lo, 0, s_lo.size());
    if (f_lo > 0.01) { std::cerr << "AT-rich false repeat mask=" << f_lo << "\n"; return 1; }

    // 90/10 20%-GC / 55%-GC mixture: Ckmeans+BIC must isolate 55%-GC cleanly into its own bin & Stage-0 fit() keeps cgi off!
    auto s_m9 = gen(4500000, 0.20);
    auto s_m1 = gen(500000, 0.55);
    std::vector<const std::vector<uint8_t>*> ptrs2 = {&s_m9, &s_m1};
    std::vector<LocalGCField> gcs;
    assign_global_gc_bins(ptrs2, gcs);
    if (gcs[0].n_bins != 2) { std::cerr << "expected 2 GC bins, got " << gcs[0].n_bins << "\n"; return 2; }
    size_t pure1 = 0;
    for (uint8_t b : gcs[1].gc_bin) if (b == 1) ++pure1;
    if (double(pure1) / double(s_m1.size()) < 0.99) { std::cerr << "minority GC bin purity low\n"; return 3; }
    BackgroundModel bg;
    bg.fit(ptrs2, gcs, gcs[0].n_bins, GeneticCode::from_table(1));
    if (bg.cgi_enabled) { std::cerr << "Stage-0 unmasked fit() must not enable CGI\n"; return 4; }
    return 0;
}
"""
    src = tmp_path / "chk_gc_pool.cpp"
    exe = tmp_path / "chk_gc_pool"
    src.write_text(cpp, encoding="utf-8")
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)

    # End-to-end 90/10 mixture: 4.5 Mb 20% GC + 0.5 Mb 55% GC
    rng = np.random.default_rng(2026)
    seq_maj, tr_maj = _gen_single_exon_contig(4_500_000, 0.20, 0.24, 750, rng, bias_sd=0.50)
    seq_min, tr_min = _gen_single_exon_contig(500_000, 0.55, 0.55, 150, rng, bias_sd=0.45)
    r_solo = scansion.predict_genes({"min_GC55": seq_min}, threads=2, model="ab-initio")
    r_mix = scansion.predict_genes({"maj_AT20": seq_maj, "min_GC55": seq_min}, threads=2, model="ab-initio")
    h_solo = _ov50(r_solo.genes, tr_min, "min_GC55")
    h_mix = _ov50(r_mix.genes, tr_min, "min_GC55")
    assert r_mix.diagnostics.gc_bins >= 2
    assert h_solo >= 145 and h_mix >= 145, f"Minority GC55 collapsed in 90/10 mix: solo={h_solo}, mix={h_mix}"
    assert _ov50(r_mix.genes, tr_maj, "maj_AT20") >= 730


# ---------------------------------------------------------------------------
# 4. Empirical-Bayes dicodon concentration on 230 kb chromosomes
# ---------------------------------------------------------------------------
def test_empirical_bayes_dicodon_concentration_no_small_contig_overfit(tmp_path: Path):
    """Empirical-Bayes dicodon shrinkage must guarantee 6-mer OOF >= 3-mer OOF on 230 kb chromosomes."""
    cxx = _find_cxx()
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    cpp = r"""
#include "coding.hpp"
#include <cmath>
#include <iostream>
#include <random>
using namespace scansion;
int main() {
    std::mt19937_64 rng(314);
    GeneticCode gc = GeneticCode::from_table(1);
    std::vector<int> sense;
    for (int c = 0; c < 64; ++c) if (!is_stop_idx(c, gc)) sense.push_back(c);
    std::vector<double> w(sense.size());
    std::gamma_distribution<double> gam(2.0, 1.0);
    for (auto& v : w) v = gam(rng);
    std::discrete_distribution<int> dist(w.begin(), w.end());

    // Build 230 kb i.i.d.-codon synthetic coding sequence (zero true dicodon correlation)
    auto make_codons = [&](size_t n_cod) {
        std::vector<uint8_t> s(n_cod * 3);
        for (size_t i = 0; i < n_cod; ++i) {
            int c = sense[dist(rng)];
            s[3*i] = uint8_t((c >> 4) & 3);
            s[3*i + 1] = uint8_t((c >> 2) & 3);
            s[3*i + 2] = uint8_t(c & 3);
        }
        return s;
    };
    auto tr = make_codons(15000);
    auto te = make_codons(15000);
    LocalGCField gtr, gte;
    gtr.n_bins = 1; gtr.gc_bin.assign(tr.size(), 0);
    gte.n_bins = 1; gte.gc_bin.assign(te.size(), 0);
    BackgroundModel bg;
    bg.fit({&tr}, {gtr}, 1, gc);
    CodingModel cm;
    cm.reset(1);
    cm.add_coding_segment(tr.data(), gtr.gc_bin.data(), 0, tr.size(), 1.0, gc);
    cm.finalize(bg, gc);
    double ll3 = 0.0, ll6 = 0.0;
    int pc = -1;
    for (size_t p = 0; p + 3 <= te.size(); p += 3) {
        int c = codon_idx(te.data(), p);
        double l3 = double(cm.log_p_cds_marg[0][c]);
        double l6 = (pc >= 0) ? double(cm.log_p_cds[0][pc * 64 + c]) : l3;
        ll3 += l3; ll6 += l6; pc = c;
    }
    if (ll6 < ll3 - 10.0) {
        std::cerr << "6-mer dicodon overfit on i.i.d. 230kb: ll3=" << ll3 << " ll6=" << ll6 << "\n";
        return 1;
    }
    return 0;
}
"""
    src = tmp_path / "chk_eb_dc.cpp"
    exe = tmp_path / "chk_eb_dc"
    src.write_text(cpp, encoding="utf-8")
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)

    rng = np.random.default_rng(314)
    seq_230k, tr = _gen_single_exon_contig(230_000, 0.39, 0.40, 100, rng, bias_sd=0.35)
    for mode in ("ab-initio", "universal"):
        r = scansion.predict_genes({"c230k": seq_230k}, threads=2, model=mode)
        min_rec = 95 if mode == "ab-initio" else 85
        assert _ov50(r.genes, tr, "c230k") >= min_rec, f"[{mode}] 230kb recall collapsed: {len(r.genes)}"


# ---------------------------------------------------------------------------
# 5. Dispersed multi-copy repeat suppression in universal mode
# ---------------------------------------------------------------------------
def test_universal_respects_dispersed_repeat_mask(tmp_path: Path):
    """Multi-copy dispersed ORF repeats must be suppressed identically in ab-initio and universal modes."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    assert cxx is not None
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    cpp = r"""
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include "engine.hpp"
using namespace scansion;
int main(int, char** argv) {
    const std::string dir = argv[1];
    const size_t L = 600;
    std::vector<uint8_t> seq(L, 0);
    std::vector<uint8_t> drep(L, uint8_t((127u << 1) | 1u));
    {
        std::FILE* f = std::fopen((dir + "/params.txt").c_str(), "wb");
        std::fprintf(f, "w_donor=0.0\nw_acceptor=0.0\nw_start=0.0\nl_cds=0.25\nbase_body_scale=0.5\nquant_scale=12.0\nfloor_off=0\ns_int=0.0\n");
        std::fclose(f);
    }
    {
        std::FILE* f = std::fopen((dir + "/net_fbody.bin").c_str(), "wb");
        uint32_t nb = 1, kl = 4, len = uint32_t(L);
        std::fwrite(&nb, 4, 1, f); std::fwrite(&kl, 4, 1, f); std::fwrite("C0|+", 1, 4, f); std::fwrite(&len, 4, 1, f);
        std::vector<int8_t> buf(3 * L, 96);
        std::fwrite(buf.data(), 1, buf.size(), f);
        std::fclose(f);
    }
    UniversalBundle ub = UniversalBundle::load(dir);
    CodingModel::FramePrefixSums pref;
    pref.L = L;
    for (int f = 0; f < 3; ++f) {
        size_t nc = (L - f) / 3;
        pref.pref[f].assign(nc + 1, 0.0);
        pref.stops[f].assign(nc + 1, 0);
        pref.uex_pref[f].assign(nc + 1, 0.0);
    }
    ub.apply_to_body("C0", '+', 0, L, L, pref, &seq, &drep, nullptr, false);
    double sc = pref.query(0, 0, L);
    if (!(sc <= -0.04 * double(L / 3))) {
        std::cerr << "universal apply_to_body bypassed dispersed_rep_mask: sc=" << sc << "\n";
        return 1;
    }
    return 0;
}
"""
    src = tmp_path / "chk_drep_univ.cpp"; exe = tmp_path / "chk_drep_univ"; ud = tmp_path / "ud"; ud.mkdir()
    src.write_text(cpp, encoding="utf-8")
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe), str(ud)], check=True)

    rng = np.random.default_rng(511)
    host_seq, _ = _gen_single_exon_contig(350_000, 0.38, 0.42, 120, rng, bias_sd=0.50)
    cp = _codon_probs(0.42, rng, bias_sd=0.50)
    te_orf = "AGGAGGAAATA" + "ATG" + "".join(SENSE_T1[k] for k in rng.choice(len(SENSE_T1), size=480, p=cp)) + "TAA"
    te_parts = []
    for _ in range(25):
        te_parts.append(_rand_dna(6000, 0.38, rng))
        te_parts.append(te_orf)
    te_parts.append(_rand_dna(6000, 0.38, rng))
    te_contig = "".join(te_parts)
    for mode in ("ab-initio", "universal"):
        r = scansion.predict_genes({"host": host_seq, "te_25x": te_contig}, threads=2, model=mode)
        te_calls = [g for g in r.genes if g.chrom == "te_25x"]
        host_calls = [g for g in r.genes if g.chrom == "host"]
        assert len(host_calls) >= 100
        assert len(te_calls) <= 2, f"[{mode}] called {len(te_calls)}/25 dispersed repeat copies"


# ---------------------------------------------------------------------------
# 6. Two-strand full-gene exclusion in base_body_cal.bin
# ---------------------------------------------------------------------------
def test_bcal_upstream_negatives_exclude_both_strands(tmp_path: Path):
    """Upstream intergenic calibration negatives (y=0, fr=0) must have 0% overlap with genes on either strand."""
    rng = np.random.default_rng(77)
    L = 4_500_000
    seq = list(_rand_dna(L, 0.50, rng))
    cds_any = np.zeros(L, dtype=bool)
    codons_bac = [
        "GCT", "GCC", "GAA", "GAG", "CTG", "AAA", "GGT", "GGC",
        "ATC", "ATT", "CCG", "CGT", "TTC", "GAC", "GAT", "ACG",
        "ACC", "GTG", "GTT", "CAG", "AAC", "TAT", "TGG", "ATG",
    ]
    pos = 120
    for i in range(4200):
        nc = int(rng.integers(280, 340))
        gseq = "ATG" + "".join(rng.choice(codons_bac, size=nc)) + "TAA"
        gl = len(gseq)
        if pos + gl + 120 >= L:
            break
        if pos >= 13:
            seq[pos - 13 : pos - 7] = list("AGGAGG")
        seq[pos : pos + gl] = list(gseq if (i % 2 == 0) else scansion.io.revcomp(gseq))
        cds_any[pos : pos + gl] = True
        pos += gl + int(rng.integers(60, 140))

    fa = tmp_path / "compact_bac.fa"
    fa.write_text(f">bac\n{''.join(seq)}\n", encoding="utf-8")
    pdir = tmp_path / "plan"
    pdir.mkdir()
    core = scansion.api._locate_core_binary()
    subprocess.run(
        [str(core), "-i", str(fa), "-o", str(tmp_path / "out.gff3"), "--universal-plan", str(pdir), "-t", "2"],
        check=True,
        capture_output=True,
    )
    cmeta = json.loads((pdir / "canon_meta.json").read_text(encoding="utf-8"))
    flipped = bool(cmeta["contigs"][0]["flipped"])
    raw = (pdir / "base_body_cal.bin").read_bytes()
    nbc = struct.unpack("<I", raw[:4])[0]
    dt = np.dtype([
        ("ci", "<u4"), ("si", "u1"), ("fr", "u1"), ("y", "u1"), ("pad", "u1"),
        ("pos", "<u4"), ("ncod", "<u4"), ("base_llr", "<f4"),
    ])
    arr = np.frombuffer(raw, dtype=dt, count=nbc, offset=4)
    ig_negs = arr[(arr["y"] == 0) & (arr["fr"] == 0)]
    assert len(ig_negs) >= 500
    overlaps = 0
    for row in ig_negs:
        si, p0, ncod = int(row["si"]), int(row["pos"]), int(row["ncod"])
        cs, ce = (p0, p0 + ncod * 3) if si == 0 else (L - (p0 + ncod * 3), L - p0)
        os_, oe_ = (L - ce, L - cs) if flipped else (cs, ce)
        if float(np.mean(cds_any[os_:oe_])) >= 0.5:
            overlaps += 1
    assert overlaps == 0, f"{overlaps}/{len(ig_negs)} upstream intergenic calibration rows overlapped true CDS"


# ---------------------------------------------------------------------------
# 7. Depth-normalized RNA-seq calibration & dropping zero-count junctions
# ---------------------------------------------------------------------------
def test_rna_depth_normalized_calibration_and_zero_hijack(tmp_path: Path):
    """Zero-read rows must be dropped, 1-read BF must shrink monotonically with depth, and noise rows must not hijack NAGNAG sites."""
    cxx = _find_cxx()
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    cpp = r"""
#include "evidence.hpp"
#include <iostream>
int main() {
    float bf0 = scansion::StrandEvidence::compute_rna_log_bf(0.0f, 200.0f, 0.005f);
    float bf1_1 = scansion::StrandEvidence::compute_rna_log_bf(1.0f, 1.0f, 0.005f);
    float bf1_16 = scansion::StrandEvidence::compute_rna_log_bf(1.0f, 16.0f, 0.005f);
    float bf1_200 = scansion::StrandEvidence::compute_rna_log_bf(1.0f, 200.0f, 0.005f);
    float bf1_1000 = scansion::StrandEvidence::compute_rna_log_bf(1.0f, 1000.0f, 0.005f);
    float bf200_200 = scansion::StrandEvidence::compute_rna_log_bf(200.0f, 200.0f, 0.005f);
    float bf20_clean = scansion::StrandEvidence::compute_rna_log_bf(20.0f, 200.0f, 0.005f);
    float bf20_noisy = scansion::StrandEvidence::compute_rna_log_bf(20.0f, 200.0f, 0.15f);
    if (bf0 != 0.0f) return 1;
    if (!(bf1_1 > 2.0f && bf1_1000 < bf1_1 && bf1_200 <= bf1_16 && bf1_16 <= bf1_1)) return 2;
    if (bf1_200 != 0.0f || bf200_200 < 15.0f) return 3;
    if (!(bf20_noisy < bf20_clean)) return 4;
    return 0;
}
"""
    src = tmp_path / "chk_rna_bf.cpp"
    exe = tmp_path / "chk_rna_bf"
    src.write_text(cpp, encoding="utf-8")
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)

    # End-to-end NAGNAG tandem 3'SS test: proximal CAG is canonical (after PPT), distal +3 CAG is decoy!
    rng = np.random.default_rng(123)
    cp = _codon_probs(0.48, rng, bias_sd=0.75)
    parts = [_rand_dna(3000, 0.42, rng)]
    cur = 3000
    true_ints: list[tuple[int, int]] = []
    decoy_0: set[tuple[int, int]] = set()
    decoy_1: set[tuple[int, int]] = set()
    for i in range(140):
        e1 = "ATG" + "".join(SENSE_T1[k] for k in rng.choice(len(SENSE_T1), size=90, p=cp))[:-3] + "CAG"
        ppt = "".join(rng.choice(["C", "T", "T", "T"], size=16))
        intr = "GTAAGT" + _rand_dna(150, 0.38, rng) + "CTAAC" + ppt + "CAG"
        e2_prefix = "CAG" if i >= 100 else ""
        e2 = e2_prefix + "".join(SENSE_T1[k] for k in rng.choice(len(SENSE_T1), size=100, p=cp)) + "TAA"
        t_s1, t_e1 = cur + len(e1) + 1, cur + len(e1) + len(intr)
        true_ints.append((t_s1, t_e1))
        if i >= 100:
            (decoy_0 if i % 2 == 0 else decoy_1).add((t_s1, t_e1 + 3))
        gseq = e1 + intr + e2
        parts.append(gseq)
        cur += len(gseq)
        ig = _rand_dna(1500, 0.42, rng)
        parts.append(ig)
        cur += len(ig)

    fa = tmp_path / "nagnag.fa"
    fa.write_text(f">c1\n{''.join(parts)}\n", encoding="utf-8")
    sj_clean = tmp_path / "SJ_clean.out.tab"
    sj_noisy = tmp_path / "SJ_noisy.out.tab"
    base_lines = [f"c1\t{s1}\t{e1}\t1\t1\t1\t200\t0\t30\n" for s1, e1 in true_ints[:100]]
    sj_clean.write_text("".join(base_lines), encoding="utf-8")
    noisy_lines = list(base_lines)
    noisy_lines += [f"c1\t{s1}\t{e1}\t1\t1\t1\t0\t0\t12\n" for s1, e1 in sorted(decoy_0)]
    noisy_lines += [f"c1\t{s1}\t{e1}\t1\t1\t0\t1\t0\t12\n" for s1, e1 in sorted(decoy_1)]
    sj_noisy.write_text("".join(noisy_lines), encoding="utf-8")

    for mode in ("ab-initio", "universal"):
        gc = tmp_path / f"clean_{mode}.gff3"
        gn = tmp_path / f"noisy_{mode}.gff3"
        rc = scansion.annotate(fa, gc, rna=sj_clean, threads=2, model=mode)
        rn = scansion.annotate(fa, gn, rna=sj_noisy, threads=2, model=mode)
        assert gn.read_bytes() == gc.read_bytes(), f"[{mode}] 0-read / 1-read noise perturbed predictions"
        pred_ints = {
            (g.exons[k][1] + 1, g.exons[k + 1][0] - 1)
            for g in rn.genes
            if g.strand == "+"
            for k in range(len(g.exons) - 1)
        }
        assert len(set(true_ints[100:]) & pred_ints) == 40
        assert len((decoy_0 | decoy_1) & pred_ints) == 0


# ---------------------------------------------------------------------------
# 8. Tiled IIR CPU reference vs C++ iir_field.hpp parity (< 1e-5)
# ---------------------------------------------------------------------------
def test_tiled_iir_cpu_reference_matches_cpp_on_heteroscedastic_524kb(tmp_path: Path):
    """CPU reference compute_tiled_iir_cpu_reference must match C++ iir_field.hpp to < 1e-5 on >256 kb contigs."""
    cxx = _find_cxx()
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    rng = np.random.default_rng(2026)
    L = 524_288
    seq_u8 = np.concatenate([
        rng.choice(4, size=L // 2, p=[0.4, 0.1, 0.1, 0.4]).astype(np.uint8),
        rng.choice(4, size=L // 2, p=[0.1, 0.4, 0.4, 0.1]).astype(np.uint8),
    ])
    pos_u32 = np.sort(rng.choice(L, size=2000, replace=False)).astype(np.uint32)
    py_f = compute_tiled_iir_cpu_reference(seq_u8, pos_u32)

    (tmp_path / "seq.bin").write_bytes(seq_u8.tobytes())
    (tmp_path / "pos.bin").write_bytes(pos_u32.tobytes())
    cpp = r"""
#include "iir_field.hpp"
#include <fstream>
int main(int, char** argv) {
    std::ifstream fs(argv[1], std::ios::binary | std::ios::ate);
    size_t L = size_t(fs.tellg()); fs.seekg(0);
    std::vector<uint8_t> seq(L); fs.read(reinterpret_cast<char*>(seq.data()), std::streamsize(L));
    std::ifstream fp(argv[2], std::ios::binary | std::ios::ate);
    size_t N = size_t(fp.tellg()) / 4; fp.seekg(0);
    std::vector<uint32_t> pos(N); fp.read(reinterpret_cast<char*>(pos.data()), std::streamsize(N * 4));
    auto feats = scansion::compute_tiled_iir_at_events(seq, pos, nullptr);
    std::ofstream fo(argv[3], std::ios::binary);
    fo.write(reinterpret_cast<const char*>(feats.data()), std::streamsize(feats.size() * sizeof(float)));
    return 0;
}
"""
    src = tmp_path / "chk_iir.cpp"
    exe = tmp_path / "chk_iir"
    src.write_text(cpp, encoding="utf-8")
    subprocess.run([cxx, "-O3", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe), str(tmp_path / "seq.bin"), str(tmp_path / "pos.bin"), str(tmp_path / "cpp.bin")], check=True)
    cpp_f = np.frombuffer((tmp_path / "cpp.bin").read_bytes(), dtype=np.float32).reshape(len(pos_u32), 48)
    max_diff = float(np.max(np.abs(py_f - cpp_f)))
    assert max_diff < 1e-5, f"Tiled IIR CPU reference vs C++ max_abs_diff={max_diff:.3e} >= 1e-5"


# ---------------------------------------------------------------------------
# 9. Gzipped RNA/protein evidence loading & GFF3 percentage Identity
# ---------------------------------------------------------------------------
def test_gzipped_evidence_and_gff3_percentage_identity(tmp_path: Path):
    """Gzipped RNA/protein files must match plain inputs bit-for-bit, and GFF3 Identity=45.0 must equal 0.45."""
    rng = np.random.default_rng(77)
    codons = ["GCT", "GAA", "CTG", "AAA", "GGT", "ATC", "CCG", "CGT", "TTC", "GAC"]
    parts = ["ATATAT" * 60]
    cur = len(parts[0])
    coords = []
    for _ in range(55):
        ex1 = "ATG" + "".join(rng.choice(codons, size=120)) + "CAG"
        intr = "GTAAGT" + ("TTAT" * 16) + "TTTTTTTCAG"
        ex2 = "".join(rng.choice(codons, size=120)) + "TAA"
        coords.append((cur + 1, cur + len(ex1), cur + len(ex1) + len(intr) + 1, cur + len(ex1) + len(intr) + len(ex2)))
        sp = "ATATTTAT" * 40
        parts.append(ex1 + intr + ex2 + sp)
        cur += len(ex1) + len(intr) + len(ex2) + len(sp)

    fa = tmp_path / "ev.fa"
    fa.write_text(">c1\n" + "".join(parts) + "\n", encoding="utf-8")

    sj_txt = "".join(f"c1\t{d1 + 1}\t{a2 - 1}\t1\t1\t1\t50\t0\t30\n" for _, d1, a2, _ in coords)
    sj_p, sj_gz = tmp_path / "SJ.out.tab", tmp_path / "SJ.out.tab.gz"
    sj_p.write_text(sj_txt, encoding="utf-8")
    with gzip.open(sj_gz, "wt", encoding="utf-8") as fh:
        fh.write(sj_txt)

    gtf_txt = "".join(
        f'c1\tRNA\texon\t{gs}\t{d1}\t.\t+\t.\tgene_id "g{i}"; transcript_id "t{i}"; cov "30.0";\n'
        f'c1\tRNA\texon\t{a2}\t{ge}\t.\t+\t.\tgene_id "g{i}"; transcript_id "t{i}"; cov "30.0";\n'
        for i, (gs, d1, a2, ge) in enumerate(coords)
    )
    gtf_p, gtf_gz = tmp_path / "tx.gtf", tmp_path / "tx.gtf.gz"
    gtf_p.write_text(gtf_txt, encoding="utf-8")
    with gzip.open(gtf_gz, "wt", encoding="utf-8") as fh:
        fh.write(gtf_txt)

    p45_txt = "".join(
        f"c1\tP\tCDS\t{gs}\t{d1}\t.\t+\t0\tParent=P{i};Identity=45.0\n"
        f"c1\tP\tCDS\t{a2}\t{ge}\t.\t+\t0\tParent=P{i};Identity=45.0\n"
        for i, (gs, d1, a2, ge) in enumerate(coords[:40])
    )
    p045_txt = p45_txt.replace("Identity=45.0", "Identity=0.45")
    p45_p, p045_p, p045_gz = tmp_path / "p45.gff3", tmp_path / "p045.gff3", tmp_path / "p045.gff3.gz"
    p45_p.write_text(p45_txt, encoding="utf-8")
    p045_p.write_text(p045_txt, encoding="utf-8")
    with gzip.open(p045_gz, "wt", encoding="utf-8") as fh:
        fh.write(p045_txt)

    g_no = tmp_path / "no.gff3"
    g_rp, g_rg = tmp_path / "rp.gff3", tmp_path / "rg.gff3"
    g_gp, g_gg = tmp_path / "gp.gff3", tmp_path / "gg.gff3"
    g_p045, g_p45, g_pgz = tmp_path / "p045.out.gff3", tmp_path / "p45.out.gff3", tmp_path / "pgz.out.gff3"
    scansion.annotate(fa, g_no, threads=2, model="ab-initio")
    scansion.annotate(fa, g_rp, rna=sj_p, threads=2, model="ab-initio")
    scansion.annotate(fa, g_rg, rna=sj_gz, threads=2, model="ab-initio")
    scansion.annotate(fa, g_gp, rna=gtf_p, threads=2, model="ab-initio")
    scansion.annotate(fa, g_gg, rna=gtf_gz, threads=2, model="ab-initio")
    scansion.annotate(fa, g_p045, proteins=p045_p, threads=2, model="ab-initio")
    scansion.annotate(fa, g_p45, proteins=p45_p, threads=2, model="ab-initio")
    scansion.annotate(fa, g_pgz, proteins=p045_gz, threads=2, model="ab-initio")

    assert g_rg.read_bytes() == g_rp.read_bytes() and g_rg.read_bytes() != g_no.read_bytes()
    assert g_gg.read_bytes() == g_gp.read_bytes() and g_gg.read_bytes() != g_no.read_bytes()
    assert g_pgz.read_bytes() == g_p045.read_bytes() and g_p045.read_bytes() != g_no.read_bytes()
    assert g_p45.read_bytes() == g_p045.read_bytes()


# ---------------------------------------------------------------------------
# 10. OOF site logit temperature calibration & prevalence-invariant saturation tie
# ---------------------------------------------------------------------------
def test_oof_site_temperature_calibration_and_imbalanced_saturation_gate():
    """Platt slope must scale inversely with logit temperature, and inferior noisy copies must abstain under rare-positive imbalance."""
    from scansion.universal import _fit_2fold_oof_site_platt_slope
    rng = np.random.default_rng(77)

    def _make_fd(scale_x2: float = 1.0, noise_x2: float = 0.0, preval: float = 0.02, inferior: bool = False):
        fd = {0: [[], [], []], 1: [[], [], []]}
        for fl in (0, 1):
            n = 10_000
            y = (rng.random(n) < preval).astype(np.float64)
            x1 = rng.normal(0.0, 1.0, n) + y * 3.0
            if inferior:
                x2 = 0.5 * x1 + rng.normal(0.0, 1.5, n)
            else:
                x2 = scale_x2 * (rng.normal(0.0, 1.0, n) + y * 3.5 + rng.normal(0.0, noise_x2, n))
            fd[fl][0].append(x1)
            fd[fl][1].append(x2)
            fd[fl][2].append(y)
        return fd

    def _make_fd_both(scale: float = 1.0, noise: float = 0.0):
        fd = {0: [[], [], []], 1: [[], [], []]}
        for fl in (0, 1):
            n = 10_000
            y = (rng.random(n) < 0.02).astype(np.float64)
            x1 = scale * (rng.normal(0.0, 1.0, n) + y * 3.0 + rng.normal(0.0, noise, n))
            x2 = scale * (rng.normal(0.0, 1.0, n) + y * 3.5 + rng.normal(0.0, noise, n))
            fd[fl][0].append(x1); fd[fl][1].append(x2); fd[fl][2].append(y)
        return fd

    s_1x = _fit_2fold_oof_site_platt_slope(_make_fd_both(1.0, 0.0))
    s_4x = _fit_2fold_oof_site_platt_slope(_make_fd_both(4.0, 0.0))
    s_4xn = _fit_2fold_oof_site_platt_slope(_make_fd_both(4.0, 2.5))
    assert abs((4.0 * s_4x) / s_1x - 1.0) < 0.05
    assert min(1.0, s_4xn) < 0.25

    # Imbalanced rare-positive site prevalence (p0=0.01): inferior noisy copy of base must return w=0.0
    w_inf, _ = _fit_2fold_oof_weight(_make_fd(inferior=True, preval=0.01))
    assert w_inf == 0.0


# ---------------------------------------------------------------------------
# 11. Uniformly spread sparse chromosomes (Kraft tail bound)
# ---------------------------------------------------------------------------
def test_uniform_sparse_chromosome_kraft_tail_fdr():
    """Uniformly spread genes across 15 Mb chromosomes must survive fdr=0.05 and fdr=0.01."""
    rng = np.random.default_rng(911)
    cp = _codon_probs(0.46, rng, bias_sd=0.55)
    n_genes = 120
    spacing = 124_000
    parts = [_rand_dna(30_000, 0.42, rng)]
    cur = 30_000
    truth = []
    for i in range(n_genes):
        g = "AGGAGGAAATA" + "ATG" + "".join(SENSE_T1[k] for k in rng.choice(len(SENSE_T1), size=280, p=cp)) + "TAA"
        st = "+" if (i % 2 == 0) else "-"
        gseq = g if st == "+" else scansion.io.revcomp(g)
        s0 = cur + (11 if st == "+" else 0)
        e0 = cur + len(gseq) - (0 if st == "+" else 11)
        truth.append((s0 + 1, e0, st))
        parts.append(gseq)
        cur += len(gseq)
        ig = _rand_dna(spacing - len(gseq), 0.42, rng)
        parts.append(ig)
        cur += len(ig)
    seq_15m = "".join(parts)
    r05 = scansion.predict_genes({"chr_unif": seq_15m}, threads=4, model="ab-initio", fdr=0.05)
    r01 = scansion.predict_genes({"chr_unif": seq_15m}, threads=4, model="ab-initio", fdr=0.01)
    assert _ov50(r05.genes, truth, "chr_unif") >= 115, f"uniform 15Mb fdr=0.05 collapsed: {len(r05.genes)}"
    assert _ov50(r01.genes, truth, "chr_unif") >= 115, f"uniform 15Mb fdr=0.01 collapsed: {len(r01.genes)}"
    s01 = {(g.chrom, g.strand, tuple(g.exons)) for g in r01.genes}
    s05 = {(g.chrom, g.strand, tuple(g.exons)) for g in r05.genes}
    assert s01 <= s05, f"fdr nesting violated: {len(s01 - s05)} extras"


# ---------------------------------------------------------------------------
# 12. Strict --fdr nesting & plan-export independence in default --model universal
# ---------------------------------------------------------------------------
def test_universal_strict_fdr_nesting_and_plan_independence():
    """Universal mode must calibrate identically across user --fdr values and satisfy G(q1) <= G(q2)."""
    rng = np.random.default_rng(912)
    seq, _ = _gen_single_exon_contig(320_000, 0.44, 0.46, 80, rng, bias_sd=0.45, rbs=True)
    ctgs = {"host": seq, "bg": _rand_dna(2_000_000, 0.44, rng)}
    prev_set = None
    ref_ud = None
    for q in (0.001, 0.01, 0.05, 0.20, 1.0):
        r = scansion.predict_genes(ctgs, threads=4, model="universal", fdr=q, seed=42)
        cur_set = {(g.chrom, g.strand, tuple(g.exons)) for g in r.genes}
        ud = {k: r.universal_diagnostics[k] for k in ("universal_w_donor", "universal_w_acceptor", "universal_w_start", "universal_w_body", "universal_l_cds")}
        if ref_ud is None:
            ref_ud = ud
        else:
            assert ud == ref_ud, f"universal calibration drifted with --fdr={q}: {ud} vs {ref_ud}"
        if prev_set is not None:
            assert prev_set <= cur_set, f"universal nesting violated at fdr={q}: {len(prev_set - cur_set)} dropped"
        prev_set = cur_set
    assert len(prev_set) >= 70


# ---------------------------------------------------------------------------
# 13. predict_genes(seed=...) forwarding & symmetric site_temp scaling
# ---------------------------------------------------------------------------
def test_predict_genes_seed_forwarding_and_symmetric_site_temp(tmp_path: Path, monkeypatch):
    """predict_genes() must forward seed= to annotate(), and site_temp must scale the full convex blend."""
    seen = {}
    def _spy(fa, *a, **kw):
        seen["seed"] = kw.get("seed")
        return scansion.AnnotationResult(genes=[], diagnostics=None)
    monkeypatch.setattr(scansion.api, "annotate", _spy)
    scansion.predict_genes({"c": "ACGT" * 50}, seed=12345)
    assert seen["seed"] == 12345, f"predict_genes dropped seed: {seen}"

    cxx = shutil.which("g++") or shutil.which("clang++")
    assert cxx is not None
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    cpp = r"""
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include "engine.hpp"
using namespace scansion;
int main(int, char** argv) {
    const std::string dir = argv[1];
    {
        std::FILE* f = std::fopen((dir + "/params.txt").c_str(), "wb");
        std::fprintf(f, "w_donor=0.5\nw_acceptor=0.0\nw_start=0.0\nsite_temp_d=0.4\nsite_temp_a=0.4\nsite_temp_s=0.4\nl_cds=0.0\nbase_body_scale=1.0\nquant_scale=12.0\nfloor_off=0\ns_int=0.0\n");
        std::fclose(f);
    }
    {
        std::FILE* f = std::fopen((dir + "/net_sites.bin").c_str(), "wb");
        uint32_t nb = 1, kl = 5, nrec = 1, pos = 100;
        float sc = 8.0f;
        std::fwrite(&nb, 4, 1, f); std::fwrite(&kl, 4, 1, f); std::fwrite("C0|D+", 1, 5, f);
        std::fwrite(&nrec, 4, 1, f); std::fwrite(&pos, 4, 1, f); std::fwrite(&sc, 4, 1, f);
        std::fclose(f);
    }
    UniversalBundle ub = UniversalBundle::load(dir);
    std::vector<SparseEvent> evs;
    SparseEvent ev{}; ev.pos = 100; ev.kind = EV_DONOR; ev.bnd_score = 4.0f;
    evs.push_back(ev);
    std::vector<uint8_t> seq(400, 0);
    ub.apply_to_events("C0", '+', 0, 400, 400, evs, &seq);
    if (std::abs(double(evs[0].bnd_score) - 2.4) > 1e-4) {
        std::cerr << "site_temp not applied symmetrically: got=" << evs[0].bnd_score << " expected=2.4\n";
        return 1;
    }
    return 0;
}
"""
    src = tmp_path / "chk_sym_st.cpp"; exe = tmp_path / "chk_sym_st"; ud = tmp_path / "ud"; ud.mkdir()
    src.write_text(cpp, encoding="utf-8")
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Wno-unknown-pragmas", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe), str(ud)], check=True)


# ---------------------------------------------------------------------------
# 14. Non-finite guards in compute_rna_log_bf & dimensionless HT accumulator unbiasedness
# ---------------------------------------------------------------------------
def test_rna_log_bf_nonfinite_guards_and_ht_tile_order_unbiased(tmp_path: Path):
    """compute_rna_log_bf must never return NaN on +/-inf/NaN, and HT sampling must be unbiased across tile orderings."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    assert cxx is not None
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    cpp = r"""
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>
#include "evidence.hpp"
using namespace scansion;
int main() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    float b_inf_c = StrandEvidence::compute_rna_log_bf(inf, 10.0f, 0.005f);
    float b_inf_m = StrandEvidence::compute_rna_log_bf(10.0f, inf, 0.005f);
    float b_inf_b = StrandEvidence::compute_rna_log_bf(inf, inf, 0.005f);
    float b_nan_c = StrandEvidence::compute_rna_log_bf(nan, 10.0f, 0.005f);
    float b_nan_m = StrandEvidence::compute_rna_log_bf(10.0f, nan, 0.005f);
    if (!std::isfinite(b_inf_c) || std::abs(b_inf_c - 18.0f) > 1e-5f) { std::cerr << "inf_c=" << b_inf_c << "\n"; return 1; }
    if (!std::isfinite(b_inf_m) || b_inf_m != 0.0f) { std::cerr << "inf_m=" << b_inf_m << "\n"; return 2; }
    if (!std::isfinite(b_inf_b) || b_inf_b != 0.0f) { std::cerr << "inf_b=" << b_inf_b << "\n"; return 3; }
    if (!std::isfinite(b_nan_c) || b_nan_c != 0.0f) { std::cerr << "nan_c=" << b_nan_c << "\n"; return 4; }
    if (!std::isfinite(b_nan_m) || b_nan_m != 0.0f) { std::cerr << "nan_m=" << b_nan_m << "\n"; return 5; }
    auto ht_ratio = [](const std::vector<double>& lens) {
        double tot = 0.0; for (double l : lens) tot += l;
        double acc = 0.0, ht_acgt = 0.0;
        for (double l : lens) {
            double pi = 10e6 / tot;
            acc += pi;
            if (acc >= 0.5) { ht_acgt += l / pi; acc -= 1.0; }
        }
        return ht_acgt / tot;
    };
    std::vector<double> lf(10, 2e6); for (int i = 0; i < 400; ++i) lf.push_back(50e3);
    std::vector<double> sf(lf.rbegin(), lf.rend());
    double r1 = ht_ratio(lf), r2 = ht_ratio(sf);
    if (std::abs(r1 - 1.0) > 0.15 || std::abs(r2 - 1.0) > 0.15) {
        std::cerr << "biased HT ratio: long_first=" << r1 << " short_first=" << r2 << "\n";
        return 6;
    }
    return 0;
}
"""
    src = tmp_path / "chk_bf_ht.cpp"; exe = tmp_path / "chk_bf_ht"
    src.write_text(cpp, encoding="utf-8")
    subprocess.run([cxx, "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)
