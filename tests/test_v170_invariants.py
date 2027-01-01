"""Permanent contract, adversarial-null, and exactness tests for SCANSION v1.7.0."""
from __future__ import annotations

from collections import Counter
import json
import shutil
import struct
import subprocess
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

from scansion import annotate
from scansion.universal import OH_LUT, _load_bundled_model


def _rc(s: str) -> str:
    return s.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def _make_multi_contig_spliced(seed: int = 20261221) -> list[tuple[str, str]]:
    rng = np.random.default_rng(seed)
    codons = [
        "GCT", "GAA", "CTG", "AAA", "GGT", "TCC", "CAG", "ATC", "TTC", "GAC",
        "CCG", "GTG", "TAC", "AAC", "CGT", "ACC", "GCG", "GAT", "CTC", "AAG",
    ]
    bases = np.array(list("ACGT"))
    contigs = []
    for ci, n_genes in enumerate((26, 22)):
        parts = ["".join(rng.choice(bases, size=500 + ci * 137))]
        for gi in range(n_genes):
            ex1 = "GCCACCATG" + "".join(rng.choice(codons, size=120 + int(rng.integers(0, 35))))
            mid = "".join(rng.choice(bases, size=40))
            intron = "GTAAGT" + mid + "CTAAC" + "TTTTTTTTCCTTT" + "CAG"
            ex2 = "".join(rng.choice(codons, size=140 + int(rng.integers(0, 35)))) + "TAA"
            gene = ex1 + intron + ex2
            if gi % 2 == 1:
                gene = _rc(gene)
            parts.append(gene + "".join(rng.choice(bases, size=420 + int(rng.integers(0, 150)))))
        contigs.append((f"ctg_{ci}", "".join(parts)))
    return contigs




def _make_intron_stub(mode: str, seed: int = 0):
    import subprocess, tempfile
    from scansion.api import _locate_core_binary
    from scansion.universal import _score_raw_call_via_hook
    mp, _ = _load_bundled_model(None, prefer_gpu_fp16=False)
    cb = _locate_core_binary()
    rng = np.random.default_rng(seed)

    def _sc(x: np.ndarray, _off: int) -> np.ndarray:
        L = len(x)
        lg = np.full((7, L), -3.0, dtype=np.float32)
        lg[3, :] = 0.0
        lg[4:, :] = -8.0
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            dfa = td / "d.fa"
            dfa.write_text(">d\n" + ("ACGT" * 60) + "\n")
            proc = subprocess.Popen(
                [str(cb), "-i", str(dfa), "-o", str(td / "o.gff3"), "--diag", str(td / "d.json"),
                 "-t", "2", "--universal-hook", str(td), "--neural-model", str(mp)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                assert proc.stdout is not None and proc.stdin is not None
                for ln in proc.stdout:
                    if ln.strip() == "UNIVERSAL_PLAN_READY":
                        break
                ((bf0, bf1, bf2, ib0), sites) = _score_raw_call_via_hook(proc, td, [x], [[(0, L)]], True)[0]
                proc.communicate(input="ABSTAIN\n", timeout=10)
            finally:
                if proc.poll() is None:
                    proc.kill()
        lg[0, :] = bf0.astype(np.float32) / 8.0
        lg[1, :] = bf1.astype(np.float32) / 8.0
        lg[2, :] = bf2.astype(np.float32) / 8.0
        if ib0 is not None:
            lg[3, :] = ib0.astype(np.float32) / 8.0
        for ch_i, kc in ((4, "D"), (5, "A"), (6, "S")):
            pa, sa = sites[kc]
            if len(pa) > 0:
                lg[ch_i, pa] = sa
        if mode == "zero":
            lg[3, :] = 0.0
        elif mode == "const_plus5":
            lg[3, :] = 5.0
        elif mode == "cds_leak":
            cds_m = (np.max(lg[0:3], axis=0) > 0.0)
            int_m = (~cds_m) & (lg[3, :] > 0.5)
            lg[3, :] = np.where(cds_m, 5.0, np.where(int_m, 3.0, 0.0)).astype(np.float32)
        elif mode == "junk50k":
            ib = np.empty(L, dtype=np.float32)
            for p0 in range(0, L, 50000):
                ib[p0 : p0 + 50000] = float(rng.normal(0.0, 2.0))
            lg[3, :] = ib
        return lg

    return _sc


def test_ngap_constant_cds_leak_and_piecewise_junk_abstain_intron_channel(tmp_path: Path):
    ctgs = _make_multi_contig_spliced(20261231)
    ngap_ctgs = []
    for k, seq in ctgs:
        parts = seq.split("GTAAGT")
        buf = [parts[0]]
        for idx_p, p in enumerate(parts[1:]):
            if idx_p % 2 == 0 and len(p) > 40:
                buf.append("GTAAGT" + p[:15] + ("N" * 25) + p[15:])
            else:
                buf.append("GTAAGT" + p)
        ngap_ctgs.append((k, "".join(buf)))
    fa = tmp_path / "ngap.fa"
    fa.write_text("".join(f">{k}\n{v}\n" for k, v in ngap_ctgs))

    r_off = annotate(fa, tmp_path / "off.gff3", threads=2, _scorer_override=_make_intron_stub("zero"))
    g_off = {(g.chrom, g.strand, tuple(g.exons)) for g in r_off.genes}
    assert len(g_off) >= 15

    r_ng = annotate(fa, tmp_path / "ng5.gff3", threads=2, _scorer_override=_make_intron_stub("const_plus5"))
    g_ng = {(g.chrom, g.strand, tuple(g.exons)) for g in r_ng.genes}
    assert r_ng.universal_diagnostics["universal_s_int"] == 0.0
    assert g_ng == g_off

    r_cl = annotate(fa, tmp_path / "cds_leak.gff3", threads=2, _scorer_override=_make_intron_stub("cds_leak", 42))
    g_cl = {(g.chrom, g.strand, tuple(g.exons)) for g in r_cl.genes}
    assert r_cl.universal_diagnostics["universal_s_int"] == 0.0
    assert g_cl == g_off

    for sd in range(5):
        rj = annotate(fa, tmp_path / f"j{sd}.gff3", threads=2, _scorer_override=_make_intron_stub("junk50k", 100 + sd))
        assert rj.universal_diagnostics["universal_s_int"] == 0.0


def test_unspliced_genome_writes_zero_byte_ibody(tmp_path: Path):
    rng = np.random.default_rng(77)
    codons = ["CTG","GCG","CCG","CAG","GAA","GAT","ACC","ATC","GGC","AAA","TTC","GTG","TGG","CAT"]
    ig_b = list("ATATATATATATCG")
    parts = []
    for i in range(60):
        g = "AGGAGGAAAAAATG" + "".join(rng.choice(codons, size=320).tolist()) + "TAA"
        parts.append(g if (i % 2 == 0) else _rc(g))
        parts.append("".join(rng.choice(ig_b, size=180).tolist()))
    fa = tmp_path / "prok.fa"
    fa.write_text(f">p0\n{''.join(parts)}\n")
    res = annotate(fa, tmp_path / "prok.gff3", threads=2)
    assert len(res.genes) >= 20
    assert res.universal_diagnostics.get("universal_ibody_written") is False
    assert res.universal_diagnostics.get("universal_s_int") == 0.0


def test_fragmented_all_n_contig_padding_zero_diffs_and_asymmetric_single_contig_folds(tmp_path: Path):
    ctgs = _make_multi_contig_spliced(20261233)
    fa0 = tmp_path / "frag.fa"
    fa1 = tmp_path / "frag_100kn.fa"
    txt = "".join(f">{k}\n{v}\n" for k, v in ctgs)
    fa0.write_text(txt)
    fa1.write_text(txt + ">ALL_N_100KB\n" + ("N" * 100_000) + "\n")
    r0 = annotate(fa0, tmp_path / "f0.gff3", threads=2)
    r1 = annotate(fa1, tmp_path / "f1.gff3", threads=2)
    s0 = {(g.chrom, g.strand, tuple(g.exons)) for g in r0.genes}
    s1 = {(g.chrom, g.strand, tuple(g.exons)) for g in r1.genes}
    assert len(s0) >= 15 and s0 == s1

    seq_body = "".join(v for _, v in ctgs)
    asym = seq_body + ("N" * (2 * len(seq_body)))
    fa_a = tmp_path / "asym.fa"
    fa_r = tmp_path / "asym_rc.fa"
    fa_a.write_text(f">chrY_like\n{asym}\n")
    fa_r.write_text(f">chrY_like\n{_rc(asym)}\n")
    ra = annotate(fa_a, tmp_path / "a.gff3", threads=2)
    rr = annotate(fa_r, tmp_path / "r.gff3", threads=2)
    assert ra.universal_diagnostics["universal_w_body"] > 0.0
    L = len(asym)
    sa = {(g.strand, tuple(g.exons)) for g in ra.genes}
    sr = {("-" if g.strand == "+" else "+", tuple((L - e + 1, L - s + 1) for s, e in reversed(g.exons))) for g in rr.genes}
    assert sa == sr


def test_thread_determinism_1t_vs_4t_vs_8t_v2_int8(tmp_path: Path):
    ctgs = _make_multi_contig_spliced(20261235)
    fa = tmp_path / "det.fa"
    fa.write_text("".join(f">{k}\n{v}\n" for k, v in ctgs))
    r1 = annotate(fa, tmp_path / "t1.gff3", threads=1)
    r4 = annotate(fa, tmp_path / "t4.gff3", threads=4)
    r8 = annotate(fa, tmp_path / "t8.gff3", threads=8)
    s1 = {(g.chrom, g.strand, tuple(g.exons)) for g in r1.genes}
    s4 = {(g.chrom, g.strand, tuple(g.exons)) for g in r4.genes}
    s8 = {(g.chrom, g.strand, tuple(g.exons)) for g in r8.genes}
    assert len(s1) >= 15 and s1 == s4 == s8


def test_fb_mea_exact_logz_fwd_eq_bwd_and_pure_uex_pref(tmp_path: Path):
    core_dir = Path(__file__).resolve().parents[1] / "src/scansion/_core"
    if not (core_dir / "fb_mea.hpp").is_file():
        pytest.skip("C++ core headers unavailable in installed wheel test")
    cxx = shutil.which("g++") or shutil.which("x86_64-conda-linux-gnu-g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")
    drv = tmp_path / "check_logz.cpp"
    drv.write_text(r"""
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "engine.hpp"
using namespace scansion;
int main() {
    std::mt19937_64 rng(20261231);
    std::string seq;
    const char* cods[] = {"GCT","GCC","GCA","GCG","GAT","GAC","GAA","GAG","GGT","GGC","ATG","CTG","AAG","CAG"};
    for (int g = 0; g < 6; ++g) {
        for (int i = 0; i < 300; ++i) seq.push_back("ACGT"[rng() % 4]);
        seq += "ATG";
        for (int i = 0; i < 45; ++i) seq += cods[rng() % 14];
        seq += "GTAAGT";
        for (int i = 0; i < 90; ++i) seq.push_back("AT"[rng() % 2]);
        seq += "TTTCAG";
        for (int i = 0; i < 55; ++i) seq += cods[rng() % 14];
        seq += "TAA";
    }
    for (int i = 0; i < 300; ++i) seq.push_back("ACGT"[rng() % 4]);
    std::vector<uint8_t> enc(seq.size());
    for (size_t i = 0; i < seq.size(); ++i) enc[i] = encode_base(seq[i]);
    const size_t L = enc.size();
    LocalGCField gc; gc.n_bins = 1; gc.gc_bin.assign(L, 0);
    GeneticCode gcode = GeneticCode::from_table(1);
    BackgroundModel bg; bg.fit({&enc}, {gc}, 1, gcode);
    std::vector<float> tan(L, 0.0f);
    CodingModel cm; cm.reset(1);
    cm.finalize(bg, gcode);
    BoundarySuite bnd;
    IntronModel im; im.enabled = true;
    SOEIntronKernel kn; kn.init(im);
    StrandEvidence ev;
    std::vector<int8_t> ib(L);
    for (size_t i = 0; i < L; ++i) ib[i] = int8_t((int(rng() % 121) - 60));
    double base_cod = 0.0;
    for (double s_int : {0.0, 0.002, 0.02, 0.1}) {
        auto pref = cm.build_prefix_sums(enc, gc, bg, tan, nullptr, nullptr, gcode, 1.0);
        auto events = extract_sparse_events(enc, bnd, ev, true, false, true, gcode);
        std::vector<double> ipref(L + 1, 0.0);
        if (s_int > 0.0) {
            double acc = 0.0;
            for (size_t p = 0; p < L; ++p) { acc += s_int * (double(ib[p]) / 8.0); ipref[p + 1] = acc; }
            for (int f = 0; f < 3; ++f) {
                pref.uex_pref[f].assign(pref.pref[f].size(), 0.0);
                size_t nc = (L >= size_t(f) + 3) ? (L - size_t(f)) / 3 : 0;
                double eacc = 0.0;
                for (size_t k = 0; k < nc && (k + 1) < pref.pref[f].size(); ++k) {
                    size_t lp = size_t(f) + 3 * k;
                    for (int j = 0; j < 3; ++j) {
                        double lv = double(ib[lp + j]) / 8.0;
                        eacc += s_int * std::log1p(std::exp(lv));
                    }
                    pref.pref[f][k + 1] += eacc;
                    pref.uex_pref[f][k + 1] = eacc;
                }
            }
            for (auto& e : events) {
                if (e.kind == EV_STOP && size_t(e.pos) + 2 < L) {
                    double su = 0.0;
                    for (int j = 0; j < 3; ++j) su += s_int * std::log1p(std::exp(double(ib[e.pos + j]) / 8.0));
                    e.bnd_score = float(double(e.bnd_score) + su);
                }
            }
        }
        double lzf = 0.0, lzb = 0.0;
        auto res = decode_strand_fb_mea("c0", '+', enc, pref, im, ev, events, false, false, gcode,
                                        gc.gc_bin.data(), &bg.neg_log_p0_ag, &kn, &lzf, &lzb, false,
                                        s_int > 0.0 ? ipref.data() : nullptr);
        double err = std::fabs(lzf - lzb);
        if (!std::isfinite(lzf) || !std::isfinite(lzb) || err > 1e-5) {
            std::fprintf(stderr, "FAIL logZ s_int=%.4f lzf=%.9f lzb=%.9f err=%.3e\n", s_int, lzf, lzb, err);
            return 2;
        }
        double q_pure = pref.query_pure_coding(0, 300, 900);
        if (s_int == 0.0) base_cod = q_pure;
        else if (std::fabs(q_pure - base_cod) > 1e-9) {
            std::fprintf(stderr, "FAIL uex_pref pure coding drift=%.3e\n", std::fabs(q_pure - base_cod));
            return 3;
        }
        (void)res;
    }
    return 0;
}
""")
    exe = tmp_path / "check_logz"
    subprocess.run([cxx, "-O2", "-std=c++20", "-I", str(core_dir), str(drv), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_single_gene_per_contig_fragmented_wbody_nonzero(tmp_path: Path):
    """Strictly 1-gene-per-contig assembly must split folds via contig parity (ci & 1) and keep w_body > 0."""
    rng = np.random.default_rng(20261239)
    codons = [
        "GCT", "GAA", "CTG", "AAA", "GGT", "TCC", "CAG", "ATC", "TTC", "GAC",
        "CCG", "GTG", "TAC", "AAC", "CGT", "ACC", "GCG", "GAT", "CTC", "AAG",
    ]
    bases = np.array(list("ACGT"))
    frags = []
    for gi in range(50):
        fl1 = "".join(rng.choice(bases, size=700))
        gene = "GCCACCATG" + "".join(rng.choice(codons, size=240)) + "TAA"
        if gi % 2 == 1:
            gene = _rc(gene)
        fl2 = "".join(rng.choice(bases, size=700))
        frags.append((f"fr_{gi}", fl1 + gene + fl2))
    fa = tmp_path / "one_gene_frags.fa"
    fa.write_text("".join(f">{k}\n{v}\n" for k, v in frags))
    res = annotate(fa, tmp_path / "fr.gff3", threads=4)
    per_ctg = Counter(g.chrom for g in res.genes)
    assert len(res.genes) >= 30
    assert max(per_ctg.values()) == 1, f"Expected strictly <=1 gene per contig, got {Counter(per_ctg.values())}"
    assert res.universal_diagnostics["universal_w_body"] > 0.0


def test_universal_hook_matches_universal_apply_byte_for_byte_with_low_coding_decoys(tmp_path: Path, monkeypatch):
    """--universal-hook must match --universal-apply byte-for-byte, and neither Stage-3 decoy loop may filter coding_nats < 4.0."""
    import scansion.universal as U
    from scansion.api import _locate_core_binary
    ctgs = _make_multi_contig_spliced(20261249)
    fa = tmp_path / "g.fa"
    fa.write_text("".join(f">{k}\n{v}\n" for k, v in ctgs))
    cb = _locate_core_binary()

    # 1. Real ONNX pipeline: --universal-hook == --universal-apply byte-for-byte
    kept_ud = tmp_path / "kept_udir"
    kept_ud.mkdir()

    class _KeepDir:
        def __init__(self, *args, **kwargs):
            self.name = str(kept_ud)
        def __enter__(self):
            return self.name
        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(U.tempfile, "TemporaryDirectory", _KeepDir)
    g_hook = tmp_path / "hook.gff3"; d_hook = tmp_path / "hook.json"
    u = U.run_universal_pipeline(
        cb, fa, g_hook, d_hook,
        [str(cb), "-i", str(fa), "-o", str(g_hook), "--diag", str(d_hook), "-t", "4"],
        4,
    )
    assert not u.get("universal_abstained", True)
    assert (kept_ud / "net_fbody.bin").is_file()
    g_apply = tmp_path / "apply.gff3"; d_apply = tmp_path / "apply.json"
    subprocess.run(
        [str(cb), "-i", str(fa), "-o", str(g_apply), "--diag", str(d_apply), "-t", "4",
         "--universal-apply", str(kept_ud)],
        check=True,
    )
    assert g_hook.read_text() == g_apply.read_text()

    # 2. Direct black-box Stage-3 low-coding decoy harness: inject pure start-site boost (+30.0) on decoys with l_cds=0.0
    #    so Stage-3 decoys decode with coding_nats < 4.0. Restoring a coding_nats >= 4.0 filter in EITHER or BOTH decoy loops fails!
    dec_ud = tmp_path / "low_cod_ud"
    dec_ud.mkdir()
    gh2, dh2 = tmp_path / "hk2.gff3", tmp_path / "hk2.json"
    ga2, da2 = tmp_path / "ap2.gff3", tmp_path / "ap2.json"
    proc = subprocess.Popen(
        [str(cb), "-i", str(fa), "-o", str(gh2), "--diag", str(dh2), "-t", "2", "--universal-hook", str(dec_ud)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert proc.stdout is not None and proc.stdin is not None
    ready = any("UNIVERSAL_PLAN_READY" in line for line in proc.stdout)
    assert ready, "scansion-core --universal-hook did not emit UNIVERSAL_PLAN_READY"
    meta = json.loads((dec_ud / "canon_meta.json").read_text())
    recs: list[tuple[str, str]] = []
    hdr, parts = None, []
    for ln in (dec_ud / "decoy_slices.fa").read_text().splitlines():
        if ln.startswith(">"):
            if hdr is not None:
                recs.append((hdr, "".join(parts)))
            hdr = ln[1:].split()[0]; parts = []
        else:
            parts.append(ln.strip().upper())
    if hdr is not None:
        recs.append((hdr, "".join(parts)))
    dt_rec = np.dtype([("pos", "<u4"), ("sc", "<f4")])
    empty = np.empty(0, dtype=dt_rec)
    site_tracks = []
    for cm in meta["contigs"]:
        ci = int(cm["ci"])
        for kc in ("D", "A", "S"):
            for st_ch in ("+", "-"):
                site_tracks.append((f"C{ci}|{kc}{st_ch}", empty))
    for did, seq in recs:
        for st_ch, s in (("+", seq), ("-", _rc(seq))):
            site_tracks.append((f"{did}|D{st_ch}", empty))
            site_tracks.append((f"{did}|A{st_ch}", empty))
            arr = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
            pos = np.flatnonzero((arr[:-2] == ord("A")) & (arr[1:-1] == ord("T")) & (arr[2:] == ord("G"))).astype(np.uint32)
            rec = np.empty(len(pos), dtype=dt_rec)
            rec["pos"] = pos
            rec["sc"] = 30.0
            site_tracks.append((f"{did}|S{st_ch}", rec))
    with open(dec_ud / "net_sites.bin", "wb") as f:
        f.write(struct.pack("<I", len(site_tracks)))
        for key, rec in site_tracks:
            kb = key.encode("ascii")
            f.write(struct.pack("<I", len(kb))); f.write(kb)
            f.write(struct.pack("<I", len(rec)))
            if len(rec) > 0:
                f.write(memoryview(rec))
    with open(dec_ud / "net_fbody.bin", "wb") as f:
        f.write(struct.pack("<I", 0))
    (dec_ud / "params.txt").write_text(
        "w_donor=0.0\nw_acceptor=0.0\nw_start=1.0\nl_cds=0.0\nbase_body_scale=1.0\nquant_scale=8.0\nfloor_off=1\ns_int=0.0\n",
        encoding="utf-8",
    )
    proc.stdin.write("APPLY\n"); proc.stdin.flush(); proc.stdin.close()
    assert proc.wait() == 0
    subprocess.run(
        [str(cb), "-i", str(fa), "-o", str(ga2), "--diag", str(da2), "-t", "2", "--universal-apply", str(dec_ud)],
        check=True,
    )
    dh2_j = json.loads(dh2.read_text())
    da2_j = json.loads(da2.read_text())
    assert dh2_j["n_genes_decoy"] >= 1, "Fixture must emit >=1 low-coding decoy gene (coding_nats < 4.0)"
    assert dh2_j["n_genes_decoy"] == da2_j["n_genes_decoy"]
    assert gh2.read_text() == ga2.read_text()


def test_smooth_ar1_noise_zero_leakage_across_20_seeds(tmp_path: Path):
    """Contiguous spatial-median OOF + BIC-gated w_body & s_int must reject smooth AR(1) noise (corr=5000bp, 20 seeds: 0/20)."""
    from scansion.api import _locate_core_binary
    from scansion.universal import run_universal_pipeline
    ctgs = _make_multi_contig_spliced(20261253)
    fa = tmp_path / "g.fa"
    fa.write_text("".join(f">{k}\n{v}\n" for k, v in ctgs))
    cb = _locate_core_binary()
    rho = float(np.exp(-1.0 / 5000.0))
    sig = float(np.sqrt(1.0 - rho * rho))
    leaks_body = leaks_int = 0
    for sd in range(20):
        rng = np.random.default_rng(7000 + sd)
        def _sc(x: np.ndarray, _off: int) -> np.ndarray:
            L = len(x)
            out = np.zeros((7, L), dtype=np.float32)
            for ch in range(7):
                w = rng.normal(0.0, sig, L)
                z = np.empty(L, dtype=np.float64); z[0] = rng.normal()
                for i in range(1, L):
                    z[i] = rho * z[i - 1] + w[i]
                out[ch] = (z * 2.0).astype(np.float32)
            return out
        og, od = tmp_path / f"ar{sd}.gff3", tmp_path / f"ar{sd}.json"
        u = run_universal_pipeline(
            cb, fa, og, od,
            [str(cb), "-i", str(fa), "-o", str(og), "--diag", str(od), "-t", "2"],
            2,
            _scorer_override=_sc,
        )
        if u.get("universal_w_body", 0.0) > 0.0:
            leaks_body += 1
        if u.get("universal_s_int", 0.0) > 0.0:
            leaks_int += 1
    assert leaks_body == 0 and leaks_int == 0, (
        f"Smooth AR(1) corr=5000bp leaked: body={leaks_body}/20 int={leaks_int}/20"
    )


def test_score_nats_subtracts_uex_and_uint_and_stop_lut_uex_gauge(tmp_path: Path):
    """C++ unit test proving (1) score_nats excludes BOTH u_ex and u_int, and (2) apply_to_intron adds lut_uex on EV_STOP."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not (core_dir / "fb_mea.hpp").is_file():
        pytest.skip("C++ core headers unavailable in installed wheel test")
    cxx = shutil.which("g++") or shutil.which("x86_64-conda-linux-gnu-g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("C++20 compiler not available")
    src_cpp = tmp_path / "check_score_stop.cpp"
    exe = tmp_path / "check_score_stop"
    src_cpp.write_text(r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "engine.hpp"
using namespace scansion;

int main() {
    std::string dna(6000, 'A');
    for (size_t i = 0; i < dna.size(); ++i) dna[i] = "ACGT"[(i * 7 + 3) & 3];
    auto fill_cod = [&](size_t a, size_t b) {
        const char* cs[4] = {"GCG","CTG","GAT","GAA"};
        for (size_t p = a, k = 0; p + 3 <= b; p += 3, ++k) {
            const char* c = cs[k & 3];
            dna[p] = c[0]; dna[p+1] = c[1]; dna[p+2] = c[2];
        }
    };
    fill_cod(1000, 1600); dna[1000]='A'; dna[1001]='T'; dna[1002]='G';
    dna[1600]='G'; dna[1601]='T'; dna[1798]='A'; dna[1799]='G';
    fill_cod(1800, 2400);
    dna[2400]='T'; dna[2401]='A'; dna[2402]='A';

    const size_t L = dna.size();
    std::vector<uint8_t> enc(L);
    for (size_t i = 0; i < L; ++i) enc[i] = encode_base(dna[i]);
    LocalGCField gc; gc.n_bins = 1; gc.gc_bin.assign(L, 0);
    GeneticCode gcode = GeneticCode::from_table(1);
    BackgroundModel bg; bg.fit({&enc}, {gc}, 1, gcode);
    std::vector<float> tan(L, 0.0f);
    CodingModel cm; cm.reset(1); cm.finalize(bg, gcode);
    BoundarySuite bnd;
    IntronModel im; im.enabled = true;
    SOEIntronKernel kn; kn.init(im);
    StrandEvidence ev;

    auto pref0 = cm.build_prefix_sums(enc, gc, bg, tan, nullptr, nullptr, gcode, 1.0);
    for (size_t p = 1000; p < 1600; p += 3) {
        int f = p % 3; size_t k = (p - f) / 3 + 1;
        for (size_t j = k; j < pref0.pref[f].size(); ++j) pref0.pref[f][j] += 1.0;
    }
    for (size_t p = 1800; p < 2400; p += 3) {
        int f = p % 3; size_t k = (p - f) / 3 + 1;
        for (size_t j = k; j < pref0.pref[f].size(); ++j) pref0.pref[f][j] += 1.0;
    }
    auto events = extract_sparse_events(enc, bnd, ev, true, false, false, gcode);
    for (auto& e : events) {
        if (e.kind == EV_START && e.pos == 1000) e.bnd_score += 12.0f;
        if (e.kind == EV_DONOR && e.pos == 1600) e.bnd_score += 12.0f;
        if (e.kind == EV_ACCEPTOR && e.pos == 1798) e.bnd_score += 12.0f;
    }

    auto r0 = decode_strand_fb_mea("c0", '+', enc, pref0, im, ev, events, false, false, gcode, gc.gc_bin.data(), &bg.neg_log_p0_ag, &kn, nullptr, nullptr, true, nullptr);
    if (r0.genes.empty()) { std::fprintf(stderr, "No gene called in baseline!\n"); return 2; }
    double sc0 = r0.genes[0].score_nats;

    // 1. Add large exon neural offset (+0.2/codon -> uex_pref) ONLY on decoded exons AND intron neural offset (+0.3/bp -> int_pref) ONLY on decoded intron!
    //    That preserves the exact same 2-exon gene structure while injecting ~80 nats u_ex + ~60 nats u_int;
    //    score_nats MUST subtract BOTH u_ex and u_int to within 1e-6!
    auto pref1 = pref0;
    for (int f = 0; f < 3; ++f) pref1.uex_pref[f].assign(pref1.pref[f].size(), 0.0);
    for (size_t ei = 0; ei < r0.genes[0].exons.size(); ++ei) {
        const auto& ex = r0.genes[0].exons[ei];
        size_t e_lim = (ei + 1 == r0.genes[0].exons.size() && ex.second >= 3) ? (ex.second - 3) : ex.second;
        for (size_t p = ex.first; p + 3 <= e_lim; p += 3) {
            int f = p % 3; size_t k = (p - f) / 3 + 1;
            for (size_t j = k; j < pref1.pref[f].size(); ++j) {
                pref1.pref[f][j] += 0.2;
                pref1.uex_pref[f][j] += 0.2;
            }
        }
    }
    std::vector<double> int_pref(L + 1, 0.0);
    for (size_t i = 0; i + 1 < r0.genes[0].exons.size(); ++i) {
        size_t ia = r0.genes[0].exons[i].second, ib = r0.genes[0].exons[i + 1].first;
        for (size_t p = ia; p < ib; ++p) int_pref[p + 1] = 0.3;
    }
    for (size_t i = 1; i <= L; ++i) int_pref[i] += int_pref[i - 1];
    auto r1 = decode_strand_fb_mea("c0", '+', enc, pref1, im, ev, events, false, false, gcode, gc.gc_bin.data(), &bg.neg_log_p0_ag, &kn, nullptr, nullptr, true, int_pref.data());
    if (r1.genes.empty() || r1.genes[0].exons.size() != r0.genes[0].exons.size()) {
        std::fprintf(stderr, "Gene structure changed under u_ex+u_int!\n"); return 3;
    }
    double sc1 = r1.genes[0].score_nats;
    if (std::fabs(sc1 - sc0) > 1e-5) {
        std::fprintf(stderr, "score_nats leaked u_ex or u_int: sc0=%.6f sc1=%.6f diff=%.6f\n", sc0, sc1, sc1 - sc0);
        return 4;
    }

    // 2. Verify UniversalBundle::apply_to_intron adds exact 3*s_int*log1p(exp(4.0)) lut_uex onto EV_STOP!
    std::vector<int8_t> raw_ib(L, int8_t(32)); // +4.0 nats/bp
    FILE* f_ib = std::fopen("ib_tmp.bin", "wb");
    std::fwrite(raw_ib.data(), 1, L, f_ib);
    std::fclose(f_ib);
    UniversalBundle ub;
    ub.active = true;
    ub.s_int = 0.05;
    ub.quant_scale = 8.0;
    for (int qi = -128; qi <= 127; ++qi) {
        const uint8_t idx = static_cast<uint8_t>(static_cast<int8_t>(qi));
        const double lv = double(qi) / ub.quant_scale;
        ub.lut_uint[idx] = ub.s_int * lv;
        ub.lut_uex[idx] = ub.s_int * ((lv > 25.0) ? lv : ((lv < -30.0) ? 0.0 : std::log1p(std::exp(lv))));
    }
    if (!ub.ibody_file.open("ib_tmp.bin")) return 7;
    ub.ibody_idx["C0|+"] = UniversalBundle::BodyIdx{0ULL, uint32_t(L)};
    auto pref2 = pref0;
    auto ev2 = events;
    float stop_before = 0.0f;
    for (const auto& e : ev2) if (e.kind == EV_STOP && e.pos == 2400) stop_before = e.bnd_score;
    std::vector<double> ip2;
    ub.apply_to_intron("C0", '+', 0, L, L, pref2, ev2, ip2);
    float stop_after = 0.0f;
    for (const auto& e : ev2) if (e.kind == EV_STOP && e.pos == 2400) stop_after = e.bnd_score;
    double expected_stop_delta = 3.0 * ub.s_int * std::log1p(std::exp(4.0));
    double got_stop_delta = double(stop_after - stop_before);
    if (std::fabs(got_stop_delta - expected_stop_delta) > 1e-4) {
        std::fprintf(stderr, "EV_STOP lut_uex mismatch: got=%.6f expected=%.6f\n", got_stop_delta, expected_stop_delta);
        return 5;
    }
    std::printf("OK sc0=%.4f sc1=%.4f stop_delta=%.6f\n", sc0, sc1, got_stop_delta);
    return 0;
}
""")
    subprocess.run([cxx, "-O2", "-std=c++20", "-I", str(core_dir), str(src_cpp), "-o", str(exe), "-lm"], check=True)
    out = subprocess.run([str(exe)], cwd=str(tmp_path), capture_output=True, text=True, check=True)
    assert out.stdout.startswith("OK ")
