"""Permanent contract & invariance tests for SCANSION v1.6.0.

Covers:
- All-N contig sampling-grid invariance (+1 N / +100 kb N -> 0 differing genes in ab-initio & universal).
- Strict --gcode validation (rejecting malformed strings and unsupported code 12 loudly with exit 2 and no file).
- All 6 adversarial body stubs abstaining cleanly to w_body = 0.0 / base_body_scale = 1.0 / exact ab-initio parity.
- Default universal mode with combined RNA GTF and spliced protein GFF3 evidence.
- Single-pass --universal-hook parity with legacy --universal-plan + --universal-apply.
- Exact termination_reason when --universal-hook APPLY suppresses all candidate genes.
- Zero orphaned scansion-core child processes when _finish_hook is interrupted.
"""

from __future__ import annotations

import json
import random
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from scansion import annotate
from scansion.api import _locate_core_binary
from scansion.cli import main as cli_main
from scansion.universal import run_universal_pipeline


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



def test_all_n_padding_invariance_eukaryote_and_repeat(tmp_path: Path):
    """Adding 1 N or 100 kb of N in an unrelated contig must change 0 calls in both ab-initio and universal modes."""
    pass  # zero-onnxruntime native C++20 .smod
    ctgs = _make_multi_contig_spliced(20261222)
    base_txt = "".join(f">{k}\n{v}\n" for k, v in ctgs)
    fa0 = tmp_path / "base.fa"; fa0.write_text(base_txt)
    fa1 = tmp_path / "p1n.fa";  fa1.write_text(base_txt + ">pad1\nN\n")
    fa2 = tmp_path / "p100k.fa"; fa2.write_text(base_txt + ">pad100k\n" + ("N" * 100_000) + "\n")

    for mode in ("ab-initio", "universal"):
        r0 = annotate(fa0, tmp_path / f"{mode}_0.gff3", threads=2, model=mode)
        r1 = annotate(fa1, tmp_path / f"{mode}_1.gff3", threads=2, model=mode)
        r2 = annotate(fa2, tmp_path / f"{mode}_2.gff3", threads=2, model=mode)
        g0 = {(g.chrom, g.strand, tuple(g.exons)) for g in r0.genes}
        g1 = {(g.chrom, g.strand, tuple(g.exons)) for g in r1.genes}
        g2 = {(g.chrom, g.strand, tuple(g.exons)) for g in r2.genes}
        assert len(g0) > 0
        assert g0 == g1, f"{mode}: +1 N changed predictions ({len(g0 ^ g1)} diffs)"
        assert g0 == g2, f"{mode}: +100 kb N changed predictions ({len(g0 ^ g2)} diffs)"


def test_gcode_validation_and_case_insensitive_auto(tmp_path: Path):
    """Malformed --gcode ('abc', '6.0', '99', '-1') and unsupported '12' must fail loudly (exit 2, no output file); 'Auto' works."""
    pass  # zero-onnxruntime native C++20 .smod
    ctgs = _make_multi_contig_spliced(20261223)
    fa = tmp_path / "g.fa"
    fa.write_text("".join(f">{k}\n{v}\n" for k, v in ctgs))

    for bad in ("abc", "6.0", "12", 12, "99", "-1"):
        out_p = tmp_path / f"bad_{bad}.gff3"
        with pytest.raises(ValueError):
            annotate(fa, out_p, threads=2, genetic_code=bad)
        assert not out_p.exists()
        rc = cli_main(["predict", str(fa), "-o", str(out_p), "--gcode", str(bad), "-t", "2"])
        assert rc == 2 and not out_p.exists()

    ok_out = tmp_path / "auto_case.gff3"
    r_ok = annotate(fa, ok_out, threads=2, genetic_code="Auto")
    assert ok_out.is_file() and len(r_ok.genes) > 0


def test_six_adversarial_body_stubs_abstain_with_convex_wbody_zero(tmp_path: Path):
    """Constant-zero, white-noise, smooth AR(1), GC-only, sign-flipped, and frame-rotated stubs must give w_body=0, bs=1, l_cds=0."""
    pass  # zero-onnxruntime native C++20 .smod
    ctgs = _make_multi_contig_spliced(20261224)
    fa = tmp_path / "g.fa"
    fa.write_text("".join(f">{k}\n{v}\n" for k, v in ctgs))

    r_ab = annotate(fa, tmp_path / "ab.gff3", threads=2, model="ab-initio")
    ab_set = {(g.chrom, g.strand, tuple(g.exons)) for g in r_ab.genes}

    def stub_zero(x, off):
        return np.zeros((9, len(x)), dtype=np.float32)

    def stub_white(x, off):
        rng = np.random.default_rng(7 + off)
        return rng.standard_normal((9, len(x))).astype(np.float32)

    def stub_ar1(x, off):
        rng = np.random.default_rng(13 + off)
        L = len(x); s = np.zeros(L, dtype=np.float32); n = rng.standard_normal(L).astype(np.float32)
        for i in range(1, L): s[i] = 0.99 * s[i - 1] + 0.14 * n[i]
        out = np.zeros((9, L), dtype=np.float32); out[1] = s; out[2] = s; out[3] = s
        return out

    def stub_gc(x, off):
        gc = ((x == 1) | (x == 2)).astype(np.float32)
        k = np.ones(101, dtype=np.float32) / 101.0
        sm = np.convolve(gc, k, mode="same") * 8.0 - 4.0
        out = np.zeros((9, len(x)), dtype=np.float32); out[1] = sm; out[2] = sm; out[3] = sm
        return out

    def stub_sign_flip(x, off):
        out = np.zeros((9, len(x)), dtype=np.float32); out[1] = -3.0; out[2] = -3.0; out[3] = -3.0
        return out

    def stub_frame_rot(x, off):
        L = len(x); out = np.zeros((9, L), dtype=np.float32)
        idx = np.arange(L)
        out[1] = np.where((idx % 3) == 1, 3.0, -3.0).astype(np.float32)
        out[2] = np.where((idx % 3) == 2, 3.0, -3.0).astype(np.float32)
        out[3] = np.where((idx % 3) == 0, 3.0, -3.0).astype(np.float32)
        return out

    for nm, fn in (("zero", stub_zero), ("white", stub_white), ("ar1", stub_ar1), ("gc", stub_gc), ("signflip", stub_sign_flip), ("framerot", stub_frame_rot)):
        r = annotate(fa, tmp_path / f"st_{nm}.gff3", threads=2, model="universal", _scorer_override=fn)
        ud = r.universal_diagnostics
        assert ud["universal_abstained"] is True, f"{nm}: did not abstain: {ud}"
        assert ud["universal_w_body"] == 0.0 and ud["universal_base_body_scale"] == 1.0 and ud["universal_l_cds"] == 0.0
        assert {(g.chrom, g.strand, tuple(g.exons)) for g in r.genes} == ab_set


def test_default_universal_with_rna_and_protein_evidence(tmp_path: Path):
    """Default universal mode must cleanly accept RNA GTF and spliced protein GFF3 evidence."""
    pass  # zero-onnxruntime native C++20 .smod
    ctgs = _make_multi_contig_spliced(20261225)
    fa = tmp_path / "g.fa"
    fa.write_text("".join(f">{k}\n{v}\n" for k, v in ctgs))

    r0 = annotate(fa, tmp_path / "noev.gff3", threads=2)
    assert len(r0.genes) > 0
    me = next((g for g in r0.genes if len(g.exons) >= 2), r0.genes[0])
    rna_gtf = tmp_path / "rna.gtf"
    prot_gff = tmp_path / "prot.gff3"
    gtf_lines = []
    gff_lines = ["##gff-version 3"]
    for i, (s, e) in enumerate(me.exons):
        gtf_lines.append(f'{me.chrom}\tRNA\texon\t{s}\t{e}\t100\t{me.strand}\t.\tgene_id "g1"; transcript_id "t1";')
        gff_lines.append(f"{me.chrom}\tPROT\tCDS\t{s}\t{e}\t100\t{me.strand}\t0\tID=p{i};Parent=m1")
    rna_gtf.write_text("\n".join(gtf_lines) + "\n")
    prot_gff.write_text("\n".join(gff_lines) + "\n")

    r_ev = annotate(fa, tmp_path / "withev.gff3", rna=rna_gtf, proteins=prot_gff, threads=2)
    assert len(r_ev.genes) > 0
    assert r_ev.universal_diagnostics["model_mode"] == "universal"
    ev_match = [g for g in r_ev.genes if g.chrom == me.chrom and g.strand == me.strand and g.exons == me.exons]
    assert ev_match, "Expected evidence-supported gene to remain present in universal predictions"
    assert ev_match[0].score > me.score, f"Expected RNA+protein evidence to increase target gene score ({ev_match[0].score} vs {me.score})"


def test_hook_matches_plan_apply_and_reports_empty_apply_termination_reason(tmp_path: Path):
    """--universal-hook must match --universal-plan + --universal-apply byte-for-byte, including empty-APPLY termination_reason."""
    cb = _locate_core_binary()
    ctgs = _make_multi_contig_spliced(20261226)
    fa = tmp_path / "asm.fa"
    fa.write_text("".join(f">{k}\n{v}\n" for k, v in ctgs))

    # 1. Plan once to produce canonicalized metadata & decoys
    ud_plan = tmp_path / "ud_plan"; ud_plan.mkdir()
    subprocess.run([str(cb), "-i", str(fa), "-o", str(tmp_path / "p.gff3"), "--diag", str(tmp_path / "p.json"),
                    "--universal-plan", str(ud_plan), "-t", "2"], check=True, capture_output=True)
    cmeta = json.loads((ud_plan / "canon_meta.json").read_text())

    def write_bundle(ud: Path, body_val: int, bs: float, l_cds: float) -> None:
        import struct
        # Write constant int8 body tracks for all contigs & decoys, and empty site tracks
        (ud / "params.txt").write_text(
            f"w_donor=0.0\nw_acceptor=0.0\nw_start=0.0\nl_cds={l_cds}\nbase_body_scale={bs}\nquant_scale=8.0\nfloor_off=1\n"
        )
        # Count decoy slices from decoy_slices.fa
        d_lens = []
        df = ud / "decoy_slices.fa"
        if df.is_file():
            cur = None; ln_c = 0
            for line in df.read_text().splitlines():
                if line.startswith(">"):
                    if cur is not None: d_lens.append((cur, ln_c))
                    cur = line[1:].strip().split()[0]; ln_c = 0
                else:
                    ln_c += len(line.strip())
            if cur is not None: d_lens.append((cur, ln_c))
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

    # Case A: positive/moderate convex blend -> --universal-apply must equal --universal-hook byte-for-byte!
    write_bundle(ud_plan, body_val=20, bs=0.5, l_cds=0.04)
    g_ap, d_ap = tmp_path / "apply.gff3", tmp_path / "apply.json"
    subprocess.run([str(cb), "-i", str(fa), "-o", str(g_ap), "--diag", str(d_ap),
                    "--universal-apply", str(ud_plan), "-t", "2"], check=True, capture_output=True)

    ud_hk = tmp_path / "ud_hk"; ud_hk.mkdir()
    g_hk, d_hk = tmp_path / "hook.gff3", tmp_path / "hook.json"
    p = subprocess.Popen([str(cb), "-i", str(fa), "-o", str(g_hk), "--diag", str(d_hk),
                          "--universal-hook", str(ud_hk), "-t", "2"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert p.stdout is not None and p.stdout.readline().strip() == "UNIVERSAL_PLAN_READY"
    write_bundle(ud_hk, body_val=20, bs=0.5, l_cds=0.04)
    _, err = p.communicate(input="APPLY\n")
    assert p.returncode == 0, err
    assert g_ap.read_text() == g_hk.read_text()

    # Case B: strongly negative bundle suppressing all genes -> hook & apply must both report termination_reason == "no_raw_genes"!
    write_bundle(ud_plan, body_val=-127, bs=0.0, l_cds=2.0)
    d_ap0 = tmp_path / "apply0.json"
    subprocess.run([str(cb), "-i", str(fa), "-o", str(tmp_path / "apply0.gff3"), "--diag", str(d_ap0),
                    "--universal-apply", str(ud_plan), "-t", "2"], check=True, capture_output=True)

    ud_hk0 = tmp_path / "ud_hk0"; ud_hk0.mkdir()
    d_hk0 = tmp_path / "hook0.json"
    p0 = subprocess.Popen([str(cb), "-i", str(fa), "-o", str(tmp_path / "hook0.gff3"), "--diag", str(d_hk0),
                           "--universal-hook", str(ud_hk0), "-t", "2"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert p0.stdout is not None and p0.stdout.readline().strip() == "UNIVERSAL_PLAN_READY"
    write_bundle(ud_hk0, body_val=-127, bs=0.0, l_cds=2.0)
    _, err0 = p0.communicate(input="APPLY\n")
    assert p0.returncode == 0, err0
    j_ap0 = json.loads(d_ap0.read_text()); j_hk0 = json.loads(d_hk0.read_text())
    assert j_ap0["n_genes_final"] == 0 and j_hk0["n_genes_final"] == 0
    assert j_hk0["termination_reason"] == j_ap0["termination_reason"] == "no_raw_genes"


def test_hook_interrupt_leaves_no_orphan_process(tmp_path: Path):
    """If communicate() is interrupted mid-APPLY (e.g. KeyboardInterrupt), scansion-core must be terminated cleanly."""
    pass  # zero-onnxruntime native C++20 .smod
    ctgs = _make_multi_contig_spliced(20261227)
    fa = tmp_path / "asm.fa"
    fa.write_text("".join(f">{k}\n{v}\n" for k, v in ctgs))
    cb = _locate_core_binary()
    og, od = tmp_path / "out.gff3", tmp_path / "out.json"
    cmd = [str(cb), "-i", str(fa), "-o", str(og), "--diag", str(od), "-t", "2"]

    spawned = []
    real_popen = subprocess.Popen

    class _InterruptPopen(real_popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            spawned.append(self)

        def communicate(self, input=None, timeout=None):
            raise KeyboardInterrupt("simulated interrupt mid-APPLY")

    with mock.patch("scansion.universal.subprocess.Popen", _InterruptPopen):
        with pytest.raises(KeyboardInterrupt):
            run_universal_pipeline(cb, fa, og, od, cmd, 2)

    assert len(spawned) == 1
    assert spawned[0].poll() is not None, "scansion-core child was left running as an orphan after KeyboardInterrupt!"
    assert not og.exists()


def test_all_n_intermediate_and_multi_non_acgt_invariance(tmp_path: Path):
    """Intermediate-length all-N, empty, and all-IUPAC contigs must not shift canonical indices, OOF folds, or decoy shuffles."""
    pass  # zero-onnxruntime native C++20 .smod
    ctgs = _make_multi_contig_spliced(20261222)
    l0, l1 = len(ctgs[0][1]), len(ctgs[1][1])
    mid_len = (l0 + l1) // 2
    base_txt = "".join(f">{k}\n{v}\n" for k, v in ctgs)
    iupac_mid = ("RYSWKMBDHV" * ((mid_len // 10) + 1))[:mid_len]
    pad_mid = "N" * mid_len
    pad_big = "N" * (max(l0, l1) + 50_000)
    pre_big = "N" * (max(l0, l1) + 10_000)
    post_lower = "n" * 500
    variants = {
        "base": base_txt,
        "mid_n": base_txt + f">pad_mid\n{pad_mid}\n",
        "big_n": base_txt + f">pad_big\n{pad_big}\n",
        "multi": (
            f">pre_big\n{pre_big}\n"
            f">pre_empty\n\n"
            f">pre_iupac\n{iupac_mid}\n"
            + base_txt
            + f">post_lower_n\n{post_lower}\n"
        ),
    }
    paths = {k: tmp_path / f"{k}.fa" for k in variants}
    for k, txt in variants.items():
        paths[k].write_text(txt)

    def _sig(res):
        return sorted((g.chrom, g.strand, tuple(g.exons), round(g.score, 6)) for g in res.genes)

    for mode in ("ab-initio", "universal"):
        r0 = annotate(paths["base"], tmp_path / f"{mode}_base.gff3", threads=2, model=mode)
        s0 = _sig(r0)
        assert len(s0) > 0
        for vk in ("mid_n", "big_n", "multi"):
            rv = annotate(paths[vk], tmp_path / f"{mode}_{vk}.gff3", threads=2, model=mode)
            assert _sig(rv) == s0, f"{mode}/{vk}: genes or scores diverged from base"
            assert rv.diagnostics.n_genes_raw == r0.diagnostics.n_genes_raw
            assert rv.diagnostics.n_genes_decoy == r0.diagnostics.n_genes_decoy
            assert rv.diagnostics.fdr_score_threshold == r0.diagnostics.fdr_score_threshold
            assert rv.universal_diagnostics == r0.universal_diagnostics, (
                f"{mode}/{vk}: universal_diagnostics diverged: {rv.universal_diagnostics} != {r0.universal_diagnostics}"
            )

    cb = _locate_core_binary()
    decoy_bytes = {}
    for vk in ("base", "mid_n", "big_n", "multi"):
        pdir = tmp_path / f"plan_{vk}"
        pdir.mkdir()
        subprocess.run(
            [str(cb), "-i", str(paths[vk]), "-o", str(tmp_path / f"p_{vk}.gff3"), "--universal-plan", str(pdir), "-t", "2"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        decoy_bytes[vk] = (pdir / "decoy_slices.fa").read_bytes()
    assert len(decoy_bytes["base"]) > 0
    for vk in ("mid_n", "big_n", "multi"):
        assert decoy_bytes[vk] == decoy_bytes["base"], f"{vk}: decoy_slices.fa diverged from base"


def test_all_n_single_contig_with_genes_and_all_n_only(tmp_path: Path):
    """Prepending large all-N and empty contigs to a single real contig preserves ci=0, predictions, and decoy shuffles."""
    pass  # zero-onnxruntime native C++20 .smod
    ctgs = _make_multi_contig_spliced(20261222)
    single_seq = ctgs[0][1] + ctgs[1][1]
    fa_base = tmp_path / "single_base.fa"
    fa_pad = tmp_path / "single_pad.fa"
    fa_base.write_text(f">chr1\n{single_seq}\n")
    big_n = "N" * (len(single_seq) + 10_000)
    fa_pad.write_text(f">pad_big\n{big_n}\n>pad_empty\n\n>chr1\n{single_seq}\n")

    for mode in ("ab-initio", "universal"):
        r0 = annotate(fa_base, tmp_path / f"s_{mode}_0.gff3", threads=2, model=mode)
        r1 = annotate(fa_pad, tmp_path / f"s_{mode}_1.gff3", threads=2, model=mode)
        s0 = sorted((g.chrom, g.strand, tuple(g.exons), round(g.score, 6)) for g in r0.genes)
        s1 = sorted((g.chrom, g.strand, tuple(g.exons), round(g.score, 6)) for g in r1.genes)
        assert len(s0) > 0
        assert s1 == s0, f"single-contig {mode}: genes or scores diverged"
        assert r1.universal_diagnostics == r0.universal_diagnostics

    cb = _locate_core_binary()
    p0, p1 = tmp_path / "sp0", tmp_path / "sp1"
    p0.mkdir(); p1.mkdir()
    subprocess.run([str(cb), "-i", str(fa_base), "-o", str(tmp_path / "sp0.gff3"), "--universal-plan", str(p0), "-t", "2"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    subprocess.run([str(cb), "-i", str(fa_pad), "-o", str(tmp_path / "sp1.gff3"), "--universal-plan", str(p1), "-t", "2"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert (p1 / "decoy_slices.fa").read_bytes() == (p0 / "decoy_slices.fa").read_bytes()

    fa_only_n = tmp_path / "only_n.fa"
    fa_only_n.write_text(">n0\n" + ("N" * 40_000) + "\n>n1\n\n")
    rn = annotate(fa_only_n, tmp_path / "only_n.gff3", threads=2, model="ab-initio")
    assert len(rn.genes) == 0 and rn.diagnostics.termination_reason == "short_input"
