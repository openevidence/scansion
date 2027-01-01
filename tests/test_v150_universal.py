"""Comprehensive end-to-end & adversarial contract tests for SCANSION v1.5.0 --model universal."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
import numpy as np
import pytest

from scansion import annotate
from scansion.api import _locate_core_binary
from scansion.universal import _IndexedFasta, _StreamingLag3Stats, _load_bundled_model

_RC = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def _rc(s: str) -> str:
    return s.translate(_RC)[::-1]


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


def test_default_ab_initio_does_not_import_onnxruntime(tmp_path: Path, monkeypatch):
    fa = tmp_path / "synth.fa"
    fa.write_text("".join(f">{c}\n{s}\n" for c, s in _make_multi_contig_spliced(7)))
    real_import = builtins.__import__

    def _block_ort(name, *args, **kwargs):
        if name == "onnxruntime" or name.startswith("onnxruntime."):
            raise ImportError("onnxruntime blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ort)
    res = annotate(fa, tmp_path / "ab.gff3", threads=2, model="ab-initio")
    assert len(res.genes) >= 20
    assert res.universal_diagnostics is None


def test_universal_runs_without_onnxruntime_and_custom_onnx_fails_loudly(tmp_path: Path, monkeypatch):
    fa = tmp_path / "synth.fa"
    fa.write_text("".join(f">{c}\n{s}\n" for c, s in _make_multi_contig_spliced(11)))
    real_import = builtins.__import__

    def _block_ort(name, *args, **kwargs):
        if name == "onnxruntime" or name.startswith("onnxruntime."):
            raise ImportError("No module named 'onnxruntime'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ort)
    # Bundled native C++20 .smod runs with zero onnxruntime installed!
    res = annotate(fa, tmp_path / "u.gff3", threads=2, model="universal")
    assert len(res.genes) >= 15
    assert res.universal_diagnostics is not None
    assert str(res.universal_diagnostics["universal_provider"]).startswith("native_cpp20")
    # Passing an explicit .onnx file to run_universal_pipeline still fails loudly when onnxruntime is absent
    from scansion.universal import run_universal_pipeline
    dummy_onnx = tmp_path / "custom.onnx"
    dummy_onnx.write_bytes(b"dummy")
    with pytest.raises(ImportError, match="onnxruntime"):
        run_universal_pipeline(
            Path("scansion-core"), fa, tmp_path / "u2.gff3", tmp_path / "d2.json",
            ["scansion-core", "-i", str(fa), "-o", str(tmp_path / "u2.gff3")], 2, model_path=dummy_onnx,
        )


def test_bundled_onnx_sha256_verified_and_tamper_rejected(tmp_path: Path, monkeypatch):
    mp, meta = _load_bundled_model()
    assert mp.is_file() and mp.stat().st_size < 3_000_000
    assert len(meta["sha256"]) == 64 and len(meta["site_log_shifts"]) == 3

    bad_dir = tmp_path / "models"
    bad_dir.mkdir()
    (bad_dir / meta["filename"]).write_bytes(b"corrupted_onnx_bytes")
    (bad_dir / "universal_v2_meta.json").write_text(json.dumps(meta))
    import scansion.universal as umod
    monkeypatch.setattr(umod, "__file__", str(tmp_path / "universal.py"))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        _load_bundled_model()


def test_streaming_lag3_matches_exact_full_array():
    rng = np.random.default_rng(42)
    s = np.cumsum(rng.normal(0.0, 0.25, size=20000))
    s -= np.mean(s)
    valid = np.ones(len(s), dtype=bool)
    valid[1000:1500] = False
    st = _StreamingLag3Stats()
    st.update(s[:9000], valid[:9000])
    st.update(s[9000:], valid[9000:])
    tau_stream = st.compute_tau_ar1()
    # Compare against exact two-pass on valid positions
    m = valid
    pos_m = s > 0.0
    mu0 = float(np.mean(s[m & (~pos_m)]))
    mu1 = float(np.mean(s[m & pos_m]))
    res = np.where(pos_m, s - mu1, s - mu0)
    pm = (valid[:-3] & valid[3:]).copy()
    pm[8997:9000] = False  # chunk boundary between two contigs
    r3 = float(np.dot(res[:-3][pm], res[3:][pm]) / np.sqrt(np.dot(res[:-3][pm], res[:-3][pm]) * np.dot(res[3:][pm], res[3:][pm])))
    tau_exact = round(max(1.0, 3.0 * (1.0 + min(0.995, r3)) / max(0.005, 1.0 - min(0.995, r3))), 2)
    assert abs(tau_stream - tau_exact) <= 0.01


def test_fasta_edge_cases_u_encoding_and_missing_track_loud_fail(tmp_path: Path):
    pass  # zero-onnxruntime native C++20 .smod
    ctgs = _make_multi_contig_spliced(20261221)
    s0 = ctgs[0][1] + "ATATGC" * 20 + ctgs[1][1]

    # 1. Exact T -> U parity
    fa_t = tmp_path / "t.fa"
    fa_u = tmp_path / "u.fa"
    fa_t.write_text(f">c0\n{s0}\n")
    fa_u.write_text(f">c0\n{s0.replace('T', 'U')}\n")
    rt = annotate(fa_t, tmp_path / "t.gff3", threads=2, model="universal")
    ru = annotate(fa_u, tmp_path / "u.gff3", threads=2, model="universal")
    assert len(rt.genes) >= 15
    assert (tmp_path / "t.gff3").read_text() == (tmp_path / "u.gff3").read_text()

    # 2. Bare '>' header, headerless leading sequence, non-ASCII byte -> N, classic lone-CR
    (tmp_path / "bare.fa").write_bytes(b">\n" + s0.encode("ascii") + b"\n")
    (tmp_path / "hdrless.fa").write_bytes(s0.encode("ascii") + b"\n")
    (tmp_path / "nonascii.fa").write_bytes(b">c0\n" + b"\xff\xfe" + s0[2:].encode("ascii") + b"\r")
    for nm in ("bare.fa", "hdrless.fa", "nonascii.fa"):
        r_edge = annotate(tmp_path / nm, tmp_path / f"{nm}.gff3", threads=2, model="universal")
        assert len(r_edge.genes) >= 15

    # 3. Missing/truncated universal bundle fails loudly (never silently falls back!)
    bad_dir = tmp_path / "bad_bundle"
    bad_dir.mkdir()
    (bad_dir / "params.txt").write_text("w_splice=0.5\nw_start=0.5\nl_cds=0.02\nquant_scale=8.0\nfloor_off=1\n")
    (bad_dir / "net_sites.bin").write_bytes(b"\x01\x00\x00\x00")  # truncated!
    (bad_dir / "net_fbody.bin").write_bytes(b"\x00\x00\x00\x00")  # missing C0|+!
    cb = _locate_core_binary()
    import subprocess
    p = subprocess.run(
        [str(cb), "-i", str(fa_t), "-o", str(tmp_path / "fail.gff3"), "--universal-apply", str(bad_dir)],
        capture_output=True, text=True,
    )
    assert p.returncode != 0


def test_universal_end_to_end_symmetry_determinism_and_adversarial_stubs(tmp_path: Path):
    pass  # zero-onnxruntime native C++20 .smod
    ctgs = _make_multi_contig_spliced(20261221)
    fa = tmp_path / "asm.fa"
    fa.write_text("".join(f">{c}\n{s}\n" for c, s in ctgs))
    fa_rc = tmp_path / "asm_rc.fa"
    fa_rc.write_text("".join(f">{c}\n{_rc(s)}\n" for c, s in reversed(ctgs)))

    r_ab = annotate(fa, tmp_path / "ab.gff3", threads=2, model="ab-initio")
    r_u2 = annotate(fa, tmp_path / "u2.gff3", threads=2)
    r_u1 = annotate(fa, tmp_path / "u1.gff3", threads=1, model="universal")
    assert len(r_ab.genes) >= 20 and len(r_u2.genes) >= 20
    # Diagnostics JSON records universal calibration fields
    assert r_u2.universal_diagnostics["model_mode"] == "universal"
    assert r_u2.universal_diagnostics["universal_abstained"] is False
    assert r_u2.universal_diagnostics["universal_l_cds"] > 0.0
    assert type(r_u2.universal_diagnostics["universal_tau_ar1"]) is float and r_u2.universal_diagnostics["universal_tau_ar1"] > 0.0
    # Exact 1t == 2t bit-identity
    assert (tmp_path / "u2.gff3").read_text() == (tmp_path / "u1.gff3").read_text()

    # Exact end-to-end RC + contig-order symmetry (symdiff == 0)
    r_rc = annotate(fa_rc, tmp_path / "urc.gff3", threads=2, model="universal")
    clen = {c: len(s) for c, s in ctgs}
    s_fwd = {(g.chrom, g.strand, tuple(g.exons)) for g in r_u2.genes}
    s_rc = {
        (g.chrom, "-" if g.strand == "+" else "+", tuple((clen[g.chrom] - e + 1, clen[g.chrom] - s + 1) for s, e in reversed(g.exons)))
        for g in r_rc.genes
    }
    assert s_fwd == s_rc

    # Adversarial stubs: constant_zero, pure_noise, smooth AR(1) noise, local GC-only -> MUST abstain & match ab-initio!
    def _stub_zero(x, off): return np.zeros((9, len(x)), dtype=np.float32)
    def _stub_white(x, off): return np.random.default_rng(12345 + off).normal(0, 1, (9, len(x))).astype(np.float32)
    def _stub_ar1(x, off):
        rng = np.random.default_rng(7777 + off)
        n = len(x); e = rng.normal(0, 0.3, n)
        s = np.empty(n, dtype=np.float32); v = 0.0
        for i in range(n): v = 0.99 * v + e[i]; s[i] = v
        out = np.zeros((9, n), dtype=np.float32); out[1] = s; out[2] = s; out[3] = s
        return out
    def _stub_gc(x, off):
        n = len(x); gc = ((x == 1) | (x == 2)).astype(np.float32)
        cs = np.concatenate([[0.0], np.cumsum(gc)]); idx = np.arange(n)
        loc = (cs[np.minimum(n, idx + 51)] - cs[np.maximum(0, idx - 50)]) / np.maximum(1, np.minimum(n, idx + 51) - np.maximum(0, idx - 50))
        out = np.zeros((9, n), dtype=np.float32); out[1] = 4.0 * (loc - 0.5); out[2] = out[1]; out[3] = out[1]
        return out

    ab_txt = (tmp_path / "ab.gff3").read_text()
    for nm, fn in (("zero", _stub_zero), ("white", _stub_white), ("ar1", _stub_ar1), ("gc", _stub_gc)):
        rs = annotate(fa, tmp_path / f"stub_{nm}.gff3", threads=2, model="universal", _scorer_override=fn)
        assert rs.universal_diagnostics["universal_l_cds"] == 0.0, f"{nm} failed body OOF gate"
        assert rs.universal_diagnostics["universal_abstained"] is True, f"{nm} failed full abstention"
        assert (tmp_path / f"stub_{nm}.gff3").read_text() == ab_txt

    # Pure uniform random DNA must return 0 genes
    rng = np.random.default_rng(123)
    rand_fa = tmp_path / "rand.fa"
    rand_fa.write_text(">r0\n" + "".join(rng.choice(list("ACGT"), size=60_000)) + "\n")
    r_null = annotate(rand_fa, tmp_path / "rnull.gff3", threads=2, model="universal")
    assert len(r_null.genes) == 0


def test_code6_loud_refusal_api_and_cli(tmp_path: Path):
    from scansion.cli import main as cli_main

    ctgs = _make_multi_contig_spliced(20261221)
    fa = tmp_path / "asm.fa"
    fa.write_text("".join(f">{c}\n{s}\n" for c, s in ctgs))
    # Native 6-channel C++20 universal model supports genetic codes [1, 4, 6, 11] cleanly
    c6_out = tmp_path / "c6_ok.gff3"
    res6 = annotate(fa, c6_out, threads=2, genetic_code=6, model="universal")
    assert c6_out.is_file() and len(res6.genes) >= 10
    # Unsupported genetic codes (e.g., vertebrate mitochondrial code 2) fail loudly with 0 output file
    api_out = tmp_path / "c2.gff3"
    cli_out = tmp_path / "c2_cli.gff3"
    with pytest.raises(ValueError):
        annotate(fa, api_out, threads=2, genetic_code=2, model="universal")
    assert not api_out.exists(), "Failed universal run must not leave a GFF3 behind"
    rc = cli_main(["predict", str(fa), "-o", str(cli_out), "--gcode", "2", "--model", "universal", "-t", "2"])
    assert rc == 2
    assert not cli_out.exists(), "CLI exit 2 must not leave a GFF3 behind"


def test_omp_missing_track_exits_cleanly_not_sigabrt_and_n6_fasta(tmp_path: Path):
    pass  # zero-onnxruntime native C++20 .smod
    import subprocess

    ctgs = _make_multi_contig_spliced(20261221)
    s0 = ctgs[0][1] + "ATATGC" * 20 + ctgs[1][1]
    fa = tmp_path / "asm.fa"
    fa.write_text(f">c0\n{s0}\n")

    # Valid nb=0 headers pass load() and trigger throwing inside decode_tasks's OpenMP loop -> MUST exit 1, never SIGABRT!
    bad = tmp_path / "bad_omp"
    bad.mkdir()
    (bad / "params.txt").write_text("w_donor=0.5\nw_acceptor=0.5\nw_start=0.5\nl_cds=0.02\nquant_scale=8.0\nfloor_off=1\n")
    (bad / "net_sites.bin").write_bytes(b"\x00\x00\x00\x00")
    (bad / "net_fbody.bin").write_bytes(b"\x00\x00\x00\x00")
    cb = _locate_core_binary()
    p = subprocess.run([str(cb), "-i", str(fa), "-o", str(tmp_path / "o.gff3"), "--universal-apply", str(bad), "-t", "2"],
                       capture_output=True, text=True)
    assert p.returncode == 1

    # N-6: '>' followed by \x0b\x0c AND whitespace-then-'>' sequence line
    fa_n6 = tmp_path / "n6.fa"
    fa_n6.write_bytes(b">\x0b\x0c\n" + s0[:20000].encode("ascii") + b"\n   >ACGT\n" + s0[20000:].encode("ascii") + b"\n")
    r_n6 = annotate(fa_n6, tmp_path / "n6.gff3", threads=2, model="universal")
    assert len(r_n6.genes) >= 15


def test_tau_undefined_abstains_and_spliced_constant_zero_abstains(tmp_path: Path):
    # Undefined tau (zero variance or < 512 pairs) must return 0.0 (abstain), not a fallback constant!
    st_const = _StreamingLag3Stats()
    st_const.update(np.ones(2000, dtype=np.float64), np.ones(2000, dtype=bool))
    assert st_const.compute_tau_ar1() == 0.0
    st_short = _StreamingLag3Stats()
    st_short.update(np.arange(100, dtype=np.float64), np.ones(100, dtype=bool))
    assert st_short.compute_tau_ar1() == 0.0

    # Spliced assembly with asymmetric donor vs acceptor candidate counts: constant-zero must give w_donor==w_acceptor==0.0!
    pass  # zero-onnxruntime native C++20 .smod
    ctgs = _make_multi_contig_spliced(20261221)
    # Pad intergenic with extra AG motifs (mismatching D vs A candidate base rates strongly!)
    fa = tmp_path / "asym_da.fa"
    fa.write_text("".join(f">{c}\n" + ("AGAGCT" * 60) + s + "\n" for c, s in ctgs))
    r_ab = annotate(fa, tmp_path / "ab.gff3", threads=2, model="ab-initio")
    r_z = annotate(fa, tmp_path / "z.gff3", threads=2, model="universal",
                   _scorer_override=lambda x, off: np.zeros((9, len(x)), dtype=np.float32))
    assert r_z.universal_diagnostics["universal_w_donor"] == 0.0
    assert r_z.universal_diagnostics["universal_w_acceptor"] == 0.0
    assert r_z.universal_diagnostics["universal_abstained"] is True
    assert (tmp_path / "ab.gff3").read_text() == (tmp_path / "z.gff3").read_text()
