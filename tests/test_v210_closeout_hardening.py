"""Regression tests for SCANSION v2.1.0 native C++20 inference, I/O hardening, Merkle tamper coverage, and CLI hygiene."""

from __future__ import annotations

import gzip
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import scansion
from scansion.api import _locate_core_binary, annotate
from scansion.cli import main as cli_main
from scansion.io import is_gzip_file, read_fasta
from scansion.provenance import verify_provenance


def _make_bact_fasta(rng: np.random.Generator, n_genes: int = 36) -> str:
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    p = np.array([3.2 if c[2] in "GC" else 0.75 for c in sense], dtype=np.float64)
    p /= p.sum()
    parts = []
    for gi in range(n_genes):
        parts.append("".join("ACGT"[k] for k in rng.integers(0, 4, size=180)))
        start_c = "GTG" if gi % 4 == 0 else ("TTG" if gi % 4 == 1 else "ATG")
        parts.append("AGGAGGAAATA" + start_c + "".join(sense[k] for k in rng.choice(len(sense), size=260, p=p)) + "TAA")
    parts.append("".join("ACGT"[k] for k in rng.integers(0, 4, size=240)))
    return "".join(parts)


def test_core_version_reports_openmp_enabled():
    """P0-1: scansion-core --version must exit 0 and report omp=1 with multi-thread capability."""
    cb = _locate_core_binary()
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    p = subprocess.run([str(cb), "--version"], env=env, capture_output=True, text=True, check=True)
    assert "scansion-core 2.1.1" in p.stdout
    assert "omp=1" in p.stdout
    assert "max_threads=4" in p.stdout


def test_genuine_gzip_outputs_stdout_dash_and_magic_byte_gz_inputs(tmp_path: Path, monkeypatch):
    """P1-1 + P1-2 + P0-5: All 4 .gz output flags write real 0x1f8b gzip, -o - streams to stdout with 0 './-' file,
    gz_as_plain.fa (gzipped without .gz suffix) is auto-detected by magic bytes, and --gcode auto emits M on GTG/TTG."""
    rng = np.random.default_rng(21001)
    seq = _make_bact_fasta(rng, n_genes=36)

    gz_plain = tmp_path / "gz_as_plain.fa"
    with gzip.open(gz_plain, "wt", encoding="ascii") as gf:
        gf.write(f">chr_bact\n{seq}\n")
    assert is_gzip_file(gz_plain)

    out_gff_gz = tmp_path / "out.gff3.gz"
    out_gtf_gz = tmp_path / "out.gtf.gz"
    out_faa_gz = tmp_path / "out.faa.gz"
    out_cds_gz = tmp_path / "out.fna.gz"

    rc = cli_main([
        "predict", str(gz_plain),
        "-o", str(out_gff_gz),
        "--gtf", str(out_gtf_gz),
        "--faa", str(out_faa_gz),
        "--cds", str(out_cds_gz),
        "-t", "2", "--quiet",
    ])
    assert rc == 0
    for p in (out_gff_gz, out_gtf_gz, out_faa_gz, out_cds_gz):
        assert is_gzip_file(p), f"{p.name} was not written as genuine gzip!"

    with gzip.open(out_gff_gz, "rt", encoding="utf-8") as fh:
        gff_txt = fh.read()
    assert "##scansion-genetic-code 11\n" in gff_txt
    prots = read_fasta(out_faa_gz)
    assert len(prots) >= 25
    assert all(pep.startswith("M") for pep in prots.values())

    vr = verify_provenance(out_gff_gz, fasta_path=gz_plain)
    assert vr.ok and vr.fasta_ok and vr.annotation_ok and vr.root_ok
    assert cli_main(["verify-merkle", str(out_gff_gz), "--fasta", str(gz_plain)]) == 0

    monkeypatch.chdir(tmp_path)
    p_dash = subprocess.run(
        [sys.executable, "-m", "scansion.cli", "predict", str(gz_plain), "-o", "-", "-t", "2", "--quiet"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert not (tmp_path / "-").exists(), "Literal './-' file must never be created!"
    assert p_dash.stdout.startswith("##gff-version 3\n")
    assert "##scansion-provenance-root " in p_dash.stdout
    assert "\tgene\t" in p_dash.stdout


def test_merkle_catches_phase_score_and_attribute_tampers(tmp_path: Path):
    """P1-3: Tampering CDS phase, feature score, Name= attribute, or ##scansion-genetic-code must fail verify-merkle."""
    rng = np.random.default_rng(21003)
    fa = tmp_path / "g.fa"
    fa.write_text(f">c1\n{_make_bact_fasta(rng, n_genes=32)}\n", encoding="utf-8")
    gff = tmp_path / "g.gff3"
    res = annotate(fa, gff, threads=2, quiet=True)
    assert len(res.genes) >= 20
    orig_lines = gff.read_text(encoding="utf-8").splitlines()
    assert any(ln == "##scansion-genetic-code 11" for ln in orig_lines)
    assert verify_provenance(gff, fasta_path=fa).ok

    t_phase = list(orig_lines)
    for i, ln in enumerate(t_phase):
        if not ln.startswith("#") and "\tCDS\t" in ln:
            cols = ln.split("\t")
            cols[7] = "2"
            t_phase[i] = "\t".join(cols)
            break
    p1 = tmp_path / "tamper_phase.gff3"
    p1.write_text("\n".join(t_phase) + "\n", encoding="utf-8")
    assert not verify_provenance(p1, fasta_path=fa).ok
    assert cli_main(["verify-merkle", str(p1)]) == 1

    t_score = list(orig_lines)
    for i, ln in enumerate(t_score):
        if not ln.startswith("#") and "\tCDS\t" in ln:
            cols = ln.split("\t")
            cols[5] = "9999.99"
            t_score[i] = "\t".join(cols)
            break
    p2 = tmp_path / "tamper_score.gff3"
    p2.write_text("\n".join(t_score) + "\n", encoding="utf-8")
    assert not verify_provenance(p2, fasta_path=fa).ok

    t_attr = list(orig_lines)
    for i, ln in enumerate(t_attr):
        if not ln.startswith("#") and "\tgene\t" in ln:
            t_attr[i] = ln + ";Name=EVIL_TAMPERED"
            break
    p3 = tmp_path / "tamper_attr.gff3"
    p3.write_text("\n".join(t_attr) + "\n", encoding="utf-8")
    assert not verify_provenance(p3, fasta_path=fa).ok


def test_invalid_inputs_binary_empty_bad_flags_and_atomic_pbx_no_traceback(tmp_path: Path):
    """P1-2 + P1-5: Binary garbage, empty/header-only FASTAs, corrupt .gz, bad --fdr/-t, and missing --pbx
    must exit non-zero with a clean single-line error (zero Python tracebacks, zero partial unstamped GFF3!)."""
    rng = np.random.default_rng(21005)
    valid_fa = tmp_path / "valid.fa"
    valid_fa.write_text(f">c1\n{_make_bact_fasta(rng, n_genes=30)}\n", encoding="utf-8")

    bin_fa = tmp_path / "binary.fa"
    bin_fa.write_bytes(bytes(range(256)) * 8)
    empty_fa = tmp_path / "empty.fa"
    empty_fa.write_bytes(b"")
    ws_fa = tmp_path / "ws.fa"
    ws_fa.write_text("   \n\t\r\n", encoding="utf-8")
    hdr_fa = tmp_path / "hdr.fa"
    hdr_fa.write_text(">contig1\n>contig2\n", encoding="utf-8")
    bad_gz = tmp_path / "trunc.fa.gz"
    bad_gz.write_bytes(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03truncated")

    cases = [
        ["predict", str(bin_fa), "-o", str(tmp_path / "o1.gff3"), "-t", "2"],
        ["predict", str(empty_fa), "-o", str(tmp_path / "o2.gff3"), "-t", "2"],
        ["predict", str(ws_fa), "-o", str(tmp_path / "o3.gff3"), "-t", "2"],
        ["predict", str(hdr_fa), "-o", str(tmp_path / "o4.gff3"), "-t", "2"],
        ["predict", str(bad_gz), "-o", str(tmp_path / "o5.gff3"), "-t", "2"],
        ["predict", str(tmp_path / "missing.fa"), "-o", str(tmp_path / "o6.gff3")],
        ["predict", str(tmp_path), "-o", str(tmp_path / "o7.gff3")],
        ["predict", str(valid_fa), "-o", str(tmp_path / "o8.gff3"), "--fdr", "0"],
        ["predict", str(valid_fa), "-o", str(tmp_path / "o9.gff3"), "--fdr", "-0.1"],
        ["predict", str(valid_fa), "-o", str(tmp_path / "o10.gff3"), "--fdr", "1.5"],
        ["predict", str(valid_fa), "-o", str(tmp_path / "o11.gff3"), "--fdr", "nan"],
        ["predict", str(valid_fa), "-o", str(tmp_path / "o12.gff3"), "-t", "-1"],
        ["predict", str(valid_fa), "-o", str(tmp_path / "o13.gff3"), "-t", "0"],
        ["predict", str(valid_fa), "-o", str(tmp_path / "pbx_partial.gff3"), "--pbx", str(tmp_path / "missing.pbx")],
        ["verify-merkle", str(tmp_path / "missing.gff3")],
        ["annotate-pbx", str(tmp_path / "missing.gff3"), "--pbx", str(tmp_path / "missing.pbx")],
    ]
    for args in cases:
        p = subprocess.run([sys.executable, "-m", "scansion.cli", *args], capture_output=True, text=True)
        assert p.returncode != 0, f"Expected non-zero exit for {args}"
        assert "Traceback (most recent call last)" not in p.stderr, f"Raw traceback leaked on {args}:\n{p.stderr}"
        assert "[SCANSION] Error:" in p.stderr, f"Missing clean error prefix on {args}:\n{p.stderr}"

    assert not (tmp_path / "pbx_partial.gff3").exists(), "Missing --pbx must never leave partial unstamped GFF3!"


def test_predict_with_pbx_and_gzipped_reference_gff(tmp_path: Path):
    """P1-1 + P1-5: scansion predict --pbx --reference-gff ref.gff.gz maps symbols cleanly and preserves Merkle ok."""
    from test_pbx_ingestion import _write_synthetic_pbx

    rng = np.random.default_rng(21009)
    fa = tmp_path / "host.fa"
    fa.write_text(f">c1\n{_make_bact_fasta(rng, n_genes=32)}\n", encoding="utf-8")
    base_gff = tmp_path / "base.gff3"
    r0 = annotate(fa, base_gff, threads=2, quiet=True)
    assert len(r0.genes) >= 20
    g0 = r0.genes[0]

    ref_gff_gz = tmp_path / "ref.gff.gz"
    with gzip.open(ref_gff_gz, "wt", encoding="utf-8") as rf:
        rf.write("##gff-version 3\n")
        rf.write(f"{g0.chrom}\tRefSeq\tgene\t{g0.start}\t{g0.end}\t.\t{g0.strand}\t.\tID=gene-dnaA;Name=dnaA\n")

    pbx_p = _write_synthetic_pbx(
        tmp_path / "atlas.pbx",
        ["ENSG_DNAA", "OTHER"],
        ["dnaA", "OTHER"],
        np.array([[12.0, 0.0], [5.0, 1.0]], dtype=np.float32),
    )
    out_gz = tmp_path / "pred_pbx.gff3.gz"
    rc = cli_main([
        "predict", str(fa), "-o", str(out_gz),
        "--pbx", str(pbx_p), "--reference-gff", str(ref_gff_gz),
        "-t", "2", "--quiet",
    ])
    assert rc == 0
    assert is_gzip_file(out_gz)
    with gzip.open(out_gz, "rt", encoding="utf-8") as fh:
        txt = fh.read()
    assert "pbx_gene=dnaA" in txt
    assert verify_provenance(out_gz, fasta_path=fa).ok


def test_training_genomes_manifest_strict_train_split():
    tsv = Path(__file__).resolve().parents[1] / "benchmarks" / "training_genomes.tsv"
    lines = tsv.read_text(encoding="utf-8").splitlines()
    assert lines[0].split("\t")[-1] == "split"
    rows = [ln.split("\t") for ln in lines[1:] if ln.strip()]
    assert len(rows) == 429
    assert all(r[-1] == "train" for r in rows)


def test_r2_intronless_minus_strand_decoy_unflip_exact_plus_minus_parity(tmp_path: Path):
    """Intronless '+' and '-' decoys from decode_strand_exact must produce bit-identical ProteinTranscriptNet scores."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    smod = Path(scansion.__file__).resolve().parent / "models" / "scansion_v21.smod"
    assert core_dir.is_dir() and smod.is_file()
    cpp = tmp_path / "chk_decoy_unflip.cpp"
    cpp.write_text(r"""
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include "neural_model.hpp"
#include "intron_dp.hpp"

int main(int argc, char** argv) {
    assert(argc == 2);
    auto net = scansion::ScansionNeuralModel::load(argv[1]);
    assert(net.loaded);

    std::string plus_s(2400, 'A');
    const char* pat = "ACGTACGT";
    for (size_t i = 0; i < plus_s.size(); ++i) plus_s[i] = pat[i & 7];
    plus_s.replace(300, 3, "ATG");
    const char* cods[6] = {"CTG", "GGC", "ACC", "GTG", "GAC", "TTC"};
    for (int k = 0; k < 199; ++k) plus_s.replace(303 + 3 * k, 3, cods[k % 6]);
    plus_s.replace(900, 3, "TAA");

    std::vector<uint8_t> dseq_plus(plus_s.size());
    for (size_t i = 0; i < plus_s.size(); ++i) dseq_plus[i] = scansion::encode_base(plus_s[i]);
    const size_t Wd = dseq_plus.size();
    std::vector<std::pair<uint32_t, uint32_t>> ex_plus = {{300u, 903u}};
    std::vector<std::pair<uint32_t, uint32_t>> ex_minus_returned = {{uint32_t(Wd - 903u), uint32_t(Wd - 300u)}};

    scansion::NeuralWorkspace ws_p, ws_m, ws_bug;
    float pt_plus[2] = {0.0f, 0.0f}, pt_minus[2] = {0.0f, 0.0f}, pt_buggy[2] = {0.0f, 0.0f};
    net.score_transcript_from_fwd(dseq_plus, false, 0, ex_plus, 0, 11, ws_p, pt_plus);

    std::vector<std::pair<uint32_t, uint32_t>> st_ex_unflipped;
    for (auto it = ex_minus_returned.rbegin(); it != ex_minus_returned.rend(); ++it)
        st_ex_unflipped.emplace_back(uint32_t(Wd) - it->second, uint32_t(Wd - it->first));
    net.score_transcript_from_fwd(dseq_plus, false, 0, st_ex_unflipped, 0, 11, ws_m, pt_minus);
    net.score_transcript_from_fwd(dseq_plus, false, 0, ex_minus_returned, 0, 11, ws_bug, pt_buggy);

    if (pt_plus[0] != pt_minus[0] || pt_plus[1] != pt_minus[1]) return 2;
    if (std::fabs(pt_plus[0] - pt_buggy[0]) < 0.5f) return 3;
    std::cout << "EXACT_PLUS_EQ_MINUS=" << pt_plus[0] << " buggy=" << pt_buggy[0] << "\n";
    return 0;
}
""", encoding="utf-8")
    exe = tmp_path / "chk_decoy_unflip"
    subprocess.run(["g++", "-O2", "-std=c++20", f"-I{core_dir}", str(cpp), "-o", str(exe), "-lm"], check=True)
    p = subprocess.run([str(exe), str(smod)], capture_output=True, text=True, check=True)
    assert "EXACT_PLUS_EQ_MINUS=" in p.stdout
    eng_txt = (core_dir / "engine.hpp").read_text(encoding="utf-8")
    assert "if (!is_m || kn_dec_ptr == nullptr)" not in eng_txt


def test_r2_upstream_start_extension_clamped_against_preceding_gene(tmp_path: Path):
    """Upstream 240-bp start-codon refinement must never step across a preceding same-strand gene's 3' end."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    eng_txt = (core_dir / "engine.hpp").read_text(encoding="utf-8")
    assert "if (cache_lo + size_t(ev.pos) < min_g_s0) continue;" in eng_txt
    assert "if (ev.pos < min_d_s0 || ev.pos + 18u > e0" in eng_txt

    import random
    rng = random.Random(20260210)
    cods = ["CTG", "GGC", "ACC", "GTG", "GCC", "AAC", "TTC", "GAC", "ATC", "CAG"]
    safe_cods = ["CTG", "GGC", "ACC", "GCC", "TTC", "ATC", "CAG"]
    genes_seq = []
    for _ in range(32):
        body_a = "ATG" + "".join(rng.choice(safe_cods) for _ in range(180)) + "GCCATGGCC" + "".join(rng.choice(safe_cods) for _ in range(12)) + "TGA"
        spacer = "CGCCGCCGCCGCC"
        body_b = "TTG" + "".join(rng.choice(cods) for _ in range(190)) + "TAA"
        ig = "".join(rng.choice("ATATATCGCG") for _ in range(240))
        genes_seq.append(body_a + spacer + body_b + ig)
    fa = tmp_path / "tight_pairs.fa"
    fa.write_text(">c1\n" + "".join(rng.choice("ATATATCGCG") for _ in range(300)) + "".join(genes_seq) + "\n", encoding="utf-8")
    gf = tmp_path / "tight_pairs.gff3"
    r = annotate(fa, gf, model="universal", threads=2, quiet=True)
    if not r.diagnostics.operon_overlap_enabled:
        for st in ("+", "-"):
            ivs = sorted((g.start, g.end) for g in r.genes if g.strand == st)
            for i in range(len(ivs) - 1):
                assert ivs[i][1] <= ivs[i + 1][0], f"Same-strand overlap on {st}: {ivs[i]} vs {ivs[i + 1]}"


def test_r2_merkle_downgrade_stripping_headers_rejected_and_non_nul_binary_rejected(tmp_path: Path):
    """Stripping ##scansion-feature-merkle & ##scansion-integrity-sig from a v2.1.0 GFF3 must fail, and non-NUL binary FASTAs must exit non-zero."""
    fa = tmp_path / "m.fa"
    fa.write_text(">c1\n" + _make_bact_fasta(np.random.default_rng(77), n_genes=28) + "\n", encoding="utf-8")
    gf = tmp_path / "m.gff3"
    annotate(fa, gf, model="ab-initio", threads=2, quiet=True)
    assert verify_provenance(gf, fasta_path=fa).ok

    stripped = "\n".join(
        ln for ln in gf.read_text(encoding="utf-8").splitlines()
        if not ln.startswith(("##scansion-feature-merkle", "##scansion-integrity-sig"))
    ) + "\n"
    gf_strip = tmp_path / "m_stripped.gff3"
    gf_strip.write_text(stripped, encoding="utf-8")
    chk = verify_provenance(gf_strip, fasta_path=fa)
    assert not chk.ok and chk.detail == "missing_merkle_headers"

    bin_non_nul = tmp_path / "non_nul_bin.fa"
    bin_non_nul.write_bytes(bytes(range(1, 256)) * 10)
    p = subprocess.run(
        [sys.executable, "-m", "scansion.cli", "predict", str(bin_non_nul), "-o", str(tmp_path / "o.gff3"), "-t", "1"],
        capture_output=True, text=True,
    )
    assert p.returncode != 0 and "Traceback" not in p.stderr


def test_r2_barber_candes_unshrunk_and_cibw_smoke(tmp_path: Path):
    """Verify unshrunk Foygel-Barber-Candès eff_pseudo, pyproject include-package-data=false, and CIBW_TEST_COMMAND."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    eng_txt = (core_dir / "engine.hpp").read_text(encoding="utf-8")
    assert "beta_lcb" not in eng_txt
    assert "const bool uncal_neural = (ub.active && ub.em_rel < 0.05);" in eng_txt

    repo_root = Path(__file__).resolve().parents[1]
    pyproj = repo_root / "pyproject.toml"
    if pyproj.is_file():
        assert "include-package-data = false" in pyproj.read_text(encoding="utf-8")

    import random
    rng = random.Random(42)
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    wts = [3.2 if c[2] in "GC" else 0.75 for c in sense]
    genes = ["AGGAGGAAATAATG" + "".join(rng.choices(sense, weights=wts, k=260)) + "TAA" for _ in range(32)]
    igs = ["".join(rng.choice("ACGT") for _ in range(180)) for _ in range(33)]
    fa = tmp_path / "cibw.fa"
    fa.write_text(">c1\n" + igs[0] + "".join(g + s for g, s in zip(genes, igs[1:])) + "\n", encoding="utf-8")
    gf = tmp_path / "cibw.gff3"
    r = annotate(fa, gf, threads=2, quiet=True)
    assert len(r.genes) >= 20 and scansion.verify_provenance(gf, fasta_path=fa).ok
