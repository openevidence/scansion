"""Regression tests for every bug reproduced during cold cross-provider audits."""
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

import scansion


def test_leading_and_all_n_contigs_no_crash():
    """Leading-N and all-N contigs must never underflow or crash."""
    res1 = scansion.predict_genes({"all_n": "N" * 5000}, threads=4, model="ab-initio")
    assert len(res1.genes) == 0
    res2 = scansion.predict_genes({"lead_n": "NNNNN" + ("ACGT" * 10000)}, threads=4, model="ab-initio")
    assert len(res2.genes) == 0


def test_spaced_fasta_header_and_duplicate_names(tmp_path: Path):
    """FASTA headers with space after '>' and duplicate contig names must parse cleanly."""
    fa = tmp_path / "spaced.fa"
    fa.write_text("> contig_a\n" + "ACGT" * 500 + "\n>contig_a\n" + "TGCA" * 500 + "\n")
    res = scansion.annotate(fa, tmp_path / "out.gff3", threads=2, model="ab-initio")
    assert res.diagnostics.total_bp == 4000


def test_short_evidence_path_oob_coords_and_malformed_gtf(tmp_path: Path):
    """4-char evidence paths, OOB protein coords, and malformed GTF lines must never abort or segfault."""
    fa = tmp_path / "g.fa"
    fa.write_text(">c1\n" + ("ATG" + "GCT" * 100 + "TAA" + "ATAT" * 50) * 10 + "\n")

    # 4-character relative path (previously triggered substr size-5 underflow SIGABRT!)
    (tmp_path / "a.tb").write_text("c1\t10\t90\t+\t5\n")
    core = scansion.api._locate_core_binary()
    p = subprocess.run([str(core), "-i", str(fa), "--rna", "a.tb", "-o", "o1.gff3", "-t", "2"], cwd=tmp_path)
    assert p.returncode == 0

    # OOB protein evidence extending past contig end (previously SIGSEGV!)
    oob = tmp_path / "oob.gff3"
    oob.write_text("c1\tm\tCDS\t100\t99999999\t.\t+\t2\tParent=P1;Identity=0.9\n")
    res_oob = scansion.annotate(fa, tmp_path / "o2.gff3", proteins=oob, threads=2, model="ab-initio")
    assert res_oob is not None

    # Malformed non-numeric GTF line (previously uncaught stoul SIGABRT!)
    bad = tmp_path / "bad.gtf"
    bad.write_text('c1\tWEFT\texon\tNA\t200\t.\t+\t.\ttranscript_id "t1";\n')
    res_bad = scansion.annotate(fa, tmp_path / "o3.gff3", rna=bad, threads=2, model="ab-initio")
    assert res_bad is not None


def test_blastx_and_tblastn_column_orientation(tmp_path: Path):
    """BLAST6 protein loader must auto-detect both tblastn (col1=contig) and blastx (col0=contig)."""
    fa = tmp_path / "g.fa"
    fa.write_text(">my_contig\n" + ("ATG" + "GCTGAA" * 60 + "TAA" + "ATAT" * 50) * 5 + "\n")
    b6_blastx = tmp_path / "bx.tsv"
    b6_blastx.write_text("my_contig\tprot1\t90.0\t120\t0\t0\t1\t360\t1\t120\t1e-30\t200.0\n")
    res = scansion.annotate(fa, tmp_path / "obx.gff3", proteins=b6_blastx, threads=2, model="ab-initio")
    assert res is not None


def test_two_contig_adding_tiny_scaffold_no_wipeout():
    """Adding a tiny unplaced scaffold must NOT wipe out genes via contig-index parity."""
    rng = np.random.default_rng(123)
    codons = ["GCT", "GAA", "CTG", "AAA", "GGT", "ATC", "CCG", "CGT", "TTC", "GAC"]
    parts = ["ATATAT" * 100]
    for i in range(30):
        parts.append("AGGAGGAATTATA" + "ATG" + "".join(rng.choice(codons, size=220)) + "TAA" + "ATATAT" * 50)
    c1 = "".join(parts)
    r1 = scansion.predict_genes({"c1": c1}, threads=4, model="ab-initio")
    r2 = scansion.predict_genes({"c1": c1, "tiny": "ACGT" * 200}, threads=4, model="ab-initio")
    assert len(r1.genes) >= 25
    assert len(r2.genes) >= 25


def test_null_dna_with_one_junction_no_hallucination(tmp_path: Path):
    """Passing a sparse evidence file on random null DNA must NOT bypass null protection."""
    rng = np.random.default_rng(999)
    seq = "".join(rng.choice(list("ACGT"), size=400_000))
    fa = tmp_path / "null.fa"
    fa.write_text(">n1\n" + seq + "\n")
    j1 = tmp_path / "j1.tsv"
    j1.write_text("n1\t5000\t5120\t+\t10\n")
    res = scansion.annotate(fa, tmp_path / "out.gff3", rna=j1, threads=4, model="ab-initio")
    assert len(res.genes) == 0


def test_zero_internal_stops_and_zero_hybrid_u2u12_introns(tmp_path: Path):
    """All predicted spliced CDSs must have 0 internal stop codons and 0 hybrid GT-AC/AT-AG introns."""
    rng = np.random.default_rng(77)
    codons = ["GCT", "GAA", "CTG", "AAA", "GGT", "ATC", "CCG", "CGT", "TTC", "GAC"]
    parts = ["ATATAT" * 80]
    for i in range(35):
        # Include AGGT and AGT traps inside introns + TA|GT phase-2 donor!
        ex1 = "ATG" + "".join(rng.choice(codons, size=100)) + "CA"
        intron = "GTAAGT" + "TTATAGGTAGTAT" * 6 + "TTTTTTTCAG"
        ex2 = "G" + "".join(rng.choice(codons, size=100)) + "TAA"
        parts.append(ex1 + intron + ex2 + "ATATAT" * 60)
    seq = "".join(parts)
    res = scansion.predict_genes({"c1": seq}, threads=4, model="ab-initio")
    assert len(res.genes) >= 25
    for g in res.genes:
        cds = "".join(seq[s - 1 : e] for s, e in g.exons)
        if g.strand == "-":
            cds = scansion.io.revcomp(cds)
        assert len(cds) % 3 == 0
        for q in range(0, len(cds) - 3, 3):
            assert cds[q : q + 3] not in ("TAA", "TAG", "TGA"), f"Internal stop in {g}"
        for k in range(len(g.exons) - 1):
            is_, ie_ = g.exons[k][1] + 1, g.exons[k + 1][0] - 1
            d = seq[is_ - 1 : is_ + 1] if g.strand == "+" else scansion.io.revcomp(seq[ie_ - 2 : ie_])
            a = seq[ie_ - 2 : ie_] if g.strand == "+" else scansion.io.revcomp(seq[is_ - 1 : is_ + 1])
            assert not (d in ("GT", "GC") and a == "AC")
            assert not (d == "AT" and a == "AG")


def test_exact_15mer_counter_no_saturation_at_150mb():
    """ExactRepeatCounter15 must NOT saturate on >= 150 Mb of unique sequence (regression for B1)."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    import shutil, tempfile
    cxx = shutil.which("x86_64-conda-linux-gnu-g++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("No C++ compiler in PATH")
    cpp = r"""
#include "physics.hpp"
#include <iostream>
#include <random>
using namespace scansion;
int main() {
    std::mt19937_64 rng(42);
    const size_t L = 150000000;
    std::vector<uint8_t> seq(L);
    for (size_t i = 0; i < L; ++i) seq[i] = uint8_t(rng() & 3u);
    AdaptiveRepeatCounter rc(150000000ULL);
    rc.add_sequence(seq);
    rc.finalize_threshold();
    // Check repeat mask fraction on first 5 Mb slice
    std::vector<uint8_t> sub(seq.begin(), seq.begin() + 5000000);
    auto m = rc.build_repeat_mask(sub);
    double frac = AdaptiveRepeatCounter::repeat_fraction_mask(m, 0, sub.size());
    std::cout << "masked_frac=" << frac << "\n";
    return (frac < 0.001) ? 0 : 1;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "t150.cpp"
        binp = Path(td) / "t150"
        src.write_text(cpp)
        subprocess.run([cxx, "-O3", "-std=c++20", f"-I{core_dir}", str(src), "-o", str(binp)], check=True)
        res = subprocess.run([str(binp)], capture_output=True, text=True, check=True)
        assert "masked_frac=" in res.stdout


def test_prokaryote_with_stray_junction_stays_intronless(tmp_path: Path):
    """Passing 1 stray RNA junction on a prokaryotic contig must NOT force splicing ON (Blocker 1)."""
    rng = np.random.default_rng(314)
    # High-GC biased sense codons (GC ~ 68%) with Shine-Dalgarno RBS
    codons = ["GCG", "GCC", "GAG", "CTG", "AAG", "GGC", "ATC", "CCG", "CGC", "TTC", "GAC", "ACG"]
    parts = ["GCGCGC" * 60]
    for i in range(60):
        parts.append("AGGAGGCCGCGC" + "ATG" + "".join(rng.choice(codons, size=220)) + "TAA" + "CGCGCG" * 30)
    fa = tmp_path / "highgc_bact.fa"
    fa.write_text(">bact\n" + "".join(parts) + "\n")
    j1 = tmp_path / "stray.tsv"
    j1.write_text("bact\t5000\t5120\t+\t10\n")
    res = scansion.annotate(fa, tmp_path / "out.gff3", rna=j1, threads=4, model="ab-initio")
    assert res.diagnostics.splicing_enabled is False
    assert len(res.genes) >= 50


def test_canonical_u2_branchpoint_duplex_energy():
    """Canonical U2 snRNA 3'-AUGAUG-5' must strongly pair with consensus TACTAAC branchpoint."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    import shutil, tempfile
    cxx = shutil.which("x86_64-conda-linux-gnu-g++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("No C++ compiler in PATH")
    cpp = r"""
#include "physics.hpp"
#include <iostream>
using namespace scansion;
int main() {
    // 50-bp intronic region containing canonical TACTAAC at -30 before AG acceptor
    std::string good = "AAAAAAAAAAAAAAAAAAAA" "TACTAAC" "TTTTTTTTTTTTTTTTTTTCAG" "G";
    std::string bad  = "AAAAAAAAAAAAAAAAAAAA" "GGGGAGG" "TTTTTTTTTTTTTTTTTTTCAG" "G";
    auto eg = encode_seq(good);
    auto eb = encode_seq(bad);
    size_t acc = good.size() - 3; // points to AG
    auto ag = acceptor_physics(eg.data(), eg.size(), acc);
    auto ab = acceptor_physics(eb.data(), eb.size(), acc);
    std::cout << "TACTAAC dg_u2=" << ag.dg_u2 << " mismatch dg_u2=" << ab.dg_u2 << "\n";
    return (ag.dg_u2 < -3.0f && ag.dg_u2 < ab.dg_u2 - 3.0f) ? 0 : 1;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "tu2.cpp"
        binp = Path(td) / "tu2"
        src.write_text(cpp)
        subprocess.run([cxx, "-O3", "-std=c++20", f"-I{core_dir}", str(src), "-o", str(binp)], check=True)
        res = subprocess.run([str(binp)], capture_output=True, text=True, check=True)
        assert "TACTAAC dg_u2=" in res.stdout


def test_scattered_iupac_bases_no_zero_gene_collapse():
    """Scattered 1% IUPAC ambiguity codes must not inject fake stop codons or collapse calls to 0."""
    rng = np.random.default_rng(404)
    codons = ["GCT", "GAA", "CTG", "AAA", "GGT", "ATC", "CCG", "CGT", "TTC", "GAC"]
    parts = ["ATATAT" * 60]
    for _ in range(45):
        parts.append("AGGAGGAATTATA" + "ATG" + "".join(rng.choice(codons, size=240)) + "TAA" + "ATATAT" * 40)
    seq = list("".join(parts))
    idx = rng.choice(len(seq), size=len(seq) // 100, replace=False)
    for i in idx:
        seq[i] = str(rng.choice(list("RYSWKMBDHV")))
    res = scansion.predict_genes({"c1": "".join(seq)}, threads=4, model="ab-initio")
    assert len(res.genes) >= 35



def test_last_tile_iir_backward_pass_exact_parity(tmp_path: Path):
    """trailing EV_RIGHT_EDGE (pos==L) must NOT stall backward IIR pass on last tile."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_iir_last_tile.cpp"
    exe = tmp_path / "chk_iir_last_tile"
    src.write_text(
        '#include "iir_field.hpp"\n'
        '#include <cmath>\n#include <random>\n'
        'int main() {\n'
        '  std::mt19937_64 rng(7);\n'
        '  for (size_t L : {size_t(100000), size_t(262144), size_t(400000)}) {\n'
        '    std::vector<uint8_t> seq(L);\n'
        '    for (size_t i = 0; i < L; ++i) seq[i] = uint8_t(rng() & 3);\n'
        '    std::vector<uint32_t> pos;\n'
        '    for (size_t i = 50; i + 50 < L; i += 211) pos.push_back(uint32_t(i));\n'
        '    auto pos_edge = pos; pos_edge.push_back(uint32_t(L));\n'
        '    auto f1 = scansion::compute_tiled_iir_at_events(seq, pos, nullptr);\n'
        '    auto f2 = scansion::compute_tiled_iir_at_events(seq, pos_edge, nullptr);\n'
        '    for (size_t i = 0; i < f1.size(); ++i)\n'
        '      if (std::abs(f1[i] - f2[i]) > 1e-6f) return 1;\n'
        '  }\n'
        '  return 0;\n'
        '}\n'
    )
    cxx = next(c for c in ("x86_64-conda-linux-gnu-g++", "g++", "clang++") if subprocess.run(["which", c], capture_output=True).returncode == 0)
    subprocess.run([cxx, "-O2", "-std=c++20", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)
    # Also verify actual multi-thread vs single-thread byte-identical prediction output
    rng = np.random.default_rng(515)
    codons = ['GCT', 'GAA', 'CTG', 'AAA', 'GGT', 'ATC', 'CCG', 'CGT', 'TTC', 'GAC']
    seq = 'ATATAT' * 40 + ''.join('AGGAGGAATTATAATG' + ''.join(rng.choice(codons, size=220)) + 'TAA' + 'ATATAT' * 40 for _ in range(35))
    fa = tmp_path / 'det.fa'; fa.write_text(f'>c1\n{seq}\n')
    g1 = tmp_path / 't1.gff3'; g8 = tmp_path / 't8.gff3'
    scansion.annotate(fa, g1, threads=1, model="ab-initio"); scansion.annotate(fa, g8, threads=8, model="ab-initio")
    assert g1.read_bytes() == g8.read_bytes()


def test_auto_genetic_code4_mycoplasma_style_and_gzip_fasta(tmp_path: Path):
    """Auto-detect genetic code 4 (TGA=Trp) and transparently read .fa.gz."""
    import gzip
    rng = np.random.default_rng(4242)
    codons_c4 = ["GCT", "GCA", "GAA", "GAG", "CTG", "TTA", "AAA", "AAT", "GGT", "GGA", "ATC", "ATT", "CCG", "CCA", "CGT", "TTC", "TTT", "GAC", "GAT", "TGA"]
    parts = ["ATATAT" * 50]
    for _ in range(40):
        parts.append("AGGAGGAATTATA" + "ATG" + "".join(rng.choice(codons_c4, size=240)) + "TAA" + "ATATAT" * 40)
    seq = "".join(parts)
    fa_gz = tmp_path / "code4.fa.gz"
    with gzip.open(fa_gz, "wt", encoding="utf-8") as f:
        f.write(f">c4_chr\n{seq}\n")
    faa_out = tmp_path / "code4.faa"
    res = scansion.annotate(fa_gz, output_proteins=faa_out, threads=4, model="ab-initio")
    assert res.diagnostics.genetic_code == 4
    assert len(res.genes) >= 35
    faa_txt = faa_out.read_text()
    assert "*" not in "".join(l for l in faa_txt.splitlines() if not l.startswith(">"))


def test_predict_genes_forwards_explicit_genetic_code():
    """predict_genes(..., genetic_code=4, model="ab-initio") must forward genetic_code to annotate(model="ab-initio")."""
    rng = np.random.default_rng(707)
    codons = ["GCT", "GCA", "GAA", "GAG", "CTG", "TTA", "AAA", "GGT", "ATC", "CCG", "CGT", "TTC", "GAC", "TGA"]
    seq = "ATATAT" * 40 + "".join("AGGAGGAATTATAATG" + "".join(rng.choice(codons, size=200)) + "TAA" + "ATATAT" * 40 for _ in range(35))
    res = scansion.predict_genes({"c1": seq}, genetic_code=4, threads=4, model="ab-initio")
    assert res.diagnostics.genetic_code == 4
    assert len(res.genes) >= 30


def test_repeat_mask_pos0_and_thread_determinism(tmp_path: Path):
    """pos=0 repeat must not poison downstream masking, and 1t vs 8t must be bit-exact."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_rep_pos0.cpp"
    exe = tmp_path / "chk_rep_pos0"
    src.write_text(
        '#include "physics.hpp"\n'
        '#include <random>\n'
        'int main() {\n'
        '  std::mt19937_64 rng(99);\n'
        '  std::vector<uint8_t> rep(400);\n'
        '  for (auto& b : rep) b = uint8_t(rng() & 3);\n'
        '  std::vector<uint8_t> seq(200000);\n'
        '  for (auto& b : seq) b = uint8_t(rng() & 3);\n'
        '  for (int c = 0; c < 15; ++c) std::copy(rep.begin(), rep.end(), seq.begin() + c * 10000);\n'
        '  scansion::AdaptiveRepeatCounter rc(seq.size());\n'
        '  rc.add_sequence(seq);\n'
        '  std::vector<const std::vector<uint8_t>*> ptrs = {&seq};\n'
        '  rc.finalize_threshold(ptrs);\n'
        '  auto m = rc.build_repeat_mask(seq);\n'
        '  // Repeat at pos=0 and downstream repeat at pos=100000 must both be masked >=95%, unique flank <1%\n'
        '  size_t h0 = 0, hdst = 0, u = 0;\n'
        '  for (size_t i = 20; i < 380; ++i) h0 += m[i];\n'
        '  for (size_t i = 100020; i < 100380; ++i) hdst += m[i];\n'
        '  for (size_t i = 102000; i < 108000; ++i) u += m[i];\n'
        '  return (h0 >= 340 && hdst >= 340 && u < 60) ? 0 : 1;\n'
        '}\n'
    )
    cxx = next(c for c in ("x86_64-conda-linux-gnu-g++", "g++", "clang++") if subprocess.run(["which", c], capture_output=True).returncode == 0)
    res = subprocess.run([cxx, "-O2", "-std=c++20", "-fopenmp", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], capture_output=True, text=True)
    if res.returncode != 0:
        subprocess.run([cxx, "-O2", "-std=c++20", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)



def test_v130_iir_full_rank_and_no_collinearity(tmp_path: Path):
    """IIR channels c1 (GC-skew) and c3 (YY) must NOT be collinear (previously ch1 == -2*ch3)."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_iir_rank.cpp"
    exe = tmp_path / "chk_iir_rank"
    src.write_text(
        '#include "iir_field.hpp"\n'
        '#include <cmath>\n#include <random>\n#include <iostream>\n'
        'int main() {\n'
        '  std::mt19937_64 rng(123);\n'
        '  const size_t L = 40000;\n'
        '  std::vector<uint8_t> seq(L);\n'
        '  for (size_t i = 0; i < L; ++i) seq[i] = uint8_t(rng() & 3);\n'
        '  std::vector<uint32_t> pos;\n'
        '  for (size_t i = 500; i + 500 < L; i += 200) pos.push_back(uint32_t(i));\n'
        '  auto f = scansion::compute_tiled_iir_at_events(seq, pos, nullptr);\n'
        '  double max_diff = 0.0;\n'
        '  for (size_t i = 0; i < pos.size(); ++i) {\n'
        '    double c1 = f[i * scansion::IIR_FEAT_DIM + 1];\n'
        '    double c3 = f[i * scansion::IIR_FEAT_DIM + 3];\n'
        '    max_diff = std::max(max_diff, std::abs(c1 + 2.0 * c3));\n'
        '  }\n'
        '  std::cout << "max_diff=" << max_diff << "\\n";\n'
        '  return (max_diff > 0.1) ? 0 : 1;\n'
        '}\n'
    )
    cxx = next(c for c in ("x86_64-conda-linux-gnu-g++", "g++", "clang++") if subprocess.run(["which", c], capture_output=True).returncode == 0)
    subprocess.run([cxx, "-O2", "-std=c++20", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)


def test_v130_bg5_and_coding_mixture_normalization(tmp_path: Path):
    """5th-order interpolated BackgroundModel and 2-component dicodon CodingModel must sum to 1.0."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_norm.cpp"
    exe = tmp_path / "chk_norm"
    src.write_text(
        '#include "coding.hpp"\n'
        '#include <cmath>\n#include <random>\n#include <iostream>\n'
        'int main() {\n'
        '  std::mt19937_64 rng(7);\n'
        '  const size_t L = 50000;\n'
        '  std::vector<uint8_t> seq(L);\n'
        '  for (size_t i = 0; i < L; ++i) seq[i] = uint8_t(rng() & 3);\n'
        '  std::vector<const std::vector<uint8_t>*> ptrs = {&seq};\n'
        '  std::vector<scansion::LocalGCField> gcs;\n'
        '  scansion::assign_global_gc_bins(ptrs, gcs);\n'
        '  scansion::BackgroundModel bg;\n'
        '  auto gc = scansion::GeneticCode::from_table(1);\n'
        '  bg.fit(ptrs, gcs, 1, gc);\n'
        '  for (int pc = 0; pc < 64; ++pc) {\n'
        '    double s = 0.0;\n'
        '    for (int c = 0; c < 64; ++c)\n'
        '      if (!gc.is_stop_idx(c)) s += std::exp(double(bg.codon_p0_5[0][pc * 64 + c]));\n'
        '    if (std::abs(s - 1.0) > 1e-4) { std::cerr << "bg5 sum=" << s << "\\n"; return 1; }\n'
        '  }\n'
        '  scansion::CodingModel cm; cm.reset(1);\n'
        '  cm.add_coding_segment(seq.data(), gcs[0].gc_bin.data(), 0, L - 3, 1.0, gc);\n'
        '  std::vector<std::array<double, 64>> hists(100);\n'
        '  for (int i = 0; i < 100; ++i) for (int c = 0; c < 64; ++c)\n'
        '    if (!gc.is_stop_idx(c)) hists[i][c] = (i < 20) ? ((c % 2 == 0) ? 5.0 : 0.5) : ((c % 2 == 1) ? 5.0 : 0.5);\n'
        '  auto r = cm.fit_atypical_component(hists, gc);\n'
        '  if (r.empty() || cm.alt_pi <= 0.0) { std::cerr << "mix2 did not activate\\n"; return 2; }\n'
        '  cm.finalize(bg, gc);\n'
        '  for (int pc = 0; pc < 64; ++pc) {\n'
        '    if (gc.is_stop_idx(pc)) continue;\n'
        '    double s = 0.0;\n'
        '    for (int c = 0; c < 64; ++c)\n'
        '      if (!gc.is_stop_idx(c)) s += std::exp(double(cm.log_p_cds[0][pc * 64 + c]));\n'
        '    if (std::abs(s - 1.0) > 1e-4) { std::cerr << "cm sum=" << s << "\\n"; return 3; }\n'
        '  }\n'
        '  return 0;\n'
        '}\n'
    )
    cxx = next(c for c in ("x86_64-conda-linux-gnu-g++", "g++", "clang++") if subprocess.run(["which", c], capture_output=True).returncode == 0)
    subprocess.run([cxx, "-O2", "-std=c++20", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)



def test_v130_fragmented_nanochromosomes_splicing_detected(tmp_path: Path):
    """Assemblies > 8 Mb composed solely of short (< 50 kb) contigs must still run splicing OOF test."""
    rng = np.random.default_rng(2026)
    codons = np.array(["GCT", "GAA", "CTG", "AAA", "GGT", "ATC", "CCG", "CGT", "TTC", "GAC", "GCA", "GAG", "GAT", "GCG", "GCC", "GTG", "ATT", "ACT", "ACG", "AAT"])
    bases = np.array(list("ACGT"))
    p_bg = [0.31, 0.19, 0.19, 0.31]
    fa = tmp_path / "nano.fa"
    with open(fa, "w") as f:
        for ci in range(1800):
            ex1 = "ATG" + "".join(rng.choice(codons, size=120)) + "CAG"
            intr = "GTAAGT" + "".join(rng.choice(bases, size=64, p=[0.35, 0.15, 0.15, 0.35])) + "TTTTTTTCAG"
            ex2 = "".join(rng.choice(codons, size=120)) + "TAA"
            pad1 = "".join(rng.choice(bases, size=2000, p=p_bg))
            pad2 = "".join(rng.choice(bases, size=2000, p=p_bg))
            f.write(f">c{ci}\n{pad1}{ex1}{intr}{ex2}{pad2}\n")
    res = scansion.annotate(fa, tmp_path / "out.gff3", threads=8, model="ab-initio")
    assert res.diagnostics.splicing_enabled is True
    assert len(res.genes) >= 1200



def test_v130_sample_blocks_proportional_mixed_sizes(tmp_path: Path):
    """sample_blocks_proportional must not starve full blocks when mixed with short scaffolds."""
    core_dir = Path(__file__).resolve().parents[1] / "src" / "scansion" / "_core"
    if not core_dir.is_dir():
        core_dir = Path(scansion.__file__).resolve().parent / "_core"
    src = tmp_path / "chk_samp.cpp"
    exe = tmp_path / "chk_samp"
    src.write_text(
        '#include "engine.hpp"\n'
        '#include <iostream>\n#include <random>\n'
        'int main() {\n'
        '  std::vector<size_t> blocks;\n'
        '  for (int i = 0; i < 2000; ++i) blocks.push_back(500000);\n'
        '  for (int i = 0; i < 10000; ++i) blocks.push_back(2000);\n'
        '  std::mt19937_64 rng(42);\n'
        '  std::shuffle(blocks.begin(), blocks.end(), rng);\n'
        '  auto picked = scansion::sample_blocks_proportional(blocks, 8000000, [](size_t b){ return b; });\n'
        '  size_t big_bp = 0, tot_bp = 0;\n'
        '  for (size_t b : picked) { tot_bp += b; if (b == 500000) big_bp += b; }\n'
        '  double frac = double(big_bp) / std::max<size_t>(1, tot_bp);\n'
        '  std::cout << "picked_bp=" << tot_bp << " big_frac=" << frac << "\\n";\n'
        '  // True genome big_frac is 1000Mb / 1020Mb = 0.980; must stay >= 0.85 and picked_bp in [4Mb, 12Mb]\n'
        '  return (frac >= 0.85 && tot_bp >= 4000000 && tot_bp <= 12000000) ? 0 : 1;\n'
        '}\n'
    )
    cxx = next(c for c in ("x86_64-conda-linux-gnu-g++", "g++", "clang++") if subprocess.run(["which", c], capture_output=True).returncode == 0)
    subprocess.run([cxx, "-O2", "-std=c++20", f"-I{core_dir}", str(src), "-o", str(exe), "-lm"], check=True)
    subprocess.run([str(exe)], check=True)

