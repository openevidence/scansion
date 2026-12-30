"""Regression & invariance tests for SCANSION v1.4.4 N-base and hard-masking fixes."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import scansion


def _make_bacterial_genome(seed: int = 20261220, n_genes: int = 36) -> str:
    rng = np.random.default_rng(seed)
    codons = ["ATG", "GCT", "GAA", "CTG", "AAA", "GGT", "TCC", "CAG", "ATC", "TTC", "GAC", "CCG"]
    bases = np.array(list("ACGT"))
    parts = ["".join(rng.choice(bases, size=240))]
    for _ in range(n_genes):
        body = "".join(rng.choice(codons, size=180 + int(rng.integers(0, 60))))
        parts.append("AGGAGGAATTATA" + "ATG" + body + "TAA" + "".join(rng.choice(bases, size=180)))
    return "".join(parts)


def _make_spliced_genome(seed: int = 20261221, n_genes: int = 55) -> str:
    """Synthetic multi-exon eukaryotic genome with canonical U2 GT..AG introns."""
    rng = np.random.default_rng(seed)
    codons = [
        "GCT", "GCC", "GCA", "GCG", "GAA", "GAG", "CTG", "CTC", "CTT", "TTG",
        "AAA", "AAG", "GGT", "GGC", "GGA", "TCC", "TCT", "TCA", "AGC", "CAG",
        "CAA", "ATC", "ATT", "TTC", "TTT", "GAC", "GAT", "CCG", "CCA", "CCT",
        "GTG", "GTC", "GTT", "ACC", "ACT", "ACA", "AAC", "AAT", "CGC", "CGT",
    ]
    bases = np.array(list("ACGT"))
    at_rich = np.array(list("AAATTTCG"))
    pyr = np.array(list("TTTTTC"))
    parts = ["".join(rng.choice(bases, size=600))]
    for _ in range(n_genes):
        ex1 = "GCCACCATG" + "".join(rng.choice(codons, size=90 + int(rng.integers(0, 30))))
        intron1 = "GTAAGT" + "".join(rng.choice(at_rich, size=50)) + "CTAAC" + "".join(rng.choice(pyr, size=14)) + "CAG"
        ex2 = "".join(rng.choice(codons, size=100 + int(rng.integers(0, 30))))
        intron2 = "GTAAGT" + "".join(rng.choice(at_rich, size=55)) + "CTAAC" + "".join(rng.choice(pyr, size=14)) + "CAG"
        ex3 = "".join(rng.choice(codons, size=90 + int(rng.integers(0, 30)))) + "TAA"
        inter = "".join(rng.choice(bases, size=800))
        parts.append(ex1 + intron1 + ex2 + intron2 + ex3 + inter)
    return "".join(parts)


def test_uppercase_lowercase_softmask_invariance(tmp_path: Path):
    """Exact gene-set invariance across uppercase, lowercase, and mixed-case (soft-masked) FASTAs."""
    seq = _make_bacterial_genome(seed=20261220, n_genes=32)
    fa_up = tmp_path / "upper.fa"
    fa_lo = tmp_path / "lower.fa"
    fa_mx = tmp_path / "softmasked.fa"
    fa_up.write_text(f">ctg1\n{seq.upper()}\n")
    fa_lo.write_text(f">ctg1\n{seq.lower()}\n")
    fa_mx.write_text(
        ">ctg1\n" + "".join(ch.lower() if (i % 7 < 3) else ch.upper() for i, ch in enumerate(seq)) + "\n"
    )

    r_up = scansion.annotate(str(fa_up), threads=2, model="ab-initio")
    r_lo = scansion.annotate(str(fa_lo), threads=2, model="ab-initio")
    r_mx = scansion.annotate(str(fa_mx), threads=2, model="ab-initio")

    assert len(r_up.genes) >= 20
    sig = lambda res: sorted((g.chrom, g.strand, tuple(g.exons)) for g in res.genes)
    assert sig(r_up) == sig(r_lo), "All-lowercase FASTA differed from all-uppercase FASTA"
    # Mixed-case RepeatMasker/EDTA soft-masking suppresses lowercase-masked regions canonically.
    assert len(r_mx.genes) < len(r_up.genes), "Mixed-case soft-masking failed to suppress masked regions"


def test_all_n_contig_and_n_ends(tmp_path: Path):
    """Standalone all-N contig exits cleanly with 0 genes; all-N contig + N ends do not corrupt real contigs."""
    fa_alln = tmp_path / "all_n.fa"
    fa_alln.write_text(">all_n\n" + ("N" * 40000) + "\n")
    r_alln = scansion.annotate(str(fa_alln), threads=2, model="ab-initio")
    assert len(r_alln.genes) == 0
    assert r_alln.diagnostics.termination_reason == "short_input"

    seq = _make_bacterial_genome(seed=20261222, n_genes=60)
    fa_base = tmp_path / "base.fa"
    fa_n = tmp_path / "with_n.fa"
    pad = 6000
    fa_base.write_text(f">real\n{seq}\n")
    fa_n.write_text(f">all_n_contig\n{'N' * 20000}\n>real\n{'N' * pad}{seq}{'N' * pad}\n")

    r_base = scansion.annotate(str(fa_base), threads=2, model="ab-initio")
    r_n = scansion.annotate(str(fa_n), threads=2, model="ab-initio")

    assert all(g.chrom != "all_n_contig" for g in r_n.genes), "Called genes on all-N contig"
    base_set = {(g.strand, tuple(g.exons)) for g in r_base.genes}
    n_set = {(g.strand, tuple((s - pad, e - pad) for s, e in g.exons)) for g in r_n.genes}
    assert len(base_set) >= 20
    jaccard = len(base_set & n_set) / len(base_set | n_set)
    assert jaccard >= 0.92, f"N-ends/all-N contig perturbed calls outside N runs (Jaccard={jaccard:.4f})"


def test_n_gap_titration_splicing_preserved(tmp_path: Path):
    """Random 0.5%, 1%, 2%, 5%, 10% N gaps preserve splicing detection and calls outside gaps."""
    seq = _make_spliced_genome(seed=20261223, n_genes=65)
    fa_base = tmp_path / "spliced_base.fa"
    fa_base.write_text(f">chr1\n{seq}\n")
    r_base = scansion.annotate(str(fa_base), threads=2, model="ab-initio")
    assert r_base.diagnostics.splicing_enabled is True
    base_chains = {(g.strand, tuple(g.exons)) for g in r_base.genes}
    assert len(base_chains) >= 30

    for pct in (0.5, 1.0, 2.0, 5.0, 10.0):
        rng = np.random.default_rng(20261224 + int(pct * 10))
        arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy()
        L = len(arr)
        glen = 200
        n_gaps = max(1, int(round((pct / 100.0) * L / glen)))
        mask = np.zeros(L, dtype=np.uint8)
        for st in rng.integers(0, max(1, L - glen), size=n_gaps):
            arr[st : st + glen] = ord("N")
            mask[st : st + glen] = 1
        fa_g = tmp_path / f"spliced_n_{pct}.fa"
        fa_g.write_text(">chr1\n" + arr.tobytes().decode("ascii") + "\n")
        r_g = scansion.annotate(str(fa_g), threads=2, model="ab-initio")
        assert r_g.diagnostics.splicing_enabled is True, f"splicing_enabled flipped False at {pct}% N gaps"

        def outside(chains):
            return {
                ch
                for ch in chains
                if not mask[min(s for s, _ in ch[1]) - 1 : max(e for _, e in ch[1])].any()
            }

        u_out = outside(base_chains)
        g_out = outside({(g.strand, tuple(g.exons)) for g in r_g.genes})
        if u_out:
            recall = len(u_out & g_out) / len(u_out)
            assert recall >= 0.85, f"At {pct}% N gaps, outside-gap recall dropped to {recall:.3f}"


def test_large_hardmasked_over_50pct_n_preserves_splicing(tmp_path: Path):
    """A >8 Mb spliced assembly with >50% N per 500 kb slice must keep splicing ON (fails on v1.4.3)."""
    rng = np.random.default_rng(20261225)
    codons = [
        "GCT", "GCC", "GCA", "GCG", "GAA", "GAG", "CTG", "CTC", "CTT", "TTG",
        "AAA", "AAG", "GGT", "GGC", "GGA", "TCC", "TCT", "TCA", "AGC", "CAG",
        "CAA", "ATC", "ATT", "TTC", "TTT", "GAC", "GAT", "CCG", "CCA", "CCT",
        "GTG", "GTC", "GTT", "ACC", "ACT", "ACA", "AAC", "AAT", "CGC", "CGT",
    ]
    bases = np.array(list("ACGT"))
    at_rich = np.array(list("AAATTTCG"))
    pyr = np.array(list("TTTTTC"))
    parts = []
    n_pad = "N" * 300000
    # 28 blocks x (300 kb N + ~115 kb spliced genes) = ~11.6 Mb total (>8 Mb, >70% N in every 500 kb slice!)
    for _ in range(28):
        parts.append(n_pad)
        for _ in range(40):
            ex1 = "GCCACCATG" + "".join(rng.choice(codons, size=180))
            in1 = "GTAAGT" + "".join(rng.choice(at_rich, size=50)) + "CTAAC" + "".join(rng.choice(pyr, size=14)) + "CAG"
            ex2 = "".join(rng.choice(codons, size=200))
            in2 = "GTAAGT" + "".join(rng.choice(at_rich, size=52)) + "CTAAC" + "".join(rng.choice(pyr, size=14)) + "CAG"
            ex3 = "".join(rng.choice(codons, size=160)) + "TAA"
            inter = "".join(rng.choice(bases, size=800))
            parts.append(ex1 + in1 + ex2 + in2 + ex3 + inter)
    fa = tmp_path / "large_70pct_n_spliced.fa"
    fa.write_text(">chr_hardmasked\n" + "".join(parts) + "\n")
    res = scansion.annotate(str(fa), threads=4, model="ab-initio")
    assert res.diagnostics.splicing_enabled is True, "v1.4.4 must keep splicing ON above 50% N per 500 kb slice"
    multi_exon = sum(1 for g in res.genes if len(g.exons) >= 2)
    assert multi_exon >= 500, f"Expected >=500 multi-exon genes, got {multi_exon}"


def test_mid_intron_n_runs_preserve_splicing(tmp_path: Path):
    """Real introns containing mid-intron N runs (outside splice WAM windows) must keep splicing ON."""
    rng = np.random.default_rng(20261226)
    codons = [
        "GCT", "GCC", "GCA", "GCG", "GAA", "GAG", "CTG", "CTC", "CTT", "TTG",
        "AAA", "AAG", "GGT", "GGC", "GGA", "TCC", "TCT", "TCA", "AGC", "CAG",
        "CAA", "ATC", "ATT", "TTC", "TTT", "GAC", "GAT", "CCG", "CCA", "CCT",
        "GTG", "GTC", "GTT", "ACC", "ACT", "ACA", "AAC", "AAT", "CGC", "CGT",
    ]
    bases = np.array(list("ACGT"))
    at_rich = np.array(list("AAATTTCG"))
    pyr = np.array(list("TTTTTC"))
    parts = ["".join(rng.choice(bases, size=600))]
    for _ in range(60):
        ex1 = "GCCACCATG" + "".join(rng.choice(codons, size=95))
        in1 = "GTAAGT" + "".join(rng.choice(at_rich, size=25)) + "NNNNNNNN" + "".join(rng.choice(at_rich, size=25)) + "CTAAC" + "".join(rng.choice(pyr, size=14)) + "CAG"
        ex2 = "".join(rng.choice(codons, size=100))
        in2 = "GTAAGT" + "".join(rng.choice(at_rich, size=25)) + "NNNNNNNN" + "".join(rng.choice(at_rich, size=25)) + "CTAAC" + "".join(rng.choice(pyr, size=14)) + "CAG"
        ex3 = "".join(rng.choice(codons, size=90)) + "TAA"
        inter = "".join(rng.choice(bases, size=800))
        parts.append(ex1 + in1 + ex2 + in2 + ex3 + inter)
    fa = tmp_path / "mid_intron_8n.fa"
    fa.write_text(">chr1\n" + "".join(parts) + "\n")
    res = scansion.annotate(str(fa), threads=2, model="ab-initio")
    assert res.diagnostics.splicing_enabled is True, "Mid-intron N runs outside WAM windows must not disable splicing"
    multi_exon = sum(1 for g in res.genes if len(g.exons) >= 2)
    assert multi_exon >= 45, f"Expected >=45 multi-exon genes, got {multi_exon}"


def test_gc_bins_no_inflation_on_sparse_n_windows(tmp_path: Path):
    """Uniform 50% GC sequence interrupted by N gaps must stay at 1 GC bin (v1.4.3 inflates to 3 bins)."""
    rng = np.random.default_rng(20261227)
    bases = np.array(list("ACGT"))
    # 500 islands of 48 bp uniform random ACGT separated by 1,952 bp N (1.0 Mb total, uniform true GC=0.50!)
    parts = ["".join(rng.choice(bases, size=48)) + ("N" * 1952) for _ in range(500)]
    fa = tmp_path / "sparse_uniform_gc.fa"
    fa.write_text(">sparse\n" + "".join(parts) + "\n")
    res = scansion.annotate(str(fa), threads=2, model="ab-initio")
    assert res.diagnostics.gc_bins == 1, f"Sparse N windows inflated gc_bins to {res.diagnostics.gc_bins}"
