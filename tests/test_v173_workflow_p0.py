"""Workflow-compliance, soft-masking, high-core scaling, streaming I/O, and `.pbx` hardening tests."""

from __future__ import annotations

import gzip
import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pytest

import scansion
from scansion.api import GenePrediction, _parse_gff3_predictions, annotate
from scansion.io import revcomp, translate_cds, write_gtf, write_proteins_fasta


def _validate_gff3_v126(gff3_path: Path, contig_lens: dict[str, int]) -> tuple[int, int]:
    """Strict GFF3 v1.26 structural validator (sequence-region, shared CDS ID, Parent refs, phase, bounds)."""
    lines = gff3_path.read_text(encoding="utf-8").splitlines()
    assert lines and lines[0] == "##gff-version 3"
    seq_regions: dict[str, tuple[int, int]] = {}
    for ln in lines[1:]:
        if ln.startswith("##sequence-region "):
            _, sid, s0, e0 = ln.split()
            seq_regions[sid] = (int(s0), int(e0))
    for sid, L in contig_lens.items():
        assert seq_regions.get(sid) == (1, L), f"Missing/bad ##sequence-region for {sid}: {seq_regions}"

    ids_seen: dict[str, str] = {}
    cds_ids_by_parent: dict[str, set[str]] = {}
    exon_ids_by_parent: dict[str, list[str]] = {}
    n_multi_exon_cds = 0
    n_genes = 0
    for ln in lines:
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        assert len(cols) == 9, f"Malformed GFF3 row: {ln}"
        chrom, _, ftype, s_s, e_s, _, strand, phase, attrs = cols
        s, e = int(s_s), int(e_s)
        assert chrom in contig_lens and 1 <= s <= e <= contig_lens[chrom]
        assert strand in ("+", "-")
        amap = dict(kv.split("=", 1) for kv in attrs.split(";") if "=" in kv)
        if ftype == "gene":
            n_genes += 1
            gid = amap["ID"]
            assert gid not in ids_seen
            ids_seen[gid] = "gene"
            if "partial" in amap:
                assert amap["partial"] == "true", f"Non-standard partial attribute: {attrs}"
                assert ("start_range" in amap) or ("end_range" in amap)
        elif ftype == "mRNA":
            tid = amap["ID"]
            assert amap["Parent"] in ids_seen and ids_seen[amap["Parent"]] == "gene"
            assert tid not in ids_seen
            ids_seen[tid] = "mRNA"
        elif ftype == "exon":
            eid = amap["ID"]
            pid = amap["Parent"]
            assert pid in ids_seen and ids_seen[pid] == "mRNA"
            assert phase == "."
            exon_ids_by_parent.setdefault(pid, []).append(eid)
        elif ftype == "CDS":
            cid = amap["ID"]
            pid = amap["Parent"]
            assert pid in ids_seen and ids_seen[pid] == "mRNA"
            assert phase in ("0", "1", "2")
            cds_ids_by_parent.setdefault(pid, set()).add(cid)

    for pid, cids in cds_ids_by_parent.items():
        assert len(cids) == 1, f"GFF3 v1.26 violation: transcript {pid} has distinct CDS IDs {cids}"
        cid = next(iter(cids))
        assert cid == f"{pid}.cds", f"Expected shared ID={pid}.cds, got {cid}"
        eids = exon_ids_by_parent.get(pid, [])
        assert len(set(eids)) == len(eids), f"Duplicate exon IDs on {pid}: {eids}"
        if len(eids) >= 2:
            n_multi_exon_cds += 1
    return n_genes, n_multi_exon_cds


def _make_bacterial_contig(
    rng: np.random.Generator, n_genes: int = 45, gtg_first: bool = False, probs: np.ndarray | None = None
) -> tuple[str, list[tuple[int, int]]]:
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    if probs is None:
        p = np.exp(rng.normal(0.0, 0.85, size=len(sense)))
        p /= p.sum()
    else:
        p = probs
    parts: list[str] = []
    coords: list[tuple[int, int]] = []
    pos = 0
    for gi in range(n_genes):
        ig = "".join("ACGT"[k] for k in rng.integers(0, 4, size=int(rng.integers(140, 260))))
        parts.append(ig); pos += len(ig)
        rbs = "AGGAGGAAATA"
        parts.append(rbs); pos += len(rbs)
        if gtg_first and gi % 4 == 0:
            start_cod = "GTG"
        elif gtg_first and gi % 4 == 1:
            start_cod = "TTG"
        else:
            start_cod = "ATG"
        nc = int(rng.integers(220, 360))
        orf = start_cod + "".join(sense[k] for k in rng.choice(len(sense), size=nc, p=p)) + "TAA"
        coords.append((pos + 1, pos + len(orf)))
        parts.append(orf); pos += len(orf)
    tail = "".join("ACGT"[k] for k in rng.integers(0, 4, size=300))
    parts.append(tail)
    return "".join(parts), coords


def test_p0_1_gff3_v126_shared_cds_id_sequence_region_and_standard_partial(tmp_path: Path):
    """P0-1: GFF3 v1.26 shared ID=<tid>.cds, ##sequence-region headers, and standard partial=true."""
    rng = np.random.default_rng(17301)
    # Build a 2-exon-capable bacterial+partial-edge genome AND verify multi-exon spliced GFF3 directly via --rna!
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    p = np.exp(rng.normal(0.0, 0.85, size=len(sense))); p /= p.sum()
    seq1, _ = _make_bacterial_contig(rng, n_genes=45, probs=p)
    seq2_base, _ = _make_bacterial_contig(rng, n_genes=25, probs=p)
    seq2 = seq2_base + "AGGAGGAAATAATG" + "".join(sense[k] for k in rng.choice(len(sense), size=320, p=p))
    fa = tmp_path / "g.fa"
    fa.write_text(f">chr1\n{seq1}\n>chr2\n{seq2}\n", encoding="utf-8")
    gff = tmp_path / "out.gff3"
    res = annotate(fa, gff, model="ab-initio", threads=2, quiet=True)
    assert len(res.genes) >= 30
    n_g, _ = _validate_gff3_v126(gff, {"chr1": len(seq1), "chr2": len(seq2)})
    assert n_g == len(res.genes)
    # Ensure NO old .cds1/.cds2 or partial=10/01 strings exist anywhere in the GFF3!
    txt = gff.read_text(encoding="utf-8")
    assert ".cds1" not in txt and ".cds2" not in txt
    assert "partial=10" not in txt and "partial=01" not in txt and "partial=11" not in txt

    # Also verify a multi-exon eukaryotic genome (shared ID=<tid>.cds across >= 2 CDS exons!)
    # Use RNA-guided splice junctions on a clean synthetic spliced gene set!
    euk_parts = []
    rna_rows = []
    pos = 0
    for gi in range(36):
        ig = "".join("ACGT"[k] for k in rng.integers(0, 4, size=300))
        euk_parts.append(ig); pos += len(ig)
        ex1 = "ATG" + "".join(sense[k] for k in rng.choice(len(sense), size=140, p=p))
        intr = "GTAAGT" + "".join("ACGT"[k] for k in rng.integers(0, 4, size=100)) + "TTTTTTTCAG"
        ex2 = "".join(sense[k] for k in rng.choice(len(sense), size=140, p=p)) + "TAA"
        s1 = pos + 1; e1 = pos + len(ex1)
        is_ = e1 + 1; ie = e1 + len(intr)
        euk_parts.extend([ex1, intr, ex2])
        pos += len(ex1) + len(intr) + len(ex2)
        rna_rows.append(f"chrE\t{is_}\t{ie}\t1\t1\t1\t25\t0\t30\n")
    euk_parts.append("".join("ACGT"[k] for k in rng.integers(0, 4, size=400)))
    euk_seq = "".join(euk_parts)
    efa = tmp_path / "euk.fa"; efa.write_text(f">chrE\n{euk_seq}\n", encoding="utf-8")
    sj = tmp_path / "SJ.out.tab"; sj.write_text("".join(rna_rows), encoding="utf-8")
    egff = tmp_path / "euk.gff3"
    eres = annotate(efa, egff, rna=sj, model="ab-initio", threads=2, quiet=True)
    _, n_multi = _validate_gff3_v126(egff, {"chrE": len(euk_seq)})
    assert n_multi >= 5, f"Expected >= 5 multi-exon spliced genes with shared .cds ID, got {n_multi}"


def test_p0_2_gtf22_excludes_stop_codon_split_codons_and_preserves_phase(tmp_path: Path):
    """P0-2: GTF2.2 excludes 3-bp stop codon from CDS, emits start/stop_codon incl. split codons, preserves phase."""
    # Construct exact genome with:
    #  G_plus_split: '+' strand, split start_codon (2 bp + 1 bp) AND split stop_codon (1 bp + 2 bp)!
    #  G_minus_split: '-' strand, split start_codon (1 bp + 2 bp) AND split stop_codon (2 bp + 1 bp)!
    #  G_partial: 5'-partial with GFF3 phase=1 (must preserve phase=1 and omit start_codon!)
    buf = ["A"] * 4000

    def _put(s1: int, dna: str) -> None:
        buf[s1 - 1 : s1 - 1 + len(dna)] = list(dna)

    # '+' gene: exon1=(101,102)='AT', exon2=(201,210)='G GCT GAA T' (1+3+3+1=8? Wait: 'GGCTGAAC' + 'T' = 10 bp -> AT+G=ATG, GCT=A, GAA=E, CAT=H? Let's make exact!)
    # Total spliced = 'AT' + 'GGCTGAACGT' + 'AA' = 'ATGGCTGAACGTAA' -> wait: 2 + 10 + 2 = 14 (not %3)! Make 2 + 8 + 2 = 12 bp = ATG GCT GAA TAA!
    _put(101, "AT")         # 101..102 (2 bp of start ATG)
    _put(201, "GGCTGAAT")   # 201..208 (1 bp 'G' of ATG + GCT + GAA + 1 bp 'T' of TAA)
    _put(301, "AA")         # 301..302 (2 bp 'AA' of stop TAA)

    # '-' gene: transcript order exon_hi=(1301,1301) -> revcomp='A' ('T' on fwd), exon_mid=(1201,1209) -> revcomp='TGGCTGAAT' (9 bp), exon_lo=(1101,1102) -> revcomp='AA' ('TT' on fwd)!
    # Total RC = 'A' + 'TGGCTGAAT' + 'AA' = 'ATGGCTGAATAA' (12 bp = ATG GCT GAA TAA)!
    _put(1301, revcomp("A"))          # 1301..1301 (1 bp of start ATG)
    _put(1201, revcomp("TGGCTGAAT"))  # 1201..1209 (2 bp 'TG' of ATG + GCT + GAA + 1 bp 'T' of TAA)
    _put(1101, revcomp("AA"))         # 1101..1102 (2 bp 'AA' of stop TAA)

    # 5'-partial '+' gene with GFF3 phase=1: 'C' + 'GCTGAA' + 'TAA' = 10 bp (skip 1 bp -> AE*)
    _put(2001, "CGCTGAATAA")

    fa = tmp_path / "split.fa"
    fa.write_text(">c1\n" + "".join(buf) + "\n", encoding="utf-8")

    # Write a GFF3 with phase=1 on G_partial and parse via _parse_gff3_predictions to verify phase preservation!
    gff_in = tmp_path / "in.gff3"
    gff_in.write_text(
        "##gff-version 3\n"
        "##sequence-region c1 1 4000\n"
        "c1\tSCANSION\tgene\t101\t302\t50.00\t+\t.\tID=gp\n"
        "c1\tSCANSION\tmRNA\t101\t302\t50.00\t+\t.\tID=gp.t1;Parent=gp\n"
        "c1\tSCANSION\tCDS\t101\t102\t50.00\t+\t0\tID=gp.t1.cds;Parent=gp.t1\n"
        "c1\tSCANSION\tCDS\t201\t208\t50.00\t+\t1\tID=gp.t1.cds;Parent=gp.t1\n"
        "c1\tSCANSION\tCDS\t301\t302\t50.00\t+\t2\tID=gp.t1.cds;Parent=gp.t1\n"
        "c1\tSCANSION\tgene\t1101\t1301\t50.00\t-\t.\tID=gm\n"
        "c1\tSCANSION\tmRNA\t1101\t1301\t50.00\t-\t.\tID=gm.t1;Parent=gm\n"
        "c1\tSCANSION\tCDS\t1101\t1102\t50.00\t-\t2\tID=gm.t1.cds;Parent=gm.t1\n"
        "c1\tSCANSION\tCDS\t1201\t1209\t50.00\t-\t2\tID=gm.t1.cds;Parent=gm.t1\n"
        "c1\tSCANSION\tCDS\t1301\t1301\t50.00\t-\t0\tID=gm.t1.cds;Parent=gm.t1\n"
        "c1\tSCANSION\tgene\t2001\t2010\t40.00\t+\t.\tID=gpart;partial=true;start_range=.,2001\n"
        "c1\tSCANSION\tmRNA\t2001\t2010\t40.00\t+\t.\tID=gpart.t1;Parent=gpart;partial=true;start_range=.,2001\n"
        "c1\tSCANSION\tCDS\t2001\t2010\t40.00\t+\t1\tID=gpart.t1.cds;Parent=gpart.t1\n",
        encoding="utf-8",
    )
    genes = _parse_gff3_predictions(gff_in)
    by_id = {g.gene_id: g for g in genes}
    assert by_id["gpart"].phases == [1] and by_id["gpart"].partial_5p and not by_id["gpart"].partial_3p

    gtf_p = tmp_path / "out.gtf"
    write_gtf(genes, gtf_p)
    rows = [ln.split("\t") for ln in gtf_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    seq = "".join(buf)
    def _concat(gid: str, ftype: str, strand: str) -> str:
        ivs = [(int(r[3]), int(r[4])) for r in rows if r[2] == ftype and f'gene_id "{gid}"' in r[8]]
        ivs.sort()
        s = "".join(seq[a - 1 : b] for a, b in ivs)
        return revcomp(s) if strand == "-" else s

    for gid, st in (("gp", "+"), ("gm", "-")):
        assert _concat(gid, "start_codon", st) == "ATG"
        assert _concat(gid, "stop_codon", st) == "TAA"
        assert _concat(gid, "CDS", st) == "ATGGCTGAA"  # strictly excludes 3-bp stop codon!
        assert _concat(gid, "CDS", st) + _concat(gid, "stop_codon", st) == "ATGGCTGAATAA"
        assert len([r for r in rows if r[2] == "start_codon" and f'gene_id "{gid}"' in r[8]]) == 2
        assert len([r for r in rows if r[2] == "stop_codon" and f'gene_id "{gid}"' in r[8]]) == 2

    # Partial gene preserves phase=1 on CDS and omits start_codon while keeping stop_codon!
    gp_cds = [r for r in rows if r[2] == "CDS" and 'gene_id "gpart"' in r[8]]
    assert len(gp_cds) == 1 and gp_cds[0][7] == "1"
    assert not [r for r in rows if r[2] == "start_codon" and 'gene_id "gpart"' in r[8]]
    assert _concat("gpart", "stop_codon", "+") == "TAA"

    faa_p = tmp_path / "out.faa"
    write_proteins_fasta(genes, fa, faa_p, genetic_code=1)
    faa_txt = faa_p.read_text(encoding="utf-8")
    assert ">gp " in faa_txt and "\nMAE\n" in faa_txt
    assert ">gpart " in faa_txt and "\nAE\n" in faa_txt


def test_p0_3_prokaryotic_alt_start_codons_translated_as_m(tmp_path: Path):
    """P0-3: Complete 5' GTG/TTG in gcode 11 (and GTG/TTG/TTA/CTG in gcode 4) translate as M; internal stay V/L."""
    assert translate_cds("GTGGTGTTGTAA", genetic_code=11) == "MVL"
    assert translate_cds("TTGGTGTTGTAA", genetic_code=11) == "MVL"
    assert translate_cds("GTGGTGTTGTAA", genetic_code=11, is_5p_partial=True) == "VVL"
    assert translate_cds("CGTGGTGTTGTAA", genetic_code=11, phase=1) == "VVL"
    assert translate_cds("CTGGTGTTGTAA", genetic_code=4) == "MVL"
    assert translate_cds("TTATGAGCTTAA", genetic_code=4) == "MWA"
    assert translate_cds("GTGGTGTTGTAA", genetic_code=1) == "VVL"

    # End-to-end live CLI/API test on a GTG/TTG-initiated bacterial contig with --gcode 11 --faa!
    rng = np.random.default_rng(17304)
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    p_b = np.array([3.5 if c[2] in "GC" else 0.7 for c in sense]) * np.exp(rng.normal(0.0, 0.5, size=len(sense))); p_b /= p_b.sum()
    no_atg = [i for i, c in enumerate(sense) if c != "ATG"]
    p_na = p_b[no_atg]; p_na = p_na / p_na.sum()
    parts_b = []
    for gi in range(60):
        parts_b.append("".join("ACGT"[k] for k in rng.integers(0, 4, size=180)))
        parts_b.append("AGGAGGAAATA")
        if gi % 4 == 0:
            sc = "GTG"
            head = "".join(sense[no_atg[k]] for k in rng.choice(len(no_atg), size=50, p=p_na))
            body = "".join(sense[k] for k in rng.choice(len(sense), size=320, p=p_b))
            parts_b.append(sc + head + body + "TAA")
        elif gi % 4 == 1:
            sc = "TTG"
            head = "".join(sense[no_atg[k]] for k in rng.choice(len(no_atg), size=50, p=p_na))
            body = "".join(sense[k] for k in rng.choice(len(sense), size=320, p=p_b))
            parts_b.append(sc + head + body + "TAA")
        else:
            parts_b.append("ATG" + "".join(sense[k] for k in rng.choice(len(sense), size=370, p=p_b)) + "TAA")
    parts_b.append("".join("ACGT"[k] for k in rng.integers(0, 4, size=300)))
    seq = "".join(parts_b)
    fa = tmp_path / "bact_gtg.fa"; fa.write_text(f">b1\n{seq}\n", encoding="utf-8")
    gff = tmp_path / "b.gff3"; faa = tmp_path / "b.faa"
    res = annotate(fa, gff, output_proteins=faa, genetic_code=11, model="ab-initio", threads=2, quiet=True)
    assert len(res.genes) >= 20
    peps = []
    cur = []
    for ln in faa.read_text(encoding="utf-8").splitlines():
        if ln.startswith(">"):
            if cur: peps.append("".join(cur)); cur = []
        else:
            cur.append(ln.strip())
    if cur: peps.append("".join(cur))
    complete_pairs = [(g, p) for g, p in zip(res.genes, peps) if not g.partial_5p]
    n_alt = sum(1 for g, _ in complete_pairs if seq[g.start - 1 : g.start + 2] in ("GTG", "TTG"))
    assert n_alt >= 3, f"Expected >= 3 GTG/TTG-initiated genes, got {n_alt}"
    assert all(p.startswith("M") for _, p in complete_pairs), f"Found non-M start: {[p[:5] for _, p in complete_pairs if not p.startswith('M')][:5]}"


def test_p0_4_repeatmasker_softmask_canonical_suppression_and_uppercase_parity(tmp_path: Path):
    """P0-4: Lowercase RepeatMasker/EDTA soft-masked TE ORFs are suppressed while unmasked host genes & uppercase parity hold."""
    rng = np.random.default_rng(17304)
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    p_host = np.exp(rng.normal(0.0, 0.85, size=len(sense))); p_host /= p_host.sum()
    host, _ = _make_bacterial_contig(rng, n_genes=55, probs=p_host)
    te_orf = "AGGAGGAAATAATG" + "".join(sense[k] for k in rng.choice(len(sense), size=380, p=p_host)) + "TAA"
    pad = "".join("ACGT"[k] for k in rng.integers(0, 4, size=600))
    te_lo = len(host) + len(pad) + 12
    te_hi = te_lo + len(te_orf) - 11

    seq_unmasked = host + pad + te_orf + pad
    seq_softmask = host + pad + te_orf.lower() + pad

    fa_u = tmp_path / "unmasked.fa"; fa_u.write_text(f">c1\n{seq_unmasked}\n", encoding="utf-8")
    fa_s = tmp_path / "softmask.fa"; fa_s.write_text(f">c1\n{seq_softmask}\n", encoding="utf-8")

    for mode in ("ab-initio", "universal"):
        ru = annotate(fa_u, tmp_path / f"u_{mode}.gff3", model=mode, threads=2, seed=173, quiet=True)
        rs = annotate(fa_s, tmp_path / f"s_{mode}.gff3", model=mode, threads=2, seed=173, quiet=True)
        n_te_u = sum(1 for g in ru.genes if min(g.end, te_hi) - max(g.start, te_lo) >= 300)
        n_te_s = sum(1 for g in rs.genes if min(g.end, te_hi) - max(g.start, te_lo) >= 300)
        n_host_s = sum(1 for g in rs.genes if g.end < len(host))
        assert n_te_u == 1, f"{mode}: unmasked TE should be called (got {n_te_u})"
        assert n_te_s == 0, f"{mode}: soft-masked TE must be suppressed (got {n_te_s})"
        assert n_host_s >= 35, f"{mode}: unmasked host genes must stay intact (got {n_host_s})"


def test_p0_5_high_core_worker_scaling_and_sliding_window_determinism(tmp_path: Path):
    """P0-5: Universal mode lifts the 16-worker cap smoothly and preserves exact 1t == 4t determinism."""
    univ_src = (Path(scansion.__file__).resolve().parent / "universal.py").read_text(encoding="utf-8")
    assert "min(16, t_req)" not in univ_src
    assert "range(0, len(flat_tasks), 64)" not in univ_src

    rng = np.random.default_rng(17305)
    seq, _ = _make_bacterial_contig(rng, n_genes=35)
    fa = tmp_path / "det.fa"; fa.write_text(f">c1\n{seq}\n", encoding="utf-8")
    r1 = annotate(fa, tmp_path / "t1.gff3", model="universal", threads=1, seed=42, quiet=True)
    r4 = annotate(fa, tmp_path / "t4.gff3", model="universal", threads=4, seed=42, quiet=True)
    assert [(g.chrom, g.strand, g.exons) for g in r1.genes] == [(g.chrom, g.strand, g.exons) for g in r4.genes]


def test_p0_6_tmp_dir_zero_slash_tmp_streaming_faa_cds_and_progress(tmp_path: Path, monkeypatch):
    """P0-6: --tmp-dir prevents /tmp writes, --faa/--cds stream 1 contig at a time, live progress + --quiet work."""
    rng = np.random.default_rng(17306)
    seq, _ = _make_bacterial_contig(rng, n_genes=30)
    fa_gz = tmp_path / "in.fa.gz"
    with gzip.open(fa_gz, "wt", encoding="utf-8") as fh:
        fh.write(f">c1\n{seq}\n")

    custom_tmp = tmp_path / "custom_scratch"
    gff = tmp_path / "out.gff3"; faa = tmp_path / "out.faa"; cds = tmp_path / "out.cds.fna"

    # Trap read_fasta so streaming write_proteins_fasta / write_cds_fasta CANNOT call whole-genome read_fasta!
    import scansion.io as sio
    monkeypatch.setattr(sio, "read_fasta", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read_fasta must not be called during streaming export")))

    # Verify tempfile.TemporaryDirectory receives dir=str(custom_tmp) (zero /tmp fallback!)
    orig_td = tempfile.TemporaryDirectory
    seen_dirs: list[str | None] = []
    def _spy_td(*args, **kwargs):
        seen_dirs.append(kwargs.get("dir"))
        return orig_td(*args, **kwargs)
    monkeypatch.setattr(tempfile, "TemporaryDirectory", _spy_td)

    res = annotate(fa_gz, gff, output_proteins=faa, output_cds=cds, tmp_dir=custom_tmp, model="ab-initio", threads=2, quiet=False)
    assert len(res.genes) >= 18
    assert seen_dirs and all(d == str(custom_tmp) for d in seen_dirs), f"Temp dir leaked outside --tmp-dir: {seen_dirs}"
    assert faa.is_file() and faa.read_text(encoding="utf-8").count(">") == len(res.genes)
    assert cds.is_file() and cds.read_text(encoding="utf-8").count(">") == len(res.genes)

    # Verify CLI --cds, --tmp-dir, live stderr progress, and --quiet!
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(scansion.__file__).resolve().parent.parent)
    p_loud = subprocess.run([sys.executable, "-m", "scansion.cli", "predict", str(fa_gz), "-o", str(tmp_path / "c1.gff3"),
                             "--cds", str(tmp_path / "c1.fna"), "--tmp-dir", str(custom_tmp), "--model", "ab-initio", "-t", "2"],
                            env=env, capture_output=True, text=True, check=True)
    assert "[SCANSION]" in p_loud.stderr
    p_quiet = subprocess.run([sys.executable, "-m", "scansion.cli", "predict", str(fa_gz), "-o", str(tmp_path / "c2.gff3"),
                              "--tmp-dir", str(custom_tmp), "--model", "ab-initio", "-t", "2", "--quiet"],
                             env=env, capture_output=True, text=True, check=True)
    assert p_quiet.stderr.strip() == ""


def test_pbx_td382_deflate_bomb_and_cli_gene_mapping(tmp_path: Path):
    """Bundled hardening: 1-KB deflate bomb raises PbxError before allocating; annotate-pbx supports --gene-id-map & --reference-gff + 0-match warning."""
    from scansion._pbx import PbxError, PbxReader
    from scansion.pbx import annotate_with_pbx, load_gene_id_map_tsv, map_genes_by_reference_gff
    from test_pbx_ingestion import _write_synthetic_pbx

    # 1. Build valid tiny synthetic .pbx then tamper raw_size & values -> 10**9 (1-KB deflate bomb!)
    good_pbx = tmp_path / "good.pbx"
    _write_synthetic_pbx(good_pbx, ["ENSG0001", "ENSG0002"], ["ACTB", "GAPDH"], np.array([[3.0, 0.0], [1.0, 5.0]], dtype=np.float32))
    from scansion._pbx import HEADER as PBX_HEADER, HEADER_LENGTH
    raw = bytearray(good_pbx.read_bytes())
    hdr = list(PBX_HEADER.unpack(raw[:HEADER_LENGTH]))
    dir_off, dir_len, dir_raw = int(hdr[6]), int(hdr[7]), int(hdr[8])
    data_off = int(hdr[10])
    d = json.loads(zlib.decompress(raw[dir_off : dir_off + dir_len], -15).decode("utf-8"))
    d["counts"]["genes"]["values"][0] = 10**9
    d["counts"]["genes"]["raw"][0] = 10**10
    dir_json = json.dumps(d).encode("utf-8")
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    new_dir = co.compress(dir_json) + co.flush()
    tail_data = bytes(raw[data_off:])
    new_data_off = dir_off + len(new_dir)
    hdr[7] = len(new_dir)
    hdr[8] = len(dir_json)
    hdr[9] = zlib.crc32(new_dir) & 0xFFFFFFFF
    hdr[10] = new_data_off
    hdr[11] = new_data_off + len(tail_data)
    hdr[12] = new_data_off
    hdr_no_crc = PBX_HEADER.pack(*hdr[:-1], 0)[:-4]
    hdr[13] = zlib.crc32(hdr_no_crc) & 0xFFFFFFFF
    bomb_p = tmp_path / "bomb.pbx"
    bomb_p.write_bytes(PBX_HEADER.pack(*hdr) + bytes(raw[HEADER_LENGTH:dir_off]) + new_dir + tail_data)
    with PbxReader(bomb_p) as r:
        with pytest.raises(PbxError):
            list(r.iter_gene_shards())

    # 2. Verify --gene-id-map TSV, --reference-gff coordinate-overlap mapping, and 0-match stderr warning!
    pred_gff = tmp_path / "pred.gff3"
    pred_gff.write_text(
        "##gff-version 3\n"
        "chr1\tSCANSION\tgene\t101\t900\t50.0\t+\t.\tID=scansion_g1\n"
        "chr1\tSCANSION\tgene\t1201\t2000\t40.0\t-\t.\tID=scansion_g2\n",
        encoding="utf-8",
    )
    ref_gff = tmp_path / "ref.gff3"
    ref_gff.write_text(
        "##gff-version 3\n"
        "chr1\tRefSeq\tgene\t120\t880\t.\t+\t.\tID=r1;Name=ACTB\n"
        "chr1\tRefSeq\tgene\t1250\t1950\t.\t-\t.\tID=r2;Name=GAPDH\n",
        encoding="utf-8",
    )
    tsv_p = tmp_path / "map.tsv"
    tsv_p.write_text("scansion_g1\tACTB\nscansion_g2\tGAPDH\n", encoding="utf-8")
    assert load_gene_id_map_tsv(tsv_p) == {"scansion_g1": "ACTB", "scansion_g2": "GAPDH"}
    assert map_genes_by_reference_gff(pred_gff, ref_gff) == {"scansion_g1": "ACTB", "scansion_g2": "GAPDH"}

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(scansion.__file__).resolve().parent.parent)
    # Zero-match warning on unmapped scansion_g* IDs!
    p0 = subprocess.run([sys.executable, "-m", "scansion.cli", "annotate-pbx", str(pred_gff), "--pbx", str(good_pbx)],
                        env=env, capture_output=True, text=True, check=True)
    assert "Warning: 0 predicted genes matched" in p0.stderr
    # --reference-gff overlap mapping matches both genes cleanly!
    p_ref = subprocess.run([sys.executable, "-m", "scansion.cli", "annotate-pbx", str(pred_gff), "--pbx", str(good_pbx),
                            "--reference-gff", str(ref_gff), "-o", str(tmp_path / "mapped.gff3")],
                           env=env, capture_output=True, text=True, check=True)
    j_ref = json.loads(p_ref.stdout)
    assert j_ref["n_matched"] == 2
    assert "pbx_gene=ACTB;" in (tmp_path / "mapped.gff3").read_text(encoding="utf-8")


def test_p0_4_canon_flip_reverses_softmask_bits_and_rc_invariance(tmp_path: Path):
    """CanonState contig RC flip reverses softmask_bits so masked TE is suppressed on BOTH flip=False and flip=True."""
    rng = np.random.default_rng(17344)
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    p_host = np.exp(rng.normal(0.0, 0.85, size=len(sense))); p_host /= p_host.sum()
    host, _ = _make_bacterial_contig(rng, n_genes=55, probs=p_host)
    te_orf = "AGGAGGAAATAATG" + "".join(sense[k] for k in rng.choice(len(sense), size=380, p=p_host)) + "TAA"
    pad = "".join("ACGT"[k] for k in rng.integers(0, 4, size=600))
    rc_tbl = str.maketrans("ACGTacgt", "TGCAtgca")
    # fwd_seq[0]='A'(0) vs comp(fwd_seq[-1])=comp('C')='G'(2) => flip=False;
    # rc_seq[0]='G'(2) vs comp(rc_seq[-1])=comp('T')='A'(0) => flip=True!
    fwd_seq = ("A" * 30) + host + pad + te_orf.lower() + pad + ("A" * 29 + "C")
    rc_seq = fwd_seq.translate(rc_tbl)[::-1]
    L = len(fwd_seq)
    te_lo = 30 + len(host) + len(pad) + 12
    te_hi = te_lo + len(te_orf) - 11
    rc_te_lo = L - te_hi + 1
    rc_te_hi = L - te_lo + 1

    fa_f = tmp_path / "fwd_sm.fa"; fa_f.write_text(f">c1\n{fwd_seq}\n", encoding="utf-8")
    fa_r = tmp_path / "rc_sm.fa";  fa_r.write_text(f">c1\n{rc_seq}\n", encoding="utf-8")

    rf = annotate(fa_f, tmp_path / "f.gff3", model="ab-initio", threads=2, seed=173, quiet=True)
    rr = annotate(fa_r, tmp_path / "r.gff3", model="ab-initio", threads=2, seed=173, quiet=True)

    n_te_f = sum(1 for g in rf.genes if min(g.end, te_hi) - max(g.start, te_lo) >= 300)
    n_te_r = sum(1 for g in rr.genes if min(g.end, rc_te_hi) - max(g.start, rc_te_lo) >= 300)
    assert n_te_f == 0, f"flip=False called soft-masked TE ({n_te_f})"
    assert n_te_r == 0, f"flip=True called soft-masked TE ({n_te_r}) — softmask_bits not reversed!"

    sig_f = {(g.strand, tuple(g.exons)) for g in rf.genes}
    sig_r = {("-" if g.strand == "+" else "+", tuple(sorted((L - e + 1, L - s + 1) for s, e in g.exons))) for g in rr.genes}
    assert len(sig_f) >= 35 and sig_f == sig_r, f"Soft-masked RC symdiff={len(sig_f ^ sig_r)} (fwd={len(sig_f)}, rc={len(sig_r)})"


def test_p0_6_utf8_non_ascii_contig_headers_faa_and_cds(tmp_path: Path):
    """Non-ASCII UTF-8 contig headers (e.g. >chr_α) match identically across GFF3, --faa, and --cds."""
    rng = np.random.default_rng(17388)
    seq, _ = _make_bacterial_contig(rng, n_genes=32)
    fa = tmp_path / "utf8.fa"
    fa.write_text(f">chr_\u03b1\n{seq}\n", encoding="utf-8")
    gff = tmp_path / "u.gff3"; faa = tmp_path / "u.faa"; cds = tmp_path / "u.cds.fna"
    res = annotate(fa, gff, output_proteins=faa, output_cds=cds, model="ab-initio", threads=2, quiet=True)
    assert len(res.genes) >= 18
    assert faa.read_text(encoding="utf-8").count(">") == len(res.genes)
    assert cds.read_text(encoding="utf-8").count(">") == len(res.genes)


def test_p0_6_non_utf8_latin1_contig_header_full_roundtrip(tmp_path: Path):
    """Non-UTF-8 raw byte contig headers (b'>chr_\xff_latin1') survive ALL 8 I/O, Merkle, predict_genes, and pbx paths."""
    from scansion.api import predict_genes
    from scansion.io import read_fasta
    from scansion.pbx import PbxExpressionSummary, annotate_with_pbx, load_gene_id_map_tsv
    from scansion.provenance import verify_provenance

    rng = np.random.default_rng(17388)
    seq, _ = _make_bacterial_contig(rng, n_genes=32)
    fa = tmp_path / "latin1.fa"
    fa.write_bytes(b">chr_\xff_latin1\n" + seq.encode("ascii") + b"\n")
    gff = tmp_path / "l.gff3"; gtf = tmp_path / "l.gtf"
    faa = tmp_path / "l.faa"; cds = tmp_path / "l.cds.fna"
    res = annotate(
        fa, gff, output_gtf=gtf, output_proteins=faa, output_cds=cds,
        model="ab-initio", threads=2, quiet=True,
    )
    assert len(res.genes) >= 18
    chk = verify_provenance(gff, fasta_path=fa)
    assert chk.ok and chk.annotation_ok and chk.root_ok and chk.fasta_ok, chk
    assert gtf.read_bytes().count(b"\ttranscript\t") == len(res.genes)
    assert faa.read_bytes().count(b">") == len(res.genes)
    assert cds.read_bytes().count(b">") == len(res.genes)

    g0 = res.genes[0]
    ref_gff = tmp_path / "ref_lat.gff3"
    ref_gff.write_bytes(
        b"##gff-version 3\nchr_\xff_latin1\tRefSeq\tgene\t"
        + f"{g0.start}\t{g0.end}\t.\t{g0.strand}\t.\tID=gene-TP53;Name=TP53;gene=TP53\n".encode("ascii")
    )
    tsv_p = tmp_path / "map_lat.tsv"
    tsv_p.write_bytes(f"{g0.gene_id}\tTP53\n".encode("ascii") + b"alt_\xff\tGENE2\n")
    mp = load_gene_id_map_tsv(tsv_p)
    assert mp[g0.gene_id] == "TP53"

    summ = PbxExpressionSummary(
        source="mem", n_cells=4, n_genes=1,
        gene_ids=["ENSG00000141510"], gene_names=["TP53"],
        counts=np.array([12.0], dtype=np.float64),
        cells_expressed=np.array([3], dtype=np.int64),
        detected=np.array([3], dtype=np.int64),
        meta={},
    )
    gff_pbx = tmp_path / "l_pbx.gff3"
    v_file = annotate_with_pbx(gff, summ, reference_gff=ref_gff, output_gff3=gff_pbx)
    assert v_file.n_matched == 1 and b"pbx_gene=TP53" in gff_pbx.read_bytes()
    v_mem = annotate_with_pbx(res.genes, summ, reference_gff=ref_gff)
    assert v_mem.n_matched == 1

    res_mem = predict_genes(read_fasta(fa), model="ab-initio", threads=2, quiet=True)
    assert len(res_mem.genes) == len(res.genes)


def test_r4_write_cds_phase_trim_gtf_short_cds_and_gz_softmask(tmp_path: Path):
    """5'-partial phase=1/2 .fna trims in-frame with .faa; GTF excludes stop on 4-5 bp CDS; .fa.gz preserves soft-mask."""
    from scansion.io import translate_cds, write_cds_fasta, write_gtf, write_proteins_fasta

    fa = tmp_path / "ph.fa"
    seq = "CATGAAAGAATAA" + "CCATGGGGCCTAA" + "CATAA"
    fa.write_text(f">c1\n{seq}\n", encoding="utf-8")
    g1 = GenePrediction(gene_id="g1", chrom="c1", strand="+", exons=[(1, 13)], score=10.0,
                        partial_5p=True, partial_3p=False, phases=[1])
    g2 = GenePrediction(gene_id="g2", chrom="c1", strand="+", exons=[(14, 26)], score=10.0,
                        partial_5p=True, partial_3p=False, phases=[2])
    g3 = GenePrediction(gene_id="g3", chrom="c1", strand="+", exons=[(27, 31)], score=10.0,
                        partial_5p=True, partial_3p=False, phases=[0])
    faa = tmp_path / "ph.faa"; cds = tmp_path / "ph.cds.fna"; gtf = tmp_path / "ph.gtf"
    write_proteins_fasta([g1, g2], fa, faa, genetic_code=1)
    write_cds_fasta([g1, g2], fa, cds)
    write_gtf([g3], gtf)

    faa_recs = [ln.strip() for ln in faa.read_text().splitlines() if ln and not ln.startswith(">")]
    cds_recs = [ln.strip() for ln in cds.read_text().splitlines() if ln and not ln.startswith(">")]
    assert len(faa_recs) == len(cds_recs) == 2
    for pep, nuc in zip(faa_recs, cds_recs):
        assert translate_cds(nuc, genetic_code=1, is_5p_partial=True, phase=0) == pep

    gtf_lines = [ln.split("\t") for ln in gtf.read_text().splitlines() if ln and not ln.startswith("#")]
    cds_rows = [c for c in gtf_lines if c[2] == "CDS"]
    stop_rows = [c for c in gtf_lines if c[2] == "stop_codon"]
    assert len(stop_rows) == 1 and (int(stop_rows[0][3]), int(stop_rows[0][4])) == (29, 31)
    assert len(cds_rows) == 1 and (int(cds_rows[0][3]), int(cds_rows[0][4])) == (27, 28)

    rng = np.random.default_rng(17391)
    host_seq, _ = _make_bacterial_contig(rng, n_genes=32)
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    p_te = np.exp(rng.normal(0.0, 0.70, size=len(sense))); p_te /= p_te.sum()
    te_orf = "ATG" + "".join(sense[k] for k in rng.choice(len(sense), size=420, p=p_te)) + "TAA"
    pad = "".join("ACGT"[k] for k in rng.integers(0, 4, size=1000))
    sm_fa = tmp_path / "sm.fa"
    sm_gz = tmp_path / "sm.fa.gz"
    txt_sm = f">chr_gz\n{host_seq + pad + te_orf.lower() + pad}\n"
    sm_fa.write_text(txt_sm, encoding="utf-8")
    with gzip.open(sm_gz, "wb") as gz:
        gz.write(txt_sm.encode("ascii"))
    r_plain = annotate(sm_fa, tmp_path / "p.gff3", model="ab-initio", threads=2, quiet=True)
    r_gz = annotate(sm_gz, tmp_path / "g.gff3", model="ab-initio", threads=2, quiet=True)
    assert [(g.start, g.end, g.strand) for g in r_plain.genes] == [(g.start, g.end, g.strand) for g in r_gz.genes]
    te_lo = len(host_seq) + len(pad) + 1
    assert not any(g.end >= te_lo and g.start <= te_lo + len(te_orf) for g in r_gz.genes)
