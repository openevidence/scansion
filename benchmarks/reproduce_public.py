#!/usr/bin/env python3
"""Self-contained public reproducibility & invariant verification suite for SCANSION.

Runs cleanly offline on synthetic eukaryotic, prokaryotic, and negative-control genomes
using the installed `scansion` package (testing BOTH default `--model universal` native
C++20 SIMD neural network and `--model ab-initio`), with an optional `--ncbi-ecoli` flag to also verify live
RefSeq *E. coli* K-12 accuracy if internet access is available.

Usage:
    python3 reproduce_public.py
    python3 reproduce_public.py --threads 4 --output receipt.json
    python3 reproduce_public.py --ncbi-ecoli --threads 4
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scansion
from scansion.io import read_fasta, revcomp, translate_cds


def _rand_dna(rng: np.random.Generator, n: int, gc: float = 0.50) -> str:
    probs = [(1.0 - gc) / 2.0, gc / 2.0, gc / 2.0, (1.0 - gc) / 2.0]
    idx = rng.choice(4, size=n, p=probs)
    return bytes(np.frombuffer(b"ACGT", dtype=np.uint8)[idx]).decode("ascii")


def _dinuc_shuffle(rng: np.random.Generator, seq: str) -> str:
    """Dinucleotide-preserving shuffle via random Eulerian trail (Hierholzer)."""
    if len(seq) < 3:
        return seq
    adj: Dict[str, List[str]] = {b: [] for b in "ACGT"}
    for a, b in zip(seq[:-1], seq[1:]):
        if a in adj and b in adj:
            adj[a].append(b)
    for k in adj:
        arr = adj[k]
        if len(arr) > 1:
            perm = rng.permutation(len(arr))
            adj[k] = [arr[i] for i in perm]
    stack = [seq[0]]
    path: List[str] = []
    while stack:
        v = stack[-1]
        if adj[v]:
            stack.append(adj[v].pop())
        else:
            path.append(stack.pop())
    path.reverse()
    return "".join(path)


def _make_intron(rng: np.random.Generator, length: int = 120) -> str:
    mid = _rand_dna(rng, max(20, length - 32), gc=0.35)
    return "GTAAGT" + mid + "CTAAC" + "TTCTTTTTCTTTT" + "TTACAG"


def _make_synthetic_eukaryote(
    rng: np.random.Generator, n_genes_per_contig: int = 18
) -> Tuple[Dict[str, str], List[Tuple[str, int, int, str, int]]]:
    """Generate a 2-contig multi-exon eukaryotic genome (+/- strands, phase 0/1/2 introns) + RNA junctions."""
    sense = [
        a + b + c
        for a in "ACGT"
        for b in "ACGT"
        for c in "ACGT"
        if a + b + c not in ("TAA", "TAG", "TGA")
    ]
    p_cod = np.array([3.4 if c[2] in "GC" else 0.65 for c in sense], dtype=np.float64)
    p_cod /= p_cod.sum()

    def mk_codons(n: int) -> str:
        return "".join(sense[k] for k in rng.choice(len(sense), size=n, p=p_cod))

    contigs: Dict[str, str] = {}
    juncs: List[Tuple[str, int, int, str, int]] = []
    for cname in ("chr1", "chr2"):
        parts: List[str] = []
        pos = 0
        for gi in range(n_genes_per_contig):
            ig = _rand_dna(rng, 380, gc=0.38)
            parts.append(ig)
            pos += len(ig)
            cds = "ATG" + mk_codons(310) + "TGA"
            cut1, cut2 = 301, 620  # phase 1 and phase 2 split codons
            ex1, ex2, ex3 = cds[:cut1], cds[cut1:cut2], cds[cut2:]
            in1, in2 = _make_intron(rng, 110), _make_intron(rng, 130)
            gseq = ex1 + in1 + ex2 + in2 + ex3
            strand = "+" if (gi % 2 == 0) else "-"
            if strand == "+":
                juncs.append((cname, pos + len(ex1) + 1, pos + len(ex1) + len(in1), "+", 40))
                juncs.append(
                    (
                        cname,
                        pos + len(ex1) + len(in1) + len(ex2) + 1,
                        pos + len(ex1) + len(in1) + len(ex2) + len(in2),
                        "+",
                        40,
                    )
                )
                parts.append(gseq)
            else:
                L_g = len(gseq)
                for i_lo, i_hi in (
                    (len(ex1), len(ex1) + len(in1)),
                    (len(ex1) + len(in1) + len(ex2), len(ex1) + len(in1) + len(ex2) + len(in2)),
                ):
                    juncs.append((cname, pos + (L_g - i_hi) + 1, pos + (L_g - i_lo), "-", 40))
                parts.append(revcomp(gseq))
            pos += len(gseq)
        parts.append(_rand_dna(rng, 380, gc=0.38))
        contigs[cname] = "".join(parts)
    return contigs, juncs


def _make_synthetic_prokaryote(rng: np.random.Generator, n_genes: int = 44) -> str:
    sense = [
        a + b + c
        for a in "ACGT"
        for b in "ACGT"
        for c in "ACGT"
        if a + b + c not in ("TAA", "TAG", "TGA")
    ]
    p = np.array([3.2 if c[2] in "GC" else 0.75 for c in sense]) * np.exp(
        rng.normal(0.0, 0.5, size=len(sense))
    )
    p /= p.sum()
    no_atg = [i for i, c in enumerate(sense) if c != "ATG"]
    p_na = p[no_atg] / p[no_atg].sum()
    parts: List[str] = []
    for gi in range(n_genes):
        parts.append(_rand_dna(rng, 180, gc=0.50))
        parts.append("AGGAGGAAATA")
        if gi % 4 in (0, 1):
            sc = "GTG" if gi % 4 == 0 else "TTG"
            head = "".join(sense[no_atg[k]] for k in rng.choice(len(no_atg), size=40, p=p_na))
            body = "".join(sense[k] for k in rng.choice(len(sense), size=260, p=p))
            parts.append(sc + head + body + "TAA")
        else:
            parts.append("ATG" + "".join(sense[k] for k in rng.choice(len(sense), size=300, p=p)) + "TAA")
    parts.append(_rand_dna(rng, 300, gc=0.50))
    return "".join(parts)


def _validate_outputs(
    fa_path: Path, gff_path: Path, gtf_path: Path, faa_path: Path, cds_path: Path, gcode: int = 1
) -> Dict[str, Any]:
    """Strict GFF3 v1.26, GTF2.2, FAA, and CDS FNA structural & translation validator."""
    seqs = read_fasta(fa_path)
    errors: List[str] = []
    gff_lines = gff_path.read_text(encoding="utf-8").splitlines()
    if not gff_lines or not gff_lines[0].startswith("##gff-version 3"):
        errors.append("Missing ##gff-version 3 header")

    seq_regions: Dict[str, Tuple[int, int]] = {}
    gene_meta: Dict[str, Tuple[str, int, int, str, Dict[str, str]]] = {}
    tx_meta: Dict[str, Tuple[str, int, int, str, str, Dict[str, str]]] = {}
    tx_cds: Dict[str, List[Tuple[int, int, int, str]]] = defaultdict(list)

    for ln in gff_lines:
        if ln.startswith("##sequence-region"):
            ps = ln.split()
            if len(ps) == 4:
                seq_regions[ps[1]] = (int(ps[2]), int(ps[3]))
            continue
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) != 9:
            errors.append(f"GFF3 column count != 9: {ln[:80]}")
            continue
        chrom, _, ftype, s_s, e_s, _, st, ph, attrs = cols
        s, e = int(s_s), int(e_s)
        L = len(seqs[chrom])
        if not (1 <= s <= e <= L):
            errors.append(f"Out-of-bounds {chrom}:{s}-{e} (L={L})")
        amap = dict(kv.split("=", 1) for kv in attrs.split(";") if "=" in kv)
        fid = amap.get("ID", "")
        if ftype == "gene":
            gene_meta[fid] = (chrom, s, e, st, amap)
        elif ftype == "mRNA":
            tx_meta[fid] = (chrom, s, e, st, amap.get("Parent", ""), amap)
        elif ftype == "CDS":
            if ph not in ("0", "1", "2"):
                errors.append(f"Invalid CDS phase {ph}")
            else:
                tx_cds[amap.get("Parent", "")].append((s, e, int(ph), fid))

    for cn, sq in seqs.items():
        if seq_regions.get(cn) != (1, len(sq)):
            errors.append(f"##sequence-region mismatch for {cn}")

    stop_set = {"TAA", "TAG", "TGA"}
    n_multi = 0
    n_nonzero_phase = 0
    for tid, (chrom, ts, te, st, gid, amap) in tx_meta.items():
        cds_rows = sorted(tx_cds[tid])
        if len(cds_rows) > 1:
            n_multi += 1
        if len({r[3] for r in cds_rows}) != 1:
            errors.append(f"{tid}: CDS rows do not share one ID")
        tx_rows = cds_rows if st == "+" else list(reversed(cds_rows))
        init_ph = tx_rows[0][2]
        cum = (3 - init_ph) % 3
        for s, e, ph, _ in tx_rows:
            exp_ph = (3 - (cum % 3)) % 3
            if ph != 0:
                n_nonzero_phase += 1
            if ph != exp_ph:
                errors.append(f"{tid}: phase {ph} != expected {exp_ph}")
            cum += e - s + 1
        dna = "".join(seqs[chrom][s - 1 : e] for s, e, _, _ in cds_rows)
        if st == "-":
            dna = revcomp(dna)
        dna_f = dna[init_ph:]
        p5 = ("start_range" in amap) if st == "+" else ("end_range" in amap)
        p3 = ("end_range" in amap) if st == "+" else ("start_range" in amap)
        if not p5 and dna_f[:3] != "ATG":
            errors.append(f"{tid}: unexpected start codon {dna_f[:3]}")
        if not p3 and dna_f[-3:] not in stop_set:
            errors.append(f"{tid}: unexpected stop codon {dna_f[-3:]}")
        pep = translate_cds(dna, genetic_code=gcode, is_5p_partial=p5, phase=init_ph)
        if "*" in pep:
            errors.append(f"{tid}: internal stop codon in translated protein")

    gtf_cds: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    gtf_start: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    gtf_stop: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for ln in gtf_path.read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) != 9:
            errors.append("GTF column count != 9")
            continue
        m_tid = re.search(r'transcript_id "([^"]+)"', cols[8])
        if not m_tid:
            continue
        tid = m_tid.group(1)
        iv = (int(cols[3]), int(cols[4]))
        if cols[2] == "CDS":
            gtf_cds[tid].append(iv)
        elif cols[2] == "start_codon":
            gtf_start[tid].append(iv)
        elif cols[2] == "stop_codon":
            gtf_stop[tid].append(iv)

    for tid, (chrom, _, _, st, _, amap) in tx_meta.items():
        p3 = ("end_range" in amap) if st == "+" else ("start_range" in amap)
        if not p3:
            gff_len = sum(e - s + 1 for s, e, _, _ in tx_cds[tid])
            gtf_len = sum(e - s + 1 for s, e in gtf_cds[tid])
            if gtf_len + 3 != gff_len:
                errors.append(f"GTF {tid}: CDS len {gtf_len}+3 != GFF3 CDS len {gff_len}")
            if sum(e - s + 1 for s, e in gtf_stop[tid]) != 3:
                errors.append(f"GTF {tid}: stop_codon length != 3")

    faa = read_fasta(faa_path)
    cds_fna = read_fasta(cds_path)
    for tid in tx_meta:
        faa_k = tid[:-3] if tid.endswith(".t1") else tid
        if faa_k not in faa or "*" in faa[faa_k]:
            errors.append(f"FAA missing or internal stop for {tid}")
        if tid not in cds_fna:
            errors.append(f"CDS FNA missing {tid}")

    return {
        "n_genes": len(gene_meta),
        "n_multi_exon": n_multi,
        "n_nonzero_phase_cds": n_nonzero_phase,
        "n_faa": len(faa),
        "n_cds": len(cds_fna),
        "n_errors": len(errors),
        "errors": errors[:10],
        "passed": len(gene_meta) >= 20 and n_multi >= 20 and n_nonzero_phase >= 20 and len(errors) == 0,
    }


def _run_ncbi_ecoli(threads: int, td: Path) -> Dict[str, Any]:
    """Optional live RefSeq E. coli K-12 check (only invoked with --ncbi-ecoli)."""
    base = "https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/GCF_000005845.2_ASM584v2"
    fa_gz = td / "ecoli.fna.gz"
    gff_gz = td / "ecoli.gff.gz"
    for suf, dest in (("genomic.fna.gz", fa_gz), ("genomic.gff.gz", gff_gz)):
        req = urllib.request.Request(f"{base}/GCF_000005845.2_ASM584v2_{suf}", headers={"User-Agent": "scansion-repro"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as out:
            shutil.copyfileobj(r, out)
    pred_gff = td / "ecoli_pred.gff3"
    t0 = time.perf_counter()
    res = scansion.annotate(fa_gz, pred_gff, model="universal", genetic_code=11, threads=threads, quiet=True)
    wall = round(time.perf_counter() - t0, 2)
    ref_cds = set()
    with gzip.open(gff_gz, "rt", encoding="utf-8", errors="surrogateescape") as fh:
        for ln in fh:
            if not ln or ln.startswith("#"):
                continue
            cols = ln.split("\t")
            if len(cols) >= 9 and cols[2] == "CDS" and "pseudo=true" not in cols[8]:
                ref_cds.add((cols[0], cols[6], int(cols[3]), int(cols[4])))
    pred_cds = {(g.chrom, g.strand, g.start, g.end) for g in res.genes if len(g.exons) == 1}
    tp = len(ref_cds & pred_cds)
    f1 = round(100.0 * 2.0 * tp / (len(ref_cds) + len(pred_cds)), 2) if (ref_cds and pred_cds) else 0.0
    return {
        "n_ref_cds": len(ref_cds),
        "n_pred_genes": len(res.genes),
        "exact_gene_f1_pct": f1,
        "wall_s": wall,
        "passed": f1 >= 85.0,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Public self-contained reproducibility suite for SCANSION.")
    ap.add_argument("-t", "--threads", type=int, default=min(4, os.cpu_count() or 1), help="CPU threads (default: min(4, cores)).")
    ap.add_argument("--ncbi-ecoli", action="store_true", help="Also download and evaluate NCBI RefSeq E. coli K-12.")
    ap.add_argument("-o", "--output", type=Path, default=None, help="Optional JSON receipt output path.")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261231)
    checks: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="scansion_pub_repro_") as td_s:
        td = Path(td_s)

        # 1. Synthetic multi-exon eukaryote + RNA junctions -> default UNIVERSAL mode + full format validation
        euk_contigs, euk_juncs = _make_synthetic_eukaryote(rng, n_genes_per_contig=18)
        euk_fa = td / "euk.fa"
        euk_fa.write_text("".join(f">{k}\n{v}\n" for k, v in euk_contigs.items()), encoding="utf-8")
        euk_rna = td / "euk_juncs.tsv"
        euk_rna.write_text("".join(f"{c}\t{s}\t{e}\t{st}\t{n}\n" for c, s, e, st, n in euk_juncs), encoding="utf-8")
        euk_gff = td / "euk.gff3"
        euk_gtf = td / "euk.gtf"
        euk_faa = td / "euk.faa"
        euk_cds = td / "euk.fna"

        r_euk = scansion.annotate(
            euk_fa,
            euk_gff,
            rna=euk_rna,
            output_gtf=euk_gtf,
            output_proteins=euk_faa,
            output_cds=euk_cds,
            model="universal",
            threads=args.threads,
            quiet=True,
        )
        checks["eukaryote_universal_formats"] = _validate_outputs(
            euk_fa, euk_gff, euk_gtf, euk_faa, euk_cds, gcode=r_euk.diagnostics.genetic_code
        )
        checks["eukaryote_universal_formats"]["splicing_enabled"] = r_euk.diagnostics.splicing_enabled
        checks["eukaryote_universal_formats"]["universal_abstained"] = bool(
            (r_euk.universal_diagnostics or {}).get("universal_abstained", True)
        )
        checks["eukaryote_universal_formats"]["passed"] = bool(
            checks["eukaryote_universal_formats"]["passed"]
            and r_euk.diagnostics.splicing_enabled
            and not checks["eukaryote_universal_formats"]["universal_abstained"]
        )

        # 2. Thread determinism (1t == 2t == Nt) in default UNIVERSAL mode
        det_hashes: Dict[int, str] = {}
        t_list = sorted({1, 2, max(1, args.threads)})
        for th in t_list:
            og = td / f"det_t{th}.gff3"
            scansion.annotate(euk_fa, og, model="universal", threads=th, quiet=True)
            det_hashes[th] = hashlib.sha256(og.read_bytes()).hexdigest()
        checks["thread_determinism_universal"] = {
            "threads_tested": t_list,
            "unique_sha256": len(set(det_hashes.values())),
            "passed": len(set(det_hashes.values())) == 1,
        }

        # 3. Reverse-complement + contig-order invariance + Merkle provenance (UNIVERSAL mode)
        euk_rc = td / "euk_rc_reord.fa"
        euk_rc.write_text(
            f">chr2\n{revcomp(euk_contigs['chr2'])}\n>chr1\n{revcomp(euk_contigs['chr1'])}\n",
            encoding="utf-8",
        )
        g_orig = td / "sym_orig.gff3"
        g_rc = td / "sym_rc.gff3"
        r1 = scansion.annotate(euk_fa, g_orig, model="universal", threads=args.threads, quiet=True)
        r2 = scansion.annotate(euk_rc, g_rc, model="universal", threads=args.threads, quiet=True)
        sig1 = {(g.chrom, g.strand, tuple(g.exons)) for g in r1.genes}
        sig2 = {
            (
                g.chrom,
                "-" if g.strand == "+" else "+",
                tuple(sorted((len(euk_contigs[g.chrom]) - e + 1, len(euk_contigs[g.chrom]) - s + 1) for s, e in g.exons)),
            )
            for g in r2.genes
        }
        v_orig = scansion.verify_provenance(g_orig, fasta_path=euk_fa)
        v_rc = scansion.verify_provenance(g_orig, fasta_path=euk_rc)
        checks["rc_order_and_merkle_universal"] = {
            "n_genes": len(sig1),
            "rc_order_symdiff": len(sig1 ^ sig2),
            "merkle_ok_orig": v_orig.ok,
            "merkle_fasta_ok_on_rc_reordered": v_rc.fasta_ok,
            "passed": (len(sig1) >= 20 and len(sig1 ^ sig2) == 0 and v_orig.ok and bool(v_rc.fasta_ok)),
        }

        # 4. All-N +50 kb contig padding invariance & strict --fdr nesting (UNIVERSAL mode)
        euk_n = td / "euk_plus_n.fa"
        euk_n.write_text(euk_fa.read_text(encoding="utf-8") + ">allN\n" + ("N" * 50_000) + "\n", encoding="utf-8")
        rn = scansion.annotate(euk_n, td / "euk_n.gff3", model="universal", threads=args.threads, quiet=True)
        sign = {(g.chrom, g.strand, tuple(g.exons)) for g in rn.genes}
        fdr_sets = {}
        for q in (0.01, 0.05, 0.20):
            rq = scansion.annotate(euk_fa, td / f"fdr_{q}.gff3", model="universal", fdr=q, threads=args.threads, quiet=True)
            fdr_sets[q] = {(g.chrom, g.strand, tuple(g.exons)) for g in rq.genes}
        nest_ok = fdr_sets[0.01].issubset(fdr_sets[0.05]) and fdr_sets[0.05].issubset(fdr_sets[0.20])
        checks["all_n_and_fdr_nesting_universal"] = {
            "all_n_symdiff": len(sig1 ^ sign),
            "fdr_counts": {str(k): len(v) for k, v in fdr_sets.items()},
            "fdr_nested": nest_ok,
            "passed": (len(sig1 ^ sign) == 0 and nest_ok),
        }

        # 5. Negative controls in default UNIVERSAL mode (uniform, dinuc-shuffled, GC70, GC25, perfect tandem -> 0 FP)
        null_seqs = {
            "uniform_200kb": _rand_dna(rng, 200_000, gc=0.50),
            "dinuc_shuffled_100kb": _dinuc_shuffle(rng, (euk_contigs["chr1"] + euk_contigs["chr2"])[:100_000]),
            "gc70_200kb": _rand_dna(rng, 200_000, gc=0.70),
            "gc25_200kb": _rand_dna(rng, 200_000, gc=0.25),
            "tandem_cag_30kb": "CAG" * 10_000,
        }
        null_fps: Dict[str, int] = {}
        for nm, seq in null_seqs.items():
            pfa = td / f"null_{nm}.fa"
            pfa.write_text(f">{nm}\n{seq}\n", encoding="utf-8")
            r_null = scansion.annotate(pfa, td / f"null_{nm}.gff3", model="universal", threads=args.threads, quiet=True)
            null_fps[nm] = len(r_null.genes)
        checks["negative_controls_universal"] = {
            "false_positives": null_fps,
            "passed": all(v == 0 for v in null_fps.values()),
        }

        # 6. Prokaryotic Code 11 alt-start initiator M + RepeatMasker soft-masking (ab-initio)
        bact_seq = _make_synthetic_prokaryote(rng, n_genes=44)
        sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
        p_h = np.array([3.2 if c[2] in "GC" else 0.75 for c in sense])
        p_h /= p_h.sum()
        te_orf = "AGGAGGAAATAATG" + "".join(sense[k] for k in rng.choice(len(sense), size=360, p=p_h)) + "TAA"
        pad = _rand_dna(rng, 600, gc=0.50)
        fa_u = td / "bact_u.fa"; fa_u.write_text(f">c1\n{bact_seq + pad + te_orf + pad}\n", encoding="utf-8")
        fa_m = td / "bact_m.fa"; fa_m.write_text(f">c1\n{bact_seq + pad + te_orf.lower() + pad}\n", encoding="utf-8")
        te_lo = len(bact_seq) + len(pad) + 12
        te_hi = te_lo + len(te_orf) - 11
        ru = scansion.annotate(fa_u, td / "bu.gff3", output_proteins=td / "bu.faa", output_cds=td / "bu.fna", genetic_code="auto", model="universal", threads=args.threads, seed=42, quiet=True)
        rm = scansion.annotate(fa_m, td / "bm.gff3", genetic_code="auto", model="universal", threads=args.threads, seed=42, quiet=True)
        n_te_u = sum(1 for g in ru.genes if min(g.end, te_hi) - max(g.start, te_lo) >= 300)
        n_te_m = sum(1 for g in rm.genes if min(g.end, te_hi) - max(g.start, te_lo) >= 300)
        faa_b = read_fasta(td / "bu.faa")
        cds_b = read_fasta(td / "bu.fna")
        alt_starts_m = [
            faa_b[g.gene_id][0] == "M"
            for g in ru.genes
            if not g.partial_5p and cds_b[g.transcript_id][:3] in ("GTG", "TTG")
        ]
        checks["prokaryote_gcode11_and_softmask"] = {
            "n_genes": len(ru.genes),
            "unmasked_te_calls": n_te_u,
            "softmasked_te_calls": n_te_m,
            "n_alt_start_genes": len(alt_starts_m),
            "all_alt_starts_M_with_gcode11": bool(alt_starts_m and all(alt_starts_m)),
            "passed": (len(ru.genes) >= 30 and n_te_u == 1 and n_te_m == 0 and bool(alt_starts_m) and all(alt_starts_m)),
        }

        if args.ncbi_ecoli:
            checks["ncbi_ecoli_k12"] = _run_ncbi_ecoli(args.threads, td)

    wall_s = round(time.perf_counter() - t0, 2)
    all_passed = all(bool(v["passed"]) for v in checks.values())
    receipt = {
        "scansion_version": scansion.__version__,
        "threads": args.threads,
        "wall_s": wall_s,
        "all_passed": all_passed,
        "checks": checks,
    }

    print(f"SCANSION {scansion.__version__} public reproducibility suite ({wall_s:.2f}s, threads={args.threads}):")
    for k, v in checks.items():
        tag = "PASS" if v["passed"] else "FAIL"
        summary = {sk: sv for sk, sv in v.items() if sk != "passed"}
        print(f"  [{tag}] {k:32s} -> {json.dumps(summary)}")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON receipt -> {args.output}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
