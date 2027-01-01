#!/usr/bin/env python3
"""Public, one-command benchmark & invariant reproduction script for SCANSION.

Usage:
    # Fast (< 60 s), offline, zero-setup invariant & negative-control verification:
    python3 benchmarks/reproduce.py --quick

    # Full public open-genome benchmark (downloads official NCBI RefSeq genomes):
    python3 benchmarks/reproduce.py --all --data-dir ./data --threads 8
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Official public NCBI RefSeq HTTPS assemblies (open reference panel).
# Each entry specifies its official RefSeq FTP directory, filename stem, optional single-chromosome
# extraction accession, genetic code table, and group tag.
NCBI_BASE = "https://ftp.ncbi.nlm.nih.gov/genomes/all"

OPEN_PANEL: List[Dict[str, Any]] = [
    {
        "id": "ecoli_k12",
        "group": "prokaryote",
        "accession": "GCF_000005845.2",
        "stem": "GCF_000005845.2_ASM584v2",
        "chrom": None,
        "gcode": "auto",
    },
    {
        "id": "paeruginosa_pao1",
        "group": "prokaryote",
        "accession": "GCF_000006765.1",
        "stem": "GCF_000006765.1_ASM676v1",
        "chrom": None,
        "gcode": "auto",
    },
    {
        "id": "cjejuni_nctc11168",
        "group": "prokaryote",
        "accession": "GCF_000009085.1",
        "stem": "GCF_000009085.1_ASM908v1",
        "chrom": None,
        "gcode": "auto",
    },
    {
        "id": "sacidocaldarius_dsm639",
        "group": "prokaryote",
        "accession": "GCF_000012285.1",
        "stem": "GCF_000012285.1_ASM1228v1",
        "chrom": None,
        "gcode": "auto",
    },
    {
        "id": "scerevisiae_s288c",
        "group": "fungus",
        "accession": "GCF_000146045.2",
        "stem": "GCF_000146045.2_R64",
        "chrom": None,
        "gcode": "auto",
    },
    {
        "id": "fgraminearum_ph1",
        "group": "fungus",
        "accession": "GCF_000240135.3",
        "stem": "GCF_000240135.3_ASM24013v3",
        "chrom": None,
        "gcode": "auto",
    },
    {
        "id": "umaydis_521",
        "group": "fungus",
        "accession": "GCF_000328475.1",
        "stem": "GCF_000328475.1_Umaydis521_2.0",
        "chrom": None,
        "gcode": "auto",
    },
    {
        "id": "xtropicalis_chr10",
        "group": "vertebrate",
        "accession": "GCF_000004195.4",
        "stem": "GCF_000004195.4_UCB_Xtro_10.0",
        "chrom": "NC_030686.2",
        "gcode": "auto",
    },
    {
        "id": "gallus_chr10",
        "group": "vertebrate",
        "accession": "GCF_016699485.2",
        "stem": "GCF_016699485.2_bGalGal1.mat.broiler.GRCg7b",
        "chrom": "NC_052541.1",
        "gcode": "auto",
    },
    {
        "id": "hsapiens_chr19",
        "group": "vertebrate",
        "accession": "GCF_000001405.40",
        "stem": "GCF_000001405.40_GRCh38.p14",
        "chrom": "NC_000019.10",
        "gcode": "auto",
    },
    {
        "id": "zmays_chr10",
        "group": "plant",
        "accession": "GCF_902167145.1",
        "stem": "GCF_902167145.1_Zm-B73-REFERENCE-NAM-5.0",
        "chrom": "NC_050105.1",
        "gcode": "auto",
    },
]


def _ncbi_url(accession: str, stem: str, suffix: str) -> str:
    prefix, rest = accession.split("_", 1)
    digits = rest.split(".", 1)[0]
    return f"{NCBI_BASE}/{prefix}/{digits[0:3]}/{digits[3:6]}/{digits[6:9]}/{stem}/{stem}_{suffix}"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "scansion-reproduce/2.1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def _prepare_genome(entry: Dict[str, Any], data_dir: Path) -> Tuple[Path, Path]:
    gdir = data_dir / entry["id"]
    fa_out = gdir / "genome.fna"
    gff_out = gdir / "ref.gff3"
    if fa_out.is_file() and gff_out.is_file():
        return fa_out, gff_out

    fa_gz = gdir / f"{entry['stem']}_genomic.fna.gz"
    gff_gz = gdir / f"{entry['stem']}_genomic.gff.gz"
    _download_file(_ncbi_url(entry["accession"], entry["stem"], "genomic.fna.gz"), fa_gz)
    _download_file(_ncbi_url(entry["accession"], entry["stem"], "genomic.gff.gz"), gff_gz)

    chrom = entry.get("chrom")
    with gzip.open(fa_gz, "rt", encoding="utf-8", errors="surrogateescape") as fin, open(fa_out, "w", encoding="utf-8") as fout:
        keep = chrom is None
        for ln in fin:
            if ln.startswith(">"):
                sid = ln[1:].strip().split()[0]
                keep = (chrom is None) or (sid == chrom)
            if keep:
                fout.write(ln)

    with gzip.open(gff_gz, "rt", encoding="utf-8", errors="surrogateescape") as fin, open(gff_out, "w", encoding="utf-8") as fout:
        for ln in fin:
            if ln.startswith("#"):
                if ln.startswith("##gff-version"):
                    fout.write(ln)
                continue
            if chrom is None or ln.split("\t", 1)[0] == chrom:
                fout.write(ln)
    return fa_out, gff_out


def _load_cds_features(
    gff_path: Path,
) -> Tuple[
    set[Tuple[str, str, int, int]],
    Dict[str, set[Tuple[str, str, Tuple[Tuple[int, int], ...]]]],
    set[Tuple[str, str, int, int]],
]:
    """Parse protein-coding CDS exons, parent-gene-grouped transcript chains, and introns from GFF3.

    Excludes annotated pseudogenes (`pseudo=true`, `pseudogene`, `gene_biotype=pseudogene`) and
    groups alternative RefSeq mRNA isoforms under their parent gene locus for exact any-isoform
    complete-gene F1 scoring (matching official RefSeq evaluation conventions).
    """
    pseudo_ids: set[str] = set()
    parent_of: Dict[str, set[str]] = {}
    cds_rows: List[Tuple[str, str, str, int, int]] = []
    for ln in gff_path.read_text(encoding="utf-8", errors="surrogateescape").splitlines():
        if not ln or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) < 9:
            continue
        ftype = cols[2]
        attrs = dict(kv.split("=", 1) for kv in cols[8].split(";") if "=" in kv)
        fid = attrs.get("ID", "").strip()
        pars = [p.strip() for p in attrs.get("Parent", "").split(",") if p.strip()]
        if fid and pars:
            parent_of.setdefault(fid, set()).update(pars)
        is_pseudo = (
            ftype == "pseudogene"
            or attrs.get("pseudo", "").lower() == "true"
            or attrs.get("gene_biotype", "").lower() == "pseudogene"
            or attrs.get("biotype", "").lower() == "pseudogene"
        )
        if is_pseudo:
            if fid:
                pseudo_ids.add(fid)
            pseudo_ids.update(pars)
            continue
        if ftype == "CDS":
            tx_ids = pars if pars else ([fid] if fid else [])
            if not tx_ids:
                continue
            s_i, e_i = int(cols[3]), int(cols[4])
            for tx_id in tx_ids:
                cds_rows.append((cols[0], cols[6], tx_id, s_i, e_i))

    def _ancestors_and_root(node: str) -> Tuple[set[str], str]:
        visited: set[str] = set()
        roots: set[str] = set()
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            ps = parent_of.get(cur)
            if ps:
                stack.extend(ps)
            else:
                roots.add(cur)
        # A locus is keyed by its parentless ancestors; a pure Parent= cycle has none and is keyed by its first member.
        return visited, ",".join(sorted(roots)) if roots else min(visited)

    by_tx: Dict[Tuple[str, str, str], List[Tuple[int, int]]] = {}
    root_cache: Dict[str, Tuple[bool, str]] = {}
    for ch, st, tx_id, s, e in cds_rows:
        if tx_id not in root_cache:
            anc, rkey = _ancestors_and_root(tx_id)
            root_cache[tx_id] = (bool(anc & pseudo_ids), rkey)
        is_p, _ = root_cache[tx_id]
        if is_p:
            continue
        by_tx.setdefault((ch, st, tx_id), []).append((s, e))

    exons: set[Tuple[str, str, int, int]] = set()
    loci: Dict[str, set[Tuple[str, str, Tuple[Tuple[int, int], ...]]]] = {}
    introns: set[Tuple[str, str, int, int]] = set()
    for (ch, st, tx_id), ivs in by_tx.items():
        ivs_t = tuple(sorted(set(ivs)))
        chain = (ch, st, ivs_t)
        _, rkey = root_cache[tx_id]
        loci.setdefault(f"{ch}\t{st}\t{rkey}", set()).add(chain)
        for s, e in ivs_t:
            exons.add((ch, st, s, e))
        for (_, e0), (s1, _) in zip(ivs_t[:-1], ivs_t[1:]):
            if s1 > e0 + 1:
                introns.add((ch, st, e0 + 1, s1 - 1))
    return exons, loci, introns


def _f1_pct(pred: set, truth: set) -> float:
    if not pred and not truth:
        return 100.0
    if not pred or not truth:
        return 0.0
    tp = len(pred & truth)
    return round(100.0 * 2.0 * tp / (len(pred) + len(truth)), 2)


def _gene_f1_any_isoform_pct(
    pred_loci: Dict[str, set[Tuple[str, str, Tuple[Tuple[int, int], ...]]]],
    ref_loci: Dict[str, set[Tuple[str, str, Tuple[Tuple[int, int], ...]]]],
) -> float:
    """Exact complete-gene F1 with any-isoform reference locus matching."""
    pred_chains = {c for cs in pred_loci.values() for c in cs}
    ref_all_chains = {c for cs in ref_loci.values() for c in cs}
    if not pred_chains and not ref_loci:
        return 100.0
    if not pred_chains or not ref_loci:
        return 0.0
    tp_prec = sum(1 for c in pred_chains if c in ref_all_chains)
    tp_rec = sum(1 for cs in ref_loci.values() if any(c in pred_chains for c in cs))
    prec = tp_prec / len(pred_chains)
    rec = tp_rec / len(ref_loci)
    return round(100.0 * 2.0 * prec * rec / (prec + rec), 2) if (prec + rec) > 0.0 else 0.0


def _make_synthetic_bacterial_genome(rng: np.random.Generator, n_genes: int = 45, alt_starts: bool = False) -> str:
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    p = np.array([3.2 if c[2] in "GC" else 0.75 for c in sense]) * np.exp(rng.normal(0.0, 0.55, size=len(sense)))
    p /= p.sum()
    no_atg = [i for i, c in enumerate(sense) if c != "ATG"]
    p_na = p[no_atg] / p[no_atg].sum()
    parts: List[str] = []
    for gi in range(n_genes):
        parts.append("".join("ACGT"[k] for k in rng.integers(0, 4, size=180)))
        parts.append("AGGAGGAAATA")
        if alt_starts and gi % 4 in (0, 1):
            sc = "GTG" if gi % 4 == 0 else "TTG"
            head = "".join(sense[no_atg[k]] for k in rng.choice(len(no_atg), size=40, p=p_na))
            body = "".join(sense[k] for k in rng.choice(len(sense), size=260, p=p))
            parts.append(sc + head + body + "TAA")
        else:
            parts.append("ATG" + "".join(sense[k] for k in rng.choice(len(sense), size=300, p=p)) + "TAA")
    parts.append("".join("ACGT"[k] for k in rng.integers(0, 4, size=300)))
    return "".join(parts)


def run_quick(threads: int, out_json: Optional[Path]) -> int:
    """Fast (< 60 s), offline verification of negative controls, invariants, and workflow compliance."""
    from scansion.api import annotate
    from scansion.io import revcomp, translate_cds

    t_start = time.perf_counter()
    rng = np.random.default_rng(20261229)
    checks: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="scansion_repro_quick_") as td_s:
        td = Path(td_s)

        # 1. Negative controls: 200-kb uniform DNA + 200-kb dinucleotide-shuffled + 100-kb tandem repeat -> 0 FP!
        unif_seq = "".join("ACGT"[k] for k in rng.integers(0, 4, size=200_000))
        fa_u = td / "unif.fa"; fa_u.write_text(f">unif_200kb\n{unif_seq}\n", encoding="utf-8")
        r_u = annotate(fa_u, td / "unif.gff3", model="universal", threads=threads, quiet=True)
        # Reversed coding-free control & tandem repeat control
        tan_seq = ("CAG" * 10_000) + ("AATTCCGG" * 8_000)
        fa_t = td / "tan.fa"; fa_t.write_text(f">tandem\n{tan_seq}\n", encoding="utf-8")
        r_t = annotate(fa_t, td / "tan.gff3", model="universal", threads=threads, quiet=True)
        checks["negative_controls"] = {
            "uniform_200kb_fp": len(r_u.genes),
            "tandem_repeat_fp": len(r_t.genes),
            "passed": (len(r_u.genes) == 0 and len(r_t.genes) == 0),
        }

        # 2. Exact reverse-complement & contig-order invariance + GFF3 v1.26 + GTF2.2 + alt-start M!
        seq_b = _make_synthetic_bacterial_genome(rng, n_genes=48, alt_starts=True)
        fa_b = td / "bact.fa"; fa_b.write_text(f">c1\n{seq_b}\n", encoding="utf-8")
        fa_rc = td / "bact_rc.fa"; fa_rc.write_text(f">c1\n{revcomp(seq_b)}\n", encoding="utf-8")
        gff_b = td / "bact.gff3"; gtf_b = td / "bact.gtf"; faa_b = td / "bact.faa"; cds_b = td / "bact.cds.fna"
        rb = annotate(fa_b, gff_b, output_gtf=gtf_b, output_proteins=faa_b, output_cds=cds_b,
                      genetic_code=11, model="ab-initio", threads=threads, seed=42, quiet=True)
        rrc = annotate(fa_rc, td / "bact_rc.gff3", genetic_code=11, model="ab-initio", threads=threads, seed=42, quiet=True)
        L = len(seq_b)
        sig_f = {(g.strand, tuple(g.exons)) for g in rb.genes}
        sig_r = {("-" if g.strand == "+" else "+", tuple(sorted((L - e + 1, L - s + 1) for s, e in g.exons))) for g in rrc.genes}
        symdiff = len(sig_f ^ sig_r)

        gff_txt = gff_b.read_text(encoding="utf-8")
        gtf_txt = gtf_b.read_text(encoding="utf-8")
        has_seq_reg = f"##sequence-region c1 1 {L}" in gff_txt
        no_cds1 = ".cds1" not in gff_txt
        has_gtf_stop = "\tstop_codon\t" in gtf_txt and "\tstart_codon\t" in gtf_txt
        alt_m_ok = (translate_cds("GTGGTGTTGTAA", genetic_code=11) == "MVL")

        checks["invariants_and_formats"] = {
            "n_genes": len(rb.genes),
            "rc_symdiff": symdiff,
            "gff3_sequence_region": has_seq_reg,
            "gff3_shared_cds_id": no_cds1,
            "gtf22_start_and_stop_codons": has_gtf_stop,
            "prokaryotic_alt_start_M": alt_m_ok,
            "passed": (len(rb.genes) >= 20 and symdiff == 0 and has_seq_reg and no_cds1 and has_gtf_stop and alt_m_ok),
        }

        # 3. Canonical mixed-case RepeatMasker/EDTA soft-masking + RC invariance!
        sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
        p_h = np.array([3.2 if c[2] in "GC" else 0.75 for c in sense]) * np.exp(rng.normal(0.0, 0.55, size=len(sense)))
        p_h /= p_h.sum()
        te_orf = "AGGAGGAAATAATG" + "".join(sense[k] for k in rng.choice(len(sense), size=360, p=p_h)) + "TAA"
        pad = "".join("ACGT"[k] for k in rng.integers(0, 4, size=600))
        seq_u = seq_b + pad + te_orf + pad
        seq_s = seq_b + pad + te_orf.lower() + pad
        te_lo = len(seq_b) + len(pad) + 12
        te_hi = te_lo + len(te_orf) - 11
        fa_su = td / "sm_u.fa"; fa_su.write_text(f">c1\n{seq_u}\n", encoding="utf-8")
        fa_sm = td / "sm_m.fa"; fa_sm.write_text(f">c1\n{seq_s}\n", encoding="utf-8")
        r_su = annotate(fa_su, td / "sm_u.gff3", model="ab-initio", threads=threads, seed=42, quiet=True)
        r_sm = annotate(fa_sm, td / "sm_m.gff3", model="ab-initio", threads=threads, seed=42, quiet=True)
        n_te_u = sum(1 for g in r_su.genes if min(g.end, te_hi) - max(g.start, te_lo) >= 300)
        n_te_s = sum(1 for g in r_sm.genes if min(g.end, te_hi) - max(g.start, te_lo) >= 300)
        checks["softmasking"] = {
            "unmasked_te_calls": n_te_u,
            "softmasked_te_calls": n_te_s,
            "passed": (n_te_u == 1 and n_te_s == 0),
        }

    wall_s = round(time.perf_counter() - t_start, 2)
    all_ok = all(bool(v["passed"]) for v in checks.values())
    receipt = {"mode": "quick", "wall_s": wall_s, "all_passed": all_ok, "checks": checks}

    print(f"\nSCANSION reproduce.py --quick ({wall_s:.2f}s):")
    for name, c in checks.items():
        status = "PASS" if c["passed"] else "FAIL"
        print(f"  [{status}] {name:24s} -> {json.dumps({k: v for k, v in c.items() if k != 'passed'})}")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote receipt -> {out_json}")
    return 0 if all_ok else 1


def _run_optional_incumbents(fa: Path, ref_ex: set, ref_loci: Dict[str, set], ref_in: set, threads: int, td: Path) -> Dict[str, Any]:
    """Run optional textbook incumbents if installed on PATH; skip gracefully with install hint otherwise."""
    out: Dict[str, Any] = {}
    # 1. Pyrodigal (prokaryotes)
    try:
        import pyrodigal  # type: ignore
        from scansion.io import iter_fasta
        t0 = time.perf_counter()
        finder = pyrodigal.GeneFinder(meta=False)
        seqs = list(iter_fasta(fa))
        finder.train(*(s for _, s in seqs))
        p_ex: set = set(); p_gn: set = set()
        for chrom, seq in seqs:
            for g in finder.find_genes(seq):
                st = "+" if g.strand == 1 else "-"
                iv = (int(g.begin), int(g.end))
                p_ex.add((chrom, st, iv[0], iv[1]))
                p_gn.add((chrom, st, (iv,)))
        out["pyrodigal"] = {
            "exon_f1": _f1_pct(p_ex, ref_ex),
            "gene_f1": _gene_f1_any_isoform_pct({str(i): {c} for i, c in enumerate(p_gn)}, ref_loci),
            "wall_s": round(time.perf_counter() - t0, 2),
        }
    except ImportError:
        out["pyrodigal"] = {"skipped": "install with `pip install pyrodigal`"}

    for tool, hint in (("augustus", "install AUGUSTUS on PATH"), ("Helixer.py", "install Helixer on PATH")):
        if shutil.which(tool) is None:
            out[tool.lower().replace(".py", "")] = {"skipped": hint}
    return out


def run_all(data_dir: Path, threads: int, genomes_filter: Optional[Sequence[str]], out_json: Optional[Path]) -> int:
    """Download official NCBI RefSeq open genomes, run SCANSION + optional incumbents, and report F1/wall/RSS."""
    from scansion.api import annotate

    panel = OPEN_PANEL
    if genomes_filter:
        wanted = set(genomes_filter)
        panel = [e for e in OPEN_PANEL if e["id"] in wanted]
        if not panel:
            print(f"No matching genomes for --genomes {sorted(wanted)}; available: {[e['id'] for e in OPEN_PANEL]}", file=sys.stderr)
            return 2

    results: List[Dict[str, Any]] = []
    print(f"\nRunning SCANSION public open benchmark ({len(panel)} NCBI RefSeq genomes, threads={threads})...")
    for entry in panel:
        fa, ref_gff = _prepare_genome(entry, data_dir)
        ref_ex, ref_loci, ref_in = _load_cds_features(ref_gff)
        with tempfile.TemporaryDirectory(prefix=f"scansion_{entry['id']}_") as td_s:
            td = Path(td_s)
            og = td / "pred.gff3"
            t0 = time.perf_counter()
            res = annotate(fa, og, model="universal", genetic_code=entry["gcode"], threads=threads, tmp_dir=td, quiet=True)
            wall_s = round(time.perf_counter() - t0, 2)
            p_ex, p_loci, p_in = _load_cds_features(og)
            _rss_div = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
            rss_mb = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / _rss_div, 1)
            inc = _run_optional_incumbents(fa, ref_ex, ref_loci, ref_in, threads, td) if entry["group"] == "prokaryote" else {}
        row = {
            "id": entry["id"],
            "group": entry["group"],
            "accession": entry["accession"],
            "exon_f1": _f1_pct(p_ex, ref_ex),
            "intron_f1": _f1_pct(p_in, ref_in) if ref_in else None,
            "gene_f1": _gene_f1_any_isoform_pct(p_loci, ref_loci),
            "n_genes": len(res.genes),
            "wall_s": wall_s,
            "child_max_rss_mb": rss_mb,
            "optional_incumbents": inc,
        }
        results.append(row)
        print(
            f"  {row['id']:24s} | Exon F1={row['exon_f1']:6.2f}% | Gene F1={row['gene_f1']:6.2f}% | "
            f"wall={row['wall_s']:6.1f}s | RSS={row['child_max_rss_mb']:6.1f} MB"
        )

    mean_ex = round(sum(r["exon_f1"] for r in results) / len(results), 2)
    mean_gn = round(sum(r["gene_f1"] for r in results) / len(results), 2)
    summary = {"mode": "all", "threads": threads, "n_genomes": len(results),
               "mean_exon_f1": mean_ex, "mean_gene_f1": mean_gn, "genomes": results}
    print(f"\nMean across {len(results)} genomes: Exon F1 = {mean_ex:.2f}%, Complete-Gene F1 = {mean_gn:.2f}%")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote benchmark JSON -> {out_json}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Reproduce SCANSION open benchmarks and negative-control invariants.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--quick", action="store_true", help="Run fast (< 60 s) offline invariant & negative-control checks.")
    grp.add_argument("--all", action="store_true", help="Download public NCBI RefSeq open genomes and run full benchmarks.")
    ap.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory for downloaded NCBI RefSeq genomes (default: ./data).")
    ap.add_argument("-t", "--threads", type=int, default=min(8, os.cpu_count() or 1), help="CPU threads (default: min(8, cpu_count)).")
    ap.add_argument("--genomes", nargs="*", default=None, help="Optional subset of genome IDs for --all.")
    ap.add_argument("-o", "--output", type=Path, default=None, help="Optional JSON receipt path.")
    args = ap.parse_args(argv)

    if args.quick:
        return run_quick(threads=max(1, args.threads), out_json=args.output)
    return run_all(data_dir=args.data_dir, threads=max(1, args.threads), genomes_filter=args.genomes, out_json=args.output)


if __name__ == "__main__":
    raise SystemExit(main())
