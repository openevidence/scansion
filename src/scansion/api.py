"""High-level Python API for SCANSION."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .io import write_cds_fasta, write_gtf, write_proteins_fasta


@dataclass
class GenePrediction:
    gene_id: str
    chrom: str
    strand: str
    exons: List[Tuple[int, int]]  # 1-based inclusive CDS intervals sorted ascending
    score: float
    phases: List[int] = field(default_factory=list)
    partial_5p: bool = False
    partial_3p: bool = False
    transcript_id: str = ""

    @property
    def start(self) -> int:
        return self.exons[0][0]

    @property
    def end(self) -> int:
        return self.exons[-1][1]

    @property
    def cds_length(self) -> int:
        return sum(e - s + 1 for s, e in self.exons)


@dataclass
class AnnotationDiagnostics:
    total_bp: int = 0
    mean_gc: float = 0.0
    gc_bins: int = 1
    genetic_code: int = 1
    splicing_enabled: bool = False
    rbs_enabled: bool = False
    operon_overlap_enabled: bool = False
    alt_starts_enabled: bool = False
    n_stage0_seeds: int = 0
    n_stage0_exon_seeds: int = 0
    em_iters_run: int = 0
    intron_median_bp: float = 0.0
    n_genes_raw: int = 0
    n_genes_decoy: int = 0
    fdr_score_threshold: float = 0.0
    n_genes_final: int = 0
    wall_sec: float = 0.0
    termination_reason: str = "unknown"


@dataclass
class AnnotationResult:
    genes: List[GenePrediction] = field(default_factory=list)
    diagnostics: AnnotationDiagnostics = field(default_factory=AnnotationDiagnostics)
    gff3_path: Optional[Path] = None
    universal_diagnostics: Optional[Dict[str, object]] = None
    pbx_validation: Optional[object] = None


def _locate_core_binary() -> Path:
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "bin" / "scansion-core",
        pkg_dir.parent.parent / "scansion-core",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("scansion-core")
    if found:
        return Path(found)
    raise FileNotFoundError(
        "Native scansion-core binary not found. Reinstall with `pip install --no-build-isolation .`."
    )


def _parse_partial_flags(amap: Dict[str, str], strand: str) -> Tuple[bool, bool]:
    p5 = False
    p3 = False
    pval = amap.get("partial", "")
    if pval == "true":
        open_l = "start_range" in amap
        open_r = "end_range" in amap
        if open_l or open_r:
            p5 = open_l if strand == "+" else open_r
            p3 = open_r if strand == "+" else open_l
        else:
            p5 = True
            p3 = True
    elif len(pval) == 2 and pval[0] in "01" and pval[1] in "01":
        p5 = pval[0] == "1"
        p3 = pval[1] == "1"
    return p5, p3


def _parse_gff3_predictions(gff3_path: Path) -> List[GenePrediction]:
    gene_meta: Dict[str, Tuple[str, str, float, bool, bool]] = {}
    tx_preds: Dict[str, GenePrediction] = {}
    tx_order: List[str] = []
    exon_rows: Dict[str, List[Tuple[int, int, int]]] = {}
    gene_has_tx: set[str] = set()
    with open(gff3_path, "r", encoding="utf-8", errors="surrogateescape") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, _, ftype, s_str, e_str, score_str, strand, phase_str, attrs = parts
            amap = {}
            for tok in attrs.split(";"):
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    amap[k] = v
            if ftype == "gene":
                gid = amap.get("ID", "")
                sc = float(score_str) if score_str != "." else 0.0
                p5, p3 = _parse_partial_flags(amap, strand)
                gene_meta[gid] = (chrom, strand, sc, p5, p3)
            elif ftype == "mRNA":
                tid = amap.get("ID", "")
                gid = amap.get("Parent", tid)
                sc = float(score_str) if score_str != "." else 0.0
                p5, p3 = _parse_partial_flags(amap, strand)
                if gid in gene_meta and score_str == ".":
                    sc = gene_meta[gid][2]
                tx_preds[tid] = GenePrediction(
                    gene_id=gid, transcript_id=tid, chrom=chrom, strand=strand,
                    exons=[], score=sc, phases=[], partial_5p=p5, partial_3p=p3,
                )
                tx_order.append(tid)
                exon_rows[tid] = []
                gene_has_tx.add(gid)
            elif ftype == "CDS":
                pid = amap.get("Parent", "")
                if pid not in tx_preds and pid in gene_meta:
                    gch, gst, gsc, gp5, gp3 = gene_meta[pid]
                    tx_preds[pid] = GenePrediction(
                        gene_id=pid, transcript_id=f"{pid}.t1", chrom=gch, strand=gst,
                        exons=[], score=gsc, phases=[], partial_5p=gp5, partial_3p=gp3,
                    )
                    tx_order.append(pid)
                    exon_rows[pid] = []
                    gene_has_tx.add(pid)
                if pid in tx_preds:
                    ph = int(phase_str) if phase_str in ("0", "1", "2") else 0
                    exon_rows[pid].append((int(s_str), int(e_str), ph))
    out: List[GenePrediction] = []
    for tid in tx_order:
        g = tx_preds[tid]
        rows = sorted(exon_rows[tid], key=lambda x: (x[0], x[1]))
        g.exons = [(s, e) for s, e, _ in rows]
        g.phases = [ph for _, _, ph in rows]
        out.append(g)
    return out


def _normalize_genetic_code(genetic_code: str | int) -> str:
    """Validate and normalize `--gcode` (`auto`, 1, 4, 6, or 11); reject malformed values loudly."""
    if isinstance(genetic_code, bool):
        raise ValueError(f"Invalid genetic_code {genetic_code!r}; expected 'auto' or an integer code in (1, 4, 6, 11).")
    if isinstance(genetic_code, int):
        if genetic_code not in (1, 4, 6, 11):
            raise ValueError(f"Unsupported genetic_code {genetic_code}; expected 'auto', 1, 4, 6, or 11.")
        return str(genetic_code)
    s = str(genetic_code).strip()
    if s.lower() == "auto":
        return "auto"
    if not s.isdigit():
        raise ValueError(f"Invalid genetic_code {genetic_code!r}; expected 'auto' or an integer code in (1, 4, 6, 11).")
    v = int(s)
    if v not in (1, 4, 6, 11):
        raise ValueError(f"Unsupported genetic_code {v}; expected 'auto', 1, 4, 6, or 11.")
    return str(v)


def annotate(
    genome_fasta: str | Path,
    output_gff3: Optional[str | Path] = None,
    *,
    rna: Optional[str | Path] = None,
    proteins: Optional[str | Path] = None,
    output_gtf: Optional[str | Path] = None,
    output_proteins: Optional[str | Path] = None,
    output_cds: Optional[str | Path] = None,
    tmp_dir: Optional[str | Path] = None,
    quiet: bool = False,
    fdr: float = 0.05,
    threads: int = 0,
    allow_partial: bool = True,
    genetic_code: str | int = "auto",
    model: str = "universal",
    seed: Optional[int] = None,
    pbx: Optional[str | os.PathLike] = None,
    _scorer_override=None,
) -> AnnotationResult:
    """Annotate eukaryotic or prokaryotic genes from raw genomic FASTA (zero retraining).

    Operates cleanly across three seamlessly unified evidence modes under ONE core model:
      - ab initio (rna=None, proteins=None)
      - + RNA-seq / isoform evidence (rna=<WEFT GTF/GFF3 or splice-junction TSV>)
      - + Protein-homology evidence (proteins=<PARALLAX BLAST6 TSV or spliced GFF3>)
    """
    genetic_code = _normalize_genetic_code(genetic_code)
    core_bin = _locate_core_binary()
    genome_path = Path(genome_fasta)
    if not genome_path.is_file():
        raise FileNotFoundError(f"Genome FASTA not found: {genome_path}")

    tmp_root: Optional[str] = None
    if tmp_dir is not None:
        tp = Path(tmp_dir)
        tp.mkdir(parents=True, exist_ok=True)
        tmp_root = str(tp)

    with tempfile.TemporaryDirectory(prefix="scansion_", dir=tmp_root) as td:
        td_path = Path(td)
        gff_out = Path(output_gff3) if output_gff3 is not None else (td_path / "predictions.gff3")
        gff_out.parent.mkdir(parents=True, exist_ok=True)
        diag_path = td_path / "diag.json"

        def _unpack_gz(src_p: Path, prefix: str, default_name: str) -> Path:
            if str(src_p).lower().endswith(".gz"):
                inner = src_p.name[:-3] if len(src_p.name) > 3 else default_name
                decomp = td_path / f"{prefix}_{inner}"
                with gzip.open(src_p, "rb") as fin, open(decomp, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
                return decomp
            return src_p

        in_fa = _unpack_gz(genome_path, "genome", "genome_unpacked.fa")
        cmd = [
            str(core_bin),
            "-i", str(in_fa),
            "-o", str(gff_out),
            "--diag", str(diag_path),
            "--fdr", str(fdr),
            "--gcode", str(genetic_code),
        ]
        if rna is not None:
            in_rna = _unpack_gz(Path(rna), "rna", "rna_unpacked.tsv")
            cmd += ["--rna", str(in_rna)]
        if proteins is not None:
            in_prot = _unpack_gz(Path(proteins), "prot", "proteins_unpacked.tsv")
            cmd += ["--proteins", str(in_prot)]
        if threads > 0:
            cmd += ["-t", str(threads)]
        if not allow_partial:
            cmd.append("--no-partial")
        if seed is not None:
            cmd += ["--seed", str(int(seed))]

        univ_info: Dict[str, object] = {}
        if model == "ab-initio":
            if not quiet:
                print(f"[SCANSION] Running ab-initio core on {genome_path.name}...", file=sys.stderr, flush=True)
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"scansion-core exited with {proc.returncode}:\n{proc.stderr}")
        elif model == "universal":
            from .universal import run_universal_pipeline
            univ_info = run_universal_pipeline(
                core_bin, in_fa, gff_out, diag_path, cmd, threads,
                genetic_code=genetic_code,
                tmp_dir=tmp_root,
                quiet=quiet,
                _scorer_override=_scorer_override,
            )
        else:
            raise ValueError(f"Unknown model {model!r}; expected 'ab-initio' or 'universal'.")

        genes = _parse_gff3_predictions(gff_out)
        pbx_val = None
        if pbx is not None:
            from .pbx import annotate_with_pbx
            pbx_val = annotate_with_pbx(
                gff_out,
                pbx,
                output_gff3=(gff_out if output_gff3 is not None else None),
            )
        if output_gff3 is not None and gff_out.is_file():
            from . import __version__
            from .provenance import (
                compute_annotation_merkle,
                compute_fasta_merkle,
                compute_provenance_root,
                stamp_gff3_provenance,
            )
            fm = compute_fasta_merkle(in_fa)
            am = compute_annotation_merkle(genes)
            msha = "ab-initio" if (model == "ab-initio" or (univ_info and univ_info.get("universal_abstained"))) else str(univ_info.get("model_sha256") or "")
            pr_root = compute_provenance_root(fm, am, msha, __version__)
            stamp_gff3_provenance(
                gff_out,
                fasta_merkle=fm,
                annotation_merkle=am,
                provenance_root=pr_root,
                model_sha256=msha,
                version=__version__,
            )
        diag_dict = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.is_file() else {}
        diag = AnnotationDiagnostics(**{k: v for k, v in diag_dict.items() if hasattr(AnnotationDiagnostics, k)})

        if output_gtf is not None:
            write_gtf(genes, output_gtf)
        if output_proteins is not None:
            write_proteins_fasta(genes, in_fa, output_proteins, genetic_code=diag.genetic_code)
        if output_cds is not None:
            write_cds_fasta(genes, in_fa, output_cds)

        return AnnotationResult(
            genes=genes,
            diagnostics=diag,
            gff3_path=Path(output_gff3) if output_gff3 is not None else None,
            universal_diagnostics=(univ_info if univ_info else None),
            pbx_validation=pbx_val,
        )


def predict_genes(
    sequences: Dict[str, str],
    *,
    fdr: float = 0.05,
    threads: int = 0,
    allow_partial: bool = True,
    genetic_code: str | int = "auto",
    model: str = "universal",
    seed: Optional[int] = None,
    pbx: Optional[str | os.PathLike] = None,
    tmp_dir: Optional[str | Path] = None,
    quiet: bool = True,
) -> AnnotationResult:
    """In-memory convenience wrapper accepting `{contig_name: dna_string}`."""
    tmp_root = str(Path(tmp_dir)) if tmp_dir is not None else None
    if tmp_root is not None:
        Path(tmp_root).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scansion_mem_", dir=tmp_root) as td:
        fa = Path(td) / "input.fa"
        with open(fa, "w", encoding="utf-8", errors="surrogateescape") as fh:
            for name, seq in sequences.items():
                fh.write(f">{name}\n")
                for i in range(0, len(seq), 80):
                    fh.write(seq[i : i + 80] + "\n")
        return annotate(
            fa, fdr=fdr, threads=threads, allow_partial=allow_partial,
            genetic_code=genetic_code, model=model, seed=seed, pbx=pbx,
            tmp_dir=tmp_root, quiet=quiet,
        )
