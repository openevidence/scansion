"""Zero-dependency `.pbx` (PBX1 v1) single-cell expression ingestion and post-hoc gene validation for SCANSION."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from urllib.parse import quote
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ._pbx import CODEC_ZSTD, PbxError, PbxReader, _has_zstd, is_pbx_source


@dataclass(frozen=True)
class PbxExpressionSummary:
    """Streaming per-gene expression summary loaded from a local `.pbx` file or HTTP(S) Range URL."""

    source: str
    n_cells: int
    n_genes: int
    gene_ids: Tuple[str, ...]
    gene_names: Tuple[str, ...]
    counts: np.ndarray            # float64 total counts per gene, shape (n_genes,)
    cells_expressed: np.ndarray   # int64 expressing cell count per gene, shape (n_genes,)
    detected: Optional[np.ndarray]  # optional gene/detected block when present
    meta: Dict[str, Any]

    def build_index(self) -> Dict[str, int]:
        idx: Dict[str, int] = {}
        for i, gid in enumerate(self.gene_ids):
            if gid and gid not in idx:
                idx[gid] = i
        for i, gnm in enumerate(self.gene_names):
            if gnm and gnm not in idx:
                idx[gnm] = i
        for i, gid in enumerate(self.gene_ids):
            lo = gid.lower()
            if lo and lo not in idx:
                idx[lo] = i
        for i, gnm in enumerate(self.gene_names):
            lo = gnm.lower()
            if lo and lo not in idx:
                idx[lo] = i
        return idx


@dataclass(frozen=True)
class PbxValidationResult:
    """Summary of matching SCANSION gene predictions against a `.pbx` expression atlas."""

    source: str
    n_cells: int
    n_genes: int
    n_predicted: int
    n_matched: int
    n_expressed: int
    matched_genes: Dict[str, Dict[str, Any]]
    annotated_gff3: Optional[Path] = None


def _summarize_counts_streaming(reader: PbxReader) -> Tuple[np.ndarray, np.ndarray]:
    """Accumulate per-gene total counts and expressing cell counts in O(shard_nnz) RAM (no densification)."""
    n_genes = reader.n_genes
    tot_counts = np.zeros(n_genes, dtype=np.float64)
    cells_expr = np.zeros(n_genes, dtype=np.int64)
    c = reader.directory.get("counts")
    if not c or n_genes == 0:
        return tot_counts, cells_expr

    if "genes" in c:
        for a, _b, sizes, _idx, vals in reader.iter_gene_shards():
            if vals.size == 0:
                continue
            nz_mask = sizes > 0
            if not np.any(nz_mask):
                continue
            ends = np.cumsum(sizes, dtype=np.int64)
            if int(ends[-1]) != int(vals.size):
                raise PbxError(f"Malformed gene shard: sum(sizes)={int(ends[-1])} != len(vals)={int(vals.size)}")
            starts = ends - sizes
            nz_pos = np.flatnonzero(nz_mask)
            pos_v = (vals > 0).astype(np.int64)
            tot_counts[a + nz_pos] = np.add.reduceat(vals.astype(np.float64, copy=False), starts[nz_pos])
            cells_expr[a + nz_pos] = np.add.reduceat(pos_v, starts[nz_pos])
        return tot_counts, cells_expr

    t_cells = c.get("cells")
    if t_cells is not None:
        if int(t_cells["codec"]) == CODEC_ZSTD and not _has_zstd():
            raise PbxError("Cells-only zstd-compressed .pbx requires zstandard (Python <3.14) or panbiota-atlas")
        for _a, _b, _ptr, idx, vals in reader.iter_cell_chunks():
            if vals.size == 0:
                continue
            np.add.at(tot_counts, idx, vals.astype(np.float64, copy=False))
            pos_idx = idx[vals > 0]
            if pos_idx.size:
                np.add.at(cells_expr, pos_idx, 1)
    return tot_counts, cells_expr


def load_pbx_expression(source: str | os.PathLike[str]) -> PbxExpressionSummary:
    """Load per-gene expression statistics from a local `.pbx` file or HTTP(S) `.pbx` Range URL."""
    s = os.fspath(source)
    with PbxReader(s) as r:
        g_ids = tuple(r.gene_ids())
        g_names = tuple(r.gene_names())
        det = r.gene_detected()
        counts, cells_expr = _summarize_counts_streaming(r)
        return PbxExpressionSummary(
            source=s,
            n_cells=r.n_cells,
            n_genes=r.n_genes,
            gene_ids=g_ids,
            gene_names=g_names,
            counts=counts,
            cells_expressed=cells_expr,
            detected=(det.copy() if det is not None else None),
            meta=dict(r.meta),
        )


def _lookup_pbx_gene(
    gene_id: str,
    gene_name: Optional[str],
    gene_id_map: Optional[Mapping[str, str]],
    idx: Mapping[str, int],
) -> Optional[int]:
    cands: List[str] = []
    if gene_id_map is not None:
        if gene_id in gene_id_map:
            cands.append(str(gene_id_map[gene_id]))
        if gene_name and gene_name in gene_id_map:
            cands.append(str(gene_id_map[gene_name]))
    cands.append(gene_id)
    if gene_name:
        cands.append(gene_name)
    for k in cands:
        if k in idx:
            return idx[k]
        lo = k.lower()
        if lo in idx:
            return idx[lo]
    return None


def annotate_with_pbx(
    prediction_or_gff3: Any,
    pbx_source: str | os.PathLike[str] | PbxExpressionSummary,
    *,
    gene_id_map: Optional[Mapping[str, str]] = None,
    output_gff3: Optional[str | os.PathLike[str]] = None,
) -> PbxValidationResult:
    """Attach `.pbx` single-cell expression support to SCANSION predictions or a GFF3 file.

    Leaves predicted coordinates, scores, and FDR filtering strictly unchanged.
    """
    summary = pbx_source if isinstance(pbx_source, PbxExpressionSummary) else load_pbx_expression(pbx_source)
    idx = summary.build_index()
    denom = float(max(1, summary.n_cells))

    in_gff: Optional[Path] = None
    gene_entries: List[Tuple[str, Optional[str]]] = []

    if isinstance(prediction_or_gff3, (str, os.PathLike)):
        in_gff = Path(prediction_or_gff3)
        seen: set[str] = set()
        for ln in in_gff.read_text(encoding="utf-8").splitlines():
            if not ln or ln.startswith("#"):
                continue
            cols = ln.split("\t")
            if len(cols) >= 9 and cols[2] == "gene":
                attrs = dict(kv.split("=", 1) for kv in cols[8].split(";") if "=" in kv)
                gid = attrs.get("ID", "")
                if gid and gid not in seen:
                    seen.add(gid)
                    gene_entries.append((gid, attrs.get("Name")))
    elif hasattr(prediction_or_gff3, "genes"):
        in_gff = getattr(prediction_or_gff3, "gff3_path", None)
        for g in prediction_or_gff3.genes:
            gene_entries.append((str(g.gene_id), None))
    else:
        for g in prediction_or_gff3:
            gene_entries.append((str(g.gene_id), None))

    matched: Dict[str, Dict[str, Any]] = {}
    n_expr = 0
    for gid, gnm in gene_entries:
        gi = _lookup_pbx_gene(gid, gnm, gene_id_map, idx)
        if gi is None:
            continue
        cnt = float(summary.counts[gi])
        ce = int(summary.cells_expressed[gi])
        frac = float(ce) / denom
        if ce > 0:
            n_expr += 1
        matched[gid] = {
            "pbx_gene": summary.gene_names[gi] or summary.gene_ids[gi],
            "pbx_gene_id": summary.gene_ids[gi],
            "pbx_counts": round(cnt, 4),
            "pbx_cells": ce,
            "pbx_frac": round(frac, 6),
        }

    out_path: Optional[Path] = None
    if output_gff3 is not None:
        if in_gff is None or not Path(in_gff).is_file():
            raise ValueError("output_gff3 requires an existing input GFF3 path or AnnotationResult with gff3_path.")
        out_path = Path(output_gff3)
        out_lines: List[str] = []
        for ln in Path(in_gff).read_text(encoding="utf-8").splitlines(keepends=True):
            if not ln or ln.startswith("#"):
                out_lines.append(ln)
                continue
            cols = ln.rstrip("\r\n").split("\t")
            if len(cols) >= 9 and cols[2] == "gene":
                attrs = dict(kv.split("=", 1) for kv in cols[8].split(";") if "=" in kv)
                gid = attrs.get("ID", "")
                if gid in matched:
                    m = matched[gid]
                    cnt_s = f"{round(float(m['pbx_counts']), 4):.4f}".rstrip("0").rstrip(".") or "0"
                    extra = f"pbx_gene={quote(str(m['pbx_gene']), safe='')};pbx_counts={cnt_s};pbx_cells={m['pbx_cells']};pbx_frac={m['pbx_frac']:.6f}"
                    kept = [
                        tok for tok in cols[8].rstrip(";").split(";")
                        if tok and not tok.startswith(("pbx_gene=", "pbx_counts=", "pbx_cells=", "pbx_frac="))
                    ]
                    base_attr = ";".join(kept)
                    cols[8] = f"{base_attr};{extra}" if base_attr else extra
                    out_lines.append("\t".join(cols) + "\n")
                    continue
            out_lines.append(ln)
        out_path.write_text("".join(out_lines), encoding="utf-8")

    return PbxValidationResult(
        source=summary.source,
        n_cells=summary.n_cells,
        n_genes=summary.n_genes,
        n_predicted=len(gene_entries),
        n_matched=len(matched),
        n_expressed=n_expr,
        matched_genes=matched,
        annotated_gff3=out_path,
    )


__all__ = [
    "PbxError",
    "PbxExpressionSummary",
    "PbxValidationResult",
    "annotate_with_pbx",
    "is_pbx_source",
    "load_pbx_expression",
]
