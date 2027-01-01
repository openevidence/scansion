"""Zero-dependency `.pbx` (PBX1 v1) single-cell expression ingestion and post-hoc gene validation for SCANSION."""

from __future__ import annotations

from dataclasses import dataclass
import bisect
import os
import sys
from pathlib import Path
from urllib.parse import quote
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from ._pbx import CODEC_ZSTD, PbxError, PbxReader, _has_zstd, is_pbx_source
from .io import open_text_in, open_text_out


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



def load_gene_id_map_tsv(tsv_path: str | os.PathLike[str]) -> Dict[str, str]:
    """Load a 2-column TSV mapping predicted GFF3 gene IDs to `.pbx` gene symbols/IDs."""
    mp: Dict[str, str] = {}
    with open_text_in(tsv_path) as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\t")
            if len(parts) >= 2 and parts[0] and parts[1]:
                mp[parts[0].strip()] = parts[1].strip()
    return mp


def map_genes_by_reference_gff(
    pred_gff3: str | os.PathLike[str],
    ref_gff: str | os.PathLike[str],
) -> Dict[str, str]:
    """Map predicted GFF3 gene IDs to reference gene symbols/IDs by largest strand-aware coordinate overlap.

    Prioritizes `gene` features over `mRNA`/`transcript` features (and prefers `gene`/`gene_name` over
    transcript accession `Name=` on `mRNA`/`transcript` rows), using a sorted prefix-max bisect index
    for O(log M + k) overlap lookup per predicted gene.
    """
    ref_raw: Dict[Tuple[str, str], List[Tuple[int, int, int, str]]] = {}
    with open_text_in(ref_gff) as fh:
        for ln in fh:
            if not ln or ln.startswith("#"):
                continue
            cols = ln.rstrip("\r\n").split("\t")
            if len(cols) < 9 or cols[2] not in ("gene", "mRNA", "transcript"):
                continue
            ftype = cols[2]
            chrom, s, e, strand = cols[0], int(cols[3]), int(cols[4]), cols[6]
            attrs: Dict[str, str] = {}
            for tok in cols[8].split(";"):
                tok = tok.strip()
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    attrs[k.strip()] = v.strip()
                elif " " in tok:
                    k, v = tok.split(" ", 1)
                    attrs[k.strip()] = v.strip().strip('"')
            if ftype == "gene":
                sym = attrs.get("Name") or attrs.get("gene") or attrs.get("gene_name") or attrs.get("ID") or attrs.get("gene_id")
                prio = 0
            else:
                # On RefSeq/Ensembl mRNA/transcript rows, Name= is often a transcript accession (NM_*/ENST*);
                # prefer gene/gene_name before falling back to Name/gene_id/ID.
                sym = attrs.get("gene") or attrs.get("gene_name") or attrs.get("Name") or attrs.get("gene_id") or attrs.get("ID")
                prio = 1
            if sym:
                ref_raw.setdefault((chrom, strand), []).append((s, e, prio, sym))

    # Build O(log M + k) sorted index with running prefix max end per (chrom, strand).
    ref_idx: Dict[Tuple[str, str], Tuple[List[int], List[int], List[Tuple[int, int, int, str]]]] = {}
    for key, rows in ref_raw.items():
        rows.sort(key=lambda r: (r[0], r[2], r[1], r[3]))
        starts = [r[0] for r in rows]
        pmax: List[int] = []
        mx = -1
        for r in rows:
            if r[1] > mx:
                mx = r[1]
            pmax.append(mx)
        ref_idx[key] = (starts, pmax, rows)

    out: Dict[str, str] = {}
    with open_text_in(pred_gff3) as fh:
        for ln in fh:
            if not ln or ln.startswith("#"):
                continue
            cols = ln.rstrip("\r\n").split("\t")
            if len(cols) < 9 or cols[2] != "gene":
                continue
            chrom, s, e, strand = cols[0], int(cols[3]), int(cols[4]), cols[6]
            attrs = dict(kv.split("=", 1) for kv in cols[8].split(";") if "=" in kv)
            gid = attrs.get("ID", "")
            if not gid or gid in out:
                continue
            entry = ref_idx.get((chrom, strand))
            if entry is None:
                continue
            starts, pmax, rows = entry
            # All intervals with rs <= e have index < hi; all with prefix max_end >= s have index >= lo.
            hi = bisect.bisect_right(starts, e)
            if hi == 0:
                continue
            lo = bisect.bisect_left(pmax, s, 0, hi)
            best_ov = 0
            best_prio = 2
            best_sym = None
            for idx_r in range(lo, hi):
                rs, re_, prio, sym = rows[idx_r]
                if re_ < s:
                    continue
                ov = min(e, re_) - max(s, rs) + 1
                if ov > best_ov or (ov == best_ov and prio < best_prio):
                    best_ov = ov
                    best_prio = prio
                    best_sym = sym
            if best_sym is not None:
                out[gid] = best_sym
    return out


def annotate_with_pbx(
    prediction_or_gff3: Any,
    pbx_source: str | os.PathLike[str] | PbxExpressionSummary,
    *,
    gene_id_map: Optional[Mapping[str, str]] = None,
    reference_gff: Optional[str | os.PathLike[str]] = None,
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
        with open_text_in(in_gff) as _igf:
            _in_lines = _igf.read().splitlines()
        for ln in _in_lines:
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
        seen_mem: set[str] = set()
        for g in prediction_or_gff3.genes:
            gid = str(g.gene_id)
            if gid not in seen_mem:
                seen_mem.add(gid)
                gene_entries.append((gid, None))
    else:
        seen_mem = set()
        for g in prediction_or_gff3:
            gid = str(g.gene_id)
            if gid not in seen_mem:
                seen_mem.add(gid)
                gene_entries.append((gid, None))

    eff_map: Optional[Dict[str, str]] = dict(gene_id_map) if gene_id_map is not None else None
    if reference_gff is not None:
        if in_gff is not None and Path(in_gff).is_file():
            ref_map = map_genes_by_reference_gff(in_gff, reference_gff)
        else:
            objs = list(prediction_or_gff3.genes) if hasattr(prediction_or_gff3, "genes") else list(prediction_or_gff3)
            if not all(hasattr(g, "chrom") and hasattr(g, "start") and hasattr(g, "end") and hasattr(g, "strand") for g in objs):
                raise ValueError("reference_gff requires a GFF3 path or GenePrediction objects with chrom/start/end/strand")
            import tempfile
            with tempfile.TemporaryDirectory(prefix="scansion_refmap_") as td_rm:
                tmp_gff = Path(td_rm) / "pred.gff3"
                with open(tmp_gff, "w", encoding="utf-8", errors="surrogateescape") as tf:
                    tf.write("##gff-version 3\n")
                    for g in objs:
                        tf.write(f"{g.chrom}\tSCANSION\tgene\t{int(g.start)}\t{int(g.end)}\t.\t{g.strand}\t.\tID={g.gene_id}\n")
                ref_map = map_genes_by_reference_gff(tmp_gff, reference_gff)
        if eff_map is None:
            eff_map = ref_map
        else:
            ref_map.update(eff_map)
            eff_map = ref_map
    matched: Dict[str, Dict[str, Any]] = {}
    n_expr = 0
    for gid, gnm in gene_entries:
        gi = _lookup_pbx_gene(gid, gnm, eff_map, idx)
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
        with open_text_in(in_gff) as _src_gf:
            _src_lines = _src_gf.readlines()
        for ln in _src_lines:
            if not ln or ln.startswith("#"):
                out_lines.append(ln)
                continue
            cols = ln.rstrip("\r\n").split("\t")
            if len(cols) >= 9 and cols[2] == "gene":
                attrs = dict(kv.split("=", 1) for kv in cols[8].split(";") if "=" in kv)
                gid = attrs.get("ID", "")
                kept = [
                    tok for tok in cols[8].rstrip(";").split(";")
                    if tok and not tok.startswith(("pbx_gene=", "pbx_counts=", "pbx_cells=", "pbx_frac="))
                ]
                base_attr = ";".join(kept)
                if gid in matched:
                    m = matched[gid]
                    cnt_s = f"{round(float(m['pbx_counts']), 4):.4f}".rstrip("0").rstrip(".") or "0"
                    extra = f"pbx_gene={quote(str(m['pbx_gene']), safe='')};pbx_counts={cnt_s};pbx_cells={m['pbx_cells']};pbx_frac={m['pbx_frac']:.6f}"
                    cols[8] = f"{base_attr};{extra}" if base_attr else extra
                else:
                    cols[8] = base_attr
                out_lines.append("\t".join(cols) + "\n")
                continue
            out_lines.append(ln)
        from .provenance import refresh_gff3_feature_integrity
        out_lines = refresh_gff3_feature_integrity(out_lines)
        with open_text_out(out_path) as _of:
            _of.write("".join(out_lines))

    if gene_entries and not matched:
        print("[SCANSION] Warning: 0 predicted genes matched `.pbx` gene IDs/names; pass --gene-id-map <tsv> or --reference-gff <gff3> to map generated scansion_g* IDs.", file=sys.stderr)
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
