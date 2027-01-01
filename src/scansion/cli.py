"""Command-line interface for SCANSION."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

from . import __version__
from .api import annotate
from ._pbx import PbxError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scansion",
        description="SCANSION: Zero-retrain eukaryotic and prokaryotic gene predictor with zero tuning knobs.",
    )
    parser.add_argument("--version", action="version", version=f"scansion {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict", help="Predict genes from genomic FASTA with optional RNA/protein evidence.")
    p.add_argument("genome", type=Path, help="Input genome FASTA file (plain or .gz; RepeatMasker/EDTA soft-masking respected).")
    p.add_argument("-o", "--output", required=True, help="Output GFF3 file path (`.gff3`, `.gff3.gz`, or `-` for stdout).")
    p.add_argument("--gtf", type=Path, default=None, help="Optional GTF2.2 output file path (`.gtf` or `.gtf.gz`).")
    p.add_argument("--faa", type=Path, default=None, help="Optional translated protein FASTA (`.faa` or `.faa.gz`).")
    p.add_argument("--cds", type=Path, default=None, help="Optional spliced nucleotide CDS FASTA (`.fna` or `.fna.gz`).")
    p.add_argument("--rna", type=Path, default=None, help="Optional RNA-seq GTF/GFF3 (e.g. WEFT) or junction TSV (plain or `.gz`).")
    p.add_argument("--proteins", type=Path, default=None, help="Optional protein hits (PARALLAX BLAST6 TSV or miniprot GFF3, plain or `.gz`).")
    p.add_argument("--pbx", default=None, help="Optional local .pbx file or HTTP(S) URL to attach single-cell expression attributes post-hoc.")
    p.add_argument("--gene-id-map", type=Path, default=None, help="Optional 2-column TSV mapping predicted gene IDs to .pbx gene symbols/IDs (with --pbx).")
    p.add_argument("--reference-gff", type=Path, default=None, help="Optional reference GFF3/GTF (plain or `.gz`) to map predicted genes to symbols by coordinate overlap (with --pbx).")
    p.add_argument("--tmp-dir", type=Path, default=None, help="Directory for temporary working files (defaults to $TMPDIR; avoids /tmp blowout on large genomes).")
    p.add_argument("--quiet", action="store_true", help="Suppress live progress lines on stderr.")
    p.add_argument("--fdr", type=float, default=0.05, help="Target-decoy spatial FDR cutoff in (0, 1) (default: 0.05; universal calibration uses fixed reference 0.05 so G(q1) <= G(q2) nests cleanly).")
    p.add_argument("-t", "--threads", type=int, default=None, help="CPU threads >= 1 (default: all available cores; scales smoothly to 64-128 cores).")
    p.add_argument("--gcode", default="auto", help="Genetic code table: auto (default), 1, 4, 6, or 11.")
    p.add_argument("--no-partial", action="store_true", help="Disable open partial-ORF calls at contig boundaries.")
    p.add_argument(
        "--model",
        choices=("universal", "ab-initio"),
        default="universal",
        help="Prediction model: universal (default, bundled 2.67 MB native C++20 SIMD neural network with zero external ML runtime) or ab-initio (fast training-free statistical fallback).",
    )
    p.add_argument("--diag-json", type=Path, default=None, help="Optional path to write diagnostic summary JSON.")

    pv = sub.add_parser("verify-merkle", help="Verify SCANSION GFF3 Merkle provenance headers (plain or `.gz`).")
    pv.add_argument("gff3", type=Path, help="Annotated GFF3 file (plain or `.gz`) with ##scansion-*-merkle headers.")
    pv.add_argument("--fasta", type=Path, default=None, help="Optional genome FASTA (plain or `.gz`) to verify fasta-merkle root.")

    pp = sub.add_parser("annotate-pbx", help="Attach .pbx single-cell expression support to an existing SCANSION GFF3.")
    pp.add_argument("gff3", type=Path, help="Input SCANSION GFF3 file (plain or `.gz`).")
    pp.add_argument("--pbx", required=True, help="Local .pbx file path or HTTP(S) .pbx URL.")
    pp.add_argument("--gene-id-map", type=Path, default=None, help="Optional 2-column TSV mapping predicted gene IDs to .pbx gene symbols/IDs.")
    pp.add_argument("--reference-gff", type=Path, default=None, help="Optional reference GFF3/GTF (plain or `.gz`) to map predicted genes to reference symbols by coordinate overlap.")
    pp.add_argument("-o", "--output", type=Path, default=None, help="Optional output GFF3 path (`.gff3` or `.gff3.gz`) with pbx_* attributes.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "verify-merkle":
            from .provenance import verify_provenance
            vr = verify_provenance(args.gff3, fasta_path=args.fasta)
            print(json.dumps(vr.__dict__, indent=2))
            return 0 if vr.ok else 1

        if args.command == "annotate-pbx":
            from .pbx import annotate_with_pbx, load_gene_id_map_tsv
            gmap = load_gene_id_map_tsv(args.gene_id_map) if args.gene_id_map is not None else None
            pr = annotate_with_pbx(
                args.gff3,
                args.pbx,
                gene_id_map=gmap,
                reference_gff=args.reference_gff,
                output_gff3=args.output,
            )
            print(json.dumps({
                "source": pr.source, "n_cells": pr.n_cells, "n_genes": pr.n_genes,
                "n_predicted": pr.n_predicted, "n_matched": pr.n_matched, "n_expressed": pr.n_expressed,
                "annotated_gff3": (str(pr.annotated_gff3) if pr.annotated_gff3 else None),
            }, indent=2))
            return 0

        if args.command == "predict":
            if not (math.isfinite(args.fdr) and 0.0 < args.fdr < 1.0):
                raise ValueError(f"Invalid --fdr {args.fdr!r}; expected a finite value strictly in (0, 1).")
            if args.threads is not None and args.threads <= 0:
                raise ValueError(f"Invalid --threads (-t) {args.threads}; expected an integer >= 1.")
            from .io import validate_fasta_file
            validate_fasta_file(args.genome, require_bases=True)
            eff_threads = 0 if args.threads is None else int(args.threads)
            out_arg: str | Path = "-" if args.output == "-" else Path(args.output)
            res = annotate(
                args.genome,
                out_arg,
                rna=args.rna,
                proteins=args.proteins,
                pbx=args.pbx,
                gene_id_map=args.gene_id_map,
                reference_gff=args.reference_gff,
                output_gtf=args.gtf,
                output_proteins=args.faa,
                output_cds=args.cds,
                tmp_dir=args.tmp_dir,
                quiet=args.quiet,
                fdr=args.fdr,
                threads=eff_threads,
                allow_partial=not args.no_partial,
                genetic_code=args.gcode,
                model=args.model,
                _prevalidated_fasta=True,
            )
            d = res.diagnostics
            if args.diag_json is not None:
                out_d = dict(d.__dict__)
                if res.universal_diagnostics:
                    out_d.update(res.universal_diagnostics)
                args.diag_json.parent.mkdir(parents=True, exist_ok=True)
                args.diag_json.write_text(json.dumps(out_d, indent=2), encoding="utf-8")
            if not args.quiet:
                print(
                    f"[SCANSION] {d.n_genes_final} genes predicted on {d.total_bp:,} bp "
                    f"(GC={100.0*d.mean_gc:.1f}%, splicing={'ON' if d.splicing_enabled else 'OFF'}, "
                    f"RBS={'ON' if d.rbs_enabled else 'OFF'}, wall={d.wall_sec:.2f}s) -> {args.output}",
                    file=sys.stderr,
                )
            return 0
    except ValueError as exc:
        msg = str(exc).splitlines()[0] if str(exc) else "invalid argument"
        print(f"[SCANSION] Error: {msg}", file=sys.stderr)
        return 2
    except (FileNotFoundError, IsADirectoryError, PermissionError, gzip.BadGzipFile, EOFError, PbxError, RuntimeError, OSError) as exc:
        msg = str(exc).strip().splitlines()[-1] if str(exc).strip() else type(exc).__name__
        print(f"[SCANSION] Error: {msg}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
