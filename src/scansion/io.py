"""FASTA, GFF3, GTF, and protein/CDS translation I/O utilities for SCANSION."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

RC_TABLE = str.maketrans("ACGTURYSWKMBDHVNacgturyswkmbdhvn", "TGCAAYRSWMKVHDBNtgcaayrswmkvhdbn")

GENETIC_CODE: Dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

INITIATOR_CODONS: Dict[int, frozenset[str]] = {
    11: frozenset({"ATG", "GTG", "TTG"}),
    4: frozenset({"ATG", "GTG", "TTG", "TTA", "CTG"}),
}


def revcomp(seq: str) -> str:
    return seq.translate(RC_TABLE)[::-1]


def _iter_fasta_bytes(path: str | Path) -> Iterator[Tuple[str, bytearray]]:
    """Stream `(contig_name, raw_sequence_bytearray)` one contig at a time with minimal Python RSS."""
    seen: set[str] = set()
    cur: str | None = None
    buf = bytearray()

    def _emit() -> Tuple[str, bytearray]:
        uname = cur
        dup_idx = 2
        while uname in seen:
            uname = f"{cur}_dup{dup_idx}"
            dup_idx += 1
        seen.add(uname)
        return uname, buf

    def _start_hdr(raw_line: bytes) -> Tuple[str, bytearray]:
        hdr = raw_line[1:].lstrip(b" \t").decode("utf-8", errors="surrogateescape")
        sp = -1
        for idx, ch in enumerate(hdr):
            if ch in (" ", "\t"):
                sp = idx
                break
        name = (hdr[:sp] if sp != -1 else hdr) if hdr else f"contig_{len(seen) + 1}"
        return name, bytearray()

    # Universal newlines, linear in file size at any line length. Only a header is ever buffered across chunks;
    # sequence bytes go straight into `buf` without their whitespace, exactly as the native core reads them.
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    with opener(path, "rb") as fh:
        hdr: bytearray | None = None  # header line being read
        at_line_start = True
        after_cr = False
        while chunk := fh.read(1 << 20):
            if after_cr and chunk.startswith(b"\n"):
                chunk = chunk[1:]
            after_cr = chunk.endswith(b"\r")
            data = chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            pos = 0
            while pos < len(data):
                if hdr is not None:
                    nl = data.find(b"\n", pos)
                    hdr += data[pos : nl if nl >= 0 else len(data)]
                    if nl < 0:
                        break
                    cur, buf = _start_hdr(bytes(hdr))
                    hdr, at_line_start, pos = None, True, nl + 1
                elif at_line_start and data.startswith(b">", pos):
                    if cur is not None:
                        yield _emit()
                    hdr, pos = bytearray(b">"), pos + 1
                else:
                    nxt = data.find(b"\n>", pos)
                    end = nxt + 1 if nxt >= 0 else len(data)
                    seq = data[pos:end].translate(None, b" \t\v\f\n")
                    if seq:
                        if cur is None:
                            cur = "contig_1"
                        buf += seq
                    at_line_start, pos = data[end - 1 : end] == b"\n", end
        if hdr is not None:
            cur, buf = _start_hdr(bytes(hdr))
        if cur is not None:
            yield _emit()


def iter_fasta(path: str | Path) -> Iterator[Tuple[str, str]]:
    """Stream `(contig_name, uppercase_seq)` one contig at a time (supports plain and `.gz` FASTA)."""
    for chrom, buf in _iter_fasta_bytes(path):
        yield chrom, buf.decode("ascii", errors="ignore").upper()


def read_fasta(path: str | Path) -> Dict[str, str]:
    return dict(iter_fasta(path))


def translate_cds(
    dna: str,
    genetic_code: int = 1,
    *,
    is_5p_partial: bool = False,
    phase: int = 0,
) -> str:
    """Translate spliced CDS DNA to protein, honoring GFF3 phase and NCBI initiator M for tables 4 & 11."""
    dna = dna.upper().replace("U", "T")
    if phase in (1, 2):
        dna = dna[phase:]
    aa: List[str] = []
    init_set = INITIATOR_CODONS.get(int(genetic_code)) if (not is_5p_partial and phase == 0) else None
    for i in range(0, len(dna) - 2, 3):
        c = dna[i : i + 3]
        if i == 0 and init_set is not None and c in init_set:
            aa.append("M")
        elif genetic_code == 4 and c == "TGA":
            aa.append("W")
        elif genetic_code == 6 and c in ("TAA", "TAG"):
            aa.append("Q")
        else:
            aa.append(GENETIC_CODE.get(c, "X"))
    if aa and aa[-1] == "*":
        aa.pop()
    return "".join(aa)


def _extract_spliced_cds_streaming(
    genes: Sequence["GenePrediction"],
    genome_fasta: str | Path,
) -> List[str | None]:
    """Stream `genome_fasta` one contig at a time, holding only compact spliced CDS slices (~O(total_cds))."""
    by_chrom: Dict[str, List[int]] = {}
    for idx, g in enumerate(genes):
        if g.exons:
            by_chrom.setdefault(g.chrom, []).append(idx)
    spliced_all: List[str | None] = [None] * len(genes)
    if not by_chrom:
        return spliced_all
    remaining = len(by_chrom)
    for chrom, buf in _iter_fasta_bytes(genome_fasta):
        idxs = by_chrom.get(chrom)
        if not idxs:
            continue
        for idx in idxs:
            g = genes[idx]
            spliced = "".join(bytes(buf[s - 1 : e]).decode("ascii", errors="ignore").upper() for s, e in g.exons)
            if g.strand == "-":
                spliced = revcomp(spliced)
            spliced_all[idx] = spliced
        remaining -= 1
        if remaining == 0:
            break
    return spliced_all


def _transcript_id(g: "GenePrediction") -> str:
    return getattr(g, "transcript_id", "") or f"{g.gene_id}.t1"


def _first_exon_phase(g: "GenePrediction") -> int:
    phases = getattr(g, "phases", None)
    if phases and len(phases) == len(g.exons):
        return int(phases[0] if g.strand == "+" else phases[-1])
    return 0


def write_proteins_fasta(
    genes: Sequence["GenePrediction"],
    genome_fasta: str | Path,
    out_faa: str | Path,
    genetic_code: int = 1,
) -> int:
    """Write protein sequences (`.faa`), streaming `genome_fasta` one contig at a time.

    The primary transcript (`.t1`) is headed by its gene ID and every alternative isoform by its transcript ID, so a
    gene's ID always names one protein, whether or not the gene has isoforms.
    """
    spliced_all = _extract_spliced_cds_streaming(genes, genome_fasta)
    written = 0
    with open(out_faa, "w", encoding="utf-8", errors="surrogateescape") as fh:
        for g, spliced in zip(genes, spliced_all):
            if not spliced:
                continue
            pep = translate_cds(
                spliced,
                genetic_code=genetic_code,
                is_5p_partial=bool(getattr(g, "partial_5p", False)),
                phase=_first_exon_phase(g),
            )
            if pep:
                tid = _transcript_id(g)
                hdr_id = g.gene_id if tid == f"{g.gene_id}.t1" else tid
                fh.write(f">{hdr_id} {g.chrom}:{g.start}-{g.end}({g.strand}) score={g.score:.2f}\n")
                for i in range(0, len(pep), 80):
                    fh.write(pep[i : i + 80] + "\n")
                written += 1
    return written


def write_cds_fasta(
    genes: Sequence["GenePrediction"],
    genome_fasta: str | Path,
    out_cds: str | Path,
) -> int:
    """Write spliced nucleotide CDS sequences (`.fna`), one record per transcript headed by its transcript ID."""
    spliced_all = _extract_spliced_cds_streaming(genes, genome_fasta)
    written = 0
    with open(out_cds, "w", encoding="utf-8", errors="surrogateescape") as fh:
        for g, spliced in zip(genes, spliced_all):
            if not spliced:
                continue
            ph = _first_exon_phase(g)
            if ph in (1, 2):
                spliced = spliced[ph:]
            if not spliced:
                continue
            fh.write(f">{_transcript_id(g)} {g.chrom}:{g.start}-{g.end}({g.strand}) score={g.score:.2f}\n")
            for i in range(0, len(spliced), 80):
                fh.write(spliced[i : i + 80] + "\n")
            written += 1
    return written


def _take_transcript_end(
    exons_tx: List[Tuple[int, int]],
    strand: str,
    n_bp: int,
    from_5p: bool,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Slice `n_bp` bases from the 5' or 3' end of transcript-ordered exons, returning `(codon_parts, trimmed_exons)`."""
    if from_5p:
        rem = n_bp
        parts: List[Tuple[int, int]] = []
        trimmed: List[Tuple[int, int]] = []
        for s, e in exons_tx:
            el = e - s + 1
            if rem <= 0:
                trimmed.append((s, e))
            elif strand == "+":
                take = min(rem, el)
                parts.append((s, s + take - 1))
                if take < el:
                    trimmed.append((s + take, e))
                rem -= take
            else:
                take = min(rem, el)
                parts.append((e - take + 1, e))
                if take < el:
                    trimmed.append((s, e - take))
                rem -= take
        return parts, trimmed
    # From 3' end: walk exons from 3' back to 5'
    rem = n_bp
    parts_rev: List[Tuple[int, int]] = []
    trimmed_rev: List[Tuple[int, int]] = []
    for s, e in reversed(exons_tx):
        el = e - s + 1
        if rem <= 0:
            trimmed_rev.append((s, e))
        elif strand == "+":
            take = min(rem, el)
            parts_rev.append((e - take + 1, e))
            if take < el:
                trimmed_rev.append((s, e - take))
            rem -= take
        else:
            take = min(rem, el)
            parts_rev.append((s, s + take - 1))
            if take < el:
                trimmed_rev.append((s + take, e))
            rem -= take
    parts_rev.reverse()
    trimmed_rev.reverse()
    return parts_rev, trimmed_rev


def write_gtf(genes: Sequence["GenePrediction"], out_gtf: str | Path) -> None:
    """Write GTF2.2-compliant gene/transcript/exon/CDS/start_codon/stop_codon annotations.

    Per GTF2.2, `CDS` excludes the 3-bp terminal stop codon on complete 3' transcripts, and
    `start_codon` / `stop_codon` features are emitted cleanly (including split codons across splice junctions).
    """
    gene_spans: Dict[str, Tuple[int, int, float]] = {}
    for g in genes:
        if not g.exons:
            continue
        cur = gene_spans.get(g.gene_id)
        if cur is None:
            gene_spans[g.gene_id] = (g.start, g.end, g.score)
        else:
            gene_spans[g.gene_id] = (min(cur[0], g.start), max(cur[1], g.end), max(cur[2], g.score))
    emitted_genes: set[str] = set()
    with open(out_gtf, "w", encoding="utf-8", errors="surrogateescape") as fh:
        for g in genes:
            if not g.exons:
                continue
            tid = _transcript_id(g)
            g_attr = f'gene_id "{g.gene_id}";'
            t_attr = f'gene_id "{g.gene_id}"; transcript_id "{tid}";'
            if g.gene_id not in emitted_genes:
                emitted_genes.add(g.gene_id)
                gs, ge, gsc = gene_spans[g.gene_id]
                fh.write(
                    f"{g.chrom}\tSCANSION\tgene\t{gs}\t{ge}\t{gsc:.2f}\t{g.strand}\t.\t{g_attr}\n"
                )
            fh.write(
                f"{g.chrom}\tSCANSION\ttranscript\t{g.start}\t{g.end}\t{g.score:.2f}\t{g.strand}\t.\t{t_attr}\n"
            )
            for s, e in g.exons:
                fh.write(
                    f"{g.chrom}\tSCANSION\texon\t{s}\t{e}\t{g.score:.2f}\t{g.strand}\t.\t{t_attr}\n"
                )

            exons_tx = list(g.exons) if g.strand == "+" else list(reversed(g.exons))
            p5 = bool(getattr(g, "partial_5p", False))
            p3 = bool(getattr(g, "partial_3p", False))
            init_ph = _first_exon_phase(g)
            total_bp = sum(e - s + 1 for s, e in exons_tx)

            # Separate 3-bp stop_codon from CDS on complete 3' transcripts (GTF2.2 spec!)
            stop_parts: List[Tuple[int, int]] = []
            cds_tx = exons_tx
            if not p3 and total_bp >= 3:
                stop_parts, cds_tx = _take_transcript_end(exons_tx, g.strand, 3, from_5p=False)

            start_parts: List[Tuple[int, int]] = []
            if not p5 and init_ph == 0 and total_bp >= 3:
                start_parts, _ = _take_transcript_end(exons_tx, g.strand, 3, from_5p=True)

            # Compute exact GTF2.2 frame in transcript order honoring initial GFF3 phase
            cds_with_ph: List[Tuple[int, int, int]] = []
            cum = (3 - init_ph) % 3
            for s, e in cds_tx:
                ph = (3 - (cum % 3)) % 3
                cds_with_ph.append((s, e, ph))
                cum += e - s + 1
            cds_with_ph.sort(key=lambda x: (x[0], x[1]))
            for s, e, ph in cds_with_ph:
                fh.write(
                    f"{g.chrom}\tSCANSION\tCDS\t{s}\t{e}\t{g.score:.2f}\t{g.strand}\t{ph}\t{t_attr}\n"
                )

            if start_parts:
                sc_cum = 0
                sp_ph: List[Tuple[int, int, int]] = []
                for s, e in start_parts:
                    sp_ph.append((s, e, (3 - (sc_cum % 3)) % 3))
                    sc_cum += e - s + 1
                sp_ph.sort(key=lambda x: (x[0], x[1]))
                for s, e, ph in sp_ph:
                    fh.write(
                        f"{g.chrom}\tSCANSION\tstart_codon\t{s}\t{e}\t{g.score:.2f}\t{g.strand}\t{ph}\t{t_attr}\n"
                    )

            if stop_parts:
                st_cum = 0
                st_ph: List[Tuple[int, int, int]] = []
                for s, e in stop_parts:
                    st_ph.append((s, e, (3 - (st_cum % 3)) % 3))
                    st_cum += e - s + 1
                st_ph.sort(key=lambda x: (x[0], x[1]))
                for s, e, ph in st_ph:
                    fh.write(
                        f"{g.chrom}\tSCANSION\tstop_codon\t{s}\t{e}\t{g.score:.2f}\t{g.strand}\t{ph}\t{t_attr}\n"
                    )
