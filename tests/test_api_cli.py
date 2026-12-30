"""End-to-end Python API, CLI, GFF3/GTF/FAA outputs, and WEFT/PARALLAX evidence hooks."""
import subprocess
import sys
from pathlib import Path
import numpy as np

import scansion


def test_cli_predict_gff3_gtf_faa_and_evidence(tmp_path: Path):
    rng = np.random.default_rng(42)
    sense_codons = ["GCT", "GAA", "CTG", "AAA", "GGT", "ATC", "CCG", "CGT", "TTC", "GAC"]
    parts = ["A" * 50 + "TGCATGCA" * 100]
    exon_coords = []
    cur = len(parts[0])
    for i in range(30):
        # 2-exon spliced eukaryotic gene with canonical CAG|GTAAGT ... TTTTTTTTCAG|
        ex1 = "ATG" + "".join(rng.choice(sense_codons, size=120)) + "CAG"
        intron = "GTAAGT" + ("TTAT" * 16) + "TTTTTTTCAG"
        ex2 = "".join(rng.choice(sense_codons, size=120)) + "TAA"
        g_start = cur + 1
        d1 = cur + len(ex1)
        a2 = d1 + len(intron) + 1
        g_end = cur + len(ex1) + len(intron) + len(ex2)
        exon_coords.append((g_start, d1, a2, g_end))
        spacer = "ATATTTAT" * 40
        parts.append(ex1 + intron + ex2 + spacer)
        cur += len(ex1) + len(intron) + len(ex2) + len(spacer)

    fa = tmp_path / "synth.fa"
    fa.write_text(">chr1\n" + "".join(parts) + "\n")

    # Write WEFT-style GTF evidence for first 10 genes + PARALLAX BLAST6 TSV
    weft_gtf = tmp_path / "weft.gtf"
    with open(weft_gtf, "w") as f:
        for i, (gs, d1, a2, ge) in enumerate(exon_coords[:10]):
            f.write(f'chr1\tWEFT\texon\t{gs}\t{d1}\t.\t+\t.\tgene_id "g{i}"; transcript_id "t{i}"; cov "20.0";\n')
            f.write(f'chr1\tWEFT\texon\t{a2}\t{ge}\t.\t+\t.\tgene_id "g{i}"; transcript_id "t{i}"; cov "20.0";\n')

    parallax_tsv = tmp_path / "parallax.tsv"
    with open(parallax_tsv, "w") as f:
        for i, (gs, d1, a2, ge) in enumerate(exon_coords[10:20]):
            alen1 = (d1 - gs + 1) // 3
            alen2 = (ge - a2 + 1) // 3
            f.write(f"p{i}\tchr1\t85.0\t{alen1}\t0\t0\t1\t{alen1}\t{gs}\t{d1}\t1e-30\t220.0\n")
            f.write(f"p{i}\tchr1\t85.0\t{alen2}\t0\t0\t{alen1+1}\t{alen1+alen2}\t{a2}\t{ge}\t1e-30\t220.0\n")

    out_gff = tmp_path / "out.gff3"
    out_gtf = tmp_path / "out.gtf"
    out_faa = tmp_path / "out.faa"
    out_diag = tmp_path / "diag.json"

    cmd = [
        sys.executable, "-m", "scansion.cli", "predict", "--model", "ab-initio",
        str(fa), "-o", str(out_gff), "--gtf", str(out_gtf), "--faa", str(out_faa),
        "--rna", str(weft_gtf), "--proteins", str(parallax_tsv),
        "--diag-json", str(out_diag), "-t", "4",
    ]
    subprocess.run(cmd, check=True)
    assert out_gff.is_file() and "##gff-version 3" in out_gff.read_text()
    assert out_gtf.is_file() and 'transcript_id "' in out_gtf.read_text()
    assert out_faa.is_file() and out_faa.read_text().startswith(">scansion_g")
    assert out_diag.is_file()



def test_write_gtf_emits_matching_exon_and_cds_rows(tmp_path: Path):
    """write_gtf must emit exon rows alongside CDS rows so downstream quantifiers/assemblers parse them."""
    from scansion.api import GenePrediction
    from scansion.io import write_gtf

    genes = [
        GenePrediction(
            gene_id="G1", chrom="chr1", strand="+",
            score=42.5, exons=[(100, 220), (350, 500)],
        ),
        GenePrediction(
            gene_id="G2", chrom="chr1", strand="-",
            score=31.0, exons=[(800, 950), (1080, 1200)],
        ),
    ]
    out = tmp_path / "out.gtf"
    write_gtf(genes, out)
    rows = [l.rstrip("\n").split("\t") for l in out.read_text().splitlines() if l.strip()]
    tx = [r for r in rows if r[2] == "transcript"]
    ex = [r for r in rows if r[2] == "exon"]
    cds = [r for r in rows if r[2] == "CDS"]
    gn = [r for r in rows if r[2] == "gene"]
    st = [r for r in rows if r[2] == "start_codon"]
    sp = [r for r in rows if r[2] == "stop_codon"]
    assert len(gn) == 2 and len(tx) == 2 and len(ex) == 4 and len(cds) == 4
    assert len(st) == 2 and len(sp) == 2
    assert all(r[7] == "." for r in ex)
    # Per GTF2.2, CDS excludes the 3-bp terminal stop codon (emitted separately as stop_codon).
    assert (cds[0][3], cds[0][4], cds[1][3], cds[1][4]) == ("100", "220", "350", "497")
    assert (sp[0][3], sp[0][4]) == ("498", "500")
    assert (cds[2][3], cds[2][4], cds[3][3], cds[3][4]) == ("803", "950", "1080", "1200")
    assert (sp[1][3], sp[1][4]) == ("800", "802")
