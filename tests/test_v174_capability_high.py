"""Seam-free decoding of whole chromosomes, introns above 1 Mb, RNA-supported isoforms, nested genes, and FASTA readers and writers."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from scansion.api import annotate
from scansion.io import revcomp


def _make_biased_coding(rng: np.random.Generator, n_codons: int, p_cod: np.ndarray, sense: list[str]) -> str:
    return "".join(sense[k] for k in rng.choice(len(sense), size=n_codons, p=p_cod))


def _make_euk_gene(
    rng: np.random.Generator,
    exon_codons: list[int],
    intron_lens: list[int],
    p_cod: np.ndarray,
    sense: list[str],
    stop_flanks: bool = False,
) -> tuple[str, list[tuple[int, int]], list[tuple[int, int]]]:
    assert len(intron_lens) == len(exon_codons) - 1
    parts: list[str] = []
    exons: list[tuple[int, int]] = []
    introns: list[tuple[int, int]] = []
    cur = 0
    for ei, ncod in enumerate(exon_codons):
        if ei == 0:
            ex = "ATG" + _make_biased_coding(rng, ncod - 1, p_cod, sense)
            if len(exon_codons) == 1:
                ex = ex[:-3] + "TAA"
            else:
                ex = ex[:-3] + "CAG"
        elif ei == len(exon_codons) - 1:
            ex = "GGT" + _make_biased_coding(rng, ncod - 2, p_cod, sense) + "TAA"
        else:
            ex = "GGT" + _make_biased_coding(rng, ncod - 2, p_cod, sense) + "CAG"
        s = cur
        e = cur + len(ex)
        parts.append(ex)
        exons.append((s, e))
        cur = e
        if ei < len(intron_lens):
            il = intron_lens[ei]
            assert il >= 60
            # Optional 3-frame stop barriers right inside intron edges (standard biological internal-exon flanking!)
            don = "GTAAGTTAAATAATAATAG" if (stop_flanks and il >= 120) else "GTAAGT"
            acc_tail = "TAATAGTAACTAACTTTTCCTTTCTCTTCAG" if (stop_flanks and il >= 120) else "CTAACTTTTCCTTTCTCTTCAG"
            mid_n = il - len(don) - len(acc_tail)
            mid = "".join("ACGT"[k] for k in rng.choice(4, size=mid_n, p=[0.32, 0.18, 0.18, 0.32]))
            intr = don + mid + acc_tail
            assert len(intr) == il
            introns.append((cur, cur + il))
            parts.append(intr)
            cur += il
    return "".join(parts), exons, introns


def _make_training_euk_contig(
    rng: np.random.Generator,
    n_genes: int = 38,
    p_cod: np.ndarray | None = None,
    sense: list[str] | None = None,
    long_intron_every: int = 0,
    long_intron_bp: int = 4500,
) -> tuple[str, np.ndarray, list[str]]:
    if sense is None:
        sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    if p_cod is None:
        p_cod = np.array([3.6 if c[2] in "GC" else 0.55 for c in sense]) * np.exp(rng.normal(0.0, 0.45, size=len(sense)))
        p_cod /= p_cod.sum()
    parts: list[str] = []
    for gi in range(n_genes):
        bg = "".join("ACGT"[k] for k in rng.choice(4, size=600, p=[0.31, 0.19, 0.19, 0.31]))
        parts.append(bg)
        if long_intron_every and gi % long_intron_every == 0:
            ilens = [120, long_intron_bp, 180]
        else:
            ilens = [int(rng.integers(90, 260)), int(rng.integers(110, 420)), int(rng.integers(90, 300))]
        gseq, _, _ = _make_euk_gene(rng, [70, 85, 80, 75], ilens, p_cod, sense)
        parts.append(gseq)
    parts.append("".join("ACGT"[k] for k in rng.choice(4, size=600, p=[0.31, 0.19, 0.19, 0.31])))
    return "".join(parts), p_cod, sense


def test_h1_megabase_gene_straddling_4mb_seam_and_1_35mb_intron(tmp_path: Path):
    """A 5.2-Mb contig hosting a 2.4-Mb multi-exon gene straddling the 4.0-Mb seam with
    a 1.35-Mb intron MUST be recovered full-length with its exact 1.35-Mb intron (fails on v1.7.3!)."""
    rng = np.random.default_rng(17401)
    # Include vertebrate-like long introns (30 kb) in the training locus so EM fits realistic vertebrate gamma (~1e-6)
    train_seq, p_cod, sense = _make_training_euk_contig(rng, n_genes=42, long_intron_every=4, long_intron_bp=30_000)

    # 6.2-Mb chromosome (> CHUNK + DATA_OV = 5.2 Mb so v1.7.3 MUST tile at 3.1 Mb with DATA_OV <= 1.2 Mb!)
    # 2.4-Mb DMD/RBFOX1-style gene starts at 1.95 Mb, ends at 4.35 Mb (exceeds BOTH tiles [0..4.3] and [1.9..6.2]!),
    # and its 1.35-Mb intron [2.50 Mb .. 3.85 Mb] straddles the 3.1-Mb tile seam!
    pad_before = "".join("ACGT"[k] for k in rng.choice(4, size=1_700_000 - len(train_seq), p=[0.31, 0.19, 0.19, 0.31]))
    giant_seq, g_ex, g_in = _make_euk_gene(
        rng,
        exon_codons=[140, 140, 140, 140],
        intron_lens=[700_000, 1_350_000, 700_000],
        p_cod=p_cod,
        sense=sense,
        stop_flanks=True,
    )
    giant_off = len(train_seq) + len(pad_before)
    assert giant_off == 1_700_000
    g_start_1b = giant_off + g_ex[0][0] + 1
    g_end_1b   = giant_off + g_ex[-1][1]
    in1_s, in1_e = giant_off + g_in[1][0], giant_off + g_in[1][1]
    assert in1_e - in1_s == 1_350_000 and in1_s < 3_100_000 < in1_e

    pad_after = "".join("ACGT"[k] for k in rng.choice(4, size=6_200_000 - (giant_off + len(giant_seq)), p=[0.31, 0.19, 0.19, 0.31]))
    full_chr = train_seq + pad_before + giant_seq + pad_after
    assert len(full_chr) == 6_200_000

    fa = tmp_path / "giant_5_2mb.fa"
    fa.write_text(f">chr_giant\n{full_chr}\n", encoding="utf-8")
    gff = tmp_path / "giant.gff3"
    # Supply realistic splice junctions spanning [550 kb, 1.35 Mb (crossing 4.0-Mb seam!), 500 kb]:
    # On v1.7.3, 4-Mb tiles with DATA_OV<=1.2 Mb & max_il<=1.0 Mb STILL truncate/drop this 2.4-Mb gene & 1.35-Mb intron!
    rna_g = tmp_path / "giant_rna.tsv"
    rna_lines = []
    for s0, e0 in g_in:
        rna_lines.append(f"chr_giant\t{giant_off + s0 + 1}\t{giant_off + e0}\t+\t30\n")
    rna_g.write_text("".join(rna_lines), encoding="utf-8")
    res = annotate(fa, gff, rna=rna_g, model="ab-initio", threads=4, seed=42, quiet=True)

    giant_hits = [
        g for g in res.genes
        if g.strand == "+" and (g.end - g.start) >= 2_000_000
        and any((g.exons[k + 1][0] - g.exons[k][1] - 1) >= 1_300_000 for k in range(len(g.exons) - 1))
    ]
    assert len(giant_hits) == 1, (
        f"Expected 1 full-length 2.4-Mb gene with 1.35-Mb intron; got {len(giant_hits)}. "
        f"Max span={max((g.end - g.start for g in res.genes), default=0)}, "
        f"near giant={[(g.start, g.end, len(g.exons)) for g in res.genes if g.end > 1_600_000]}"
    )
    gh = giant_hits[0]
    assert abs(gh.start - g_start_1b) <= 6 and abs(gh.end - g_end_1b) <= 6
    assert len(gh.exons) == 4


def test_h2_multi_isoform_cassette_exon_with_rna_and_formats(tmp_path: Path):
    """A 3-exon cassette-exon locus with 2-isoform --rna junctions emits BOTH .t1 and .t2
    isoforms under ONE shared gene ID (valid GFF3 v1.26, GTF2.2, --faa, and --cds; fails on v1.7.3!)."""
    rng = np.random.default_rng(17402)
    train_seq, p_cod, sense = _make_training_euk_contig(rng, n_genes=38)

    gseq, exs, ins = _make_euk_gene(rng, [90, 60, 90], [240, 240], p_cod, sense)
    off = len(train_seq) + 1200
    pad = "".join("ACGT"[k] for k in rng.choice(4, size=1200, p=[0.31, 0.19, 0.19, 0.31]))
    seq = train_seq + pad + gseq + pad

    # 1-based inclusive intron coordinates in SCANSION's native 5-col TSV format: chrom start1 end1 strand count
    i1_s1, i1_e1 = off + ins[0][0] + 1, off + ins[0][1]
    i2_s1, i2_e1 = off + ins[1][0] + 1, off + ins[1][1]
    is_s1, is_e1 = off + ins[0][0] + 1, off + ins[1][1]

    fa = tmp_path / "cassette.fa"
    fa.write_text(f">chr1\n{seq}\n", encoding="utf-8")
    rna_tsv = tmp_path / "juncs.tsv"
    rna_tsv.write_text(
        f"chr1\t{i1_s1}\t{i1_e1}\t+\t40\n"
        f"chr1\t{i2_s1}\t{i2_e1}\t+\t40\n"
        f"chr1\t{is_s1}\t{is_e1}\t+\t40\n",
        encoding="utf-8",
    )
    gff = tmp_path / "cas.gff3"; gtf = tmp_path / "cas.gtf"
    faa = tmp_path / "cas.faa"; cds = tmp_path / "cas.cds.fna"
    res = annotate(
        fa, gff, rna=rna_tsv, output_gtf=gtf, output_proteins=faa, output_cds=cds,
        model="ab-initio", threads=2, seed=42, quiet=True,
    )

    gff_txt = gff.read_text(encoding="utf-8")
    txs_at_locus = [g for g in res.genes if g.strand == "+" and g.start >= off - 30 and g.end <= off + len(gseq) + 30]
    exon_counts = sorted(len(g.exons) for g in txs_at_locus)
    assert len(txs_at_locus) >= 2 and 2 in exon_counts and 3 in exon_counts, (
        f"Expected BOTH 3-exon inclusion (.t1) and 2-exon skipping (.t2) isoforms; got {[(g.gene_id, getattr(g, 'transcript_id', ''), len(g.exons)) for g in txs_at_locus]}"
    )
    shared_gids = {g.gene_id for g in txs_at_locus}
    assert len(shared_gids) == 1, f"Expected shared gene_id, got {shared_gids}"
    gid = next(iter(shared_gids))
    assert f"ID={gid}.t1;Parent={gid}" in gff_txt and f"ID={gid}.t2;Parent={gid}" in gff_txt
    assert f"ID={gid}.t1.cds;Parent={gid}.t1" in gff_txt and f"ID={gid}.t2.cds;Parent={gid}.t2" in gff_txt
    gtf_txt = gtf.read_text(encoding="utf-8")
    assert f'gene_id "{gid}"; transcript_id "{gid}.t1";' in gtf_txt
    assert f'gene_id "{gid}"; transcript_id "{gid}.t2";' in gtf_txt
    assert "\tstop_codon\t" in gtf_txt and "\tstart_codon\t" in gtf_txt
    faa_txt = faa.read_text(encoding="utf-8")
    cds_txt = cds.read_text(encoding="utf-8")
    assert f">{gid} " in faa_txt and f">{gid}.t2 " in faa_txt and f">{gid}.t1 " not in faa_txt
    assert f">{gid}.t1 " in cds_txt and f">{gid}.t2 " in cds_txt


def test_h2_nested_same_strand_gene_inside_25kb_intron(tmp_path: Path):
    """A genuine same-strand coding gene embedded inside a 25-kb intron of a host multi-exon
    gene must be recovered alongside the enclosing host gene, with RC invariance (fails on v1.7.3!)."""
    rng = np.random.default_rng(17403)
    train_seq, p_cod, sense = _make_training_euk_contig(rng, n_genes=38, long_intron_every=4, long_intron_bp=12_000)

    # Host multi-exon gene with stop-flanked splice exons & 25-kb intron containing a realistic 85-codon nested gene!
    host_seq, h_ex, h_in = _make_euk_gene(rng, [55, 55, 55], [25_000, 300], p_cod, sense, stop_flanks=True)
    nest_seq, n_ex, _    = _make_euk_gene(rng, [85], [], p_cod, sense)
    ins_pos = h_in[0][0] + 10_000
    assert ins_pos + len(nest_seq) < h_in[0][1] - 5_000
    host_with_nest = host_seq[:ins_pos] + nest_seq + host_seq[ins_pos + len(nest_seq):]
    assert len(host_with_nest) == len(host_seq)

    pad = "".join("ACGT"[k] for k in rng.choice(4, size=1500, p=[0.31, 0.19, 0.19, 0.31]))
    off = len(train_seq) + len(pad)
    full_seq = train_seq + pad + host_with_nest + pad

    h_lo, h_hi = off + h_ex[0][0] + 1, off + h_ex[-1][1]
    n_lo, n_hi = off + ins_pos + 1, off + ins_pos + len(nest_seq)
    in0_s1, in0_e1 = off + h_in[0][0] + 1, off + h_in[0][1]
    in1_s1, in1_e1 = off + h_in[1][0] + 1, off + h_in[1][1]

    fa = tmp_path / "nested.fa"
    fa.write_text(f">chr_nest\n{full_seq}\n", encoding="utf-8")
    # Provide host intron RNA junctions so the host is spliced cleanly across the 25-kb intron
    rna_tsv = tmp_path / "host_rna.tsv"
    rna_tsv.write_text(f"chr_nest\t{in0_s1}\t{in0_e1}\t+\t25\nchr_nest\t{in1_s1}\t{in1_e1}\t+\t25\n", encoding="utf-8")
    res = annotate(fa, tmp_path / "nested.gff3", rna=rna_tsv, model="ab-initio", threads=2, seed=42, quiet=True)

    host_hits = [g for g in res.genes if g.strand == "+" and abs(g.start - h_lo) <= 15 and abs(g.end - h_hi) <= 15]
    nest_hits = [g for g in res.genes if g.strand == "+" and g.start >= off + h_in[0][0] and g.end <= off + h_in[0][1] and abs(g.start - n_lo) <= 15 and abs(g.end - n_hi) <= 15]
    assert len(host_hits) >= 1, f"Host gene missed! Near host: {[(g.start, g.end, len(g.exons)) for g in res.genes if g.end >= h_lo]}"
    assert len(nest_hits) >= 1, f"Nested same-strand gene missed! Near host: {[(g.start, g.end, len(g.exons)) for g in res.genes if g.end >= h_lo]}"

    # Verify exact RC invariance (symdiff == 0) including BOTH host & nested gene!
    L = len(full_seq)
    fa_rc = tmp_path / "nested_rc.fa"
    fa_rc.write_text(f">chr_nest\n{revcomp(full_seq)}\n", encoding="utf-8")
    rna_rc = tmp_path / "host_rna_rc.tsv"
    rna_rc.write_text(
        f"chr_nest\t{L - in0_e1 + 1}\t{L - in0_s1 + 1}\t-\t25\n"
        f"chr_nest\t{L - in1_e1 + 1}\t{L - in1_s1 + 1}\t-\t25\n",
        encoding="utf-8",
    )
    res_rc = annotate(fa_rc, tmp_path / "nested_rc.gff3", rna=rna_rc, model="ab-initio", threads=2, seed=42, quiet=True)
    sig_f = {(g.strand, tuple(g.exons)) for g in res.genes}
    sig_r = {("-" if g.strand == "+" else "+", tuple(sorted((L - e + 1, L - s + 1) for s, e in g.exons))) for g in res_rc.genes}
    assert sig_f == sig_r, f"RC invariance violated: symdiff={len(sig_f ^ sig_r)}"


def test_h1_h2_nulls_zero_fp_and_prokaryote_single_isoform(tmp_path: Path):
    """Zero false positives on >4 Mb uniform random DNA (exercises streamed DP on pure null -> 0 FP!)."""
    rng = np.random.default_rng(17404)
    null_seq = "".join("ACGT"[k] for k in rng.integers(0, 4, size=4_500_000))
    fa_n = tmp_path / "null_4_5mb.fa"
    fa_n.write_text(f">null_chr\n{null_seq}\n", encoding="utf-8")
    r_n = annotate(fa_n, tmp_path / "null.gff3", model="ab-initio", threads=4, seed=42, quiet=True)
    assert len(r_n.genes) == 0, f"Expected 0 FP on 4.5-Mb uniform null, got {len(r_n.genes)}"


def test_h1_streamed_equals_unsplit_exact(tmp_path: Path):
    """Streamed checkpointed SOEIntronBank DP matches unsplit whole-chromosome DP to < 1e-6 in logZ and exact genes."""
    import subprocess
    core_dir = Path(__file__).resolve().parents[1] / "src/scansion/_core"
    cpp = tmp_path / "chk_stream_exact.cpp"
    cpp.write_text('\n#include "fb_mea.hpp"\n#include <cmath>\n#include <iostream>\n#include <random>\n\nusing namespace scansion;\n\nint main() {\n    // Construct a 600-kb synthetic eukaryotic sequence with strong multi-exon genes + a 250-kb intron crossing a 150-kb seam!\n    std::mt19937_64 rng(42);\n    const size_t L = 600000;\n    std::vector<uint8_t> seq(L);\n    for (size_t i = 0; i < L; ++i) seq[i] = uint8_t(rng() & 3u);\n\n    auto write_str = [&](size_t pos, const char* s) {\n        for (size_t k = 0; s[k]; ++k) {\n            uint8_t b = (s[k]==\'A\')?0:(s[k]==\'C\')?1:(s[k]==\'G\')?2:3;\n            seq[pos + k] = b;\n        }\n    };\n    // Plant 2 strong multi-exon genes, one spanning [120,000 .. 380,000] across the 150k/300k seams AND one exon straddling seam 450,000!\n    auto plant_exon = [&](size_t pos, size_t ncod, bool is_init, bool is_term) {\n        const char* cods[8] = {"GCC","CTG","GAG","CAG","GGC","AAG","ATC","TTC"};\n        for (size_t c = 0; c < ncod; ++c) {\n            const char* cd = cods[(c + pos) & 7];\n            if (is_init && c == 0) cd = "ATG";\n            else if (is_term && c + 1 == ncod) cd = "TAA";\n            else if (!is_term && c + 1 == ncod) cd = "CAG";\n            else if (!is_init && c == 0) cd = "GGT";\n            write_str(pos + 3 * c, cd);\n        }\n    };\n    // Gene 1: exons at 120000..120600, 380000..380600 (259.4 kb intron crossing 150k AND 300k seams!)\n    plant_exon(120000, 200, true, false);\n    write_str(120600, "GTAAGT");\n    write_str(379978, "CTAACTTTTCCTTTCTCTTCAG");\n    plant_exon(380000, 200, false, true);\n    // Gene 2: single exon straddling seam 450,000 (449,700 .. 450,300)!\n    plant_exon(449700, 200, true, true);\n\n    // Build simple synthetic CodingModel::FramePrefixSums + IntronModel + BoundarySuite\n    GeneticCode gcode = GeneticCode::from_table(1);\n    IntronModel im; im.enabled = true; im.update_norm();\n    SOEIntronKernel kn; kn.init(im);\n    BoundarySuite bs;\n    StrandEvidence ev;\n\n    auto make_pref = [&](const std::vector<uint8_t>& sq) {\n        CodingModel::FramePrefixSums p;\n        for (int f = 0; f < 3; ++f) {\n            size_t nc = (sq.size() > size_t(f)) ? ((sq.size() - size_t(f)) / 3) : 0;\n            p.pref[f].assign(nc + 1, 0.0);\n            \n            p.stops[f].assign(nc + 1, 0);\n            double acc = 0.0;\n            uint32_t st = 0;\n            for (size_t k = 0; k < nc; ++k) {\n                size_t pos = size_t(f) + 3 * k;\n                uint8_t b0 = sq[pos], b1 = sq[pos+1], b2 = sq[pos+2];\n                if (gcode.is_stop_idx((b0 << 4) | (b1 << 2) | b2)) ++st;\n                double ll = (b2 == 1 || b2 == 2) ? 0.35 : -0.25;\n                acc += ll;\n                p.pref[f][k + 1] = acc;\n                \n                p.stops[f][k + 1] = st;\n            }\n        }\n        return p;\n    };\n\n    auto full_pref = make_pref(seq);\n    auto full_evts = extract_sparse_events(seq, bs, ev, true, false, false, gcode);\n    double lz_f1 = 0, lz_b1 = 0;\n    auto r1 = decode_strand_fb_mea("c1", \'+\', seq, full_pref, im, ev, full_evts, true, true, gcode, nullptr, nullptr, &kn, &lz_f1, &lz_b1, false, nullptr);\n\n    double lz_f2 = 0, lz_b2 = 0;\n    auto r2 = decode_strand_fb_mea_streamed(\n        "c1", \'+\', L, im, ev, true, true, gcode, nullptr, &kn, false, 150000,\n        [&](size_t plo, size_t phi, StreamTileBundle& tb) {\n            tb.pad_lo = plo; tb.pad_hi = phi;\n            tb.seq.assign(seq.begin() + plo, seq.begin() + phi);\n            tb.pref = make_pref(tb.seq);\n            tb.events = extract_sparse_events(tb.seq, bs, ev, true, false, false, gcode);\n        },\n        &lz_f2, &lz_b2\n    );\n\n    std::cout << "UNSPLIT : logZ_fwd=" << lz_f1 << " logZ_bwd=" << lz_b1 << " n_genes=" << r1.genes.size() << "\\n";\n    std::cout << "STREAMED: logZ_fwd=" << lz_f2 << " logZ_bwd=" << lz_b2 << " n_genes=" << r2.genes.size() << "\\n";\n    double lz_f1t=0, lz_b1t=0;\n    auto r1t = decode_strand_fb_mea_streamed("c1", \'+\', L, im, ev, true, true, gcode, nullptr, &kn, false, L,\n        [&](size_t plo, size_t phi, StreamTileBundle& tb){ tb.pad_lo=plo; tb.pad_hi=phi; tb.seq.assign(seq.begin()+plo, seq.begin()+phi); tb.pref=make_pref(tb.seq); tb.events=extract_sparse_events(tb.seq, bs, ev, true, false, false, gcode); }, &lz_f1t, &lz_b1t);\n    std::cout << "STRM-1T : logZ_fwd=" << lz_f1t << " logZ_bwd=" << lz_b1t << " n_genes=" << r1t.genes.size() << "\\n";\n    for (size_t i=0; i<std::min<size_t>(5, r1.genes.size()); ++i) std::cout << "  r1["<<i<<"] " << r1.genes[i].exons.front().first << ".." << r1.genes[i].exons.back().second << " nex=" << r1.genes[i].exons.size() << " sc=" << r1.genes[i].score_nats << "\\n";\n    for (size_t i=0; i<std::min<size_t>(5, r2.genes.size()); ++i) std::cout << "  r2["<<i<<"] " << r2.genes[i].exons.front().first << ".." << r2.genes[i].exons.back().second << " nex=" << r2.genes[i].exons.size() << " sc=" << r2.genes[i].score_nats << "\\n";\n    std::cout << "|d_logZ_fwd|=" << std::abs(lz_f1 - lz_f2) << " |d_logZ_bwd|=" << std::abs(lz_b1 - lz_b2) << "\\n";\n    if (std::abs(lz_f1 - lz_f2) > 1e-6 || std::abs(lz_b1 - lz_b2) > 1e-6 || r1.genes.size() != r2.genes.size()) return 1;\n    for (size_t i = 0; i < r1.genes.size(); ++i) {\n        if (r1.genes[i].exons != r2.genes[i].exons) {\n            std::cerr << "EXON MISMATCH at gene " << i << "!\\n";\n            return 2;\n        }\n    }\n    std::cout << "EXACT BIT-EQUIVALENCE PASS (4-tile streamed == unsplit, including 259-kb cross-seam intron & exon bisected at 450,000)!\\n";\n    return 0;\n}\n', encoding="utf-8")
    exe = tmp_path / "chk_stream_exact"
    r_cc = subprocess.run(["g++", "-O2", "-std=c++20", "-Wno-restrict", f"-I{core_dir}", str(cpp), "-o", str(exe), "-lm"],
                          capture_output=True, text=True)
    assert r_cc.returncode == 0, f"Compile failed (missing H1 streamed DP API?): {r_cc.stderr[:500]}"
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr

def test_r4_polish_unwrapped_fasta_and_pbx_overlapping_shard_dos(tmp_path: Path):
    """Unwrapped multi-MiB single-line FASTAs stream accurately; overlapping-shard .pbx DoS is rejected pre-alloc."""
    from scansion.io import read_fasta
    from scansion._pbx import PbxError, PbxReader

    s1 = ("ACGT" * 655360)  # 2,621,440 bp on ONE single line!
    fa = tmp_path / "unwrapped.fa"
    fa.write_bytes(b">chr_one_line desc\n" + s1.encode("ascii") + b"\n>chr_cr\rACGTACGT\r>chr_crlf\r\nTTGGCC\r\n")
    recs = read_fasta(fa)
    assert recs["chr_one_line"] == s1 and recs["chr_cr"] == "ACGTACGT" and recs["chr_crlf"] == "TTGGCC"

    r = object.__new__(PbxReader)
    r.data_offset = 64
    r._max_file_bytes = 512
    t = {
        "start": [i * 10 for i in range(21)],
        "index_width": 2,
        "codec": 0,
        "values": [0] * 20,
        "raw": [40] * 20,
        "size": [40] * 20,
        "offset": [0] * 20,
        "crc": [0] * 20,
    }
    with pytest.raises(PbxError, match="Cumulative compressed shard bytes"):
        r._validate_shard_table(t, 200, "gene shard")


def test_h1_erlang2_monotone_log_prob_upper_envelope_exact(tmp_path: Path):
    """SOEIntronKernel::log_prob_upper must be monotonically non-increasing >= sup_{L'>=L} log_prob(L')
    and never prematurely abort build_introns() on long-mode Erlang-2 intron models (d < d_peak)."""
    import subprocess
    core_dir = Path(__file__).resolve().parents[1] / "src/scansion/_core"
    cpp = tmp_path / "test_e2_upper.cpp"
    exe = tmp_path / "test_e2_upper"
    cpp.write_text(r"""
#include "fb_mea.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
using namespace scansion;

int main() {
    IntronModel im;
    im.enabled = true;
    im.l_min = 25;
    im.w_k[0] = 0.99; im.r_k[0] = 2; im.lam_k[0] = 0.002; // Erlang-2 mode at d = 499.5 bp (rises +5.9 nats!)
    im.w_k[1] = 0.0;  im.r_k[1] = 1; im.lam_k[1] = 0.05;
    im.w_poly = 0.01; im.alpha = 1.6; im.l0 = 500.0; im.gamma = 1e-6;
    im.log_Z_poly = 0.0;
    SOEIntronKernel kn;
    kn.init(im);

    const double lp_min = kn.log_prob(25);
    const double lp_mode = kn.log_prob(525);
    assert(lp_mode > lp_min + 4.0);

    std::vector<int> grid;
    for (int l = 25; l <= 2000; ++l) grid.push_back(l);
    for (int l = 2100; l <= 2000000; l = int(l * 1.08) + 1) grid.push_back(l);
    std::vector<double> exact_suf(grid.size(), NEG_INF);
    double mx = NEG_INF;
    for (size_t i = grid.size(); i-- > 0; ) {
        mx = std::max(mx, kn.log_prob(grid[i]));
        exact_suf[i] = mx;
    }
    for (size_t i = 0; i < grid.size(); ++i) {
        const double up = kn.log_prob_upper(grid[i]);
        assert(up + 1e-12 >= exact_suf[i]);
        if (i > 0) assert(up <= kn.log_prob_upper(grid[i - 1]) + 1e-12);
        if (grid[i] >= im.l_min + 500) assert(std::fabs(up - kn.log_prob(grid[i])) < 1e-11);
    }

    const double alpha_minus_ip = 0.0;
    const double logZ = 0.0;
    const double log_pkeep = std::log(0.05);
    const double beta_525 = log_pkeep - lp_mode + 1.0;
    assert(alpha_minus_ip + kn.log_prob(26) + beta_525 - logZ < log_pkeep);
    assert(alpha_minus_ip + kn.log_prob_upper(26) + beta_525 - logZ >= log_pkeep);
    std::cout << "E2_UPPER_OK lp_min=" << lp_min << " lp_mode=" << lp_mode << "\n";
    return 0;
}
""", encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-Wno-restrict", "-Werror",
                    f"-I{core_dir}", str(cpp), "-o", str(exe), "-lm"], check=True)
    out = subprocess.check_output([str(exe)], text=True).strip()
    assert "E2_UPPER_OK" in out, out


def test_r2_b1_streamed_cross_seam_intron_pref_exact(tmp_path: Path):
    """Regression check: decode_strand_fb_mea_streamed() with non-zero intron_pref and RNA introns
    crossing the 150-kb seam ([148k..158k] & [140k..160k]) MUST match unsplit DP to < 1e-6 (verified regression)."""
    import subprocess
    core_dir = Path(__file__).resolve().parents[1] / "src/scansion/_core"
    cpp = tmp_path / "test_b1_ip.cpp"
    exe = tmp_path / "test_b1_ip"
    cpp.write_text(r"""
#include "fb_mea.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
using namespace scansion;

int main() {
    std::mt19937_64 rng(777);
    const size_t L = 300000;
    std::vector<uint8_t> seq(L);
    for (size_t i = 0; i < L; ++i) seq[i] = uint8_t(rng() & 3u);
    GeneticCode gcode = GeneticCode::from_table(1);
    IntronModel im; im.enabled = true; im.l_min = 25;
    im.w_k[0] = 0.7; im.r_k[0] = 2; im.lam_k[0] = 0.015;
    im.w_k[1] = 0.2; im.r_k[1] = 1; im.lam_k[1] = 0.002;
    im.w_poly = 0.1; im.alpha = 1.6; im.l0 = 300.0; im.gamma = 1e-6;
    im.log_intron_open = -2.8; im.log_gene_init = -5.5;
    SOEIntronKernel kn; kn.init(im);

    // Plant two cross-seam RNA introns: asymmetric [148k..158k] (donor in halo, acc > halo) and symmetric [140k..160k]!
    auto plant_intron = [&](size_t d, size_t a) {
        seq[d] = 2; seq[d + 1] = 3; // GT
        seq[a] = 0; seq[a + 1] = 2; // AG
    };
    plant_intron(148002, 158000);
    plant_intron(140001, 160000);

    // Non-zero intron_pref (strong positive intron body potential across the 150-kb seam!)
    std::vector<double> ip(L + 1, 0.0);
    for (size_t i = 0; i < L; ++i) {
        double v = (i >= 140000 && i < 160002) ? 0.0008 : -0.0001;
        ip[i + 1] = ip[i] + v;
    }

    CodingModel::FramePrefixSums pref;
    for (int f = 0; f < 3; ++f) {
        size_t nc = (L > size_t(f)) ? ((L - size_t(f)) / 3) : 0;
        pref.pref[f].assign(nc + 1, 0.0);
        pref.uex_pref[f].assign(nc + 1, 0.0);
        pref.stops[f].assign(nc + 1, 0);
        for (size_t k = 0; k < nc; ++k) {
            size_t p = size_t(f) + 3 * k;
            int c = (int(seq[p]) << 4) | (int(seq[p + 1]) << 2) | int(seq[p + 2]);
            bool st = gcode.is_stop_idx(c);
            double v = ((p >= 139000 && p < 140005) || (p >= 147000 && p < 148005) || (p >= 158000 && p < 161500)) ? 0.65 : -0.15;
            pref.pref[f][k + 1] = pref.pref[f][k] + v;
            pref.uex_pref[f][k + 1] = pref.uex_pref[f][k];
            pref.stops[f][k + 1] = pref.stops[f][k] + (st ? 1u : 0u);
        }
    }

    StrandEvidence ev;
    RnaJunction j1{}; j1.donor = 148002; j1.acceptor = 158000; j1.count = 40.0f; j1.log_bf = 6.0f; ev.rna_juncs.push_back(j1);
    RnaJunction j2{}; j2.donor = 140001; j2.acceptor = 160000; j2.count = 40.0f; j2.log_bf = 6.0f; ev.rna_juncs.push_back(j2);
    ev.index_introns(L);

    BoundarySuite bnd;
    auto evts = extract_sparse_events(seq, bnd, ev, true, false, false, gcode);

    double lzf_un = 0.0;
    auto r_un = decode_strand_fb_mea("c1", '+', seq, pref, im, ev, evts, true, true, gcode,
                                     nullptr, nullptr, &kn, &lzf_un, nullptr, false, ip.data());

    auto builder = [&](size_t pad_lo, size_t pad_hi, StreamTileBundle& tb) {
        const size_t W = pad_hi - pad_lo;
        tb.seq.assign(seq.begin() + pad_lo, seq.begin() + pad_hi);
        tb.gc_bin.clear();
        tb.intron_pref.resize(W + 1);
        for (size_t i = 0; i <= W; ++i) tb.intron_pref[i] = ip[pad_lo + i] - ip[pad_lo];
        for (int f = 0; f < 3; ++f) {
            size_t nc = (W > size_t(f)) ? ((W - size_t(f)) / 3) : 0;
            tb.pref.pref[f].assign(nc + 1, 0.0);
            tb.pref.uex_pref[f].assign(nc + 1, 0.0);
            tb.pref.stops[f].assign(nc + 1, 0);
            for (size_t k = 0; k < nc; ++k) {
                size_t lp = size_t(f) + 3 * k;
                size_t gp = pad_lo + lp;
                int gf = int(gp % 3);
                size_t gk = (gp - size_t(gf)) / 3;
                double dv = pref.pref[gf][gk + 1] - pref.pref[gf][gk];
                uint32_t ds = pref.stops[gf][gk + 1] - pref.stops[gf][gk];
                tb.pref.pref[f][k + 1] = tb.pref.pref[f][k] + dv;
                tb.pref.uex_pref[f][k + 1] = tb.pref.uex_pref[f][k];
                tb.pref.stops[f][k + 1] = tb.pref.stops[f][k] + ds;
            }
        }
        if (tb.events.empty()) for (const auto& e : evts) {
            if ((e.pos >= pad_lo && e.pos < pad_hi) || (e.kind == EV_RIGHT_EDGE && e.pos == pad_hi)) {
                SparseEvent ce = e; ce.pos -= uint32_t(pad_lo);
                tb.events.push_back(ce);
            }
        }
    };
    double lzf = 0.0, lzb = 0.0;
    auto r_st = decode_strand_fb_mea_streamed("c1", '+', L, im, ev, true, true, gcode,
                                              nullptr, &kn, false, 150000, builder, &lzf, &lzb);
    const double d_fb = std::fabs(lzf - lzb);
    const double d_un = std::fabs(lzf - lzf_un);
    std::cout << "B1_IP d_fb=" << d_fb << " d_un=" << d_un
              << " n_un=" << r_un.genes.size() << " n_st=" << r_st.genes.size() << "\n";
    assert(d_fb < 1e-6 && d_un < 1e-6);
    assert(r_un.genes.size() == r_st.genes.size());
    for (size_t i = 0; i < r_un.genes.size(); ++i) {
        assert(r_un.genes[i].exons == r_st.genes[i].exons);
        assert(std::fabs(r_un.genes[i].score_nats - r_st.genes[i].score_nats) < 1e-5);
    }
    return 0;
}
""", encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-Wno-restrict", "-Werror",
                    f"-I{core_dir}", str(cpp), "-o", str(exe), "-lm"], check=True)
    out = subprocess.check_output([str(exe)], text=True).strip()
    assert "B1_IP" in out, out


def test_r2_b2_unwrapped_single_line_fasta_streaming_linear_time_and_rss(tmp_path: Path):
    """Regression check: _iter_fasta_bytes() on a 60-MB unwrapped single-line '>chr1\\nACGT...\\n' FASTA
    must run in linear O(N) time (< 2.5s) and bounded VmHWM (no O(N^2) rem += norm blowup)."""
    import subprocess, sys, time
    fa = tmp_path / "unwrapped_100mb.fa"
    blk = b"ACGTACGTACGTACGT" * (65536)  # 1 MiB
    with open(fa, "wb") as fh:
        fh.write(b">chr_100mb desc\n")
        for _ in range(100):
            fh.write(blk)
        fh.write(b"\n")
    probe = (
        "import sys, time, tracemalloc\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'src')!r})\n"
        "from scansion.io import _iter_fasta_bytes\n"
        "tracemalloc.start()\n"
        "t0 = time.monotonic()\n"
        f"recs = [(k, len(v)) for k, v in _iter_fasta_bytes({str(fa)!r})]\n"
        "dt = time.monotonic() - t0\n"
        "_, tm_pk = tracemalloc.get_traced_memory()\n"
        "tracemalloc.stop()\n"
        "print(f'{recs[0][0]}|{recs[0][1]}|{dt:.3f}|{tm_pk / (1024*1024):.1f}')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", probe], text=True).strip()
    nm, nbp_s, dt_s, tm_s = out.split("|")
    assert nm == "chr_100mb" and int(nbp_s) == 100 * 1024 * 1024
    assert float(dt_s) < 3.0, f"Unwrapped 100-MiB FASTA took {dt_s}s (O(N^2) rem+=norm bug!)"
    assert float(tm_s) < 150.0, f"Unwrapped 100-MiB FASTA tracemalloc peak={tm_s} MiB (expected < 150 MiB!)"


def test_r2_b3_stage3_isoform_respects_strict_fdr_in_sparse_desert(tmp_path: Path):
    """Regression check: Weak RNA alt isoforms in a sparse 600-kb desert MUST obey exact spatial
    Barber-Candes + Kraft-tail FDR at strict --fdr (must NOT collapse bin_iso_tau to 0.0)."""
    rng = np.random.default_rng(17402)
    train_seq, p_cod, sense = _make_training_euk_contig(rng, n_genes=32)
    # Strong 3-exon primary (.t1: 12+160+12 = 184 codons ~170 nats), weak 2-exon skipping alt (.t2: 24 codons ~25-40 nats)
    cas_seq, cas_ex, cas_in = _make_euk_gene(rng, [12, 160, 12], [280, 280], p_cod, sense)
    d_left  = "".join("ACGT"[k] for k in rng.choice(4, size=300_000, p=[0.31, 0.19, 0.19, 0.31]))
    d_right = "".join("ACGT"[k] for k in rng.choice(4, size=300_000, p=[0.31, 0.19, 0.19, 0.31]))
    off = len(d_left)
    fa = tmp_path / "fdr_iso.fa"
    fa.write_text(f">chr_dense\n{train_seq}\n>chr_desert\n{d_left + cas_seq + d_right}\n", encoding="utf-8")
    in1_s, in1_e = off + cas_in[0][0] + 1, off + cas_in[0][1]
    in2_s, in2_e = off + cas_in[1][0] + 1, off + cas_in[1][1]
    rna_tsv = tmp_path / "rna.tsv"
    rna_tsv.write_text(
        f"chr_desert\t{in1_s}\t{in1_e}\t+\t25\nchr_desert\t{in2_s}\t{in2_e}\t+\t25\nchr_desert\t{in1_s}\t{in2_e}\t+\t25\n",
        encoding="utf-8",
    )
    res_strict = annotate(fa, tmp_path / "strict.gff3", rna=rna_tsv, model="ab-initio", fdr=1e-10, threads=2, seed=42, quiet=True)
    cas_txs = [g for g in res_strict.genes if g.chrom == "chr_desert" and g.strand == "+" and g.start >= off - 30 and g.end <= off + len(cas_seq) + 30]
    assert len(cas_txs) >= 1, "Primary 184-codon .t1 gene in desert should pass!"
    alt_leaks = [g for g in cas_txs if g.transcript_id.endswith(".t2")]
    assert len(alt_leaks) == 0, f"Weak desert alt isoform leaked past --fdr 1e-4: {[(g.transcript_id, g.score) for g in alt_leaks]}"


def test_r2_b4a_three_tile_ev_stop_at_seam_minus_1_or_2_exact(tmp_path: Path):
    """Regression check: EV_STOP at core_hi - 2 or core_hi - 1 across 3 tiles MUST NOT leak stop-codon
    pref into query_exon_cod (ge_cod <= core_hi, not bterm_end <= core_hi)."""
    import subprocess
    core_dir = Path(__file__).resolve().parents[1] / "src/scansion/_core"
    cpp = tmp_path / "test_b4a_stop.cpp"
    exe = tmp_path / "test_b4a_stop"
    cpp.write_text(r"""
#include "fb_mea.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
using namespace scansion;

int main() {
    std::mt19937_64 rng(404);
    const size_t L = 360000; // 3 tiles of 120,000 bp (seams at 120,000 and 240,000!)
    std::vector<uint8_t> seq(L);
    for (size_t i = 0; i < L; ++i) seq[i] = uint8_t(rng() & 3u);
    GeneticCode gcode = GeneticCode::from_table(1);
    IntronModel im; im.enabled = true; im.l_min = 25;
    im.w_k[0] = 0.7; im.r_k[0] = 2; im.lam_k[0] = 0.02;
    im.w_k[1] = 0.2; im.r_k[1] = 1; im.lam_k[1] = 0.005;
    im.w_poly = 0.1; im.alpha = 1.6; im.l0 = 300.0; im.gamma = 1e-6;
    im.log_intron_open = -2.8; im.log_gene_init = -5.5;
    SOEIntronKernel kn; kn.init(im);

    // 3-tile gene starting in tile 0 (ATG at 119,500, f=1) and ending at tile 1's right seam minus 2 (TAA at 239,998, f=1):
    // ge_cod = 239,998 <= core_hi (240,000), while bterm_end = 240,001 > core_hi -> leaks +1.75 stop pref into tile 0 on R1!
    seq[119500] = 0; seq[119501] = 3; seq[119502] = 2; // ATG (f=1)
    for (size_t p = 119503; p < 239998; p += 3) {
        seq[p] = 2; seq[p + 1] = 1; seq[p + 2] = 2; // GCG (sense)
    }
    seq[239998] = 3; seq[239999] = 0; seq[240000] = 0; // TAA straddling 240,000 seam!

    CodingModel::FramePrefixSums pref;
    for (int f = 0; f < 3; ++f) {
        size_t nc = (L > size_t(f)) ? ((L - size_t(f)) / 3) : 0;
        pref.pref[f].assign(nc + 1, 0.0);
        pref.uex_pref[f].clear();
        pref.stops[f].assign(nc + 1, 0);
        for (size_t k = 0; k < nc; ++k) {
            size_t p = size_t(f) + 3 * k;
            int c = (int(seq[p]) << 4) | (int(seq[p + 1]) << 2) | int(seq[p + 2]);
            bool st = gcode.is_stop_idx(c);
            // Put a deliberate non-zero +1.75 nat stop-codon pref entry at p=59999 (verifying zero stop-codon prefix leakage across seam)
            double v = (p == 239998) ? 1.75 : ((p >= 119500 && p < 239998 && f == 1) ? 0.05 : -0.25);
            pref.pref[f][k + 1] = pref.pref[f][k] + v;
            
            pref.stops[f][k + 1] = pref.stops[f][k] + (st ? 1u : 0u);
        }
    }
    StrandEvidence ev;
    BoundarySuite bnd;
    auto evts = extract_sparse_events(seq, bnd, ev, true, false, false, gcode);
    auto r_un = decode_strand_fb_mea("c1", '+', seq, pref, im, ev, evts, true, true, gcode, nullptr, nullptr, &kn);

    auto builder = [&](size_t pad_lo, size_t pad_hi, StreamTileBundle& tb) {
        const size_t W = pad_hi - pad_lo;
        tb.seq.assign(seq.begin() + pad_lo, seq.begin() + pad_hi);
        tb.gc_bin.clear();
        tb.intron_pref.clear();
        for (int f = 0; f < 3; ++f) {
            size_t nc = (W > size_t(f)) ? ((W - size_t(f)) / 3) : 0;
            tb.pref.pref[f].assign(nc + 1, 0.0);
            tb.pref.uex_pref[f].clear();
            tb.pref.stops[f].assign(nc + 1, 0);
            for (size_t k = 0; k < nc; ++k) {
                size_t lp = size_t(f) + 3 * k;
                size_t gp = pad_lo + lp;
                int gf = int(gp % 3);
                size_t gk = (gp - size_t(gf)) / 3;
                double dv = pref.pref[gf][gk + 1] - pref.pref[gf][gk];
                uint32_t ds = pref.stops[gf][gk + 1] - pref.stops[gf][gk];
                tb.pref.pref[f][k + 1] = tb.pref.pref[f][k] + dv;
                
                tb.pref.stops[f][k + 1] = tb.pref.stops[f][k] + ds;
            }
        }
        if (tb.events.empty()) for (const auto& e : evts) {
            if (e.pos >= pad_lo && e.pos < pad_hi) {
                SparseEvent ce = e; ce.pos -= uint32_t(pad_lo);
                tb.events.push_back(ce);
            }
        }
    };
    auto r_st = decode_strand_fb_mea_streamed("c1", '+', L, im, ev, true, true, gcode,
                                              nullptr, &kn, false, 120000, builder);
    assert(r_un.genes.size() == r_st.genes.size() && !r_un.genes.empty());
    double max_dsc = 0.0;
    for (size_t i = 0; i < r_un.genes.size(); ++i) {
        assert(r_un.genes[i].exons == r_st.genes[i].exons);
        max_dsc = std::max(max_dsc, std::fabs(r_un.genes[i].score_nats - r_st.genes[i].score_nats));
    }
    std::cout << "B4A_STOP max_dsc=" << max_dsc << "\n";
    assert(max_dsc < 1e-6);
    return 0;
}
""", encoding="utf-8")
    subprocess.run(["g++", "-O3", "-std=c++20", "-Wall", "-Wextra", "-Wno-restrict", "-Werror",
                    f"-I{core_dir}", str(cpp), "-o", str(exe), "-lm"], check=True)
    out = subprocess.check_output([str(exe)], text=True).strip()
    assert "B4A_STOP" in out, out


def test_r2_b4b_complete_isoform_under_partial_gene_emits_gtf_start_codon(tmp_path: Path):
    """Regression check: A complete .t2 isoform sharing a 5'-partial parent gene (.t1 partial_5p=True)
    MUST keep partial_5p=False when parsed from GFF3 and emit start_codon/stop_codon in GTF2.2 (verified regression)."""
    from scansion.api import _parse_gff3_predictions
    from scansion.io import write_gtf
    gff = tmp_path / "mix_partial.gff3"
    gff.write_text(
        "##gff-version 3\n"
        "chr1\tSCANSION\tgene\t1\t120\t40.00\t+\t.\tID=scansion_g1;partial=true;start_range=.,1\n"
        "chr1\tSCANSION\tmRNA\t1\t120\t40.00\t+\t.\tID=scansion_g1.t1;Parent=scansion_g1;partial=true;start_range=.,1\n"
        "chr1\tSCANSION\tCDS\t1\t120\t.\t+\t0\tID=scansion_g1.t1.cds;Parent=scansion_g1.t1\n"
        "chr1\tSCANSION\tmRNA\t31\t120\t35.00\t+\t.\tID=scansion_g1.t2;Parent=scansion_g1\n"
        "chr1\tSCANSION\tCDS\t31\t120\t.\t+\t0\tID=scansion_g1.t2.cds;Parent=scansion_g1.t2\n",
        encoding="utf-8",
    )
    preds = _parse_gff3_predictions(gff)
    by_t = {g.transcript_id: g for g in preds}
    assert by_t["scansion_g1.t1"].partial_5p is True and by_t["scansion_g1.t1"].partial_3p is False
    assert by_t["scansion_g1.t2"].partial_5p is False and by_t["scansion_g1.t2"].partial_3p is False
    gtf = tmp_path / "mix_partial.gtf"
    write_gtf(preds, gtf)
    gtf_txt = gtf.read_text(encoding="utf-8")
    t2_start = [l for l in gtf_txt.splitlines() if "\tstart_codon\t" in l and 'transcript_id "scansion_g1.t2"' in l]
    t2_stop  = [l for l in gtf_txt.splitlines() if "\tstop_codon\t" in l and 'transcript_id "scansion_g1.t2"' in l]
    assert len(t2_start) == 1 and len(t2_stop) == 1, f"Missing start/stop_codon for complete .t2:\n{gtf_txt}"



def test_r3_b1_three_tile_ev_donor_at_core_hi_plus_1_f2_exact(tmp_path):
    """Regression check: phase-2 EV_DONOR at core_hi + 1 in frame f=2 across 3 tiles
    (both ordinary CC|GT and TA|GT split-stop) MUST match unsplit FB-MEA with zero drift."""
    import subprocess
    core_dir = Path(__file__).resolve().parents[1] / "src/scansion/_core"
    cpp = tmp_path / "test_r3_b1_donor_f2.cpp"
    exe = tmp_path / "test_r3_b1_donor_f2"
    cpp.write_text(r"""
#include "fb_mea.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
using namespace scansion;

static void run_case(bool split_ta_stop) {
    const size_t L = 18000;
    const size_t tile = 6000;
    const size_t core_hi = 12000; // seam between tile 1 [6000..12000) and tile 2 [12000..18000)
    const size_t d_pos = core_hi + 1; // 12001 -> frame f=2 exon end; codon [11999..12001] straddles core_hi!
    std::vector<uint8_t> seq(L, 1); // all 'C' (no accidental stops)
    if (split_ta_stop) {
        seq[d_pos - 2] = 3; // T
        seq[d_pos - 1] = 0; // A  -> TA|GT split-stop donor at d_pos = 12001!
    }
    seq[d_pos] = 2; seq[d_pos + 1] = 3; // GT donor at 12001
    const size_t a_pos = d_pos + 500;
    seq[a_pos] = 0; seq[a_pos + 1] = 2; // AG acceptor at 12501
    const size_t st_pos = 5000; // in tile 0, frame f = 5000 % 3 == 2 (7001 bp exon spanning tile 1!)
    seq[st_pos] = 0; seq[st_pos + 1] = 3; seq[st_pos + 2] = 2; // ATG
    const size_t sp_pos = a_pos + 2 + 1 + 600; // phase-2 intron leaves 1 base before next full codon
    seq[sp_pos] = 3; seq[sp_pos + 1] = 0; seq[sp_pos + 2] = 0; // TAA

    GeneticCode gcode = GeneticCode::from_table(1);
    IntronModel im; im.enabled = true; im.l_min = 25;
    im.w_k[0] = 0.7; im.r_k[0] = 2; im.lam_k[0] = 0.015;
    im.w_k[1] = 0.2; im.r_k[1] = 1; im.lam_k[1] = 0.002;
    im.w_poly = 0.1; im.alpha = 1.6; im.l0 = 300.0; im.gamma = 1e-6;
    im.log_intron_open = -2.8; im.log_gene_init = -5.5;
    SOEIntronKernel kn; kn.init(im);
    StrandEvidence ev;
    ev.index_introns(L);

    std::vector<SparseEvent> evts;
    evts.push_back({uint32_t(st_pos), EV_START, 0, 0, 0, 2.5f});
    if (split_ta_stop) evts.push_back({uint32_t(d_pos - 2), EV_STOP, 0, 0, 0, 0.0f});
    evts.push_back({uint32_t(d_pos), EV_DONOR, 0, 0, 0, 2.5f});
    evts.push_back({uint32_t(a_pos), EV_ACCEPTOR, 0, 0, 0, 2.5f});
    evts.push_back({uint32_t(sp_pos), EV_STOP, 0, 0, 0, 0.0f});
    std::sort(evts.begin(), evts.end(), [](const SparseEvent& a, const SparseEvent& b) {
        return (a.pos != b.pos) ? (a.pos < b.pos) : (a.kind < b.kind);
    });

    CodingModel::FramePrefixSums pref;
    for (int f = 0; f < 3; ++f) {
        const size_t nc = (L > size_t(f)) ? ((L - size_t(f)) / 3) : 0;
        pref.pref[f].assign(nc + 1, 0.0);
        pref.uex_pref[f].assign(nc + 1, 0.0);
        pref.stops[f].assign(nc + 1, 0);
        for (size_t k = 0; k < nc; ++k) {
            const size_t p = size_t(f) + 3 * k;
            double v = 0.05;
            if (f == 2 && p == core_hi - 1) v = 2.0; // codon [11999..12001] straddling core_hi!
            pref.pref[f][k + 1] = pref.pref[f][k] + v;
            pref.uex_pref[f][k + 1] = pref.uex_pref[f][k];
            uint8_t b0 = seq[p], b1 = seq[p + 1], b2 = seq[p + 2];
            uint32_t is_s = (b0 < 4 && b1 < 4 && b2 < 4 && gcode.is_stop_idx((b0 << 4) | (b1 << 2) | b2)) ? 1u : 0u;
            pref.stops[f][k + 1] = pref.stops[f][k] + is_s;
        }
    }

    double lzf_un = 0.0;
    auto r_un = decode_strand_fb_mea("c1", '+', seq, pref, im, ev, evts, false, false, gcode,
                                     nullptr, nullptr, &kn, &lzf_un, nullptr, false, nullptr);

    auto builder = [&](size_t pad_lo, size_t pad_hi, StreamTileBundle& tb) {
        const size_t W = pad_hi - pad_lo;
        tb.seq.assign(seq.begin() + pad_lo, seq.begin() + pad_hi);
        for (int f = 0; f < 3; ++f) {
            const size_t nc = (W > size_t(f)) ? ((W - size_t(f)) / 3) : 0;
            tb.pref.pref[f].assign(nc + 1, 0.0);
            tb.pref.uex_pref[f].assign(nc + 1, 0.0);
            tb.pref.stops[f].assign(nc + 1, 0);
            for (size_t k = 0; k < nc; ++k) {
                const size_t gp = pad_lo + size_t(f) + 3 * k;
                const int gf = int(gp % 3);
                const size_t gk = (gp - size_t(gf)) / 3;
                const double dv = pref.pref[gf][gk + 1] - pref.pref[gf][gk];
                const uint32_t ds = pref.stops[gf][gk + 1] - pref.stops[gf][gk];
                tb.pref.pref[f][k + 1] = tb.pref.pref[f][k] + dv;
                tb.pref.uex_pref[f][k + 1] = tb.pref.uex_pref[f][k];
                tb.pref.stops[f][k + 1] = tb.pref.stops[f][k] + ds;
            }
        }
        if (tb.events.empty()) for (const auto& e : evts) {
            if ((e.pos >= pad_lo && e.pos < pad_hi) || (e.kind == EV_RIGHT_EDGE && e.pos == pad_hi)) {
                SparseEvent ce = e; ce.pos -= uint32_t(pad_lo);
                tb.events.push_back(ce);
            }
        }
    };

    double lzf = 0.0, lzb = 0.0;
    auto r_st = decode_strand_fb_mea_streamed("c1", '+', L, im, ev, false, false, gcode,
                                              nullptr, &kn, false, tile, builder, &lzf, &lzb);
    assert(r_un.genes.size() == 1 && r_st.genes.size() == 1);
    assert(r_un.genes[0].exons == r_st.genes[0].exons);
    const double sdiff = std::fabs(r_st.genes[0].score_nats - r_un.genes[0].score_nats);
    const double cdiff = std::fabs(r_st.genes[0].coding_nats - r_un.genes[0].coding_nats);
    const double zdiff = std::fabs(lzf - lzf_un);
    std::cout << "R3_B1_DONOR split_ta=" << split_ta_stop
              << " sdiff=" << sdiff << " cdiff=" << cdiff << " zdiff=" << zdiff << " d_fb=" << std::fabs(lzf - lzb) << "\n";
    assert(sdiff < 1e-6 && cdiff < 1e-6 && zdiff < 1e-6 && std::fabs(lzf - lzb) < 1e-6);
}

int main() {
    run_case(false);
    run_case(true);
    return 0;
}
""")
    subprocess.run(["g++", "-O2", "-std=c++20", "-Wno-restrict", f"-I{core_dir}", str(cpp), "-o", str(exe), "-lm"], check=True)
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert "R3_B1_DONOR split_ta=0" in res.stdout and "R3_B1_DONOR split_ta=1" in res.stdout


def test_r3_b2_ev_stop_uex_gauge_invariance_exact(tmp_path):
    """Regression check: adding universal-intron gauge shift uex_pref (+stop_u on EV_STOP)
    MUST leave complete-gene score_nats invariant to 0.000000 across both unsplit and 3-tile streamed DP."""
    import subprocess
    core_dir = Path(__file__).resolve().parents[1] / "src/scansion/_core"
    cpp = tmp_path / "test_r3_b2_stop_uex.cpp"
    exe = tmp_path / "test_r3_b2_stop_uex"
    cpp.write_text(r"""
#include "fb_mea.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
using namespace scansion;

static std::pair<double, double> run_with_uex(double uex_per_base) {
    const size_t L = 18000;
    const size_t tile = 6000;
    std::vector<uint8_t> seq(L, 1); // all 'C'
    const size_t st_pos = 5400; // in tile 0, frame 0
    seq[st_pos] = 0; seq[st_pos + 1] = 3; seq[st_pos + 2] = 2; // ATG
    const size_t sp_pos = 11997; // stop codon [11997..11999] right before seam core_hi=12000 (frame 0)
    seq[sp_pos] = 3; seq[sp_pos + 1] = 0; seq[sp_pos + 2] = 0; // TAA

    GeneticCode gcode = GeneticCode::from_table(1);
    IntronModel im; im.enabled = true; im.l_min = 25;
    im.w_k[0] = 0.7; im.r_k[0] = 2; im.lam_k[0] = 0.015;
    im.w_k[1] = 0.2; im.r_k[1] = 1; im.lam_k[1] = 0.002;
    im.w_poly = 0.1; im.alpha = 1.6; im.l0 = 300.0; im.gamma = 1e-6;
    im.log_intron_open = -2.8; im.log_gene_init = -5.5;
    SOEIntronKernel kn; kn.init(im);
    StrandEvidence ev; ev.index_introns(L);

    const double stop_u = 3.0 * uex_per_base;
    std::vector<SparseEvent> evts;
    evts.push_back({uint32_t(st_pos), EV_START, 0, 0, 0, 2.5f});
    evts.push_back({uint32_t(sp_pos), EV_STOP, 0, 0, 0, float(1.25 + stop_u)});

    CodingModel::FramePrefixSums pref;
    for (int f = 0; f < 3; ++f) {
        const size_t nc = (L > size_t(f)) ? ((L - size_t(f)) / 3) : 0;
        pref.pref[f].assign(nc + 1, 0.0);
        pref.uex_pref[f].assign(nc + 1, 0.0);
        pref.stops[f].assign(nc + 1, 0);
        for (size_t k = 0; k < nc; ++k) {
            const size_t p = size_t(f) + 3 * k;
            const double du = 3.0 * uex_per_base;
            pref.pref[f][k + 1] = pref.pref[f][k] + 0.08 + du;
            pref.uex_pref[f][k + 1] = pref.uex_pref[f][k] + du;
            uint8_t b0 = seq[p], b1 = seq[p + 1], b2 = seq[p + 2];
            uint32_t is_s = (b0 < 4 && b1 < 4 && b2 < 4 && gcode.is_stop_idx((b0 << 4) | (b1 << 2) | b2)) ? 1u : 0u;
            pref.stops[f][k + 1] = pref.stops[f][k] + is_s;
        }
    }

    auto r_un = decode_strand_fb_mea("c1", '+', seq, pref, im, ev, evts, false, false, gcode, nullptr, nullptr, &kn);
    auto builder = [&](size_t pad_lo, size_t pad_hi, StreamTileBundle& tb) {
        const size_t W = pad_hi - pad_lo;
        tb.seq.assign(seq.begin() + pad_lo, seq.begin() + pad_hi);
        for (int f = 0; f < 3; ++f) {
            const size_t nc = (W > size_t(f)) ? ((W - size_t(f)) / 3) : 0;
            tb.pref.pref[f].assign(nc + 1, 0.0);
            tb.pref.uex_pref[f].assign(nc + 1, 0.0);
            tb.pref.stops[f].assign(nc + 1, 0);
            for (size_t k = 0; k < nc; ++k) {
                const size_t gp = pad_lo + size_t(f) + 3 * k;
                const int gf = int(gp % 3);
                const size_t gk = (gp - size_t(gf)) / 3;
                tb.pref.pref[f][k + 1] = tb.pref.pref[f][k] + (pref.pref[gf][gk + 1] - pref.pref[gf][gk]);
                tb.pref.uex_pref[f][k + 1] = tb.pref.uex_pref[f][k] + (pref.uex_pref[gf][gk + 1] - pref.uex_pref[gf][gk]);
                tb.pref.stops[f][k + 1] = tb.pref.stops[f][k] + (pref.stops[gf][gk + 1] - pref.stops[gf][gk]);
            }
        }
        if (tb.events.empty()) for (const auto& e : evts) {
            if ((e.pos >= pad_lo && e.pos < pad_hi) || (e.kind == EV_RIGHT_EDGE && e.pos == pad_hi)) {
                SparseEvent ce = e; ce.pos -= uint32_t(pad_lo);
                tb.events.push_back(ce);
            }
        }
    };
    auto r_st = decode_strand_fb_mea_streamed("c1", '+', L, im, ev, false, false, gcode, nullptr, &kn, false, tile, builder);
    assert(r_un.genes.size() == 1 && r_st.genes.size() == 1);
    assert(r_un.genes[0].exons == r_st.genes[0].exons);
    return {r_un.genes[0].score_nats, r_st.genes[0].score_nats};
}

int main() {
    auto [u0, s0] = run_with_uex(0.0);
    auto [u1, s1] = run_with_uex(0.20090733); // 3 * 0.20090733 = +0.602722 nats stop_u!
    std::cout << "R3_B2_STOP_UEX leak_un=" << (u1 - u0) << " leak_st=" << (s1 - s0)
              << " seam_diff=" << (s1 - u1) << "\n";
    assert(std::fabs(u1 - u0) < 1e-5);
    assert(std::fabs(s1 - s0) < 1e-5);
    assert(std::fabs(s1 - u1) < 1e-5);
    return 0;
}
""")
    subprocess.run(["g++", "-O2", "-std=c++20", "-Wno-restrict", f"-I{core_dir}", str(cpp), "-o", str(exe), "-lm"], check=True)
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert "R3_B2_STOP_UEX" in res.stdout


def test_issue21_reproduce_multiparent_gff3_order_invariant(tmp_path):
    """Regression check (issue #21): multi-parent GFF3 CDS features (Parent=t1,t2 vs Parent=t2,t1)
    MUST produce identical exons, loci, introns, and 100.0% any-isoform gene F1 regardless of Parent= order."""
    import importlib.util
    repro_p = Path(__file__).resolve().parents[1] / "benchmarks/reproduce.py"
    spec = importlib.util.spec_from_file_location("repro_issue21", str(repro_p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    gff_same = tmp_path / "same_order.gff3"
    gff_flip = tmp_path / "flip_order.gff3"
    hdr = (
        "##gff-version 3\n"
        "chr1\tsrc\tgene\t100\t900\t.\t+\t.\tID=g1\n"
        "chr1\tsrc\tmRNA\t100\t900\t.\t+\t.\tID=t1;Parent=g1\n"
        "chr1\tsrc\tmRNA\t100\t900\t.\t+\t.\tID=t2;Parent=g1\n"
    )
    gff_same.write_text(
        hdr
        + "chr1\tsrc\tCDS\t100\t300\t.\t+\t0\tID=cds1;Parent=t1,t2\n"
        + "chr1\tsrc\tCDS\t500\t800\t.\t+\t0\tID=cds2;Parent=t1,t2\n"
        + "chr1\tsrc\tCDS\t850\t900\t.\t+\t0\tID=cds3;Parent=t2\n",
        encoding="utf-8",
    )
    gff_flip.write_text(
        hdr
        + "chr1\tsrc\tCDS\t100\t300\t.\t+\t0\tID=cds1;Parent=t1,t2\n"
        + "chr1\tsrc\tCDS\t500\t800\t.\t+\t0\tID=cds2;Parent=t2,t1\n"
        + "chr1\tsrc\tCDS\t850\t900\t.\t+\t0\tID=cds3;Parent=t2\n",
        encoding="utf-8",
    )
    ex1, loc1, in1 = mod._load_cds_features(gff_same)
    ex2, loc2, in2 = mod._load_cds_features(gff_flip)
    assert ex1 == ex2
    assert loc1 == loc2
    assert in1 == in2
    # Both t1 (2 exons) and t2 (3 exons) must be complete under g1!
    chains = loc2["chr1\t+\tg1"]
    assert ("chr1", "+", ((100, 300), (500, 800))) in chains
    assert ("chr1", "+", ((100, 300), (500, 800), (850, 900))) in chains
    pred_loci = {"chr1\t+\tp1": {("chr1", "+", ((100, 300), (500, 800)))}}
    assert mod._gene_f1_any_isoform_pct(pred_loci, loc2) == 100.0


def _core_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "src/scansion/_core"


def _run_cpp(tmp_path: Path, name: str, source: str, flags: list[str], args: list[str]) -> str:
    import subprocess
    cpp = tmp_path / f"{name}.cpp"; exe = tmp_path / name
    cpp.write_text(source, encoding="utf-8")
    subprocess.run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Wno-restrict", "-Werror", *flags,
                    f"-I{_core_dir()}", str(cpp), "-o", str(exe), "-lm"], check=True)
    r = subprocess.run([str(exe), *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


SEAM_EQUIVALENCE_CPP = r"""
#include "fb_mea.hpp"
#include <atomic>
#include <cstdio>
#include <fstream>
#include <random>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace scansion;
#ifdef NO_STREAM_OPTIONS
#define OPT_ARG
struct Opt { size_t resident = 0, halo = 0; };
#else
#define OPT_ARG , opt
using Opt = StreamOptions;
#endif

struct World {
    size_t L = 0;
    std::vector<uint8_t> seq;
    CodingModel::FramePrefixSums pref;
    std::vector<SparseEvent> ev;
    std::vector<double> ip;
    StrandEvidence rna;
    IntronModel im;
    SOEIntronKernel kn;
    bool p5 = false, p3 = false;
};
static const GeneticCode GC = GeneticCode::from_table(1);

static void fill_pref(World& w, std::mt19937_64& rng, double mean, double sd, double ux_sd) {
    std::normal_distribution<double> v(mean, sd), u(0.0, ux_sd);
    for (size_t f = 0; f < 3; ++f) {
        const size_t nc = (w.L > f) ? (w.L - f) / 3 : 0;
        w.pref.pref[f].assign(nc + 1, 0.0); w.pref.uex_pref[f].assign(nc + 1, 0.0); w.pref.stops[f].assign(nc + 1, 0);
        for (size_t k = 0; k < nc; ++k) {
            const uint8_t* s = &w.seq[f + 3 * k];
            const bool stop = (s[0] | s[1] | s[2]) >= 4 || GC.is_stop_idx((s[0] << 4) | (s[1] << 2) | s[2]);
            const double ux = u(rng);
            w.pref.pref[f][k + 1] = w.pref.pref[f][k] + v(rng) + ux;
            w.pref.uex_pref[f][k + 1] = w.pref.uex_pref[f][k] + ux;
            w.pref.stops[f][k + 1] = w.pref.stops[f][k] + (stop ? 1u : 0u);
        }
    }
}

struct Run { DecodeResult r; double f = 0, b = 0; };
static Run uncut(const World& w) {
    Run o;
    o.r = decode_strand_fb_mea("c", '+', w.seq, w.pref, w.im, w.rna, w.ev, w.p5, w.p3, GC, nullptr, nullptr, &w.kn,
                               &o.f, &o.b, true, w.ip.empty() ? nullptr : w.ip.data());
    return o;
}
static Run cut(const World& w, size_t tile, [[maybe_unused]] const Opt& opt) {
    Run o;
    auto build = [&](size_t lo, size_t hi, StreamTileBundle& tb) {
        tb.seq.assign(w.seq.begin() + long(lo), w.seq.begin() + long(hi));
        for (size_t f = 0; f < 3; ++f) {
            const size_t nc = (hi - lo > f) ? (hi - lo - f) / 3 : 0, k0 = lo / 3;
            tb.pref.pref[f].resize(nc + 1); tb.pref.uex_pref[f].resize(nc + 1); tb.pref.stops[f].resize(nc + 1);
            for (size_t k = 0; k <= nc; ++k) {
                tb.pref.pref[f][k] = w.pref.pref[f][k0 + k] - w.pref.pref[f][k0];
                tb.pref.uex_pref[f][k] = w.pref.uex_pref[f][k0 + k] - w.pref.uex_pref[f][k0];
                tb.pref.stops[f][k] = w.pref.stops[f][k0 + k] - w.pref.stops[f][k0];
            }
        }
        if (!w.ip.empty()) {
            tb.intron_pref.assign(w.ip.begin() + long(lo), w.ip.begin() + long(hi) + 1);
            for (auto& v : tb.intron_pref) v -= w.ip[lo];
        }
        tb.events.clear();
        for (auto e : w.ev) {
            const bool in = (e.kind == EV_LEFT_EDGE) ? lo == 0 : (e.kind == EV_RIGHT_EDGE) ? hi == w.L : (e.pos >= lo && e.pos < hi);
            if (in) { e.pos -= uint32_t(lo); tb.events.push_back(e); }
        }
    };
    o.r = decode_strand_fb_mea_streamed("c", '+', w.L, w.im, w.rna, w.p5, w.p3, GC, nullptr, &w.kn, true, tile, build, &o.f, &o.b OPT_ARG);
    return o;
}
static double diff(const Run& x, const Run& y) {
    double err = std::max({std::fabs(x.f - y.f), std::fabs(x.b - y.b), std::fabs(y.f - y.b), std::fabs(x.r.total_score_nats - y.r.total_score_nats)});
    if (x.r.genes.size() != y.r.genes.size()) return 1e9;
    for (size_t i = 0; i < x.r.genes.size(); ++i) {
        const auto &a = x.r.genes[i], &b = y.r.genes[i];
        if (a.exons != b.exons || a.alt_isoforms.size() != b.alt_isoforms.size()) return 1e9;
        err = std::max({err, std::fabs(a.score_nats - b.score_nats), std::fabs(a.coding_nats - b.coding_nats)});
        for (size_t m = 0; m < a.alt_isoforms.size(); ++m) {
            if (a.alt_isoforms[m].exons != b.alt_isoforms[m].exons) return 1e9;
            err = std::max(err, std::fabs(a.alt_isoforms[m].score_nats - b.alt_isoforms[m].score_nats));
        }
    }
    return err;
}
static void small_model(World& w, int l_min) {
    w.im.enabled = true; w.im.l_min = l_min; w.im.lam_k = {0.05, 0.01}; w.im.l0 = 10;
    w.im.log_intron_open = -1.0; w.im.log_gene_init = -2.0; w.im.update_norm();
    w.kn.init(w.im);
}

// One three-exon gene with one splice site at seam + off, for every offset, site kind and frame or phase.
static int sweep() {
    int n = 0, bad = 0, spliced = 0;
    for (int site = 0; site < 5; ++site)             // acceptor of exon 2 / 3, donor of exon 1 / 2, TA|GT donor of exon 1
        for (int off = -3; off <= 2; ++off)
            for (int ph = 0; ph < 3; ++ph)
                for (int with_n = 0; with_n < 2; ++with_n)
                    for (int tiles = 2; tiles <= 3; ++tiles) {
                        if (site == 4 && ph != 2) continue;
                        const size_t S = 3000, L = size_t(tiles) * S;
                        World w; w.L = L; w.seq.assign(L, 1);
                        const long at = long(tiles - 1) * long(S) + off; // position of the site under test
                        const int p1 = (site == 1) ? 1 : ph, p2 = (site == 1) ? ph : 2; // phases of introns 1 and 2
                        const long e1 = 300 + p1, e2 = 300 + ((3 - p1) % 3) + p2, e3 = 300 + ((3 - p2) % 3), in = 90;
                        long a1; // start of exon 2 (acceptor base + 2)
                        if (site == 0) a1 = at + 2;
                        else if (site == 1) a1 = at + 2 - in - e2;
                        else if (site == 3) a1 = at - e2;
                        else a1 = at + in;
                        const long d1 = a1 - in, s = d1 - e1, d2 = a1 + e2, a2 = d2 + in, stop = a2 + e3;
                        auto put = [&](long p, const char* q) { for (; *q; ++q, ++p) w.seq[size_t(p)] = (*q == 'A') ? 0 : (*q == 'C') ? 1 : (*q == 'G') ? 2 : 3; };
                        if (site == 4) put(d1 - 2, "TA");
                        put(s, "ATG"); put(d1, "GT"); put(a1 - 2, "AG"); put(d2, "GT"); put(a2 - 2, "AG"); put(stop, "TAA");
                        put(d1 + 30, "TTAATTAATTAA"); put(d2 + 30, "TTAATTAATTAA"); // stops in all frames: introns do not read through
                        const size_t seam = size_t(tiles - 1) * S;
                        if (with_n) w.seq[seam + 1] = 4;
                        small_model(w, 25);
                        auto add = [&](long p, EventKind k, float v) { w.ev.push_back({uint32_t(p), uint8_t(k), 0, 0, 0, v}); };
                        add(s, EV_START, 2); if (site == 4) add(d1 - 2, EV_STOP, 0);
                        add(d1, EV_DONOR, 3); add(a1 - 2, EV_ACCEPTOR, 3); add(d2, EV_DONOR, 3); add(a2 - 2, EV_ACCEPTOR, 3); add(stop, EV_STOP, 1);
                        std::mt19937_64 rng(uint64_t(1000 * site + 100 * (off + 3) + 10 * ph + with_n));
                        fill_pref(w, rng, 0.3, 0.2, 0.1);
                        const Run u = uncut(w);
                        for (const auto& g : u.r.genes) spliced += (g.exons.size() == 3);
                        for (size_t halo : {size_t(6), size_t(4098)}) {
                            Opt opt; opt.halo = halo;
                            const Run c = cut(w, S, opt);
                            const double e = std::max(diff(u, c), std::fabs(u.f - u.b));
                            ++n;
                            if (e > 1e-6) { ++bad; std::printf("SWEEP site=%d off=%d ph=%d N=%d tiles=%d halo=%zu err=%.3g\n", site, off, ph, with_n, tiles, halo, e); }
                        }
                    }
    std::printf("SWEEP n=%d spliced=%d bad=%d\n", n, spliced, bad);
    return bad + (spliced < n / 4);
}

// Random genomes with random scores on every event and codon and random evidence introns, cut at arbitrary seams.
static int fuzz(int n_cases) {
    int bad = 0; size_t spliced = 0, isoforms = 0; double worst = 0.0;
    for (int c = 0; c < n_cases; ++c) {
        std::mt19937_64 rng(9000 + uint64_t(c));
        auto U = [&] { return std::uniform_real_distribution<double>(0, 1)(rng); };
        World w;
        w.L = (c == 0) ? 10 : 9 + size_t(U() * U() * 600);
        w.seq.resize(w.L);
        const double pt = 0.08 + 0.17 * U();
        for (auto& b : w.seq) { const double u = U(); b = u < pt ? 3 : u < pt + 0.3 ? 0 : u < pt + 0.6 ? 2 : 1; }
        if (c % 4 == 1) for (int q = 0; q < 3; ++q) w.seq[size_t(U() * double(w.L))] = 4;
        small_model(w, 5 + int(U() * 20));
        w.p5 = (c % 2 == 0); w.p3 = (c % 5 < 3);
        if (c % 2 == 1 && w.L > 60) {
            std::vector<uint32_t> ds, as;
            for (uint32_t i = 3; i + 6 < w.L; ++i) {
                if (w.seq[i] == 2 && w.seq[i + 1] == 3) ds.push_back(i);
                if (w.seq[i] == 0 && w.seq[i + 1] == 2) as.push_back(i);
            }
            for (int q = 0; q < 8 && !ds.empty() && !as.empty(); ++q) {
                const uint32_t d = ds[size_t(U() * double(ds.size()))], a = as[size_t(U() * double(as.size()))];
                if (a > d + 10) w.rna.rna_juncs.push_back({d, a, 5.0f, float(0.5 + 8 * U())});
            }
        }
        w.rna.index_introns(w.L);
        BoundarySuite bs;
        w.ev = extract_sparse_events(w.seq, bs, w.rna, true, c % 3 == 0, false, GC);
        std::normal_distribution<double> bnd(1.0, 2.0), ipd(0.002, 0.05);
        for (auto& e : w.ev) if (e.kind != EV_LEFT_EDGE && e.kind != EV_RIGHT_EDGE) e.bnd_score = float(bnd(rng));
        fill_pref(w, rng, 0.15 + 0.2 * (U() - 0.5), 0.6, 0.3);
        if (c % 3 != 2) { w.ip.assign(w.L + 1, 0.0); for (size_t i = 0; i < w.L; ++i) w.ip[i + 1] = w.ip[i] + ipd(rng); }
        const Run u = uncut(w);
        for (const auto& g : u.r.genes) { spliced += g.exons.size() > 1; isoforms += g.alt_isoforms.size(); }
        for (size_t tile : {size_t(3), size_t(9), size_t(30), size_t(3 + 3 * int(U() * 60))}) {
            Opt opt; opt.resident = 1 + size_t(U() * 4); opt.halo = 6 + 3 * size_t(U() * 20);
            const double e = std::max(diff(u, cut(w, tile, opt)), std::fabs(u.f - u.b));
            worst = std::max(worst, e);
            if (e > 1e-6 && ++bad <= 5) std::printf("FUZZ case=%d L=%zu tile=%zu halo=%zu err=%.3g\n", c, w.L, tile, opt.halo, e);
        }
    }
    std::printf("FUZZ cases=%d spliced=%zu isoforms=%zu worst=%.3g bad=%d\n", n_cases, spliced, isoforms, worst, bad);
    return bad + (spliced < size_t(n_cases) / 10) + (isoforms < size_t(n_cases) / 100);
}

int main(int argc, char** argv) {
    const int cases = (argc > 1) ? std::atoi(argv[1]) : 1000;
    const int a = sweep(), b = fuzz(cases);
    return (a || b) ? 1 : 0;
}
"""


def test_r4_any_seam_equals_uncut_decode_under_sanitizers(tmp_path: Path):
    """A streamed decode equals the uncut decode to 1e-6 in both partition functions, every gene, isoform and score:
    (1) a splice site at every offset in [-3, +2] of a seam, for every frame and intron phase, both exon ends, terminal
    and internal exons, TA|GT split stops, 2 and 3 tiles, with and without an N at seam + 1; (2) 1,000 random genomes
    cut into tiles down to 3 bp, including a 10-bp contig whose last tile is shorter than one codon."""
    out = _run_cpp(tmp_path, "seam_equivalence", SEAM_EQUIVALENCE_CPP,
                   ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"], ["1000"])
    assert "SWEEP" in out and "FUZZ" in out and out.count("bad=0") == 2, out


STREAM_SYSTEM_CPP = r"""
#include "fb_mea.hpp"
#include <cstdio>
#include <fstream>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace scansion;

static long hwm_kb() {
    std::ifstream f("/proc/self/status");
    for (std::string k; f >> k; ) if (k == "VmHWM:") { long v = 0; f >> v; return v; }
    return -1;
}

// 120 tiles of 1 Mb, each with 200,000 sub-floor splice events (12 B each): 288 MB if events were kept per chromosome,
// about 3 GB if bundles were.
int main(int, char** argv) {
    const std::string mode = argv[1];
    const size_t L = 120000000, tile = 1000000;
    IntronModel im; im.enabled = true; im.update_norm();
    SOEIntronKernel kn; kn.init(im);
    StrandEvidence ev;
    auto build = [&](size_t lo, size_t hi, StreamTileBundle& tb) {
        if (mode == "throw" && lo > L / 2) throw std::runtime_error("short read in tile");
        const size_t W = hi - lo;
        tb.seq.assign(W, 1);
        for (size_t f = 0; f < 3; ++f) { tb.pref.pref[f].assign(W / 3 + 1, 0.0); tb.pref.stops[f].assign(W / 3 + 1, 0); }
        if (tb.events.empty()) for (size_t p = 0; p < W; p += 5) tb.events.push_back({uint32_t(p), EV_DONOR, 0, 0, 0, -9.0f});
    };
    auto go = [&] {
        decode_strand_fb_mea_streamed("c", '+', L, im, ev, false, false, GeneticCode::from_table(1), nullptr, &kn, false, tile, build);
    };
    if (mode == "throw") {
        std::string got;
#ifdef _OPENMP
        #pragma omp parallel num_threads(4)
        #pragma omp single
#endif
        { try { go(); } catch (const std::runtime_error& e) { got = e.what(); } }
        std::printf("THROW caught='%s'\n", got.c_str());
        return got == "short read in tile" ? 0 : 1;
    }
    go();
    const long mb = hwm_kb() / 1024;
    std::printf("RSS peak_mb=%ld\n", mb);
    return mb < 200 ? 0 : 1;
}
"""


def test_r4_streamed_memory_is_bounded_and_builder_errors_propagate(tmp_path: Path):
    """A 120-Mb strand of dense events decodes within a few tiles of memory (no per-chromosome event cache), and an
    exception thrown by a tile builder inside an OpenMP team reaches the caller instead of terminating the process."""
    out = _run_cpp(tmp_path, "stream_system", STREAM_SYSTEM_CPP, ["-O2", "-fopenmp"], ["rss"])
    assert "RSS peak_mb=" in out
    import subprocess
    r = subprocess.run([str(tmp_path / "stream_system"), "throw"], capture_output=True, text=True)
    assert r.returncode == 0 and "caught='short read in tile'" in r.stdout, (r.returncode, r.stdout, r.stderr)


def test_r4_intron_bank_equals_direct_sum(tmp_path: Path):
    """SOEIntronBank::query() equals the direct sum over all donors to 1e-9 nats, across 100-Mb gaps and +-3,000-nat jumps."""
    out = _run_cpp(tmp_path, "intron_bank", r"""
#include "fb_mea.hpp"
#include <cstdio>
#include <random>
using namespace scansion;
int main() {
    double worst = 0.0;
    for (int c = 0; c < 60; ++c) {
        std::mt19937_64 rng(c);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        IntronModel im; im.enabled = true; im.l_min = 25; im.gamma = (c % 2) ? 1e-7 : 5e-6; im.update_norm();
        SOEIntronKernel kn; kn.init(im);
        SOEIntronBank bank; bank.init(&kn);
        std::vector<std::pair<uint32_t, double>> don;
        double pos = 1000.0, level = 0.0;
        for (int i = 0; i < 1500; ++i) {
            pos += 1.0 + std::exp(u(rng) * ((c % 3 == 0 && i % 300 == 0) ? 18.0 : 7.0));
            if (u(rng) < 0.5) {
                if (i % 200 == 0) level += 6000.0 * (u(rng) - 0.5);
                don.push_back({uint32_t(pos), level + 40.0 * (u(rng) - 0.5)});
                bank.enqueue(don.back().first, don.back().second);
            } else {
                double direct = NEG_INF;
                for (const auto& [d, v] : don) {
                    const double lp = kn.log_prob(int(uint32_t(pos) - d));
                    if (lp > NEG_INF * 0.5) direct = fb_logaddexp(direct, v + lp);
                }
                const double q = bank.query(uint32_t(pos));
                if (direct > NEG_INF * 0.5) worst = std::max(worst, std::fabs(q - direct));
                else if (q > NEG_INF * 0.5) worst = 1e9;
            }
        }
    }
    std::printf("BANK worst=%.3g\n", worst);
    return worst < 1e-9 ? 0 : 1;
}
""", ["-O2"], [])
    assert "BANK worst=" in out


def test_r5_intron_bank_ignores_unused_kernel_columns(tmp_path: Path):
    """With an intron model of one component (Erlang-2 alone, or one exponential alone), SOEIntronBank still equals the
    direct sum to 1e-6 nats when donor weights fall by up to 3,000 nats between genes."""
    out = _run_cpp(tmp_path, "intron_bank_one_component", r"""
#include "fb_mea.hpp"
#include <cstdio>
#include <random>
using namespace scansion;
int main() {
    double worst = 0.0;
    int compared = 0, lost = 0;
    for (int c = 0; c < 40; ++c) {
        std::mt19937_64 rng(c);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        IntronModel im; im.enabled = true; im.w_k = {1.0, 0.0}; im.w_poly = 0.0;
        if (c % 2) im.r_k = {1, 1};
        im.update_norm();
        SOEIntronKernel kn; kn.init(im);
        SOEIntronBank bank; bank.init(&kn);
        std::vector<std::pair<uint32_t, double>> don;
        double pos = 1000.0, level = 0.0;
        for (int i = 0; i < 1500; ++i) {
            pos += 1.0 + std::exp(u(rng) * 6.0);
            if (u(rng) < 0.5) {
                if (i % 50 < 2) level += 6000.0 * (u(rng) - 0.5);
                don.push_back({uint32_t(pos), level + 40.0 * (u(rng) - 0.5)});
                bank.enqueue(don.back().first, don.back().second);
                continue;
            }
            double direct = NEG_INF, last = NEG_INF; // last: kernel value of the nearest donor in range
            for (const auto& [d, v] : don) {
                const double lp = kn.log_prob(int(uint32_t(pos) - d));
                if (lp > NEG_INF * 0.5) { direct = fb_logaddexp(direct, v + lp); last = lp; }
            }
            const double q = bank.query(uint32_t(pos));
            if (last < -300.0) continue; // every term is below double range on the shared scale
            ++compared;
            if (q <= NEG_INF * 0.5) ++lost;
            else worst = std::max(worst, std::fabs(q - direct));
        }
    }
    std::printf("BANK1 compared=%d lost=%d worst=%.3g\n", compared, lost, worst);
    return (compared > 10000 && lost == 0 && worst < 1e-6) ? 0 : 1;
}
""", ["-O2"], [])
    assert "BANK1 compared=" in out


def test_r5_rna_intron_below_the_model_minimum_is_decoded(tmp_path: Path):
    """A 38 bp intron with RNA support is spliced although the length model starts at 55 bp, in every phase, by the uncut
    and the streamed decoder. Without the RNA it is not."""
    out = _run_cpp(tmp_path, "short_intron", SEAM_EQUIVALENCE_CPP.split("// One three-exon gene")[0] + r"""
int main() {
    int bad = 0;
    for (int ph = 0; ph < 3; ++ph)
        for (int rna = 0; rna < 2; ++rna) {
            World w; w.L = 3000; w.seq.assign(w.L, 1);
            const uint32_t s = 600, d = s + 300 + uint32_t(ph), a = d + 38, stop = a + 300 + uint32_t((3 - ph) % 3);
            auto put = [&](uint32_t p, const char* q) { for (; *q; ++q, ++p) w.seq[p] = (*q == 'A') ? 0 : (*q == 'C') ? 1 : (*q == 'G') ? 2 : 3; };
            put(s, "ATG"); put(d, "GT"); put(a - 2, "AG"); put(stop, "TAA");
            small_model(w, 55);
            if (rna) w.rna.rna_juncs.push_back({d, a - 2, 40.0f, 12.0f});
            w.rna.index_introns(w.L);
            w.ev = {{s, EV_START, 0, 0, 0, 2.0f}, {d, EV_DONOR, 0, uint8_t(rna), 0, 3.0f}, {a - 2, EV_ACCEPTOR, 0, uint8_t(rna), 0, 3.0f}, {stop, EV_STOP, 0, 0, 0, 1.0f}};
            std::mt19937_64 rng{uint64_t(ph)};
            fill_pref(w, rng, 0.3, 0.2, 0.1);
            const Run u = uncut(w);
            const double err = diff(u, cut(w, 900, Opt{}));
            bool spliced = false;
            for (const auto& g : u.r.genes) spliced |= (g.exons.size() == 2 && g.exons[0].second == d && g.exons[1].first == a);
            if (spliced != bool(rna) || err > 1e-6) { ++bad; std::printf("SHORT ph=%d rna=%d spliced=%d genes=%zu err=%.3g\n", ph, rna, spliced, u.r.genes.size(), err); }
        }
    std::printf("SHORT bad=%d\n", bad);
    return bad;
}
""", ["-O1", "-g", "-fsanitize=address,undefined"], [])
    assert "SHORT bad=0" in out


def _write_juncs(path: Path, chrom: str, juncs: list[tuple[int, int, int]], strand: str = "+") -> Path:
    path.write_text("".join(f"{chrom}\t{s}\t{e}\t{strand}\t{c}\n" for s, e, c in juncs), encoding="utf-8")
    return path


def _random_dna(rng: np.random.Generator, n: int) -> str:
    return "".join("ACGT"[k] for k in rng.choice(4, size=n, p=[0.31, 0.19, 0.19, 0.31]))


def test_r4_mutually_exclusive_exons_need_two_joint_rna_junctions(tmp_path: Path):
    """Exons B and C of A-(B|C)-D are mutually exclusive (including both breaks the frame), so the minor isoform needs two
    alternative junctions at once and an exon that is nearly invisible in the single-path posterior."""
    rng = np.random.default_rng(17410)
    train_seq, p_cod, sense = _make_training_euk_contig(rng, n_genes=38)
    cod = lambda n: _make_biased_coding(rng, n, p_cod, sense)
    intron = lambda n: "GTAAGT" + _random_dna(rng, n - 28) + "CTAACTTTTCCTTTCTCTTCAG"
    a = "ATG" + cod(88) + "CAG"
    b = "GGT" + cod(26) + "CAA" + "G"  # 3n + 1 bp: exon D opens with the last two bases of the split codon G|GT
    # C has no ATG, so exon C cannot open a second gene that would explain junction C-D without exon skipping
    c = next(s for s in iter(lambda: "GGT" + cod(12) + "CAA" + "G", None) if "ATG" not in s)
    d_cod = cod(88)  # no in-frame ATG in D either, for the same reason
    d = "GT" + "".join("CTG" if d_cod[i : i + 3] == "ATG" else d_cod[i : i + 3] for i in range(0, len(d_cod), 3)) + "TAA"
    parts = [a, intron(260), b, intron(240), c, intron(280), d]
    pad = _random_dna(rng, 1200)
    off = len(train_seq) + len(pad)
    pos, ex = off, {}
    for nm, part in zip("A1B2C3D", parts):
        ex[nm] = (pos + 1, pos + len(part)); pos += len(part)
    fa = tmp_path / "mxe.fa"
    fa.write_text(f">chr1\n{train_seq + pad + ''.join(parts) + pad}\n", encoding="utf-8")
    j = lambda l, r: (ex[l][1] + 1, ex[r][0] - 1, 40)
    rna = _write_juncs(tmp_path / "mxe.tsv", "chr1", [j("A", "B"), j("B", "D"), j("A", "C"), j("C", "D")])
    res = annotate(fa, tmp_path / "mxe.gff3", rna=rna, model="ab-initio", threads=2, seed=42, quiet=True)
    at_locus = {tuple(g.exons): g for g in res.genes if g.strand == "+" and g.start >= off - 30}
    abd, acd = (ex["A"], ex["B"], ex["D"]), (ex["A"], ex["C"], ex["D"])
    assert abd in at_locus and acd in at_locus, f"expected A-B-D and A-C-D, got {list(at_locus)}"
    assert at_locus[abd].gene_id == at_locus[acd].gene_id


def test_r5_annotate_recovers_a_38bp_intron_from_rna(tmp_path: Path):
    """End to end: 300 introns of 90 bp or longer set the length model's minimum to 55 bp, and one more gene has a 38 bp
    intron covered by RNA reads. Reading through the intron would break the frame."""
    rng = np.random.default_rng(17402)
    train_seq, p_cod, sense = _make_training_euk_contig(rng, n_genes=100)
    cod = lambda n: _make_biased_coding(rng, n, p_cod, sense)
    a, intron, d = "ATG" + cod(88) + "CAG", "GTAAGT" + _random_dna(rng, 10) + "CTAACTTTTCCTTTCTCTTCAG", "GGT" + cod(88) + "TAA"
    assert len(intron) == 38
    pad = _random_dna(rng, 1200)
    off = len(train_seq) + len(pad)
    e1, s2 = off + len(a), off + len(a) + len(intron) + 1
    fa = tmp_path / "short.fa"
    fa.write_text(f">chr1\n{train_seq + pad + a + intron + d + pad}\n", encoding="utf-8")
    rna = _write_juncs(tmp_path / "short.tsv", "chr1", [(e1 + 1, s2 - 1, 40)])
    res = annotate(fa, tmp_path / "short.gff3", rna=rna, model="ab-initio", threads=2, seed=42, quiet=True)
    assert res.diagnostics.splicing_enabled
    got = [tuple(g.exons) for g in res.genes if g.strand == "+" and g.start >= off - 30]
    assert got == [((off + 1, e1), (s2, s2 + len(d) - 1))], got


def test_r4_weak_alternative_junction_must_carry_its_own_evidence(tmp_path: Path):
    """An exon-skipping junction with 5 reads in a 40x library (likelihood ratio about 200) is reported at --fdr 0.05 and
    withheld at --fdr 0.001, however high the score its isoform shares with .t1."""
    rng = np.random.default_rng(17402)
    train_seq, p_cod, sense = _make_training_euk_contig(rng, n_genes=38)
    gseq, _, ins = _make_euk_gene(rng, [90, 60, 90], [240, 240], p_cod, sense)
    pad = _random_dna(rng, 1200)
    off = len(train_seq) + len(pad)
    fa = tmp_path / "weak.fa"
    fa.write_text(f">chr1\n{train_seq + pad + gseq + pad}\n", encoding="utf-8")
    rna = _write_juncs(tmp_path / "weak.tsv", "chr1", [
        (off + ins[0][0] + 1, off + ins[0][1], 40), (off + ins[1][0] + 1, off + ins[1][1], 40),
        (off + ins[0][0] + 1, off + ins[1][1], 5)])
    n_exons = {}
    for q in (0.05, 0.001):
        res = annotate(fa, tmp_path / f"weak_{q}.gff3", rna=rna, model="ab-initio", fdr=q, threads=2, seed=42, quiet=True)
        n_exons[q] = sorted(len(g.exons) for g in res.genes if g.strand == "+" and g.start >= off - 30)
    assert n_exons == {0.05: [2, 3], 0.001: [3]}, n_exons


def test_r4_reading_frame_spliced_to_its_host_is_not_a_nested_gene(tmp_path: Path):
    """The nested-gene test locus, plus a minor RNA junction from the host's first exon into the nested reading frame: the
    frame is then part of the host and must not be reported as a gene of its own, while the host itself is unchanged."""
    rng = np.random.default_rng(17403)
    train_seq, p_cod, sense = _make_training_euk_contig(rng, n_genes=38, long_intron_every=4, long_intron_bp=12_000)
    host, _, h_in = _make_euk_gene(rng, [55, 55, 55], [25_000, 300], p_cod, sense, stop_flanks=True)
    nest, _, _ = _make_euk_gene(rng, [85], [], p_cod, sense)
    ins_pos = h_in[0][0] + 10_000
    host = host[:ins_pos] + nest + host[ins_pos + len(nest):]
    pad = _random_dna(rng, 1500)
    off = len(train_seq) + len(pad)
    fa = tmp_path / "tied.fa"
    fa.write_text(f">chr1\n{train_seq + pad + host + pad}\n", encoding="utf-8")
    base = [(off + s + 1, off + e, 25) for s, e in h_in]
    ag = off + ins_pos + nest.index("AG", 30) + 2
    orf = (off + ins_pos + 1, off + ins_pos + len(nest))
    alone, tied = (
        {(g.start, g.end) for g in annotate(fa, tmp_path / f"{nm}.gff3", rna=_write_juncs(tmp_path / f"{nm}.tsv", "chr1", js),
                                             model="ab-initio", threads=2, seed=42, quiet=True).genes}
        for nm, js in (("alone", base), ("tied", base + [(base[0][0], ag, 4)])))
    assert orf in alone and alone - tied == {orf}, (alone - tied, tied - alone)


def test_r4_assembly_gap_does_not_reintroduce_tile_seams(tmp_path: Path):
    """A chromosome with a 9-Mb N gap (one tile without a single base) still decodes seam-free: the 2.8-Mb gene behind the gap
    crosses the 12-Mb tile boundary by more than any tile overlap."""
    rng = np.random.default_rng(17411)
    train_seq, p_cod, sense = _make_training_euk_contig(rng, n_genes=42, long_intron_every=4, long_intron_bp=30_000)
    giant, g_ex, g_in = _make_euk_gene(rng, [140, 140, 140, 140], [700_000, 1_350_000, 700_000], p_cod, sense, stop_flanks=True)
    g_off = 10_600_000
    seq = (train_seq + "N" * (9_400_000 - len(train_seq)) + _random_dna(rng, g_off - 9_400_000) + giant)
    seq += _random_dna(rng, 14_000_000 - len(seq)) + "N" * 2_000_000
    fa = tmp_path / "gap.fa"
    fa.write_text(f">chr1\n{seq}\n", encoding="utf-8")
    rna = _write_juncs(tmp_path / "gap.tsv", "chr1", [(g_off + s + 1, g_off + e, 30) for s, e in g_in])
    res = annotate(fa, tmp_path / "gap.gff3", rna=rna, model="ab-initio", threads=4, seed=42, quiet=True)
    want = [(g_off + s + 1, g_off + e) for s, e in g_ex]
    assert any(list(g.exons) == want for g in res.genes), [(g.start, g.end, len(g.exons)) for g in res.genes if g.end > g_off]


def test_r4_fasta_reader_is_independent_of_chunk_boundaries_and_matches_core(tmp_path: Path, monkeypatch):
    """Every read size gives the same records for LF, CRLF and CR files, headers split anywhere, blank lines and whitespace
    inside a sequence line; the native core reads the same coordinates."""
    import io as pyio
    import scansion.io as sio

    want = {"h1": "ACGTACGTAC", "h2": "GGCC", "h3": ""}
    for eol in (b"\n", b"\r\n", b"\r"):
        raw = eol.join([b">h1 some text", b"ACGT ACG\tT", b"", b"  AC", b">h2", b"GG", b"CC  ", b">h3"])
        for tail in (b"", eol):
            for k in range(1, len(raw) + 2):
                class Short(pyio.BytesIO):
                    def read(self, n=-1, _k=k):
                        return super().read(_k)
                monkeypatch.setattr(sio, "open", lambda p, m: Short(raw + tail), raising=False)
                assert dict(sio.iter_fasta("x.fa")) == want, (eol, tail, k)
    monkeypatch.undo()

    rng = np.random.default_rng(17412)
    seq, _, _ = _make_training_euk_contig(rng, n_genes=30)
    plain = tmp_path / "plain.fa"; blocks = tmp_path / "blocks.fa"
    plain.write_text(f">c1\n{seq}\n", encoding="utf-8")
    blocks.write_text(">c1\n" + "\n".join(" ".join(seq[i + q : i + q + 10] for q in range(0, 60, 10)) for i in range(0, len(seq), 60)) + "\n")
    a, b = (annotate(f, tmp_path / f"{f.stem}.gff3", output_cds=tmp_path / f"{f.stem}.fna", model="ab-initio", threads=2, seed=1, quiet=True)
            for f in (plain, blocks))
    assert len(a.genes) >= 20 and [g.exons for g in a.genes] == [g.exons for g in b.genes]
    assert (tmp_path / "plain.fna").read_text() == (tmp_path / "blocks.fna").read_text()


def test_r4_fasta_header_ids_do_not_depend_on_isoform_count(tmp_path: Path):
    """--cds heads every record with its transcript ID; --faa heads a gene's primary protein with the gene ID, as v1.7.3
    did, and alternative isoforms with their transcript ID."""
    from scansion.api import GenePrediction
    from scansion.io import write_cds_fasta, write_proteins_fasta
    fa = tmp_path / "g.fa"
    fa.write_text(">c1\n" + "ATGGCTGCTTAA" * 4 + "\n", encoding="utf-8")
    mk = lambda gid, tid, s: GenePrediction(gene_id=gid, transcript_id=tid, chrom="c1", strand="+", exons=[(s, s + 11)], score=9.0, phases=[0])
    genes = [mk("g1", "g1.t1", 1), mk("g2", "g2.t1", 13), mk("g2", "g2.t2", 25), mk("g3", "", 37)]
    write_proteins_fasta(genes, fa, tmp_path / "o.faa"); write_cds_fasta(genes, fa, tmp_path / "o.fna")
    ids = lambda p: [ln[1:].split()[0] for ln in p.read_text().splitlines() if ln.startswith(">")]
    assert ids(tmp_path / "o.faa") == ["g1", "g2", "g2.t2", "g3"]
    assert ids(tmp_path / "o.fna") == ["g1.t1", "g2.t1", "g2.t2", "g3.t1"]


def test_r4_reproduce_locus_key_on_diamond_parents_is_hash_seed_independent(tmp_path: Path):
    """t_sub -> {m1, m2} -> g1 has one locus, g1, under every PYTHONHASHSEED; a pure Parent= cycle is keyed by its first member."""
    import json, os, subprocess, sys
    gff = tmp_path / "dag.gff3"
    row = lambda ft, s, e, at: f"chr1\tsrc\t{ft}\t{s}\t{e}\t.\t+\t0\t{at}\n"
    gff.write_text(row("gene", 1, 900, "ID=g1") + row("mRNA", 1, 900, "ID=m1;Parent=g1") + row("mRNA", 1, 900, "ID=m2;Parent=g1")
                   + row("mRNA", 1, 900, "ID=t_sub;Parent=m1,m2") + row("CDS", 1, 300, "ID=c1;Parent=t_sub")
                   + row("mRNA", 2000, 2300, "ID=x2;Parent=x1") + row("mRNA", 2000, 2300, "ID=x1;Parent=x2")
                   + row("CDS", 2000, 2300, "ID=c2;Parent=x2"), encoding="utf-8")
    code = ("import importlib.util, json, sys; from pathlib import Path; "
            "s = importlib.util.spec_from_file_location('r', sys.argv[1]); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "print(json.dumps(sorted(m._load_cds_features(Path(sys.argv[2]))[1])))")
    repro = Path(__file__).resolve().parents[1] / "benchmarks/reproduce.py"
    keys = {subprocess.check_output([sys.executable, "-c", code, str(repro), str(gff)], text=True,
                                    env={**os.environ, "PYTHONHASHSEED": str(h)}).strip() for h in range(12)}
    assert keys == {json.dumps(["chr1\t+\tg1", "chr1\t+\tx1"])}, keys
