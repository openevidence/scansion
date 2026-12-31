"""Genomes on which v1.7.4 lost genes or mistranslated starts: small replicons, gene families in dense genomes, and
alternative start codons. NC_008608.1 (plasmid) and NC_086500.1 (mitochondrion) are unmodified NCBI RefSeq records."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

import scansion

DATA = Path(__file__).parent / "data"
SENSE = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if (a + b + c) not in ("TAA", "TAG", "TGA")]
AT3 = np.array([2.2 if c[2] in "AT" else 0.45 for c in SENSE])
AT3 = AT3 / AT3.sum()


def _dna(rng: np.random.Generator, n: int) -> str:
    return "".join(rng.choice(list("ACGT"), size=n))


def _orf(rng: np.random.Generator, n_codons: int, start: str = "ATG") -> str:
    return "AGGAGGAAATA" + start + "".join(SENSE[k] for k in rng.choice(len(SENSE), size=n_codons, p=AT3)) + "TAA"


def _specimen(tmp_path: Path, acc: str) -> Path:
    fa = tmp_path / f"{acc}.fna"
    fa.write_bytes(gzip.decompress((DATA / f"{acc}.fna.gz").read_bytes()))
    return fa


def test_alternative_starts_translate_to_met_under_auto_gcode(tmp_path: Path):
    """Without introns, --gcode auto reports Table 11, and GTG and TTG initiators become M in --faa."""
    rng = np.random.default_rng(17504)
    seq = _dna(rng, 400) + "".join(_orf(rng, 260, ("ATG", "GTG", "TTG")[i % 3]) + _dna(rng, 200) for i in range(60))
    fa = tmp_path / "g.fa"
    fa.write_text(f">c\n{seq}\n", encoding="utf-8")
    r = scansion.annotate(fa, tmp_path / "g.gff3", output_proteins=tmp_path / "g.faa", model="ab-initio", threads=2, quiet=True)
    assert not r.diagnostics.splicing_enabled and r.diagnostics.genetic_code == 11
    prots = ["".join(x.splitlines()[1:]) for x in (tmp_path / "g.faa").read_text(encoding="utf-8").split(">")[1:]]
    assert len(prots) >= 40 and all(p.startswith("M") for p in prots)


def test_gene_family_survives_in_dense_genome_and_repeat_null_holds_in_sparse_genome(tmp_path: Path):
    """Twelve identical genes among 120 others are a family and are called. The same reading frame, dispersed in the
    same twelve copies through a genome that is 97% non-coding, keeps the full repeat null and is not called."""
    rng = np.random.default_rng(17503)
    fam = _orf(rng, 140)
    for spacer, want in ((350, 12), (9_000, 0)):
        parts, ivs, pos = [], [], 0

        def put(s: str) -> None:
            nonlocal pos
            parts.append(s)
            pos += len(s)

        put(_dna(rng, 400))
        for i in range(132):
            if i % 11 == 5:
                ivs.append((pos + 11, pos + len(fam)))
                put(fam)
            else:
                put(_orf(rng, 280))
            put(_dna(rng, spacer))
        fa = tmp_path / f"s{spacer}.fa"
        fa.write_text(f">c\n{''.join(parts)}\n", encoding="utf-8")
        r = scansion.annotate(fa, tmp_path / f"s{spacer}.gff3", model="ab-initio", threads=2, quiet=True)
        hit = sum(any(g.strand == "+" and g.end == e for g in r.genes) for _, e in ivs)
        assert hit == want, (spacer, hit, len(r.genes))


def test_small_mitochondrion_detects_table_4(tmp_path: Path):
    """A 25 kb red-alga mitochondrion (24 annotated genes, UGA = Trp)."""
    r = scansion.annotate(_specimen(tmp_path, "NC_086500.1"), tmp_path / "m.gff3", threads=2, quiet=True)
    assert r.diagnostics.genetic_code == 4 and len(r.genes) >= 15, (r.diagnostics.genetic_code, len(r.genes))


def test_plasmid_is_annotated_on_its_own_and_its_shuffles_are_not(tmp_path: Path):
    """A 31 kb plasmid (32 annotated genes) has too few genes to calibrate the network, yet is annotated. Eight
    base-shuffled copies of it yield nothing."""
    fa = _specimen(tmp_path, "NC_008608.1")
    r = scansion.annotate(fa, tmp_path / "p.gff3", threads=2, quiet=True)
    assert len(r.genes) >= 24, len(r.genes)
    seq = "".join(fa.read_text(encoding="utf-8").splitlines()[1:])
    for k in range(8):
        s = tmp_path / f"s{k}.fa"
        s.write_text(">s\n" + "".join(np.random.default_rng(k).permutation(list(seq))) + "\n", encoding="utf-8")
        assert not scansion.annotate(s, tmp_path / f"s{k}.gff3", threads=2, quiet=True).genes, k
