# SCANSION

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

SCANSION predicts protein-coding genes directly from a genome FASTA file, with no per-species retraining and zero tuning knobs.

The same command annotates bacteria, archaea, fungi, protists, plants, and animals. It detects whether a genome uses introns and which genetic code it translates (codes 1, 4, 6, or 11). Sequence alone is enough, and you can add RNA-seq splice junctions, proteins from related species, or single-cell expression files when you have them.

[![SCANSION benchmark results across 16 unseen genera, 27 genomes, and negative controls](https://raw.githubusercontent.com/openevidence/scansion/main/figures/scansion_benchmarks.png)](https://raw.githubusercontent.com/openevidence/scansion/main/figures/scansion_benchmarks.png)

## Headline Results

- **Leads on unseen eukaryotic genera:** In an independent blind test on 16 unseen genera (527 Mb across vertebrates, invertebrates, land plants, and fungi, zero genus overlap with the [429 RefSeq training genomes](https://github.com/openevidence/scansion/blob/main/benchmarks/training_genomes.tsv)), SCANSION on 8 CPU threads reaches 80.1% exon F1, 83.5% intron F1, and 49.6% complete-gene F1 (measured at v1.7.0 freeze; v2.1.0 evaluation pending). That leads Helixer on an H100 GPU by 6.1, 7.5, and 9.4 percentage points, and leads AUGUSTUS by more than 23 points. Nucleotide F1 is 88.9%, within uncertainty of Helixer at 87.9%.
- **Works across domains of life with low memory and zero ML runtime dependencies:** Across the 27-assembly open RefSeq and held-out panel (intact chromosomes, 10–50 kb fragmented assemblies, bacteria, archaea, protists, phages, and plasmids) on 8 CPU threads, SCANSION runs natively in C++20 SIMD with `numpy` as its only Python dependency, keeping median whole-tree memory at 1.19 GiB across the 27 assemblies (under 2 GiB on 25 of 27, 2.11 GiB on 152 Mb fragmented maize, and 3.52 GiB on 152 Mb intact maize chromosome 10; whole 3.09 Gb human GRCh38 uses ~4–8 GiB RAM plus temporary disk scratch in `--tmp-dir`).
- **Calibrated against random and repetitive DNA:** Spatial shuffled decoys set the score threshold for each genome automatically, yielding zero false genes across 500 kb to 160 Mb of standalone uniform, repeat-spiked, dinucleotide-matched, and trinucleotide-matched DNA (including 20 independent 20 Mb uniform random seeds and 160 Mb deserts appended or prepended to a real genome), zero false genes across all six degraded tandem-repeat controls (down from 3,667 previously), and zero calls across 800 dinucleotide shuffles of 40 small genomes.
- **Reproducible and tamper-evident:** Predictions stay identical across thread counts and when you reverse-complement or reorder contigs, and stricter false-discovery thresholds always return a strict subset of looser ones. Every GFF3 output carries Merkle checksums over both the genome sequence and all GFF3 feature columns that let you verify no coordinates, phases, scores, or attributes were altered.

## Installation

```bash
pip install scansion
```

Prebuilt wheels include the multi-core OpenMP C++20 engine and the bundled 2.67 MB INT8 neural network on Linux (`x86_64`) and macOS Apple Silicon (`arm64`) for Python 3.10+, with `numpy` as the only runtime dependency. Installing from source requires a C++20 compiler.

## Quick Start

### Command Line

```bash
# Annotate any genome on CPU (plain or .gz input/output; use -o - for stdout)
scansion predict genome.fa.gz -o genes.gff3.gz --faa proteins.faa.gz -t 8

# Add optional RNA-seq junctions (GTF, GFF3, or STAR SJ.out.tab) and related proteins (miniprot GFF3 or BLAST6 TSV)
scansion predict genome.fa --rna SJ.out.tab --proteins related.gff3 -o genes.gff3 -t 8

# Use the fast training-free statistical model alone
scansion predict genome.fa --model ab-initio -o genes.gff3 -t 8

# Verify that a GFF3 file (plain or .gz) still matches its genome FASTA
scansion verify-merkle genes.gff3.gz --fasta genome.fa.gz
```

### Python API

```python
import scansion

result = scansion.annotate("genome.fa", output_gff3="genes.gff3", threads=8)
print(len(result.genes), result.diagnostics.splicing_enabled)

# Attach single-cell expression counts from a .pbx file without altering gene calls
scansion.annotate_with_pbx("genes.gff3", "atlas.pbx", reference_gff="ref.gff.gz", output_gff3="genes_expr.gff3")

# Verify provenance headers
check = scansion.verify_provenance("genes.gff3", fasta_path="genome.fa")
assert check.ok
```

## How It Works

[![SCANSION five-step self-calibrating gene annotation pipeline](https://raw.githubusercontent.com/openevidence/scansion/main/figures/scansion_architecture.png)](https://raw.githubusercontent.com/openevidence/scansion/main/figures/scansion_architecture.png)

SCANSION fits local GC bins, coding statistics, repeat copy numbers, splicing support, and the genetic code directly from your input sequence. It then combines those genome-specific scores with one bundled 2.67 MB C++20 neural network (pretrained on [429 genus-disjoint NCBI RefSeq genomes](https://github.com/openevidence/scansion/blob/main/benchmarks/training_genomes.tsv)) whose weights on splice sites, start/stop codons, exons, and introns are fitted by two-fold spatial cross-validation on the target genome itself, falling back smoothly to the statistical model when the network is out of distribution. A sparse semi-Markov forward-backward decoder streams each chromosome end to end across 524-kb tiles with exact frontier state transfer, keeping genes and multi-megabase introns whole while spatial shuffled decoys calibrate the false-discovery threshold.

With `--rna`, a gene can carry alternative isoforms (`.t2`, `.t3`, ...) wherever splice junctions support them at the same false-discovery level (for unfiltered STAR `SJ.out.tab` tables, pre-filtering to junctions with at least ten uniquely mapped reads avoids seeding minor isoforms from alignment noise). Genes nested on the same strand inside introns longer than 10 kb are reported as genes of their own.

## Comparator Scope & Known Limits

- **Comparator scope:** Sequence-only benchmarks compare against permissive open-source tools run out of the box without per-species training: [Helixer](https://github.com/weberlab-hhu/Helixer) (release 0.3.8 on H100 GPU), [AUGUSTUS](https://github.com/Gaius-Augustus/Augustus), and Pyrodigal. [Tiberius](https://github.com/Gaius-Augustus/Tiberius) (Gabriel et al., *Bioinformatics* 2024), a strong GPU deep-learning ab-initio predictor particularly on mammalian genomes, is not yet included in the 16-genus table and is an important additional baseline. BRAKER3 / GeneMark-ETP is omitted from automated benchmarks because GeneMark requires a non-redistributable academic license key.
- **CPU vs GPU runtime:** On 8 CPU threads, SCANSION runs on standard CPU nodes without a GPU, whereas GPU-native predictors (Helixer, Tiberius) run faster when an H100/A100 GPU is available. On a 60-thread machine, human chromosome 19 takes about 4.4 minutes and maize chromosome 10 about 11.6 minutes, against 7.9 and 20.1 minutes on 8 threads. Peak memory grows with the thread count, to 3.0 and 4.6 GiB in those two runs.
- **Processed pseudogenes, retrotransposons, and uncomplemented reversed frames:** Standalone uniform, repeat-spiked, dinucleotide-matched, and trinucleotide-matched 160 Mb controls and all six degraded tandem-repeat files return zero false genes, while dedicated 5 Mb stress files of human chr19 processed pseudogenes (62 calls), RepeatMasker LTRs (119 calls), and uncomplemented reversed coding sequences (2,052 calls; total 15-file stress calls drop from 4,964 to 2,233) still produce predictions when unmasked. Supplying RepeatMasker/EDTA lowercase soft-masked FASTA suppresses transposon open reading frames cleanly.
- **Very small genomes and unsupported organelle codes:** Small viruses (5 to 16 kb) and reduced plastids can return zero genes when too short to fit genome-specific codon statistics and poorly matched to pretrained weights. Animal mitochondrial genetic codes (2, 5, 9, 13, 14) are rejected with an explicit error rather than mis-translated.
- **Repeated genes:** In coding-dense bacterial genomes, multi-copy gene families are retained; in repeat-rich eukaryotes with low coding density, unmasked identical copies are conservatively treated as mobile elements (budding yeast families with four or more identical copies remain mostly suppressed).
- **Single-cell expression ID mapping:** Predicted GFF3 genes use generated IDs (`scansion_g1`, ...). Pass `--gene-id-map <tsv>` or `--reference-gff <gff3.gz>` to `scansion predict` or `scansion annotate-pbx` to map onto symbol-keyed `.pbx` atlases.

## Reproducibility, Citation & License

Run the self-contained offline invariant & format verification suite (`python3 benchmarks/reproduce_public.py`) or reproduce the open NCBI RefSeq benchmark (`python3 benchmarks/reproduce.py --all --data-dir ./data`) from [benchmarks/reproduce_public.py](https://github.com/openevidence/scansion/blob/main/benchmarks/reproduce_public.py) and [benchmarks/reproduce.py](https://github.com/openevidence/scansion/blob/main/benchmarks/reproduce.py). The full 429-genome training accession list is published in [benchmarks/training_genomes.tsv](https://github.com/openevidence/scansion/blob/main/benchmarks/training_genomes.tsv). Full version history lives in [CHANGELOG.md](https://github.com/openevidence/scansion/blob/main/CHANGELOG.md) and [GitHub Releases](https://github.com/openevidence/scansion/releases).

If you use SCANSION in published work, please cite [CITATION.cff](https://github.com/openevidence/scansion/blob/main/CITATION.cff). Released under the [MIT License](https://github.com/openevidence/scansion/blob/main/LICENSE).

```bibtex
@software{tarashansky2026scansion,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {SCANSION: Zero-Retrain Eukaryotic and Prokaryotic Gene Prediction},
  year    = {2026},
  url     = {https://github.com/openevidence/scansion},
  note    = {Corresponding author: OpenEvidence}
}
```
