# SCANSION

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

SCANSION predicts protein-coding genes directly from a genome FASTA file, with no species training and no tuning knobs.

The same command annotates bacteria, archaea, fungi, protists, plants, and animals. It detects whether a genome uses introns and which genetic code it translates (codes 1, 4, 6, or 11). Sequence alone is enough, and you can add RNA-seq splice junctions, proteins from other species, or single-cell expression files when you have them.

[![SCANSION benchmark results across 16 unseen genera, 27 genomes, and negative controls](figures/scansion_benchmarks.png)](figures/scansion_benchmarks.png)

## Headline Results

- **Leads on unseen eukaryotic genera:** In an independent blind test on 16 unseen genera (527 Mb across vertebrates, invertebrates, land plants, and fungi, run on the same bundled neural network shipped in v1.7.5), SCANSION on 8 CPU threads reaches 80.1% exon F1, 83.5% intron F1, and 49.6% complete-gene F1. That leads Helixer on an H100 GPU by 6.1, 7.5, and 9.4 percentage points, and leads AUGUSTUS by more than 23 points. Nucleotide F1 is 88.9%, within uncertainty of Helixer at 87.9%.
- **Works across domains of life:** Across 27 assemblies on 8 CPU threads, v1.7.5 averages 81.07% exon F1 and 62.82% complete-gene F1, with peak memory under 4.5 GiB. It handles fragmented assemblies, plasmids, phages, alternative genetic codes, and genomes with multi-copy gene families.
- **Calibrated against random DNA:** Shuffled decoys set the score threshold for each genome automatically, yielding zero false genes across 160 Mb of random, dinucleotide-matched, and trinucleotide-matched DNA, and zero calls on 25 copies of a dispersed transposon reading frame.
- **Reproducible and tamper-evident:** Predictions stay identical when you reverse-complement or reorder contigs, and stricter false-discovery thresholds always return a strict subset of looser ones. Every GFF3 output carries order-invariant Merkle checksums that let you verify that the genome and annotation still match.

## Installation

```bash
pip install scansion
```

Prebuilt wheels include the native C++20 core and the bundled universal neural network on Linux and macOS (Python 3.10+). Installing from source requires a C++20 compiler.

## Quick Start

### Command Line

```bash
# Annotate any genome on CPU (no species flags required)
scansion predict genome.fa -o genes.gff3 -t 8

# Add optional RNA-seq junctions (GTF, GFF3, or STAR SJ.out.tab) and related proteins
scansion predict genome.fa --rna SJ.out.tab --proteins related.gff3 -o genes.gff3 -t 8

# Use the fast training-free statistical model alone
scansion predict genome.fa --model ab-initio -o genes.gff3 -t 8

# Verify that a GFF3 file still matches its genome FASTA
scansion verify-merkle genes.gff3 --fasta genome.fa
```

### Python API

```python
import scansion

result = scansion.annotate("genome.fa", output_gff3="genes.gff3", threads=8)
print(len(result.genes), result.diagnostics.splicing_enabled)

# Attach single-cell expression counts from a .pbx file without altering gene calls
scansion.annotate_with_pbx("genes.gff3", "atlas.pbx", gene_id_map=id_to_symbol, output_gff3="genes_expr.gff3")

# Verify provenance headers
check = scansion.verify_provenance("genes.gff3", fasta_path="genome.fa")
assert check.ok
```

## How It Works

[![SCANSION five-step self-calibrating gene annotation pipeline](figures/scansion_architecture.png)](figures/scansion_architecture.png)

SCANSION fits local GC bins, coding statistics, repeat copy numbers, splicing support, and the genetic code directly from your input sequence. It then combines those genome-specific scores with one bundled neural network whose weight is fitted by two-fold cross-validation on the same genome, falling back automatically to the statistical model when the network does not help. A genome too small or too gene-poor for that fit uses the network as it is, and every call must still beat shuffled decoys. A sparse semi-Markov forward-backward decoder reads each chromosome end to end, so genes and introns of any length stay whole, and spatial shuffled-sequence decoys set the final false-discovery threshold.

With `--rna`, a gene can carry alternative isoforms (`.t2`, `.t3`, ...) wherever splice junctions support them at the same false-discovery level. Genes nested on the same strand inside introns longer than 10 kb are reported as genes of their own.

## Known Limits

- **Runtime on large eukaryotes:** On 8 CPU threads, SCANSION averages about 7 minutes per assembly on the 16-genus blind set, which is slower than Helixer on an H100 GPU (2.3 minutes) and AUGUSTUS on 16 CPU workers (3.7 minutes).
- **Hard repeat and pseudogene controls:** While random and Markov-matched DNA produces zero false genes, degraded tandem repeats, long terminal repeat retrotransposons, some human pseudogenes, and coding-dense genomes read backwards (which keep their three-base rhythm) can still trigger false calls.
- **Very small genomes:** On plasmids of 5 to 45 kb, most calls match annotated genes but many short genes are missed. Small viruses (5 to 16 kb) and reduced plastids often return no genes at all, usually because the neural network scores their real genes as non-coding and the sequence is too short to learn its own codon usage. Animal mitochondria return none, because they use genetic codes 2, 5, and 9, which are not supported.
- **Repeated genes:** In gene-dense genomes such as bacteria, identical gene families are reported, and so are transposase genes. In sparse genomes, repeats are treated as mobile elements, so identical gene families can be missed. Budding yeast families of four or more identical copies remain mostly suppressed.
- **Single-cell expression ID mapping:** Predicted GFF3 genes use generated IDs such as `scansion_g1`. Pass `--gene-id-map <tsv>` or `--reference-gff <gff3>` to `scansion annotate-pbx` (or `gene_id_map=` in Python) to map them onto symbol-keyed `.pbx` atlases.

## History, Citation & License

Reproduce invariants (`python3 benchmarks/reproduce.py --quick`) or the open RefSeq benchmark (`python3 benchmarks/reproduce.py --all --data-dir ./data`) from [benchmarks/reproduce.py](benchmarks/reproduce.py). Full release notes live in [CHANGELOG.md](CHANGELOG.md) and [GitHub Releases](https://github.com/openevidence/scansion/releases).

If you use SCANSION in published work, please cite [CITATION.cff](CITATION.cff). Released under the [MIT License](LICENSE).

```bibtex
@software{tarashansky2026scansion,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {SCANSION: Zero-Retrain Eukaryotic and Prokaryotic Gene Prediction},
  year    = {2026},
  url     = {https://github.com/openevidence/scansion},
  note    = {Corresponding author: OpenEvidence}
}
```
