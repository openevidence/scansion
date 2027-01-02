# Changelog

All notable changes and historical benchmark tables for SCANSION are documented in this file.

## 2.1.1 (2027-01-01)

Gene calls are identical to 2.1.0. This release changes only how work is spread over threads.

### Changed
- **Faster on many cores (`_core/engine.hpp`):** Chromosome strands of 24 Mb or more used to be decoded one at a time, and the base-resolution network never used more than 8 threads. Strands now run side by side, and the network uses up to 22 workers, as far as the thread count and the memory available allow. Output is the same at every setting. Mean of two runs per version on one machine:

| Genome, threads | Time, 2.1.0 | Time, 2.1.1 | Speed-up | Memory, 2.1.0 | Memory, 2.1.1 |
|---|---|---|---|---|---|
| Maize chr10, 60 | 1,268 s | 697 s | 1.82x | 5.89 GiB | 4.59 GiB |
| Human chr19, 60 | 490 s | 265 s | 1.85x | 4.27 GiB | 3.03 GiB |
| Fruit fly, 32 | 1,016 s | 484 s | 2.10x | 2.98 GiB | 3.01 GiB |
| Human chr19, 16 | 503 s | 431 s | 1.17x | 2.31 GiB | 2.49 GiB |
| *Xenopus* chr10, 16 | 474 s | 402 s | 1.18x | 2.16 GiB | 2.35 GiB |
| *F. graminearum*, 16 | 305 s | 298 s | 1.02x | 1.68 GiB | 1.89 GiB |

- **Less memory on large machines (`_core/physics.hpp`):** The C library kept up to 64 MB of freed memory for every thread. Above 8 threads, all threads now share 512 MB of it. This applies to Linux builds with glibc.
- **Default thread count:** Without `-t`, the network now follows OpenMP's default thread count. It used to start 8 threads on any machine.

### Known costs
- **Memory on 16 threads:** The wider network needs more workspaces, so peak memory rises by about 8% to 12%, as in the last three rows.
- **Little change on 8 threads:** Over the 27-genome benchmark, mean time goes from 305 to 297 s and median memory from 1.18 to 1.19 GiB. Long chromosomes run about 4% to 7% faster; most shorter genomes are within run-to-run noise.
- **Maize on 60 threads is still slower than in 1.7.5** (697 s against 367 s), whose decoder used more memory.

## 2.1.0 (2026-12-31)

### Added & Improved
- **Native C++20 SIMD neural inference (`scansion_v21.smod`, zero `onnxruntime` dependency):** Replaced external `onnxruntime` inference and multiple ONNX files with a single 2.67 MB INT8 native C++20 SIMD bundle (`SCOUT-12` coarse filter + 1-bp dilated ConvNeXt `Fine1bpNet` + translated-peptide `ProteinTranscriptNet`) supporting genetic codes 1, 4, 6, and 11 out of the box with `numpy` as the sole Python runtime dependency.
- **Cox alternating-renewal partial-intron boundary recovery (`_core/fb_mea.hpp`):** Models 5'- and 3'-intron-truncated genes at scaffold edges using the exact stationary intron time-share and mixture-exponential survival law of the genome's fitted intron-length distribution.
- **Two-fold cross-validated intronic-stop & conditional chimera barrier (`_core/engine.hpp`, `universal.py`):** Calibrates 3'-UTR vs intronic stop logits and a non-positive intergenic-intron barrier on spatial halves with held-out real-intron likelihood protection, suppressing multi-gene chimeric fusions without splitting long vertebrate introns.
- **Low-memory 524-kb zero-seam chromosome streaming & single-pass 8-scale register-fused IIR (`_core/fb_mea.hpp`, `_core/iir_field.hpp`, `universal.py`):** Cuts 27-genome like-for-like median whole-tree peak RAM from 2.54 GiB to 1.21 GiB (-52%; under 1.94 GiB on 25 of 27 assemblies, 2.18 GiB on 152-Mb fragmented maize, and 3.51 GiB vs 3.98 GiB max on 152-Mb maize chr10) while preserving exact chromosome-wide partition functions (`|logZ_fwd - logZ_bwd| < 1e-12`) across multi-megabase introns; serializing `>24-Mb` streamed chromosome strands bounds single-chromosome tile concurrency on 60-thread nodes (`zmays_chr10` 60-thread runtime `1,320 s` vs `367 s` in v1.7.5).
- **Horvitz-Thompson empirical-tail & phase-invariant 3-bp MI calibration (`_core/engine.hpp`, `universal.py`):** Extrapolates unsampled decoy stratum weights at the empirical Rényi upper-tail rate of shuffled decoys and separates coding from homogeneous repeat periodicity per segment, holding 0 false genes across 500-kb to 160-Mb standalone uniform (including 20 independent 20-Mb seeds), repeat-spiked, dinucleotide-matched (Markov-1), and trinucleotide-matched (Markov-2) DNA (alone, Markov-1 appended/prepended, or tandem-insert appended to *F. graminearum*), and 0 false genes across all 6 degraded tandem-repeat controls (3,667 -> 0; total 15-file stress calls 4,964 -> 2,233, with 62 on human chr19 pseudogenes, 119 on RepeatMasker LTRs, and 2,052 on uncomplemented reversed coding sequence).
- **Public reproducibility, macOS OpenMP wheels & CLI hardening (`setup.py`, `cli.py`, `api.py`, `io.py`, `provenance.py`, `pbx.py`, `benchmarks/`):** Added macOS Apple Silicon `libomp` multi-core compilation, genuine `.gz` compression on all output flags, `-o -` streaming to stdout, magic-byte gzip input detection across `predict`/`verify-merkle`/`annotate-pbx`, full 9-column GFF3 Merkle tamper detection (covering CDS phase, score, and attributes while preserving `##scansion-genetic-code`), crisp single-line CLI errors, `benchmarks/training_genomes.tsv` (all 429 RefSeq training accessions, excluding all held-out validation families), and offline `benchmarks/reproduce_public.py`.

## 1.7.5 (2026-12-31)

### Fixed
- **Small and gene-poor sequences no longer return zero genes (`_core/engine.hpp`, `universal.py`):** A sequence with too little codon bias to train on stopped before the neural network ran. The network now runs on it uncalibrated: site scores count in full, and body scores are divided by the network's own autocorrelation length. The genome's total score, less 1.5 times that of its shuffled controls, must reach the genome-wide bound before any gene is reported. Of 15 plasmids that returned nothing in v1.7.4, 14 now return genes, as do two red-alga mitochondria, 5 of 12 small viruses, and the first 15 Mb of orangutan chromosome 10 (0 to 187 genes, 95.9% of called bases annotated as coding).
- **Identical gene families in gene-dense genomes (`_core/engine.hpp`, `_core/coding.hpp`):** Repeats always counted as mobile elements. Their penalty is now scaled by the odds that a repeat is non-coding, (1 - d) / d for coding density d, capped at 1. Sparse genomes such as human and maize are unchanged. Genes with four or more identical copies found: *Phytoplasma luffae* 8 to 92 of 162, *Pseudonocardia* 0 to 24 of 24, *E. coli* O157:H7 32 to 58 of 70.
- **Start codons in `--faa` under `--gcode auto`:** Genomes without introns now report genetic code 11, so GTG and TTG starts are written as M. The codons read as amino acids and stops are the same as in code 1.
- **Genetic code 4 in small genomes:** The evidence needed to choose code 4 or 6 scales with genome length instead of a fixed 250 nats.

### Known costs
- **Decayed tandem repeats:** On three synthetic 500 kb arrays that already triggered false calls, these rise from 656 to 1,028. The other 12 repeat, pseudogene, and reversed-sequence controls are unchanged.
- **Scores against RefSeq:** Insertion-sequence genes that RefSeq joins across a frameshift are reported as two genes. Complete-gene F1 therefore falls from 85.25% to 84.34% on *Undibacterium*, while the share of coding bases found rises from 97.2% to 98.1%. On *Blastocystis* in default mode, exon F1 falls from 36.37% to 36.06% and complete-gene F1 from 12.67% to 12.38%; the cause is not traced.
- **Runtime:** Sequences without measurable codon bias now take a full network pass. A 160 Mb control that v1.7.4 dismissed in 13 seconds takes about 12 minutes on 8 threads.

## 1.7.4 (2026-12-31)

### Added
- **Seam-free decoding of whole chromosomes (`_core/fb_mea.hpp`, `_core/engine.hpp`, `_core/intron_dp.hpp`):** Chromosomes above about 5 Mb used to be decoded in overlapping 4 Mb windows, which truncated genes longer than the overlap, and introns above 1 Mb were never considered. The forward and backward recursions now carry their state across tile boundaries, so partition function, posteriors, genes and scores equal an uncut decode to 1e-6 nats for a splice site, start or stop at any offset from a boundary, including chromosomes with megabase assembly gaps. There is no intron length cap: candidate introns are found by a lossless max-tree search.
- **Alternative isoforms from RNA junctions (`_core/fb_mea.hpp`, `_core/engine.hpp`, `_core/main.cpp`, `api.py`, `io.py`):** With `--rna`, a locus can report `.t2`, `.t3`, ... beside its primary transcript, including mutually exclusive exons that need two alternative junctions at once. An isoform differs from `.t1` only where reads support it. It must pass the decoy threshold as a complete transcript, and its weakest alternative junction must pass an e-value test (e-BH) at the same `--fdr`. GFF3, GTF, `--faa`, `--cds` and Merkle checksums cover every isoform.
- **Genes nested in long introns (`_core/engine.hpp`):** Introns above 10 kb of called genes are decoded once more on their own. A same-strand gene found inside must pass the same decoy threshold, must not overlap any host isoform, and must not be joined to the host by an RNA junction.

### Changed
- **Runtime and memory:** Decoder memory is bounded by the number of threads, not by chromosome length. The recursions now run in order along each chromosome, so on 60 threads the 152 Mb maize chromosome 10 takes about 10% longer than in v1.7.3. On 8 threads, average runtime over the 27-genome benchmark is no higher.
- **FASTA whitespace (`io.py`, `_core/main.cpp`):** Spaces and tabs inside sequence lines are ignored by the core and the Python writers alike. Reading is linear in file size for sequences on one unwrapped line and independent of buffer boundaries.
- **`--faa` header IDs:** A gene's primary protein keeps the gene ID, as before; alternative isoforms use their transcript ID. `--cds` headers always use transcript IDs, as before.

### Fixed
- **Errors while reading network score tracks** inside a parallel decode are reported instead of terminating the process.
- **`benchmarks/reproduce.py` ([#21](https://github.com/openevidence/scansion/issues/21)):** `CDS` rows with several parents count for every parent, and the locus key no longer depends on parent order or on `PYTHONHASHSEED`.
- **`.pbx` reader:** Overlapping shards whose total compressed size exceeds the file are rejected before allocation.

## 1.7.3 — 2026-12-29

### Workflow Compliance, Soft-Masking, High-Core Scaling & Streaming I/O
- **GFF3 v1.26 compliance (`_core/main.cpp`):** Multi-exon `CDS` records of a transcript now share one identical `ID=<tid>.cds;Parent=<tid>` (keeping distinct `.exon1`, `.exon2`, ... IDs), `##sequence-region <seqid> 1 <len>` directives are emitted after `##gff-version 3`, and partial genes emit standard `partial=true` with strand-aware `start_range` / `end_range`.
- **GTF2.2 compliance (`io.py`, `api.py`):** `--gtf` now emits standard `gene`, `transcript`, `exon`, `CDS` (excluding the 3-bp terminal stop codon on complete 3' transcripts), `start_codon`, and `stop_codon` rows — including split start/stop codons across splice junctions on both strands — while preserving GFF3 column 8 `phase`.
- **Prokaryotic initiator Methionine (`io.py`):** `--faa` now translates complete 5' alternative start codons (`GTG`/`TTG` in Genetic Code 11; `GTG`/`TTG`/`TTA`/`CTG` in Genetic Code 4) as `M` while keeping internal codons and 5'-partial genes unchanged.
- **RepeatMasker / EDTA soft-masking (`_core/dna.hpp`, `main.cpp`, `engine.hpp`):** Lowercase `acgt` bases are preserved in a compact 1-bit/bp bitmask at ingest and integrated canonically into the unified 1-byte dispersed-repeat code using exact reverse-complement-symmetric local 65-bp dinucleotide entropy ($h_2$) and 301-bp ORF-scale soft-mask density (coupled `(h2, cf)` selection against de novo $k$-mer repeat scores), suppressing soft-masked transposon ORFs while preserving short low-complexity coding tracts and keeping all-uppercase / all-lowercase FASTAs byte-identical.
- **64–128 core scaling (`universal.py`, `_core/engine.hpp`, `_core/physics.hpp`):** Removed the 16-worker cap and 64-tile synchronization barrier in `universal` mode in favor of a continuous bounded sliding window, and added deterministic intra-contig OpenMP chunking across Stage-0 scanning, repeat-code construction, and base-site extraction (`1t == 16t == 60t`).
- **Zero `/tmp` blowout & streaming FASTA export (`api.py`, `io.py`, `cli.py`, `universal.py`):** Added `--tmp-dir`, `--cds` (spliced nucleotide CDS FASTA), and live stderr progress (`--quiet` to silence). Protein (`--faa`) and CDS (`--cds`) writers now stream input FASTA one contig at a time instead of loading the entire genome into Python memory.
- **`.pbx` hardening & CLI mapping (`_pbx.py`, `pbx.py`, `cli.py`):** Added RFC 1951 (1,032x) and shard-metadata pre-allocation bounds checks before `np.empty`, `--gene-id-map` and `--reference-gff` overlap mapping on `scansion annotate-pbx`, a clear stderr warning when zero genes match, and full stripping of stale `pbx_*` attributes from unmatched genes when re-annotating with a second `.pbx` atlas.

## 1.7.2 (2026-12-28)

### Added
- Zero-dependency `.pbx` (PBX1 v1) single-cell expression ingestion (`scansion.load_pbx_expression`, `scansion.annotate_with_pbx`, optional `pbx=` argument on `annotate()` / `predict_genes()`, `--pbx` on `scansion predict`, and standalone `scansion annotate-pbx`) using only `numpy` and Python's standard library.
- Contig-order-invariant Merkle provenance headers (`##scansion-fasta-merkle`, `##scansion-annotation-merkle`, `##scansion-provenance-root`, `##scansion-model-sha256`) on written GFF3 outputs with `< 5 ms` annotation-only / small-FASTA verification via `scansion.verify_provenance()` and `scansion verify-merkle`.

### Changed
- Replaced uniform post-threshold neural repeat clamping with 1-byte packed 4-bit normalized dinucleotide entropy ($h_2$) and 3-bit continuous logarithmic copy-number excess ($\min(1, \log(\mathrm{cnt}/\mathrm{thr})/\log 3.5)$), restoring 4–15-copy paralog, plasmid, and prophage recall (*B. burgdorferi* `82.41 -> 86.46`, *E. faecium* `89.47 -> 90.66`, *E. coli* O157:H7 `87.16 -> 88.08`, *D. discoideum* `59.05 -> 60.70`) while maintaining `0 / 25` calls on 25-copy dispersed transposable-element ORFs, lifting 27-genome mean Exon / Gene F1 to `81.04 / 62.85` (`+0.08 / +0.11 pp`), and reducing peak whole-tree RSS from `4.69` to `4.54` GiB.
- Updated `scansion predict --fdr` help string to document that universal plan calibration uses fixed reference `0.05` so final predictions nest strictly across `--fdr` thresholds.

## v1.7.1 — 2026-12-28

### Fixed
- **Mid-intron scaffold N-gap invariance (`universal` mode):** Mask `seq >= 4` neural body/intron channels and gate neural boundary/body/intron fusion by local ACGT reliability `min(phi_1024, phi_8192)^2` with unscaled base restoration (`1/100 → 87/100` on *S. pombe* chr III 3 kb N-gap + 200x RNA-seq; `0/100 → 50/100` *de novo* at 1.5 kb).
- **Spatial Stage-3 target-decoy FDR & strict `--fdr` nesting:** Continuous density-stratified Horvitz-Thompson spatial Barber-Candès FDR bounded by `2 * total_acgt * exp(-sc)` with dimensionless probability sampling (`K <= 2`), fresh post-universal local density, and fixed-reference (`0.05`) plan calibration independent of user `--fdr`. Recovers uniformly spread sparse chromosomes (`0/65 → 65/65` on 55 Mb at `fdr=0.05`; `0/120 → 120/120` on 15 Mb at `fdr=0.01`; `0 → 685` *ab-initio* / `557` universal genes on *M. musculus* chr13 at `fdr=0.01`), eliminates universal `--fdr` nesting violations on *G. gallus* N50 and *P. aeruginosa*, and reduces 160-Mb M1 / M2 spike FPs from `4 / 8 → 0 / 0`.
- **Heteroscedastic multi-GC & small-contig statistical invariance:** Local-GC histogram repeat thresholds, ACGT-weighted 1D Ckmeans GC binning (within-bin excess SD `<= 0.042`), per-bin non-coding CGI fitting, per-bin tandem `p_match` (`0/300 → 300/300` on 90/10 AT/GC mixture), and Empirical-Bayes Dirichlet-Multinomial dicodon regularization (`0 → 91` *ab-initio* / `89` universal genes on RefSeq *S. cerevisiae* chr I).
- **Universal dispersed-repeat masking, calibration negative exclusion, RNA depth normalization & evidence I/O:** Enforce `dispersed_rep_mask` in universal decoding (`25/25 → 0/25` multi-copy TE ORFs), exclude both-strand CDS intervals from `base_body_cal.bin` negatives (`89.0% → 0.0%`), use depth-normalized Geometric-vs-Geometric RNA Bayes factors dropping `c <= 0` with non-finite guards, match tiled IIR CPU reference to `< 1e-9` in double precision, unpack `.gz` `--rna`/`--proteins` files and GFF3 percentage `Identity`, symmetrically apply 2-fold OOF joint site temperature scaling, forward `seed` through `predict_genes()` to `annotate()`, guard `#pragma omp` with `#ifdef _OPENMP`, and gracefully abstain on unsupported genetic codes (`GAA_div30`/`GAA_div50` crashes `2 → 0`).

### Verified Benchmark Summary (8-thread CPU, paired vs v1.7.0)
- **All 27 real genomes mean:** Exon F1 `81.02 → 80.96` (`-0.06 pp`), Gene F1 `62.72 → 62.74` (`+0.02 pp`); Blind Val-5 `79.64/46.39 → 79.77/46.69`; Frag-3 `73.57/40.71 → 73.47/40.78`; Peak tree RSS `4.53 → 4.69 GiB`; Mean 8t wall `246.5s → 266.3s` (`1.08x`).
- **Verification:** `19/19` pytest files passing (`133 passed, 1 skipped` without CUDA), `+OpenMP` & bare no-OpenMP `-Werror` clean, ASan/UBSan clean (`14/14` invariant tests), 5-class universal null suite clean.

## v1.7.0 (2026-12-23)

### Added
- **16.4-kb-context genetic-code-conditioned v2 universal backbone (`universal_v2_int8.onnx`, `universal_v2_gc4_int8.onnx`, `universal_v2_fp16.onnx`):** Trained on 445 distinct RefSeq genomes (426 prior packed train genomes + 15 chromosome-level RefSeq land plants + 4 genetic-code-6 genomes [2 previously genus-disjoint but unpacked in v1.6.0 plus 2 newly cleared], zero genus overlap with benchmarks) using genetic-code FiLM conditioning, standard cross-entropy, ORF-rich aged-TE plant intergenic negatives, and training-only reversed/mutated-tandem negatives. Genetic-code FiLM layers are algebraically folded directly into Conv1d weights for CPU (per-channel INT8 with FP32 output head, 2.31 MB each, 1.51x MACs/bp vs v1.6.0, overflow-safe on both AVX2 and AVX-512 VNNI CPUs), while `universal_v2_fp16.onnx` (4.64 MB) auto-enables on `CUDAExecutionProvider` (L4 GPU: human chr19 75.70 / 46.09 in 252.8 s, maize chr10 73.63 / 54.23 in 732.3 s, *E. coli* `1t == 8t` 0 diffs). Universal mode retains `supported_genetic_codes = [1, 4, 11]` so code-6 ciliates remain cleanly protected via `--model ab-initio`.
- **Zero-RAM N-gap-safe Intron-vs-IG gauge channel:** Adds a 7th neural output channel (`intron - intergenic` log-ratio) calibrated by 2-fold out-of-fold segment-level logistic regression with within-gene intron-vs-CDS specificity gating, `acgt`-masked slice summation (zero full-contig float64 prefix arrays), and exact forward-backward MEA integration (decoded gene scores subtract both exon and intron neural gauge terms). Unspliced genomes write 0 bytes of `net_ibody.bin`; N-gapped constant, CDS+intron-leak, and piecewise-constant noise tracks strictly abstain (`s_int = 0.0`, 0 differing genes).
- **Biological-exon `w_body` calibration & contiguous spatial-median OOF splitting:** Replaces fixed 60-bp window / 180-bp offset calibration with each EM gene's full longest stop-free exon paired with length-capped upstream intergenic spans (closing the 60-bp / 180-bp constant; **9** open constants remain after registering the preexisting 4.0-nat coding-evidence floor and the 3-codon minimum exon length in body calibration). Contiguous per-contig spatial-median OOF splitting (falling back to contig parity on 1-gene contigs) eliminates smooth AR(1) fold leakage (0/300 across 0, 500, and 5,000 bp) while preserving `w_body > 0` on single-chromosome terminal-N (chrY-like) and strictly 1-gene-per-contig assemblies.
- **All-N contig invariance (PR #14, @kvnloo), dynamic short-contig tiling, and GCC-12 portability:** Preserves PR #14 (@kvnloo, zero-ACGT contig canonical sorting), delivering **0 / 0** diffs on an added `+100 kb N` contig in both `ab-initio` and `universal` modes on *F. graminearum* N50 10 kb (was 83) and chicken N50 50 kb (was 14 ab-initio / 4 universal) with **0** `ab-initio` changes across all 30 genomes and 20 nulls/appends. Adds `#include <cstddef>` + `std::ptrdiff_t(dq_head)` in `fb_mea.hpp` for GCC-12 builds and dynamic short-contig tiling (`margin_len = 8,192`, `core_len = 49,152`, exact `RF/2 = 8,188`).
- **Permanent v1.7.0 invariant suite (`tests/test_v170_invariants.py`):** Adds 9 permanent tests covering N-gap constant, CDS+intron-leak, piecewise-constant, and 20-seed 5,000-bp smooth AR(1) abstention, real-ONNX and low-coding-decoy `--universal-hook == --universal-apply` parity, 0-byte unspliced `ibody`, added all-N contig and asymmetric chrY / strictly 1-gene-per-contig invariance, `1t == 4t == 8t` determinism, and C++ exact `|logZ_fwd - logZ_bwd| < 1e-5`, pure coding-score gauge invariance, and stop-codon gauge updates (121 passed, 1 skipped under bare `pytest tests/`).

### Benchmarks & Measured Trade-offs (v1.7.0 vs v1.6.0, code commit `d80c8c50`)
- **All 9/9 intact open eukaryotes improve (+1.15 exon / +2.84 gene F1):** Mean 78.69 / 55.17 to **79.84 / 58.01** (+4.30 / +8.69 over Helixer 0.3.8 75.54 / 49.32; poplar 81.41 / 62.22, maize 73.69 / 53.91 CPU / 73.63 / 54.23 L4 GPU, frog 88.56 / 58.84, bee 85.40 / 64.27, human 75.37 / 45.42 CPU / 75.70 / 46.09 L4 GPU).
- **Fragmented, validation, and microbial targets:** All 3 fragmented assemblies improve (maize N50 50 kb 67.82 / 43.72 to 72.20 / 48.75; *F. gram* N50 10 kb 66.20 / 46.39 to 66.81 / 47.24; chicken 81.30 / 24.21 to 81.69 / 26.13); 5 validation genomes average 79.64 / 46.39 (+0.86 / +3.30); *M. florum* 96.04 / 96.18 (+1.24), *M. pneumoniae* 84.82 (+4.42), phage T4 88.85 / 90.39 (+3.01), *S. acidocaldarius* 82.37 (+1.10), *S. cerevisiae* 88.55 / 89.81, *E. coli* 89.74 / 89.71.
- **Nulls, appended stability, and 5-seed determinism:** `fgram_with_null_spikes` drops 2 to **0**; standalone mutated tandem repeats and reversed DNA drop 50.5% auto (5,083 to **2,517**; L1, pseudogene, RepeatMasker, and dinuc nulls stay flat 125 to 124; `--gcode 1` 15-null sum 6,015 to 3,416): `CGGCAG_div30` 56 to **0**, `CAG_div50` 1,224 to **475**, `CGGCAG_div50` 1,229 to **739**, `reversed_5mb` 2,574 to **1,303**; appended 5 / 50 / 160 Mb host Jaccard improves to 0.969 / 0.929 / 0.900 (extra calls 0 / 1 / 4); 5-seed flips improve on both *E. coli* (0.00146 to **0.00000**, 0 / 4,119 genes) and *F. graminearum* (0.00778 to **0.00427**, −45%).
- **Measured trade-offs:** With the 1.51x-MACs/bp v2 backbone, same-container paired 16t CPU wall time is 1.15x–1.26x slower than v1.6.0 (*E. coli* 53.9 to 61.9 s, yeast 132.6 to 152.5 s, *A. gambiae* 2R paired 194.9 to 230.8 s [1.18x; unpaired single-run log 178.1 to 427.0 s], *F. gram* 251.3 to 290.7 s, human 334.7 to 402.9 s, 250-Mb chr1 1,163.2 to 1,464.8 s; 8t 1.16x–1.21x) and whole-tree peak RSS shifts −4.8% to +6.9% (*F. gram* −0.9%, human +4.4%, 250-Mb chr1 7.95 to 8.50 GB, 8t *F. gram* −4.8%, chicken +2.9%, poplar +3.8%). Open-suite nucleotide F1 dips on *H. sapiens* chr19 (88.90 to 88.10, −0.80), *A. mellifera* LG1 (96.55 to 96.22, −0.33), *G. gallus* chr10 (93.18 to 92.93, −0.25), and *X. tropicalis* chr10 (93.07 to 92.83, −0.24) while exon and gene F1 rise on all 9/9. Secondary accuracy/null trades: *T. gondii* 75.22 / 37.69 to 71.09 / 33.95 (Nt 92.04 to 90.57), `amr_plasmid` 81.43 / 81.72 to 80.43 / 80.71 (Nt 93.23 to 93.17), *L. major* 74.80 / 75.40 to 74.22 / 74.98, `petromyzon (held-out)` exon 78.47 to 78.04 and Nt 87.05 to 85.95 (gene +1.35 to 29.74), `rhizophagus (held-out)` Nt 79.62 to 79.58, chicken N50 Nt 91.99 to 91.40, *C. jejuni* 90.22 to 90.19, *P. aeruginosa* Nt 98.81 to 98.79, *S. acidocaldarius* Nt 98.74 to 98.72, forced `--gcode 1` `GAA_div30` 411 to 429 and `reversed_yeast` 2,114 to 2,440, `append_160mb` extra FPs 3 to 4, and `fgram` INT8-vs-FP32 Jaccard 0.9711 to 0.9664 (70.20/56.65 vs 70.16/56.58).

## v1.6.0 (2026-12-22)

### Added
- **BIC-gated convex body fusion (`coding.hpp`, `engine.hpp`, `universal.py`):** Blends ab-initio and neural coding log-likelihood ratios as `(1 - w_body) * base_llr + (w_body / tau_ar1) * net_llr`, where `w_body = dll_net / (dll_base + dll_net)` is the collinearity-free 2-fold out-of-fold marginal logistic likelihood share measured on stop-free 60-bp windows (`base_body_cal.bin`) once the BIC body gate passes. All 6 adversarial body stubs (constant-zero, white-noise, smooth AR(1), GC-only, sign-flipped, frame-rotated) abstain cleanly to `w_body = 0.0` (exact `ab-initio` parity).
- **Single-pass `--universal-hook` execution (`engine.hpp`, `main.cpp`, `universal.py`):** Streams canonicalized contigs and Stage-3 shuffled decoy slices (capped at 10 Mb ACGT) to ONNX inference in a single core invocation without re-running Stages 0–2, over a single child process with clean `SIGTERM`/`SIGKILL` termination on Ctrl-C or Python exception. Paired 16-thread speedups: 1.05x (*E. coli*), 1.20x (*S. cerevisiae*), 1.60x (*F. graminearum*), 1.75x (*H. sapiens* chr19: 594.2 to 339.9 s), and 1.25x (250-Mb chr1: 1,505.0 to 1,205.9 s; 8-thread paired: 1.29x–1.57x). Large-genome whole-tree peak RSS is approximately unchanged within run-to-run spread (medians −2.3% to −5.8%; per-pair −13.7% to +14.2% on *F. graminearum* and −6.5% to +3.1% on human chr19; single paired 250-Mb chr1 8.79 to 8.28 GiB; 8t −7.0% to +3.2%), while small-genome whole-tree RSS rises (+30.4% *E. coli*, +13.2% *S. cerevisiae*).
- **ACGT-budgeted stratified EM (`EM_TARGET_BP = 64 Mb`):** Replaces `EM_TARGET_TILES = 32` with 64 Mb ACGT-stratified sampling across evenly spaced `(+/-)` pairs, restoring fragmented maize `zmays_chr10_152mb_n50_50kb` from 0.00 / 0.00 to 67.82 / 43.72 (`universal`) and 37.83 / 13.05 (`ab-initio`). Eight open constant cliffs remain (`EM_TARGET_BP = 64 Mb` updates Row 4 and the 60-bp calibration window plus 180-bp upstream offset are added; `MAX_DECOY_BP = 10 Mb` stays <= 0.08 pp on the 9-genome `ab-initio` mean, up to 0.27 exon / 0.42 gene F1 on individual genomes such as frog, honeybee, and mosquito).
- **All-`N` contig sampling-grid invariance (`engine.hpp`):** Counts only valid ACGT bases in physics/boundary/EM background samplers and enforces coprime-to-3 stride on WAM/calibration grids, giving 0 differing genes under +100 kb `N` on tested intact genomes (*S. cerevisiae*, *E. coli*, `CAG_div30`, phage T4, *M. florum*) and under +1 `N` everywhere tested, while cutting fragmented +100 kb `N` diffs sharply (*F. graminearum* N50 10 kb: 1,513 to 83; chicken N50 50 kb: 405 to 14 `ab-initio`; 4 `universal`).
- **Strict `--gcode` validation (`api.py`, `cli.py`):** Accepts `auto` (case-insensitive) and core tables 1, 4, 6, and 11; rejects malformed strings (`abc`, `6.0`, `99`) and unsupported table `12` loudly with exit 2 and no output file.
- **Permanent regression tests (`tests/test_v160_invariants.py`):** Self-contained suite (runs under both bare `pytest tests` and `python3 -m pytest`, 110 passed, 1 skipped) verifying +1 `N` / +100 kb `N` invariance, `--gcode` validation (including `12`), all 6 adversarial body stubs, default universal with RNA GTF + spliced protein GFF3 evidence, `--universal-hook` vs `--universal-plan`/`--universal-apply` byte-for-byte parity (including `termination_reason == "no_raw_genes"` on empty APPLY), 0 orphaned child processes on `KeyboardInterrupt`, and 1-based evidence coordinates verified to boost target gene scores.

### Changed
- **Independent unseen-genus evaluations (16 genomes, 526.9 Mb, 64,326 loci, 0 overlap):** Sweeps v1.5.0 16/0/0 on Exon F1 (+2.48 pp to **78.98%**), Intron F1 (+1.99 pp to **82.72%**), Complete Gene F1 (+5.35 pp to **46.44%**), and same-container 8t CPU wall time (**1.57x faster**, 562.4 to 358.5 s; whole-tree RSS 3.59 to 3.51 GiB, per-proc 2.72 to 2.69 GiB). Beats H100 Helixer 0.3.8 on **5/5** accuracy metrics (4/5 95% CI > 0: Exon +5.00 [+1.80, +8.78], Intron +6.77 [+3.04, +11.34], Gene +6.25 [+0.43, +11.77], CDS Ov50 +2.60 [+0.73, +4.44]; Nt +0.44 [−1.38, +2.24]), winning 16/20 per-clade metrics (5/5 vertebrates, 5/5 invertebrates, 5/5 fungi, land-plant Intron +0.37 while still trailing Helixer on CDS Ov50 −0.71, Exon −1.65, Nt −3.73, and Gene −7.03 after +5.82/+11.07 exon/gene gains over v1.5.0). Passes all 25 held-out null runs with **0** false genes across all 11/11 Markov-1 runs (including 10 Mb and 160 Mb embedded spikes; real-contig turnover 4.8%–18.3%) and **0** invariance/repeat flips.
- **9-genome open eukaryotic mean:** 76.15 / 49.43 (v1.5.0) to **78.69 / 55.17** (+2.54 exon / +5.74 gene F1; all 9/9 improved; +3.15 / +5.85 over Helixer 0.3.8; open-vs-blind generalization gap |z| <= 0.31).
- **Held-out validation and non-eukaryote gains:** All 5 held-out eukaryotic validation genomes improve (+1.7 to +7.5 pp exon / +1.5 to +12.0 pp gene); *S. cerevisiae* 86.39 / 87.93 to 88.00 / 89.34; *E. coli* 88.22 to 89.13; *M. pneumoniae* (code 4) 75.11 to 80.40; phage T4 85.61 to 85.88; *T. gondii* 73.68 / 34.67 to 75.22 / 37.69; *L. major* 72.84 to 74.80.
- **Appended background stability:** 5 / 50 / 160 Mb Markov-1 extra calls drop 2 / 13 / 30 to 0 / 1 / 3 (host Jaccard 0.958 / 0.899 / 0.863).
- **Trade-offs (all reported openly):** Under convex `l_cds = w_body / tau_ar1`, low neural agreement on reversed-DNA EM pseudo-genes (`w_body = 0.076`) smoothly falls back toward `ab-initio`, raising `reversed_5mb` 448 to 2,574 (vs `ab-initio` 3,213) and `reversed_yeast --gcode 1` 1,344 to 2,114 (auto refused: 0; 15 standalone open nulls excl. `reversed_yeast`: 2,974 to 5,208 auto, 3,718 to 6,015 `--gcode 1`). Additional trades occur on `CGGCAG_div50` (929 to 1,229), `CAG_div50` (1,190 to 1,224), `GAA_div30/50 --gcode 1` (381/363 to 411/396), `hg38_pseudogenes` (55 to 56), `fgram_with_null_spikes` (1 to 2, both `SPIKE_CGGCAG_div30_500kb`; 0 on the other 5 spikes), 5-seed flip share (*E. coli* 0.00048 to 0.00146, *F. graminearum* 0.00143 to 0.00778), *S. acidocaldarius* (81.95 to 81.27), *M. florum* (95.12 to 94.80), small-genome whole-tree peak RSS (*E. coli* +30.4%, *S. cerevisiae* +13.2%), small shifts on `ab-initio` 9-genome mean (59.46 / 28.40 to 59.18 / 28.33; *P. tetraurelia* 70.98 / 46.83 to 70.81 / 46.62), and `ab-initio` nulls/appends (15 standalone nulls drop 7,118 to 6,594 overall while `reversed_5mb` rises 3,045 to 3,213 and `append_5/50mb` rise 51/337 to 67/367, `host_J` 0.850/0.743 to 0.847/0.733). On held-out specificity gains are paired with lower overall sensitivity on Nt Sn (−1.20 pp, 91.41 to 90.21%) and CDS Ov50 Sn (−2.57 pp, 90.05 to 87.48%), and small fungal-clade F1 dips vs v1.5.0 (Nt F1 −0.21 pp, CDS Ov50 F1 −0.43 pp). Default nucleotide F1 dips up to −0.97 pp on a subset of secondary open targets (e.g., *M. pneumoniae*, phage T4, *Rhizophagus*), and unpaired single-run chicken/poplar 16t wall times show host variance (paired 8t runs speed up 1.29x–1.46x). Five-seed vertebrate gene-structure flip share remains ~26%–30% (chicken chr10 30.0% vs 30.4% in v1.5.0; exon F1 spread 84.9–85.3).

## v1.5.0 (2026-12-21)

### Added
- **Universal neural model as default (`pip install scansion`):** Makes the SHA-256-verified 1.54 MB quantized INT8 ONNX model (`src/scansion/models/universal_v1_int8.onnx`, trained on 426 RefSeq genomes with 16 validation genomes across 13 families held out strictly disjoint) the default `model="universal"` path with `onnxruntime>=1.16` as a core dependency (keeping `[universal]` extra for backwards compatibility). Pass `--model ab-initio` as a temporary training-free fallback for genetic code 6 ciliates or fast zero-neural runs (sequence-only runs remain byte-identical to v1.4.5).
- **Model-declared genetic-code domain (`supported_genetic_codes: [1, 4, 11, 12]`):** Refuses genetic code 6 loudly (`ValueError` / CLI exit 2, writing no output GFF3 file — including on 0-coding-signal inputs when `--gcode 6` is requested) with an actionable `--model ab-initio` message because 0 Table-6 genomes were in training (verified on *P. tetraurelia* `ab-initio` 70.98 / 46.83 and *T. thermophila* `ab-initio` 74.49 / 47.70).
- **Self-calibrated out-of-fold fusion (`src/scansion/universal.py`):** Fits 2-fold out-of-fold BIC-gated blending weights separately for donors (`w_donor`), acceptors (`w_acceptor`), same-ORF starts (`w_start`), and frame-specific CDS body log-odds (`log(P(f_k)/(P(IG)+P(Intron)))`), so constant, white-noise, smooth AR(1), sign-flipped, and frame-rotated body tracks abstain cleanly to exact `ab-initio` output. Estimates `1 / tau_ar1` over both `+` and `-` strands of merged EM gene intervals via exact 1-pass streaming float64 sufficient statistics (abstaining if `< 512` pairs or zero variance) and records calibration fields on `AnnotationResult.universal_diagnostics` and CLI `--diag-json`.
- **Streaming low-memory I/O & OpenMP error handling:** Uses lazy raw-bytes FASTA streaming (matching `scansion-core` for `U`/`u` encoding, bare `>`, whitespace headers, headerless sequences, CR/LF endings, and 1-to-1 non-ASCII-to-`N` mapping), 64-kb tile-parallel ONNX execution (`intra_op=1`, exact `1t == Nt` determinism), 4-MiB tiled base-site dumping, POSIX `pread` (`EINTR` retry, `_WIN32` mutex + `_fseeki64` shim), temp-staged GFF3/diagnostic output published only on success, and OpenMP `try/catch` propagation so truncated or missing tracks fail cleanly (exit 1).
- **Permanent regression & adversarial test suite (`tests/test_v150_universal.py`):** Covers default `universal` execution, zero `onnxruntime` import in `--model ab-initio`, loud refusal (with no output GFF3 written) when `onnxruntime` is missing or genetic code 6 is detected/requested (including on 0-coding-signal input), SHA-256 tamper rejection, streaming lag-3 parity, undefined-`tau` abstention, `T -> U` and FASTA edge-case parity, multi-threaded missing-track clean exit 1, exact `1t == 2t` and RC/order symmetry (`symdiff = 0`), and clean abstention on spliced constant-zero, white-noise, and smooth AR(1) tracks (`104 passed, 1 skipped`).

### Fixed
- **Locus-scoped GTF/GFF3 evidence grouping (PR #10, thanks `@kvnloo`):** Scoped transcript and CDS grouping by contig and strand and matched exact attribute keys (`tests/test_evidence_locus_and_attrs.py`).

### Benchmarks & Known Caveats (`45c7186b`/`ec17067a`, whole-GRCh38 run on `34ed8b5c`)
- **Independent unseen-genus evaluations (16 genomes, 526.9 Mb, 64,326 RefSeq loci, 0 overlap):** Sweeps v1.4.5 16/0/0 on all 5 accuracy metrics (Nt 75.97 to 86.83%, Exon 59.62 to 76.50%, Intron 65.51 to 80.74%, Gene 21.77 to 41.08%, CDS Ov50 70.86 to 84.41%; 0 code-6 refusals, 0 internal stops across 66,420 genes) and beats H100-GPU Helixer 0.3.8 on 4 of 5 accuracy metrics on 8 CPU threads (Intron +4.78 pp, 95% CI +0.57 to +9.77; Exon +2.52 pp; Gene +0.89 pp; CDS Ov50 +0.48 pp; Nt −1.04 pp) at 2.69 GiB peak RSS (vs 6.47 GiB Helixer, 16/0/0; 620.3 s CPU-8 vs 51.6 s v1.4.5 / 137.2 s Helixer H100 / 220.4 s AUGUSTUS 16w). Wins 4/5 vertebrate, 5/5 invertebrate (+10.1 exon / +11.4 gene), and 5/5 fungal metrics (+5.2 exon / +6.2 gene); land plants gain +18.3 to +27.2 pp over v1.4.5 while trailing Helixer (−7.5 exon / −18.1 gene). held-out shuffle/RC/repeat/standalone Markov-1 nulls call 0 FPs; embedded spikes drop 34 to 1 (10 Mb) and 144 to 2 (160 Mb; real-contig exact-CDS turnover 5.2%–25.2%).
- **Open eukaryotic 9-genome development mean (`45c7186b`):** 59.46 / 28.40 (`ab-initio`) to **76.15 / 49.43** (`universal`, +16.69 / +21.03 pp; 5/9 wins exon and 4/9 wins gene vs Helixer 0.3.8 at 75.54 / 49.32; 8 non-maize mean 77.94 / 51.07 vs 75.79 / 48.71). All 5 held-out validation genomes improve (`petromyzon (held-out)` 45.15/2.75 to 75.72/20.28, `peromyscus (held-out)` 64.78/8.92 to 83.79/32.33, `vanessa (held-out)` 59.52/24.62 to 77.98/39.84, `selaginella (held-out)` 67.84/30.98 to 75.95/45.96, `rhizophagus (held-out)` 58.06/34.61 to 62.79/40.62); *S. cerevisiae* 81.06/83.75 to 86.39/87.93.
- **Open nulls, append stability, and scale:** Standalone open-pack nulls drop 58.2% auto (7,118 to 2,974, counting 2 refused code-6 nulls emitting 0 output) and 47.8% (to 3,718) running every null via `--gcode 1` (reversed yeast 13,007 to refused / 1,344 under `--gcode 1`; *F. graminearum* spike-ins 31 to 1; `CAG_div30` 22 to 24; `GAA_div30` under `--gcode 1` 152 to 381). Appended 5 / 50 / 160 Mb host-gene Jaccard rises 0.850 / 0.743 / 0.658 to 0.959 / 0.889 / 0.844 (extra false genes 51 / 337 / 538 to 2 / 13 / 30). 250-Mb GRCh38 chr1 peak RSS is 7.34 GiB (16t vs 6.78 GiB `ab-initio` on `45c7186b`); whole 3.09 Gb GRCh38.p14 (measured on pre-split commit `34ed8b5c`, pooled splice weight, identical streaming I/O) calls 19,228 genes in 114.2 min on 32 CPU threads (7.24 GiB Python / 19.65 GiB peak RSS).
- **Trade-offs & remaining thresholds:** Symmetric Stage-3 shuffled decoys drop ~140x, making the fixed 2.5-nat floor (`coding_nats >= 4.0`) operative on 18/27 real open targets. Universal mode runs ~8.9x slower than `ab-initio` on 16 CPU threads (up to 18.8x on *T. gondii*), uses ~10 B/bp `$TMPDIR` scratch (up to ~21–23 B/bp on < 10 Mb genomes), and dips on Table-4 *M. florum* (95.82/95.96 to 95.12/95.25), Table-4 *M. pneumoniae* (77.06 to 75.11), phage T4 (86.51/87.97 to 85.61/87.07), `CAG_div30` (22 to 24), and `GAA_div30` under `--gcode 1` (152 to 381). **7** open fixed threshold remain (5 from 1.4.x + `EM_TARGET_TILES = 32` + `2.5`-nat score floor in `engine.hpp`).

## v1.4.5 (2026-12-20)

### Fixed
- **Exact whole-assembly reverse-complement and contig-order invariance (1.0000 Jaccard, 0 differing genes):**
  - *Layer 1 (algorithmic symmetry refinements):* `physics.hpp::assign_global_gc_bins()` samples GC windows on a centered stride (symmetric to within 1 bp under floor division); `engine.hpp::build_all_tasks()` and `build_probe_folds()` partition contigs into equal-width tiles/slices (within 1 bp); stratified EM uses exact mirror-midpoint tile indexing `((2 * k + 1) * n_pairs) / (2 * keep_pairs)`; and `resolve_antisense_shadows()` / `deduplicate_seam_overlaps()` use strict zero-tolerance total-order tie-breakers. Without canonicalization (Layer 1 alone), reverse-complement Jaccard moves from 0.2903 to 0.7504 on *Z. mays* chr10 (exon F1 38.99 vs 38.50) and 0.9210 to 0.9422 on *F. graminearum* (exon F1 64.67 vs 64.38), stays 0.9973 on *E. coli*, and decreases from 0.9935 to 0.9762 on *S. cerevisiae*.
  - *Layer 2 (exact input canonicalization):* `engine.hpp::run_scansion()` canonicalizes each contig to `min_lex(seq, revcomp(seq))` (swapping `ev_plus <-> ev_minus` in strand space for `--rna` 5-column 1-based junction TSV / STAR / GTF and `--proteins` BLAST6 / GFF3 tracks) and orders contigs by content (`length DESC, dual FNV-1a hash ASC, bytes ASC, name ASC`), restoring original coordinates and contig order before returning.
  - Across six whole genomes (*E. coli* K-12, *S. cerevisiae*, *F. graminearum*, *Z. mays* chr10, *U. maydis*, and *L. major*), both reverse-complement and contig-order exact-gene Jaccard reach 1.0000 (0 differing genes). Residual inner-step orientation sensitivity remains if a single terminal base edit flips a contig's canonical orientation (11 genes on *E. coli*, 94 on *S. cerevisiae*; ~5%–6% borderline calls on *F. graminearum* even without flipping); removing that inner-step residual is targeted for `v1.5.0`.
- **Memory & timing notes:** 5-run interleaved wall times improve on *E. coli* (4.83 to 4.13 s), *F. graminearum* (37.90 to 36.96 s, −505 MB peak RSS), and *Z. mays* chr10 (77.81 to 76.73 s); content-ordered decoding increases peak RSS on *S. cerevisiae* (1282.2 to 1595.1 MB, +24%) and single-run *L. major* (1512 to 1994 MB, +32%).
- **Permanent symmetry regression suite:** Added `tests/test_v145_symmetry.py` testing exact gene-set equality (zero tolerance) under reverse-complementation, contig reversal, mixed selective-RC plus permutation, a multi-slice heterogeneous-GC assembly that fails on v1.4.4 (43 differing genes, RC Jaccard 0.8562), active `--rna` 5-column 1-based junction TSV reverse-complementation, and active `--proteins` BLAST6 reverse-complementation (`93 passed, 1 skipped`).
- **Open fixed threshold count (`1.4.x` line):** 5 fixed heuristic thresholds remain (Stage-1 OOF splicing gate in `engine.hpp`, 3-state CGI/HGC HMM KL gate in `coding.hpp`, GC isochore bin step in `physics.hpp`, plus `SITE_BND_FLOOR = -3.0` and `POST_KEEP = 0.015` in `fb_mea.hpp`).

## v1.4.4 (2026-12-20)

### Bug Fix — Unread `N` Runs and Hard-Masked Assemblies
- **Exclude unread `N` runs from GC variance, probe/decoy slicing, and splice WAM training:** `assign_global_gc_bins()` weights GC windows by ACGT fraction (`n / w`, identically `1.0` on all `N`-free windows) and subtracts exact excess binomial sampling variance `g(1-g)*(1/n - 1/w)` on partially-`N` windows (zero on `N`-free windows, smooth and monotone with no two-tier cliff). Stage-1 `build_probe_folds()`, Stage-2 M-step decoy slicing, and stratified `em_bp_tot` budget strictly by ACGT base count instead of dropping slices above 50% `N`.
- **WAM-window `N`-free splice training (`splice_wams_clean` / `gene_intron_wams_clean`):** `fit_boundary_models_from_genes()`, Stage-1 `fit_fold_splice()`, and Stage-2 M-step intron-length fitting exclude candidate introns whose donor (`[-3..+6)`) or acceptor (`[-20..+3)`) WAM windows contain `N`, blocking exonic `N`-bridging pseudo-introns while preserving real introns that carry mid-intron masked repeats (hard-masked *H. sapiens* chr22 49.45/8.85 to 49.52/8.62; mid-intron 8-`N` *F. graminearum* 67.16/51.41 to 67.48/51.89).
- **Restores splicing on long-block hard-masked assemblies (caveat for dense short masks):** On hard-masked *Z. mays* chr10 (78.24% RepeatMasker `N`), splicing stays ON in both orientations and exon / gene F1 rises from 2.75 / 6.25 in v1.4.3 to **47.23 / 15.37** in v1.4.4 (+8.83 exon / +1.62 gene over unmasked 38.40 / 13.75). On densely WindowMasker hard-masked *F. graminearum* (7.02% total `N`, 108,185 short ~19 bp runs hitting 92% of genes), splicing stays ON (12.78 / 2.11 vs 0.61 / 1.16 in v1.4.3), but unmasked or soft-masked input remains strongly recommended because dense short `N` runs still split coding ORFs.
- **Measured v1.4.3 `N`-gap breakpoint:** On *F. graminearum* titrated with random `N` gaps, v1.4.3 flipped `splicing_enabled` OFF between 2% and 5% for short 25-bp `N` runs and whenever all 500-kb probe slices exceeded 50% `N`. v1.4.4 keeps splicing ON across 0.5%–5% 25-bp `N` gaps (OFF at 7.5%–10%) and 0.5%–55% 500-bp scaffold `N` gaps.
- **Exact `N`-free parity, optional `--seed`, and tests (`tests/test_v144_n_masking.py`):** SHA-256 bit-identical to v1.4.3 on `N`-free genomes (including fragmented 200-bp-contig assemblies), exact uppercase/lowercase/soft-masked invariance (Jaccard 1.0000), clean `short_input` (0 genes) on standalone all-`N` contigs, optional `--seed` flag on `scansion-core` (default 0 reproduces exact v1.4.3 decoy shuffle seeds; 5-seed call-flip share 0.12% on *E. coli* and 0.39% on *F. graminearum*), and 6 permanent regression tests (89 passed, 1 skipped).
- **Open constant cliffs remaining on the 1.4.x line:** 3 (`engine.hpp` Stage-1 OOF splicing gate, `coding.hpp` 3-state CGI/HGC HMM KL gate, and `physics.hpp` GC isochore bin step).

## v1.4.3 (2026-12-19)

- **Variance-matched Chernoff/KL tandem repeat threshold (`physics.hpp`):** Replaced the hand-anchored 0.58 Gaussian approximation and 0.94 upper clamp in `tandem_q_threshold()` with a bisected Chernoff/KL-divergence bound (`N_eff * D_KL(q || pm) = log(12 * 1e5)`, `q*(0.25) = 0.6757`, with a `0.99` numerical saturation guard). In paired 12-genome full-assembly benchmarks against v1.4.2, mean accuracy rises by +0.56 nt / +1.00 exon / +0.93 intron / +0.75 gene F1 (9/12 exon F1 and 10/12 gene F1 improved, including blind human chr21 +4.75 exon, blind *N. crassa* +3.04 exon / +3.81 gene, *S. cerevisiae* +1.75 exon / +3.33 intron / +1.35 gene, human chr22 +0.91 exon, *D. melanogaster* +0.89 exon, and blind *O. sativa* +0.75 exon / +1.50 gene; max exon dip -0.37 on *D. rerio*) while holding 0 false calls across standard, 24 Mb random, and non-coding / >=75%-identity tandem microsatellite nulls.
- **Diagnostics parity (PR #7):** Preserved `termination_reason` in Python `AnnotationDiagnostics` (default `"unknown"`) and CLI `--diag-json` output (thanks `@birnayt`).

## v1.4.2 (2026-12-19)

- Built `scansion-core` with `-fPIE -pie` (`ET_DYN`) on Linux so `auditwheel`/`patchelf` repair cannot produce a non-PIE `ET_EXEC` binary whose `PT_DYNAMIC` overlaps a read-only `PT_LOAD` page on glibc 2.39+ (fixing wheel `SIGSEGV` before `main()`; thanks @birnayt).
- Added `CIBW_TEST_COMMAND` in `.github/workflows/publish.yml` to verify `ET_DYN` (Linux) and clean `scansion-core --help` execution before uploading wheels to PyPI.

## v1.4.1 (2026-12-19)

- Made `BackgroundModel::fit_cgi` window tiling reverse-complement- and contig-order-invariant via regular per-contig stratified stepping (`k % stride == 0`) over symmetric window pairs, 5-word shifted `std::popcount`, and OpenMP chunked scanning (`0.78 s` at 16t vs `2.44 s` on 3.1 Gb GRCh38; *S. pombe* chr III RC Jaccard `93.45% -> 99.36%`; #2, @birnayt).

## v1.4.0 (2026-12-19)

### Core accuracy, null calibration, and speed

- **Final-pass exact Forward–Backward and joint-feature MEA decoding (`fb_mea.hpp`):** Replaces the final Viterbi pass with exact sparse-event Forward–Backward posterior decoding (`P(f) - 0.5`) over 2-state Erlang-2, geometric, and 10-term Gamma–Laplace sum-of-exponentials polymer intron kernels, probability-conservation pruning past `exon_def_flat_len()`, and an RNA-only competing non-coding track.
- **21 of 26 *ab initio* assemblies improved (median +0.82 pp, mean +3.39 pp exon F1):** Large gains on extreme-AT and ciliate genomes (*P. falciparum* 42.1 to 65.9 exon / 25.9 to 50.7 gene F1, *D. discoideum* 32.8 to 51.0 exon / 18.2 to 38.1 gene F1, *S. lemnae* 13.0 to 39.1 exon F1, *P. persalinus* 57.6 to 62.8 exon F1, *O. trifallax* 49.5 to 52.0 exon F1), *M. musculus* chr19 (48.1 to 51.6 exon F1), *A. thaliana* chr1+2 (75.6 to 77.8 exon / 49.9 to 52.6 gene F1), and *H. sapiens* chr22 (49.6 to 50.1 exon / 7.6 to 8.5 gene F1).
- **Zero false positives on 129 giant random-DNA controls and 54% fewer lncRNA upgrades:** Overlap-free deterministic 2-fold out-of-fold seed scoring in Stage 0 and EM eliminates the 3/86 giant-random (24–48 Mb) false positives from v1.3.0 (`0/24` standard nulls, `0/129` extended 2–48 Mb sweep). Human chr22 spliced lncRNA false upgrades drop from 26/963 (2.70%) to 12/963 (1.25%).
- **Repeat entropy clamping, boundary calibration, and faster GRCh38:** Adds composition-aware tandem EMA thresholds, packed 7-bit cluster-mean normalized dinucleotide entropy clamping (0 extra RAM), stationary tile-mean IIR initialization (mirrored in `cuda_accel.py`), exact Bayes log-odds calibration in `LogisticCalibrator`, nested Stage-1 OOF splicing selection, and same-scale FDR ranking. Full 3.1 Gb human GRCh38 runs 1.29x faster (345.0 s vs 446.2 s, 16 threads) at 14.55 GiB peak RSS.

### Community contributions and diagnostics

- Added `termination_reason` to the diagnostic JSON output (following feedback from `@Ruheng-W` on issue #1) and matching `exon` rows alongside `CDS` rows in `write_gff3()`.
- Merged community I/O and format-contract improvements from `@birnayt`:
  - Case-insensitive `.gtf`/`.gff`/`.gff3` extension handling and CRLF stripping in RNA and protein evidence loaders (PR #4).
  - Python `scansion.io` FASTA naming, duplicate-header, empty/headerless contig, and U/IUPAC translation parity with `scansion-core` (PR #3).
  - Case-insensitive `.gz` FASTA handling in `scansion.annotate()` and ASCII sequence-line whitespace trimming parity between C++ and Python (PR #5).
  - 64 KiB chunked binary FASTA reader splitting on LF, CRLF, or lone CR in `scansion-core` for full universal-newline parity with Python (PR #6).

## v1.3.0 (2026-12-17)

- Improved 31 of 34 *ab initio* metrics over v1.2.0: all 14 standard eukaryotic assemblies + whole *A. thaliana* (`35.3 -> 51.2` gene F1), all 7/7 prokaryotes (`70.3–91.2` gene F1), all 4/4 bacterial+plasmid genomes (`+6.9` to `+13.9 pp` plasmid CDS), and *O. trifallax* (`9.1 -> 49.5` exon / `0.0 -> 60.2` intron F1).
- Strand-symmetric 5th-order interpolated Markov null, bidirectional 3-state non-coding HMM (`IG/HGC/CGI`), and 2-component 5th-order dicodon coding mixture.
- Exact stop-bounded semi-Markov active exon-start DP (removing `score_micro_exon`), factored Plackett–Luce `StartChoiceModel`, weighted clamp-consistent Kraft partition bisection, and size-independent `sample_blocks_proportional`.
- `write_gtf()` now emits matching `exon` rows before every `CDS` row for downstream mapper/assembler interoperability (`VERNIER`, `WEFT`).
- Full 3.1 Gb GRCh38 (16t): `14.20 GB` RAM, `8.2 min`, `14,822` genes. Standard null suite `0/24` (extended `3/86 >= 24 Mb` vs `5/85` in v1.2.0).

## v1.2.0 — 2026-12-17

Production-scale and genetic-code release.

### Memory and scale

- **5×–10× lower peak memory (3.0 B/bp persistent in all modes).** Eight redundant whole-genome arrays (`rc_seqs`, `all_seqs`, `gc_smooth`, `gc_minus`, `drep_minus`, `tandem_plus/minus`, dense `prot_ll` and `rna_cov`) are replaced by on-demand tile slicing, interval-rasterized RNA/protein evidence, and strand-paired stratified EM above 150 Mb.
- The full 3.1 Gb human GRCh38 genome runs end to end in 14.68 GB peak RSS (7.7 min, 16 threads) *ab initio* and 14.64 GB (7.4 min) with protein evidence, vs a calculated ~77–152 GB in v1.1.0. A 6.2 Gb diploid human genome runs in 22.81 GB (14.4 min, 21,554 genes).
- Explicit guard for contigs above 4.29 Gb.

### Repeat masking

- **Scale-safe deterministic repeat counter** (k from 15 to 20, order-independent 8-bit 3-hash count-min sketch, exact 3-row min-Poisson collision expectation, run-closing footprint). Removes 4-bit counter saturation above 1 Gb: 0 falsely masked bases on synthetic unique DNA up to 14.6 Gb. Exact run-closing (±k/2) avoids flanking-exon bleed, and output is byte-identical across 1, 5, 16 and 32 threads.
- False-positive control is scale-invariant, but repeat-mask sensitivity decreases at multi-Gb scale as k rises to 18–20 and k-mer sampling turns on.

### Fixes and performance

- Fixed the last-tile backward IIR pass (`EV_RIGHT_EDGE`, `pos == L`) cursor stall in `compute_tiled_iir_at_events` (max error 0.0) and parallelized independent 256 kb IIR tiles.
- Global RNA junction calibration, native STAR `SJ.out.tab` and `.fa.gz` input, data-sized tile overlap with seam deduplication, and an O(E log E) antisense shadow resolver.

### Genetic codes

- **Automatic genetic-code detection (`--gcode auto|1|4|6|11`).** A stratified 4 Mb out-of-fold coding-gain test plus an in-frame reassigned-codon test, identical for Tables 1, 4 and 6, with no size cap and no protein veto; `auto` and a forced `--gcode` give byte-identical output once selected.
- Detects Code 4 (*M. genitalium* gene F1 16.0 to 85.1) and Code 6 ciliates in development (*Paramecium* 90.4 / 65.6 / 76.8 / 41.9, *Tetrahymena* 103 Mb 86.9 / 60.2 / 64.7 / 33.2), with zero false switches on *P. falciparum* and *D. discoideum*, and on 4/4 fresh ciliates (*Oxytricha*, *Stylonychia*, *Pseudocohnilembus* 76.9 / 59.6 / 63.6 / 20.5, *Ichthyophthirius* 57.2 / 27.4 / 35.9 / 6.2).

### Accuracy changes vs v1.1.0

Better:

- Genetic codes: *M. genitalium* 16.0 to 85.1 gene F1; 13/13 ciliates on Code 6; 18/20 on Code 4; 0/47 false switches.
- All prokaryotes: +0.2 to +3.8 gene F1 (*S. coelicolor* 73.1 to 76.9).
- *S. cerevisiae*: exon F1 70.8 to 73.3, intron F1 29.2 to 32.7.
- *M. musculus* chr18 *ab initio* exon F1 21.5 to 25.1; *D. rerio* chr25 54.1 to 55.5.
- *N. crassa* trim stability: spread 3.7 to 0.8 pp (42.9–43.7%).
- Human chr22 spliced lncRNA false upgrades: 12/963 to 5/963.

Worse:

- 6 of 14 eukaryote *ab initio* rows sit more than 0.5 exon F1 below v1.1.0: *H. sapiens* chr22 43.1 to 40.9, *N. crassa* 45.4 to 43.2, *M. musculus* chr19 43.4 to 42.1, *H. sapiens* chr21 17.8 to 17.1, *D. melanogaster* 2L 66.4 to 65.8 (gene 40.9 to 39.3), *A. thaliana* chr1+2 72.1 to 71.5; also whole *A. thaliana* 70.7 to 70.0 and *O. sativa* chr12 33.0 to 32.8.
- Contig-order agreement dipped on *S. pombe* (99.05% to 97.42%) and *C. elegans* (80.1% to 79.1%).
- With protein evidence, exon F1 changes range from -1.7 to +0.3 pp across 14 eukaryotic rows.

## v1.1.0

- Vertebrate long-intron and cross-kingdom upgrade: canonical U2 branchpoint, unified intron-length physics with a smooth log-normal exon potential, matched-isochore splice decoys and IUPAC marginalization.
- *Ab initio* exon F1 on *H. sapiens* chr22 rose to 43.1 and on *N. crassa* to 45.4.

## v1.0.0

- First release: zero-retrain gene prediction across kingdoms in one C++20/OpenMP core, with optional RNA-seq and cross-species protein evidence.

---

## Historical Release Benchmark Archive (Migrated from Prior README)

The version-by-version release notes and paired benchmark tables from earlier README revisions are preserved here for reference.

### What's New in v1.7.2 (Multi-Copy Paralog Recovery, Zero-Dep `.pbx` Ingestion & Merkle Provenance)

SCANSION **v1.7.2** builds directly on live v1.7.1 (`+6` net lines in `src/scansion/_core/`, zero new mandatory dependencies, zero new model weights) with four targeted improvements:
1. **Continuous copy-number neural repeat weighting (`physics.hpp`, `coding.hpp`, `engine.hpp`):** Packs 4-bit normalized dinucleotide entropy $h_2$ and 3-bit continuous logarithmic copy-number excess $c_f = \min(1, \log(\mathrm{cnt}/\mathrm{thr})/\log 3.5)$ inside the existing 1 B/bp repeat mask. Preserves full Stage-2 base EM repeat protection on repeat-rich eukaryotes while recovering genuine 4–15-copy paralog, plasmid, and prophage families (*B. burgdorferi* `82.41 → 86.46`, *E. faecium* `89.47 → 90.66` with `>=4`-copy recall `20.0% → 88.6%`, *E. coli* O157:H7 `87.16 → 88.08`, *D. discoideum* `59.05 → 60.70`) and holding 25-copy dispersed transposable-element ORFs at `0 / 25` calls in both modes.
2. **Zero-dependency `.pbx` (PBX1 v1) single-cell expression ingestion:** Streams per-gene counts and expressing-cell fractions from local `.pbx` files or HTTP(S) Range URLs using only `numpy` and Python's standard library (`load_pbx_expression`, `annotate_with_pbx`, `predict_genes(..., pbx=...)`, `scansion predict --pbx`, and `scansion annotate-pbx`), attaching optional post-hoc GFF3 attributes without changing predicted coordinates, scores, or `--fdr` nesting.
3. **Contig-order-invariant Merkle provenance headers (`< 5 ms` annotation-only / small-FASTA verification):** Stamps written GFF3 outputs with `##scansion-fasta-merkle`, `##scansion-annotation-merkle`, `##scansion-provenance-root`, and `##scansion-model-sha256`, verifiable via `scansion.verify_provenance()` or `scansion verify-merkle <gff3> --fasta <genome.fa>`.
4. **Paired 8-thread CPU certification (`v1.7.1 → v1.7.2`):** 27-genome mean Exon / Gene F1 rises **`80.96 / 62.74 → 81.04 / 62.85` (`+0.08 / +0.11` pp)**, peak whole-tree RSS drops **`4.69 → 4.54 GiB` (`-0.15` GiB)** at exact wall parity (`266.3s → 266.5s`), `160-Mb` M1/M2 & `fgram_with_null_spikes` stay `0 / 0 / 0` spike FPs, and all `21 / 21` pytest files pass.

### Paired v1.7.1 vs v1.7.2 Benchmark Summary (8-thread CPU, identical hardware)

| Benchmark / Suite | v1.7.1 Exon / Gene F1 | v1.7.2 Exon / Gene F1 | Delta (pp) | Wall (8t) |
| --- | ---: | ---: | ---: | ---: |
| **All 27 real genomes (mean)** | 80.96 / 62.74 | **81.04 / 62.85** | +0.08 / +0.11 | 266.3s → 266.5s |
| **Intact 9 eukaryotes (mean)** | 79.66 / 58.01 | **79.69 / 58.01** | +0.03 / +0.00 | 346.6s → 348.4s |
| **Fragmented 3 eukaryotes (mean)** | 73.47 / 40.78 | **73.46 / 40.88** | -0.01 / +0.10 | 577.7s → 580.0s |
| **Blind Val-5 holdout (mean)** | 79.77 / 46.69 | **79.90 / 46.92** | +0.13 / +0.23 | 219.1s → 220.0s |
| **Prokaryotes & misc 10 (mean)** | 84.96 / 81.60 | **85.11 / 81.76** | +0.15 / +0.16 | 124.2s → 122.1s |
| *H. sapiens* chr19 | 75.60 / 46.28 | **75.41 / 46.25** | -0.19 / -0.03 | 372.9s → 387.6s |
| *G. gallus* chr10 (intact) | 85.66 / 46.49 | **85.61 / 46.00** | -0.05 / -0.49 | 183.4s → 196.2s |
| *Z. mays* chr10 (intact) | 72.83 / 51.12 | **72.81 / 51.17** | -0.02 / +0.05 | 944.7s → 944.7s |
| *P. marinus* (blind Val-5) | 79.10 / 30.44 | **79.42 / 31.13** | +0.32 / +0.69 | 280.2s → 272.3s |
| *P. maniculatus* (blind Val-5) | 87.27 / 46.15 | **87.25 / 46.43** | -0.02 / +0.28 | 310.4s → 323.6s |
| *G. gallus* chr10 N50=50kb | 80.80 / 26.84 | **80.97 / 27.32** | +0.17 / +0.48 | 197.7s → 216.6s |
| *Z. mays* chr10 N50=50kb | 72.80 / 48.33 | **72.62 / 48.15** | -0.18 / -0.18 | 1034.5s → 1037.5s |
| *S. acidocaldarius* (archaea) | 82.38 / 82.51 | **82.38 / 82.51** | +0.00 / +0.00 | 42.8s → 42.1s |
| AMR plasmid p4C141 | 82.11 / 82.39 | **82.11 / 82.39** | +0.00 / +0.00 | 5.3s → 4.1s |

- **Peak whole-tree RSS (27 real genomes):** `4.69 GiB → 4.54 GiB` (`-0.15 GiB`); **Mean 8-thread wall:** `266.3s → 266.5s` (`1.00x`).
- **Adversarial spikes & nulls:** `160-Mb` M1 / M2 spikes `0 / 0 → 0 / 0` FP; `degraded_real_L1_div15` `0` FP; structureless `1 / 20 / 160 Mb` uniform nulls `0 / 0 / 0` FP; `append_10mb` vs `prepend_10mb` role-swap `0 / 0` spike FP (`symdiff = 0`); `12` standalone controls `4,067 → 4,079`, `GAA_div30`/`GAA_div50` `726 → 722`, `hg38_chr19_pseudogenes` `73 → 42` (`dinuc_5mb`, `rmsk_dna/line/satellite/sine` remain `0` FP).

### What's New in v1.7.1 (Robustness, Calibration & Edge-Case Hardening)

SCANSION **v1.7.1** is a targeted statistical and systems hardening release on top of v1.7.0 (same unified FB-MEA decoder and ONNX weights, zero new tuning flags):

- **Mid-intron scaffold N-gap recovery in universal mode:** Explicitly masks non-ACGT bases (`seq >= 4`) across neural body and intron channels and weights neural boundary/body/intron fusion by continuous local ACGT completeness (`min(phi_1024, phi_8192)^2`) with unscaled base restoration, lifting *S. pombe* chr III mid-intron N-gap recall from `0/100 → 50/100` (1.5 kb *de novo*) and `1/100 → 87/100` (3.0 kb + 200x RNA-seq).
- **Spatial Barber-Candès Stage-3 FDR with continuous Kraft tail bound & strict `--fdr` nesting:** Replaces the global `total_acgt / 10 Mb` decoy floor with local density-stratified Horvitz-Thompson spatial FDR bounded continuously by `2 * total_acgt * exp(-sc)`, with fixed-reference (`0.05`) plan calibration decoupled from user `--fdr`. Recovers uniformly spread sparse chromosomes (`0/65 → 65/65` on 55 Mb at `fdr=0.05`; `0/120 → 120/120` on 15 Mb at `fdr=0.01`; `0 → 685` *ab-initio* / `557` universal genes on real *M. musculus* chr13 at `fdr=0.01`), achieves `0` universal `--fdr` nesting violations on real *G. gallus* N50 and *P. aeruginosa*, and reduces 160-Mb M1 / M2 spike false positives from **4 / 8 → 0 / 0** while keeping `fgram_with_null_spikes` at `12,384` host genes and `0` spike FPs.
- **Heteroscedastic multi-GC & small-contig statistical invariance:** Replaces global-GC repeat occupancy, unweighted GC binning, coding-contaminated CGI fitting, and global tandem match probability with local-GC histograms, ACGT-weighted 1D Ckmeans GC binning (within-bin excess SD `<= 0.042`), per-bin non-coding CGI fitting, and per-bin `p_match` (`0/300 → 300/300` recall on a 90/10 AT/GC mixture), plus Empirical-Bayes Dirichlet-Multinomial dicodon regularization (`0 → 91` *ab-initio* / `89` universal genes on RefSeq *S. cerevisiae* chr I).
- **Universal repeat masking, clean calibration negatives, depth-normalized RNA & evidence I/O:** Enforces `dispersed_rep_mask` identically in universal mode (`25/25 → 0/25` multi-copy TE ORFs), excludes both-strand CDS intervals from `base_body_cal.bin` upstream negatives (`89.0% → 0.0%` contamination), uses a depth-normalized Geometric-vs-Geometric RNA Bayes factor dropping `c <= 0` with non-finite guards, enforces double-precision tiled IIR CPU reference parity (`< 1e-9`), transparently unpacks `.gz` `--rna`/`--proteins` inputs and GFF3 percentage `Identity`, symmetrically scales site logits via 2-fold OOF joint temperature, exposes `seed` in `annotate()`/`predict_genes()`, and gracefully abstains on unsupported genetic codes (`GAA_div30`/`GAA_div50` crashes `2 → 0`).


## What's New in v1.7.0

- **16.4-kb-context v2 backbone & automatic CUDA FP16:** Trained on 445 RefSeq genomes (zero genus overlap with benchmarks) with genetic-code conditioning, aged-TE plant negatives, and reversed/tandem negatives. Folded INT8 runs on CPU; CUDA FP16 auto-enables with `onnxruntime-gpu`.
- **Intron-vs-intergenic scoring channel:** Adds a 7th neural channel distinguishing introns from intergenic sequence, calibrated per genome via 2-fold out-of-fold regression with intron-vs-coding specificity gating and exact forward-backward decoding (0 extra bytes on unspliced genomes).
- **All 9/9 eukaryotes improve (+1.15 exon / +2.84 gene F1):** Mean F1 climbs 78.69 / 55.17 to **79.84 / 58.01**, ahead of Helixer 0.3.8 (75.54 / 49.32) by +4.30 / +8.69. Poplar (**81.41 / 62.22**) beats Helixer on both; maize jumps to **73.69 / 53.91** on CPU (**73.63 / 54.23** on L4 GPU).
- **Fragmented assemblies, validation genomes, and microbes rise:** Maize N50 50 kb reaches **72.20 / 48.75** (Helixer 39.31 / 22.30), *F. gram* N50 10 kb **66.81 / 47.24**, chicken **81.69 / 26.13**. The 5 validation genomes average 79.64 / 46.39; *M. florum* hits 96.04, *M. pneumoniae* 84.82, T4 88.85.
- **Mutated-tandem & reversed false calls halved; 0 / 6 spikes:** Spiked *F. graminearum* false calls drop 2 to **0**. Standalone mutated tandems and reversed DNA drop 50.5% auto (5,083 to **2,517**; L1, pseudogene, and RepeatMasker nulls stay flat 125 to 124); append Jaccard hits 0.969 / 0.929 / 0.900.
- **Canonicalization, all-N invariance (PR #14), and seed stability:** Full-exon vs length-capped upstream IG calibration closes the 60-bp / 180-bp constant (**9** open constants remain after registering the preexisting 4.0-nat floor and 3-codon exon minimum). PR #14 (@kvnloo) gives 0 / 0 diffs on an added all-`N` contig; 5-seed flips drop to 0.0000 / 0.00427.
- **CPU speed, whole-tree memory, and L4 GPU:** With the 1.51x-MACs/bp v2 backbone, paired 16-thread CPU runs take 1.15x–1.26x vs v1.6.0 (human 335 to 403 s, *A. gambiae* 195 to 231 s, 250-Mb chr1 1,163 to 1,465 s; 8t 1.16x–1.21x) with −4.8% to +6.9% whole-tree RSS (250-Mb chr1 7.95 to 8.50 GB). L4 GPU runs human in 253 s (75.70 / 46.09) and maize in 732 s.
- **Measured trade-offs:** Open-suite Nt F1 dips on *H. sapiens* (−0.80), *A. mellifera* (−0.33), *G. gallus* (−0.25), and *X. tropicalis* (−0.24) while exon/gene rise on all 9/9. Secondary dips occur on *T. gondii* (−4.13/−3.74, Nt −1.47), `amr_plasmid` (−1.00), *L. major* (−0.58), `petromyzon (held-out)` (−0.43 ex, −1.10 Nt; +1.35 gn), chicken N50 Nt (−0.59), forced `--gcode 1` `GAA_div30`/`reversed_yeast`, `append_160mb` (3 to 4), and INT8/FP32 Jaccard (0.971 to 0.966).

#### Open Development Eukaryotic Suite (v1.7.0 vs v1.6.0, 16t CPU)

| Open Eukaryotic Benchmark (16t CPU) | v1.6.0 `universal` Ex / Gn | v1.7.0 `universal` Ex / Gn | Delta vs v1.6.0 (Ex / Gn) | Helixer 0.3.8 Ex / Gn |
|---|---:|---:|---:|---:|
| *H. sapiens* chr19 | 75.10 / 44.55 | 75.37 / **45.42** | +0.27 / +0.87 | **75.71** / 41.24 |
| *G. gallus* chr10 | 85.12 / 40.74 | **85.56** / **43.71** | +0.44 / +2.97 | 82.24 / 34.97 |
| *X. tropicalis* chr10 | 87.46 / 53.20 | **88.56** / **58.84** | +1.10 / +5.64 | 79.68 / 26.93 |
| *A. mellifera* LG1 | 84.98 / 61.02 | **85.40** / **64.27** | +0.42 / +3.25 | 83.92 / 59.61 |
| *A. gambiae* 2R | 77.69 / 55.92 | **77.91** / **55.93** | +0.22 / +0.01 | 75.40 / 52.21 |
| *Z. mays* chr10 | 68.46 / 46.67 | **73.69** / 53.91 | +5.23 / +7.24 | 73.50 / **54.19** |
| *P. trichocarpa* chr19 | 79.45 / 57.14 | **81.41** / **62.22** | +1.96 / +5.08 | 79.15 / 59.57 |
| *F. graminearum* PH-1 | 69.77 / 56.21 | **70.20** / **56.65** | +0.43 / +0.44 | 58.96 / 43.03 |
| *U. maydis* | 80.21 / 81.10 | **80.45** / **81.15** | +0.24 / +0.05 | 71.29 / 72.13 |
| **9-genome mean** | **78.69 / 55.17** | **79.84 / 58.01** | **+1.15 / +2.84** | **75.54 / 49.32** |

### What's New in v1.6.0

- **BIC-gated convex body fusion (same 1.54 MB model):** Replaces additive coding double-counting with `(1 − w_body) · base_llr + (w_body / tau_ar1) · net_llr`, where `w_body = dll_net / (dll_base + dll_net)` is fit via 2-fold out-of-fold marginal logistic likelihood on stop-free 60-bp windows once the BIC body gate passes. All 6 adversarial body stubs abstain to exact `ab-initio`.
- **Independent unseen-genus sweep (16 genomes, 0 overlap):** Sweeps v1.5.0 16/0/0 on Exon (+2.48 pp to **78.98**), Intron (+1.99 to **82.72**), Gene (+5.35 to **46.44**), and speed (1.57x faster, 358.5 s on 8t CPU), and beats H100 Helixer 0.3.8 on **5/5** accuracy metrics (4/5 CI > 0: Exon +5.00, Intron +6.77, Gene +6.25, CDS Ov50 +2.60; Nt +0.44) at 2.69 vs 6.47 GiB RSS.
- **Per-clade unseen-genus wins & zero Markov-1 false genes:** Wins 16/20 clade metrics vs Helixer (5/5 vertebrates, invertebrates, fungi; land-plant Intron +0.37, still trailing −1.65 exon / −7.03 gene after +5.82 / +11.07 jumps over v1.5.0). Calls **0** false genes across 11/11 Markov-1 nulls (up to 160 Mb spikes, turnover 4.8%–18.3%); Nt Sn (−1.20) and CDS Ov50 Sn (−2.57) dip.
- **All 9 open eukaryotes improve (+2.54 exon / +5.74 gene F1):** Mean open eukaryotic F1 climbs 76.15 / 49.43 to **78.69 / 55.17**, beating Helixer 0.3.8 (75.54 / 49.32) by +3.15 / +5.85 (8 non-maize 79.97 / 56.23; human gene F1 +8.83 pp to 44.55, poplar exon 79.45). All 5 held-out validation genomes gain +1.7 to +7.5 pp exon (+1.5 to +12.0 pp gene); yeast hits 88.00 / 89.34.
- **Fragmented maize fixed and `--model ab-initio` preserved:** ACGT-budgeted EM (64 Mb target ACGT) lifts fragmented maize 0.00 / 0.00 to **67.82 / 43.72** (`ab-initio` 37.83 / 13.05; Helixer 39.31 / 22.30). Restored dinucleotide-shuffled decoys (10 Mb ACGT cap) keep `ab-initio` intact on code-6 ciliates (*P. tetraurelia* 70.81 / 46.62, *T. thermophila* 74.89 / 48.64) and *Peromyscus* (65.62 / 9.53).
- **Same-host speed and whole-tree RSS (`--universal-hook`):** Paired 16t runs speed up 1.05x–1.75x (human 594 to 340 s, 250-Mb chr1 1.25x; 8t: 1.29x–1.57x). Large-genome whole-tree RSS stays within run spread (medians −2.3% to −5.8%, per-pair −13.7% to +14.2%; 250-Mb chr1 8.79 to 8.28 GiB; 8t −7.0% to +3.2%); small genomes rise (+30.4% *E. coli*, +13.2% yeast).
- **Grid invariance, validation, and cliffs:** Non-`N` coprime-to-3 grids give 0 diffs under +100 kb `N` on intact genomes (*S. cerevisiae*, *E. coli*, `CAG_div30`, T4, *M. florum*) and +1 `N`, cutting fragmented +100 kb `N` diffs (*F. gram* N50 10 kb 1,513 to 83; chicken 405 to 14 ab-initio; 4 universal). `--gcode` checks `auto`, 1, 4, 6, 11; 8 cliffs remain (+60-bp window / 180-bp offset).
- **Appended stability and null trade-offs:** Appended 5 / 50 / 160 Mb universal extra calls drop 2 / 13 / 30 to **0 / 1 / 3** (Jaccard 0.958 / 0.899 / 0.863; random 2 / 24 / 160 Mb: 0 / 0 / 0). On reversed DNA (`w_body = 0.076`), `reversed_5mb` rises 448 to 2,574 (`ab-initio` 3,045 to 3,213) and `reversed_yeast --gcode 1` 1,344 to 2,114 (15 open nulls excl. `reversed_yeast`: 2,974 to 5,208 auto).
- **Additional minor trades:** Shifts occur on `CGGCAG_div50` (929 to 1,229), `CAG_div50` (1,190 to 1,224), `GAA_div30/50_g1` (381/363 to 411/396; 15 `--gcode 1` nulls 3,718 to 6,015), spikes (1 to 2), 5-seed flips (0.00146 / 0.00778), *S. acidocaldarius* (−0.68), *M. florum* (−0.32), and `ab-initio` (15 nulls drop 7,118 to 6,594; append 5/50 Mb 51/337 to 67/367).

#### Unseen-Genus Eukaryotic Evaluation Suite (v1.6.0; 16 Genomes, 526.9 Mb, 64,326 Loci, 0 Genus Overlap)

| Method (Hardware) | Nt F1 | Exon F1 | Intron F1 | Gene F1 | CDS Ov50 F1 | Mean Wall | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SCANSION v1.6.0** (8t CPU, 1.54 MB) | **88.32** | **78.98** | **82.72** | **46.44** | **86.53** | 358.5 s | 2.69 GiB |
| SCANSION v1.5.0 (8t CPU, same-container) | 86.83 | 76.50 | 80.74 | 41.08 | 84.41 | 562.4 s | 2.72 GiB |
| Helixer 0.3.8 (H100 GPU, 4 clade models) | 87.88 | 73.98 | 75.96 | 40.19 | 83.93 | 137.2 s | 6.47 GiB |
| SCANSION v1.4.5 (8t CPU, `ab-initio`) | 75.97 | 59.62 | 65.51 | 21.77 | 70.86 | 51.6 s | 2.68 GiB |
| AUGUSTUS 3.5.0 (16w CPU, clade model) | 68.74 | 56.37 | 59.82 | 21.64 | 63.44 | 220.4 s | 0.69 GiB |

*Paired 95% bootstrap CIs (`B = 10,000`) for SCANSION v1.6.0 vs Helixer 0.3.8: Nt +0.44 pp (−1.38 to +2.24, 10/0/6), Exon +5.00 pp (+1.80 to +8.78, 13/0/3), Intron +6.77 pp (+3.04 to +11.34, 14/0/2), Gene +6.25 pp (+0.43 to +11.77, 12/0/4), CDS Ov50 +2.60 pp (+0.73 to +4.44, 14/0/2). Same-container whole-tree peak RSS (`sum(VmRSS)`): 3.51 GiB vs 3.59 GiB v1.5.0; vs v1.5.0 trade-offs: overall Nt Sn −1.20 pp and CDS Ov50 Sn −2.57 pp; fungi clade Nt F1 −0.21 pp and CDS Ov50 F1 −0.43 pp. Land plants vs Helixer: Intron +0.37 pp, CDS Ov50 −0.71 pp, Exon −1.65 pp, Nt −3.73 pp, Gene −7.03 pp.*

#### Open Development Eukaryotic Suite (v1.6.0 vs v1.5.0, 16t CPU)

| Open Eukaryotic Benchmark (16t CPU) | v1.5.0 `universal` Ex / Gn | v1.6.0 `universal` Ex / Gn | Delta vs v1.5.0 (Ex / Gn) | Helixer 0.3.8 Ex / Gn |
|---|---:|---:|---:|---:|
| *H. sapiens* chr19 | 72.38 / 35.72 | 75.10 / **44.55** | +2.72 / +8.83 | **75.71** / 41.24 |
| *G. gallus* chr10 | 83.27 / 33.13 | **85.12** / **40.74** | +1.85 / +7.61 | 82.24 / 34.97 |
| *X. tropicalis* chr10 | 85.58 / 46.51 | **87.46** / **53.20** | +1.88 / +6.69 | 79.68 / 26.93 |
| *A. mellifera* LG1 | 83.66 / 56.51 | **84.98** / **61.02** | +1.32 / +4.51 | 83.92 / 59.61 |
| *A. gambiae* 2R | 75.78 / 52.89 | **77.69** / **55.92** | +1.91 / +3.03 | 75.40 / 52.21 |
| *Z. mays* chr10 | 61.80 / 36.26 | 68.46 / 46.67 | +6.66 / +10.41 | **73.50** / **54.19** |
| *P. trichocarpa* chr19 | 76.05 / 50.21 | **79.45** / 57.14 | +3.40 / +6.93 | 79.15 / **59.57** |
| *F. graminearum* PH-1 | 69.09 / 55.16 | **69.77** / **56.21** | +0.68 / +1.05 | 58.96 / 43.03 |
| *U. maydis* | 77.71 / 78.46 | **80.21** / **81.10** | +2.50 / +2.64 | 71.29 / 72.13 |
| **9-genome mean** | **76.15 / 49.43** | **78.69 / 55.17** | **+2.54 / +5.74** | **75.54 / 49.32** |

### What's New in v1.5.0

- **Universal model is now the default (`pip install scansion`):** Ships a SHA-256-verified 1.54 MB INT8 ONNX model trained on 426 RefSeq genomes (16 validation genomes across 13 families held out disjoint, 0 benchmark-genus overlap) with `onnxruntime>=1.16` as a core dependency. Pass `--model ab-initio` for the temporary training-free fallback (sequence-only runs remain byte-identical to v1.4.5).
- **Self-calibrated out-of-fold fusion:** Fits 2-fold out-of-fold BIC-gated weights separately for donors, acceptors, same-ORF starts, and frame-specific CDS bodies (`CDS_f0/1/2` vs `IG + Intron`). Constant, white-noise, smooth AR(1), sign-flipped, and frame-rotated body tracks abstain cleanly to exact `ab-initio` output; `1 / tau_ar1` streams over both strands of EM gene intervals.
- **Independent unseen-genus evaluations (16 genomes, 0 overlap):** Across 16 unseen-genus eukaryotes (4 vertebrate, 4 invertebrate, 4 land plant, 4 fungi; 526.9 Mb, 64,326 loci, 0 code-6 refusals, 0 internal stops across 66,420 genes), v1.5.0 sweeps v1.4.5 16/0/0 on all 5 metrics and beats H100 Helixer 0.3.8 on 4/5 metrics on 8 CPU threads: Intron +4.78 pp (95% CI +0.57 to +9.77), Exon +2.52 pp (−1.61 to +7.00), Gene +0.89 pp (−6.62 to +7.87), CDS Ov50 +0.48 pp (−2.83 to +3.18); Nucleotide −1.04 pp (−3.91 to +1.45).
- **Per-clade unseen-genus breakdown and nulls:** Beats Helixer on 4/5 vertebrate, 5/5 invertebrate (+10.1 exon / +11.4 gene), and 5/5 fungal metrics (+5.2 exon / +6.2 gene); land plants jump +18.3 to +27.2 pp over v1.4.5 yet trail Helixer (−7.5 exon / −18.1 gene). held-out shuffle/RC/repeat/standalone nulls call 0 FPs; embedded spikes drop 34 to 1 (10 Mb) and 144 to 2 (160 Mb; turnover 5.2%–25.2%).
- **Open benchmarks and nulls:** On the 9 open genomes, mean exon / gene F1 rises 59.46 / 28.40 to **76.15 / 49.43**, all 5 validation genomes gain +4.7 to +30.6 pp, and *S. cerevisiae* hits 86.39 / 87.93. Open nulls drop 58.2% auto (7,118 to 2,974, counting 2 refused code-6 nulls) and 47.8% (3,718) under `--gcode 1`; appended 5 / 50 / 160 Mb host Jaccard hits 0.959 / 0.889 / 0.844.
- **Streaming memory and GRCh38.p14 scale:** On 16 CPU threads, a 250-Mb human chr1-length run peaks at 7.34 GiB RSS (vs 6.78 GiB `ab-initio`). On pre-split commit `34ed8b5c` (pooled splice weight; identical streaming I/O), whole 3.09 Gb human GRCh38.p14 calls 19,228 genes in 114.2 min on 32 CPU threads (7.24 GiB Python / 19.65 GiB peak RSS).
- **Cutoff and genetic-code scope:** Symmetric Stage-3 shuffled decoys drop ~140x, so the fixed 2.5-nat floor (`coding_nats >= 4.0`) is typically operative (18/27 real open targets). Genetic code 6 is refused loudly with exit 2 and no output file (0 Table-6 training genomes; use `--model ab-initio`, where *P. tetraurelia* scores 70.98 / 46.83 and *T. thermophila* 74.49 / 47.70).
- **Runtime, scratch, and PR #10:** Default universal runs ~8.9x slower than `ab-initio` on 16 CPU threads (up to 18.8x on *T. gondii*) and uses ~10 B/bp `$TMPDIR` scratch (up to ~21–23 B/bp on < 10 Mb genomes). Includes locus-scoped GTF/GFF3 evidence grouping (PR #10) and leaves 7 open constant cliffs.
- **Measured trade-offs:** Small dips occur on Table-4 *M. florum* (95.82 to 95.12 exon F1), Table-4 *M. pneumoniae* (77.06 to 75.11), phage T4 (86.51 to 85.61), `CAG_div30` (22 to 24 false calls), and `GAA_div30` under forced `--gcode 1` (152 to 381).

#### Unseen-Genus Eukaryotic Evaluation Suite (v1.5.0; 16 Genomes, 526.9 Mb, 64,326 Loci, 0 Genus Overlap)

| Method (Hardware) | Nt F1 | Exon F1 | Intron F1 | Gene F1 | CDS Ov50 F1 | Mean Wall | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SCANSION v1.5.0** (8t CPU, 1.54 MB) | 86.83 | **76.50** | **80.74** | **41.08** | **84.41** | 620.3 s | 2.69 GiB |
| Helixer 0.3.8 (H100 GPU, 4 clade models) | **87.88** | 73.98 | 75.96 | 40.19 | 83.93 | 137.2 s | 6.47 GiB |
| SCANSION v1.4.5 (8t CPU, `ab-initio`) | 75.97 | 59.62 | 65.51 | 21.77 | 70.86 | 51.6 s | 2.68 GiB |
| AUGUSTUS 3.5.0 (16w CPU, clade model) | 68.74 | 56.37 | 59.82 | 21.64 | 63.44 | 220.4 s | 0.69 GiB |

#### Open Development Eukaryotic Suite (16t CPU)

| Open Eukaryotic Benchmark (16t CPU) | v1.5.0 `ab-initio` Ex / Gn | v1.5.0 `universal` Ex / Gn | Delta (Ex / Gn) | Helixer 0.3.8 Ex / Gn |
|---|---:|---:|---:|---:|
| *H. sapiens* chr19 | 50.08 / 10.15 | **72.38 / 35.72** | +22.30 / +25.57 | 75.71 / 41.24 |
| *G. gallus* chr10 | 60.84 / 6.95 | **83.27 / 33.13** | +22.43 / +26.18 | 82.24 / 34.97 |
| *X. tropicalis* chr10 | 70.73 / 17.71 | **85.58 / 46.51** | +14.85 / +28.80 | 79.68 / 26.93 |
| *A. mellifera* LG1 | 75.57 / 40.14 | **83.66 / 56.51** | +8.09 / +16.37 | 83.92 / 59.61 |
| *A. gambiae* 2R | 65.67 / 37.05 | **75.78 / 52.89** | +10.11 / +15.84 | 75.40 / 52.21 |
| *Z. mays* chr10 | 38.65 / 13.34 | **61.80 / 36.26** | +23.15 / +22.92 | 73.50 / 54.19 |
| *P. trichocarpa* chr19 | 50.33 / 20.02 | **76.05 / 50.21** | +25.72 / +30.19 | 79.15 / 59.57 |
| *F. graminearum* PH-1 | 64.61 / 49.09 | **69.09 / 55.16** | +4.48 / +6.07 | 58.96 / 43.03 |
| *U. maydis* | 58.67 / 61.11 | **77.71 / 78.46** | +19.04 / +17.35 | 71.29 / 72.13 |
| **9-genome mean** | **59.46 / 28.40** | **76.15 / 49.43** | **+16.69 / +21.03** | **75.54 / 49.32** |

### What's New in v1.4.5

- **Exact whole-assembly reverse-complement and contig-order invariance (1.0000 Jaccard, 0 differing genes):** Centered GC window sampling, equal-width tiling, mirror-midpoint stratified-EM selection, strict zero-tolerance tie-breakers, and deterministic input canonicalization (`min_lex(seq, revcomp(seq))` with `ev_plus <-> ev_minus` swap and content-based contig ordering) guarantee identical gene sets under whole-assembly reverse-complementation and contig reordering across *ab initio*, `--rna`, and `--proteins` runs (see Known issues for residual single-base edit sensitivity when an edit flips a contig's internal orientation).
- **5-seed stability, timing, and memory trade-offs:** 5-seed call-flip share drops 36% on *F. graminearum* (0.00391 to 0.00249; *E. coli* unchanged at 0.00121). 5-run interleaved wall times improve on *E. coli* (4.83 to 4.13 s), *F. graminearum* (37.90 to 36.96 s, −505 MB peak RSS), and *Z. mays* chr10 (77.81 to 76.73 s), whereas content-ordered decoding increases peak RSS on *S. cerevisiae* (1282.2 to 1595.1 MB, +24%) and single-run *L. major* (1512 to 1994 MB, +32%).
- **Open constant cliffs remaining (1.4.x):** 5 open rows (`engine.hpp` Stage-1 OOF splicing gate, `coding.hpp` 3-state CGI HMM KL gate, `physics.hpp` GC isochore bin step, and `fb_mea.hpp` `SITE_BND_FLOOR` / `POST_KEEP`).

| Assembly (v1.4.5 vs v1.4.4, 16t) | v1.4.4 Ex/Gn | v1.4.5 Ex/Gn | RC Jaccard (v1.4.4 → v1.4.5) | Order Jaccard (v1.4.4 → v1.4.5) | Wall / Peak RSS (v1.4.5) |
|---|---:|---:|---:|---:|---:|
| *E. coli* K-12 | 87.71 / 87.66 | 87.71 / 87.66 | 0.9973 → 1.0000 | — | 4.13 s / 811.9 MB |
| *S. cerevisiae* | 80.94 / 83.69 | 81.06 / 83.75 | 0.9935 → 1.0000 | 0.9772 → 1.0000 | 17.89 s / 1595.1 MB |
| *F. graminearum* PH-1 | 64.38 / 48.95 | 64.61 / 49.09 | 0.9210 → 1.0000 | 0.9389 → 1.0000 | 36.96 s / 4339.2 MB |
| *Z. mays* chr10 | 38.50 / 13.74 | 38.65 / 13.34 | 0.2903 → 1.0000 | — | 76.73 s / 6131.6 MB |
| *U. maydis* | 58.63 / 61.05 | 58.67 / 61.11 | 0.9777 → 1.0000 | 0.9825 → 1.0000 | — |
| *L. major* | 67.75 / 70.06 | 67.56 / 69.89 | 0.9494 → 1.0000 | 0.9985 → 1.0000 | — |

### What's New in v1.4.4

- **Hard-masked and `N`-gappy assembly fix:** `assign_global_gc_bins()` weights windows by ACGT fraction (`n / w`) and subtracts exact excess binomial GC variance on partially-`N` windows, Stage-1/Stage-2 slices budget by ACGT count, and splice training requires `N`-free donor (`[-3..+6)`) and acceptor (`[-20..+3)`) WAM windows (preserving real introns with mid-intron repeats).
- **Exact `N`-gap resilience and `N`-free parity:** In v1.4.3, splicing flipped OFF at 2%–5% 25-bp `N` runs or >50% per-slice `N`; v1.4.4 keeps splicing ON across 0.5%–5% 25-bp gaps (OFF at 7.5%–10%) and 0.5%–55% 500-bp gaps, stays SHA-256 identical on `N`-free genomes (fragmented contigs included), adds `--seed`, and keeps standalone nulls at 0 (3 open cliffs remain on 1.4.x).

| v1.4.4 Verification Case | v1.4.3 Exon / Gene F1 | v1.4.4 Exon / Gene F1 | v1.4.4 Wall (16t) | v1.4.4 Peak RSS |
|---|---:|---:|---:|---:|
| *E. coli* K-12 unmasked (0% `N`) | 87.71 / 87.66 | 87.71 / 87.66 | 4.51 s | 832.6 MB |
| *F. graminearum* unmasked | 64.28 / 48.76 | 64.38 / 48.95 | 26.70 s | 4901.9 MB |
| *F. graminearum* soft-masked | 64.28 / 48.76 | 64.38 / 48.95 | 27.61 s | 4923.4 MB |
| *F. graminearum* hard-masked (7.02% `N`) | 0.61 / 1.16 | **12.78 / 2.11** | — | — |
| *F. graminearum* mid-intron 8-`N` | 67.16 / 51.41 | **67.48 / 51.89** | — | — |
| *Z. mays* chr10 unmasked | 38.40 / 13.75 | 38.50 / 13.74 | 74.36 s | 6189.7 MB |
| *Z. mays* chr10 soft-masked | 38.40 / 13.75 | 38.50 / 13.74 | 77.02 s | 6034.8 MB |
| *Z. mays* chr10 hard-masked (78.24% `N`) | 2.75 / 6.25 | **47.23 / 15.37** | — | — |
| *H. sapiens* chr22 hard-masked (64.2% `N`) | 49.45 / 8.85 | 49.52 / 8.62 | — | — |

### What's New in v1.4.3

- **Variance-matched Chernoff/KL tandem threshold:** Replaces the 0.58 Gaussian tandem trigger and 0.94 clamp with a composition-exact KL-divergence bound (`N_eff * D_KL(q || pm) = log(12 * 1e5)`), reducing false tandem triggers inside coding exons.
- **Broad accuracy lift with zero false genes on standard nulls:** In paired 12-genome full-assembly benchmarks vs v1.4.2, mean accuracy rises +1.00 pp exon F1 and +0.75 pp gene F1 (blind human chr21 +4.75 exon, blind *N. crassa* +3.04/+3.81, *S. cerevisiae* +1.75/+1.35, human chr22 +0.91, *D. melanogaster* +0.89; 0 false genes on all 5 standalone standard nulls via Stage-0 exit; see Known issues (1.4.3) for decoded false calls once Stage 0 is bypassed).
- **Diagnostic JSON parity:** `AnnotationDiagnostics` and CLI `--diag-json` now preserve `termination_reason` verbatim from `scansion-core`.

### What's New in v1.4.0

- **Final-pass Forward–Backward and MEA decoding:** Replaces the final Viterbi pass with exact sparse-event Forward–Backward posterior decoding and joint-feature maximum expected accuracy (`P(f) - 0.5`) using Erlang-2, geometric, and 10-term Gamma–Laplace polymer intron kernels plus an RNA-only non-coding track.
- **Gains across 21 of 26 assemblies (median +0.8 pp, mean +3.4 pp exon F1):** Extreme-AT and ciliate eukaryotes jump sharply (*P. falciparum* 42.1 to 65.9 exon F1, *D. discoideum* 32.8 to 51.0, *S. lemnae* 13.0 to 39.1, *P. persalinus* 57.6 to 62.8, *O. trifallax* 49.5 to 52.0), alongside gains on mouse chr19 (+3.5), *A. thaliana* (+2.2), and human chr22 (+0.5).
- **Zero false positives on giant random DNA and 54% fewer lncRNA upgrades:** Overlap-free 2-fold out-of-fold seed scoring removes all 3/86 false positives on 24–48 Mb random DNA (0/24 standalone standard nulls, 0/129 extended 2–48 Mb sweep; see Known issues for decoded repeats and spiked-in contigs). Human chr22 spliced lncRNA false upgrades fall from 26/963 (2.70%) to 12/963 (1.25%).
- **Repeat entropy clamping and faster whole-genome decoding:** Composition-aware tandem thresholds, packed 7-bit dinucleotide entropy clamping (zero extra RAM), stationary IIR tile initialization, and exact Bayes logistic shifts lift full 3.1 Gb human GRCh38 speed 1.29x (345.0 s vs 446.2 s, 16 threads) at 14.55 GiB peak RSS.
- **Diagnostics and community I/O hardening:** Adds `termination_reason` to diagnostic JSON, emits `exon` rows alongside `CDS` in both GFF3 and GTF, and integrates universal CR/LF/CRLF FASTA parsing, case-insensitive `.gz`/`.GTF`/`.GFF3` loading, whitespace trimming, and U/IUPAC parity (PRs #3–#6).

<details>
<summary>Previous release notes (v1.3.0 and v1.2.0)</summary>

- **v1.3.0:** Matched 5th-order interpolated Markov null, bidirectional 3-state non-coding HMM, 2-component 5th-order dicodon coding mixture, exact stop-bounded semi-Markov exon DP, Plackett–Luce start choice, proportional block sampling, and GTF `exon` rows.
- **v1.2.0:** 3.0 B/bp persistent memory footprint, scale-safe deterministic 3-hash repeat counter (k = 15 to 20), automatic genetic-code selection (Tables 1/11, 4, and 6), and STAR `SJ.out.tab` / `.fa.gz` support.

</details>

---

## Production-Scale Proof

The table below measures `--model ab-initio` head-to-head on a 23-vCPU x86_64 CPU node (full 3.1 Gb human GRCh38 finishes in 5.75 min / 345.0 s at 14.55 GiB peak RSS). In default `--model universal` on 16 CPU threads (same-container paired measurement), v1.6.0 finishes a 250-Mb human chr1-length contig in 1,205.9 s (1.25x faster than v1.5.0 at 1,505.0 s) at 8.28 GiB whole process-tree peak RSS (6.75 GiB largest single process, vs 8.79 GiB tree / 6.97 GiB single in v1.5.0); whole 3.09 Gb GRCh38.p14 runs in 114.2 min on 32 CPU threads (v1.5.0 streaming measurement).

| Assembly | Size | Threads (x86_64 CPU) | Mode | v1.3.0 Peak RSS / Wall | v1.4.0 Peak RSS / Wall | Genes Called |
|---|---:|---:|---|---:|---:|---:|
| *H. sapiens* chr22 | 50.8 Mb | 16 | *ab initio* | 3.49 GiB / 50.0 s | 3.55 GiB / 41.7 s | 670 |
| Whole *A. thaliana* | 119.7 Mb | 32 | *ab initio* | 9.63 GiB / 66.8 s | 10.41 GiB / **54.6 s** | 36,623 |
| **Full *H. sapiens* GRCh38** | **3.10 Gb** | **16** | ***ab initio*** | 14.54 GiB / 446.2 s (7.44 min) | **14.55 GiB / 345.0 s (5.75 min)** | **14,166** |

Extracted from the single whole-GRCh38 run, exon, intron, and gene F1 all rise over v1.3.0 across all three evaluated chromosomes. Chr22 moves from 63.8 / 46.3 / 46.7 / 5.9 to 63.0 / 46.5 / 47.0 / 6.4, chr20 from 59.3 / 39.5 / 39.5 / 4.7 to 58.3 / 39.6 / 39.6 / 5.2, and chr21 from 42.0 / 26.8 / 24.2 / 1.6 to 40.4 / 26.9 / 24.5 / 2.2.

---


## Independent 20-Genome Open Benchmark (v1.4.3, Audited)

On 20 independent open datasets (14 eukaryotic + 6 prokaryotic/phage/plasmid; `scansion==1.4.3` from PyPI, default settings; scorer `v1.2`, gene-ID locus grouping, tie tolerance 0.5 pp, 95% bootstrap CI) against Helixer 0.3.8 (GPU H100, official lineage models), AUGUSTUS 3.5.0 (unmasked, `--stopCodonExcludedFromCDS=false`), and Prodigal 2.6.3:

| Comparison (Matched Denominator) | Paired N | W / T / L | SCANSION 1.4.3 | Incumbent | Mean Delta (95% CI) |
|---|---:|---:|---:|---:|---:|
| Eukaryotes (all 14) Exon F1 vs. AUGUSTUS best | 14 | 4/1/9 | 56.35 | 59.22 | −2.87 pp (−8.49 to 3.31) |
| Eukaryotes (11 same-species) Exon F1 vs. AUGUSTUS | 11 | 2/1/8 | 54.54 | 59.19 | −4.65 pp (−11.28 to 3.24) |
| Eukaryotes (5 cross-species) Exon F1 vs. AUGUSTUS | 5 | 3/0/2 | 64.05 | 56.00 | +8.05 pp (−8.54 to 30.70) |
| Eukaryotes (12 native-lineage) Exon F1 vs. Helixer GPU | 12 | 3/0/9 | 54.62 | 67.16 | −12.54 pp (−22.32 to −1.96) |
| Eukaryotes (9 intact native) Exon F1 vs. Helixer GPU | 9 | 1/0/8 | 59.07 | 75.54 | −16.47 pp (−24.22 to −8.51) |
| Eukaryotes (9 intact native) Gene F1 vs. Helixer GPU | 9 | 1/0/8 | 28.34 | 49.32 | −20.98 pp (−30.03 to −11.51) |
| Prokaryotes/Phage/Plasmid (6) Gene F1 vs. Prodigal default | 6 | 1/1/4 | 85.61 | 74.74 | +10.87 pp |
| Prokaryotes/Phage/Plasmid (6) Gene F1 vs. Prodigal best-code | 6 | 0/2/4 | 85.61 | 88.81 | −3.20 pp (−5.61 to −1.15) |

- **Where SCANSION 1.4.3 loses (eukaryotes):** Across 7 intact vertebrate/invertebrate/land-plant chromosomes, it trails Helixer 0.3.8 by −8.17 to −35.10 pp exon F1 (mean −20.06 pp) and −9.43 to −40.45 pp gene F1 (mean −26.16 pp). Across all 12 native-lineage eukaryotes it is 2W/0T/10L on gene F1 (mean −16.75 pp); on fungi it trails on *U. maydis* (−13.13 pp exon / −11.43 pp gene).
- **Where SCANSION 1.4.3 loses (prokaryotes/phage/plasmid vs. Prodigal best-code):** Trails on *P. aeruginosa* PAO1 (−4.16 pp, 86.39 vs. 90.55), archaeon *S. acidocaldarius* (−5.21 pp, 80.13 vs. 85.34), phage T4 (−1.62 pp, 87.15 vs. 88.77), and standalone AMR plasmid `p4C141` (−8.01 pp, 74.63 vs. 82.64), while tying *C. jejuni* (+0.06 pp, 89.53 vs. 89.47).
- **Where SCANSION 1.4.3 wins (eukaryotes & drafts):** Cross-species eukaryotes vs. AUGUSTUS (+8.05 pp exon F1, 3W/0T/2L), fungus *F. graminearum* vs. Helixer (+5.32 pp exon / +5.73 pp gene), and smaller fragmented drafts vs. Helixer (`fgraminearum_n50_10kb` +27.68 pp exon / +19.50 pp gene; `gallus_chr10_n50_50kb` +4.59 pp exon, −11.29 pp gene).
- **Where SCANSION 1.4.3 wins (protists & genetic codes):** Non-native protists (`lmajor_full` +20.63 pp exon / +13.17 pp gene vs. Helixer; Helixer timed out >1,542 s converting `tgondii_full` on 2,264 contigs) and automatic Code 4 detection on *M. florum* (95.82 vs. Prodigal default 11.65 and explicit `-g 4` 96.07).

---

## Benchmarks — Internal Panel (v1.4.0 vs v1.3.0, Verified Programmatically)

The tables below are the internal development/evaluation panel (not yet re-run for 1.4.3; see the independent 20-genome benchmark above for 1.4.3 vs. Helixer 0.3.8, AUGUSTUS 3.5.0, and Prodigal 2.6.3). Baselines: AUGUSTUS was run in unmasked species-trained mode (`--gff3=off`, 2.5 Mb chunks, no `--softmasking`); Prodigal 2.6.3 reports both default (table 11) and `-g 4` (table 4) on *M. genitalium*. GeneMark-ES is license-gated and was not run in this environment.

### 1. Public Multi-Kingdom Development Panel (*Ab Initio*, 16t / 32t x86_64 CPU)

| Genome | v1.3.0 (nt / ex / int / gene F1) | v1.4.0 (nt / ex / int / gene F1) | AUGUSTUS unmasked species model | Prodigal (nt / gene) | v1.4.0 Wall / Peak RSS |
|---|---:|---:|---:|---:|---:|
| *E. coli* K-12 (4.6 Mb) | 97.0 / 87.8 / 0.0 / 87.8 | 97.0 / 87.8 / 0.0 / 87.8 | — | 98.3 / 90.3 | 5.4 s / 0.70 GiB |
| *S. cerevisiae* (12.2 Mb) | 95.7 / 77.3 / 33.2 / 80.6 | **95.4 / 79.1 / 35.5 / 82.2** | 98.5 / 84.0 / 46.7 / 85.8 | 96.7 / 72.3 | 21.8 s / 0.97 GiB |
| *S. pombe* (12.6 Mb) | 97.7 / 82.4 / 83.8 / 77.8 | **97.8 / 82.8 / 84.3 / 78.0** | 98.6 / 87.8 / 91.0 / 82.4 | 92.2 / 32.0 | 18.0 s / 2.12 GiB |
| *C. elegans* I+III (28.9 Mb) | 93.4 / 82.0 / 86.8 / 50.6 | **93.7 / 82.9 / 87.4 / 52.0** | 93.5 / 82.9 / 86.8 / 52.3 | 53.8 / 0.3 | 29.9 s / 3.18 GiB |
| *D. melanogaster* 2L (24.9 Mb) | 89.9 / 72.9 / 78.5 / 50.9 | 89.8 / 72.8 / 78.5 / 50.8 | 91.9 / 73.6 / 77.2 / 53.6 | 49.5 / 2.9 | 28.7 s / 3.72 GiB |
| *A. thaliana* chr1+2 (49.0 Mb) | 90.0 / 75.6 / 83.0 / 49.9 | **90.4 / 77.8 / 84.7 / 52.6** | 88.5 / 78.2 / 83.1 / 57.5 | 58.6 / 5.4 | 46.8 s / 4.21 GiB |
| *H. sapiens* chr22 (50.8 Mb) | 70.1 / 49.6 / 51.3 / 7.6 | **70.0 / 50.1 / 51.7 / 8.5** | 73.9 / 62.4 / 61.8 / 16.0 | 2.7 / 0.1 | 41.7 s / 3.55 GiB |
| *M. musculus* chr19 (61.4 Mb) | 63.4 / 48.1 / 47.7 / 13.3 | **67.8 / 51.6 / 51.2 / 12.5** | 62.8 / 63.2 / 61.4 / 12.2 (human) | 5.5 / 0.3 | 56.8 s / 3.92 GiB |
| Whole *A. thaliana* (119.7 Mb, 32t) | 89.8 / 76.3 / 83.7 / 51.2 | **90.0 / 77.5 / 84.4 / 52.2** | — | — | 54.6 s / 10.41 GiB |

### 2. Evaluation Genomes Outside the Development Set (*Ab Initio*, 16t x86_64 CPU)

The first four genomes were originally held out in v1.0.0; the bottom three were added after the v1.1.0 freeze (human chr20 and mouse chr18 are additional chromosomes of development species; *A. fumigatus* is a separate species).

| Genome | v1.3.0 *ab initio* (nt / ex / int / gene) | v1.4.0 *ab initio* (nt / ex / int / gene) | AUGUSTUS best related (ex / gene) | AUGUSTUS unmasked species model |
|---|---:|---:|---:|---:|
| *N. crassa* LG I | 92.7 / 61.0 / 65.8 / 45.6 | **92.3 / 61.1 / 66.3 / 45.9** | 71.8 / 58.2 | 96.6 / 77.3 / 81.8 / 65.6 |
| *O. sativa* chr12 | 63.4 / 44.4 / 53.6 / 8.5 | **64.2 / 45.9 / 55.2 / 9.4** | 49.3 / 22.4 | 54.6 / 47.4 / 50.2 / 19.7 |
| *D. rerio* chr25 | 72.0 / 67.5 / 71.1 / 13.3 | **72.7 / 68.4 / 71.9 / 14.1** | 64.0 / 14.3 | 70.8 / 68.4 / 69.3 / 17.5 |
| *H. sapiens* chr21 | 44.4 / 24.2 / 23.1 / 2.3 | 42.6 / 21.0 / 20.7 / 3.1 | 51.8 / 7.1 | 62.8 / 52.8 / 50.7 / 8.3 |
| *H. sapiens* chr20 | 65.4 / 44.9 / 44.3 / 8.2 | **65.8 / 46.4 / 46.1 / 7.5** | 59.0 / 12.2 | 74.5 / 62.4 / 59.9 / 17.1 |
| *M. musculus* chr18 | 65.6 / 44.7 / 42.5 / 4.7 | **65.9 / 46.9 / 45.1 / 4.5** | 45.8 / 4.1 | 46.6 / 50.4 / 49.2 / 5.1 (human) |
| *A. fumigatus* | 94.6 / 67.0 / 73.3 / 48.4 | 94.3 / 66.8 / 73.0 / 47.7 | 70.3 / 50.8 | 95.8 / 72.4 / 78.2 / 53.6 |

### 3. Prokaryote GC Panel (32%–72% GC), Ciliates & Extreme-AT Genomes (16t CPU)

| Genome | Auto Code | Splicing | v1.3.0 (nt / ex / int / gene F1) | v1.4.0 (nt / ex / int / gene F1) | Prodigal (nt / gene) |
|---|---:|---:|---:|---:|---:|
| *M. genitalium* (32% GC, Table 4) | 4 | OFF | 98.6 / 91.2 / 0.0 / 91.2 | **98.5 / 91.9 / 0.0 / 91.9** | 87.6 / 17.8 (default); 98.5 / 90.0 (`-g 4`) |
| *B. thetaiotaomicron* (43% GC, no SD) | 1 | OFF | 96.9 / 85.2 / 0.0 / 85.2 | 96.9 / 84.6 / 0.0 / 84.6 | 98.3 / 86.0 |
| *Synechocystis* PCC6803 (47% GC) | 1 | OFF | 96.9 / 81.0 / 0.0 / 81.0 | **96.9 / 81.1 / 0.0 / 81.1** | 98.7 / 83.9 |
| *E. coli* K-12 (51% GC) | 1 | OFF | 97.0 / 87.8 / 0.0 / 87.8 | 97.0 / 87.8 / 0.0 / 87.8 | 98.3 / 90.3 |
| *M. tuberculosis* (66% GC) | 1 | OFF | 95.8 / 70.3 / 0.0 / 70.3 | **95.9 / 70.4 / 0.0 / 70.4** | 97.5 / 73.3 |
| *H. salinarum* (66% GC, archaeon) | 1 | OFF | 94.6 / 86.1 / 0.0 / 86.1 | **94.6 / 86.2 / 0.0 / 86.2** | 98.4 / 89.0 |
| *S. coelicolor* (72% GC) | 1 | OFF | 97.8 / 82.2 / 0.0 / 82.2 | **97.8 / 82.3 / 0.0 / 82.3** | 98.5 / 84.6 |
| *P. falciparum* 3D7 (19% GC, Table 1) | 1 | ON | 86.6 / 42.1 / 48.3 / 25.9 | **95.6 / 65.9 / 72.6 / 50.7** | — |
| *D. discoideum* (22% GC, Table 1) | 1 | ON | 80.3 / 32.8 / 43.7 / 18.2 | **88.9 / 51.0 / 60.6 / 38.0** | — |
| *O. trifallax* (67 Mb, Table 6) | 6 | ON | 91.5 / 49.5 / 60.2 / 32.9 | **91.7 / 52.0 / 62.7 / 36.0** | — |
| *S. lemnae* (50 Mb, Table 6) | 6 | ON | 88.9 / 13.0 / 0.0 / 21.1 | **91.9 / 39.1 / 41.5 / 29.3** | — |
| *P. persalinus* (55 Mb, Table 6) | 6 | ON | 78.9 / 57.6 / 62.5 / 22.1 | **79.0 / 62.8 / 66.0 / 28.7** | — |

### 4. Bacterial + Plasmid Recall (50% Overlap / Exact CDS Recall, 16t CPU)

| Assembly | v1.3.0 Chromosome (ov / ex) | v1.4.0 Chromosome (ov / ex) | v1.3.0 Plasmid (ov / ex) | v1.4.0 Plasmid (ov / ex) |
|---|---:|---:|---:|---:|
| *K. pneumoniae* HS11286 | 91.2% / 80.1% | 91.2% / 80.0% | 61.6% / 52.3% | **61.6% / 52.5%** |
| *K. pneumoniae* MGH 78578 | 93.7% / 86.1% | 93.7% / 86.0% | 70.3% / 57.9% | **71.3% / 58.9%** |
| *E. coli* O157:H7 | 89.8% / 83.7% | 89.9% / 83.7% | 72.7% / 53.4% | **72.7% / 53.4%** |
| *S. enterica* LT2 | 94.7% / 83.4% | 94.7% / 83.3% | 88.2% / 74.5% | **88.2% / 74.5%** |

### 5. Unified Evidence Modes (RNA-seq & Cross-Species Protein, 16t CPU)

- **Real Illumina RNA-seq (SRR24726866, 4,546 junctions on *S. pombe*):** 98.1 / 89.6 / 92.5 / 85.7 in 16.7 s (vs 98.2 / 90.2 / 93.4 / 86.0 in 19.7 s in v1.3.0).
- ***H. sapiens* chr22 (+ mouse proteins):** 80.8 / 72.5 / 75.8 / 32.7 in 27.6 s (vs 80.1 / 71.8 / 75.1 / 31.7 in 42.3 s in v1.3.0).
- ***M. musculus* chr19 (+ human proteins):** 87.1 / 81.3 / 85.5 / 37.6 in 33.6 s (vs 87.0 / 81.4 / 85.4 / 38.8 in 48.5 s in v1.3.0).
- ***A. thaliana* chr1+2 (+ rice proteins):** 90.9 / 80.3 / 86.9 / 59.0 in 38.3 s (vs 91.0 / 80.6 / 87.0 / 59.7 in 46.5 s in v1.3.0).
- **Human chr22 spliced lncRNA resistance:** Feeding 963 clean multi-exon Ensembl lncRNAs at 50x depth yields 12/963 (1.25%) new false protein-coding upgrades — 54% fewer than v1.3.0 (26/963, 2.70%).

### 6. Adversarial Nulls & Measured Invariants

- **Standard null suite:** 0/4 on the 4 benchmark nulls (6 Mb random, 11 Mb dinucleotide-shuffled, 6.5 Mb real intergenic, real intergenic plus 1 stray junction) and 0/20 on 20 fresh 2–32 Mb random and 11 Mb leading-gap files (0/24 total).
- **Extended giant random-DNA stress sweep (129 files, 2–48 Mb, GC 0.35–0.68):** 0/43 below 24 Mb and 0/86 at 24–48 Mb (0/129 total, down from 3/86 in v1.3.0).
- **Structural integrity:** 0 internal stop codons and 0 hybrid U2/U12 (GT-AC or AT-AG) introns across all 26 genome assemblies and 4 evidence-guided runs.
- **Thread determinism:** Byte-identical GFF3 output across 1, 16, and 32 threads on *S. pombe* chr III.
- **Contig-order exact-gene Jaccard (v1.4.0 vs v1.3.0; now 100.00% in v1.4.5):** *S. pombe* 98.97% (was 98.84%), *S. cerevisiae* 97.55% (was 96.72%), *C. elegans* 92.28% (was 92.29%), *A. fumigatus* 83.92% (was 93.63%).
- **Reverse-complement exact-gene Jaccard (vs v1.3.0):** *S. pombe* chr III 93.45% (was 94.03%), *A. fumigatus* 81.83% (was 83.06%).

---
