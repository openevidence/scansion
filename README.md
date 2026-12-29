# SCANSION

[![Paper](https://img.shields.io/badge/Paper-SCANSION.pdf-b31b1b.svg)](https://github.com/openevidence/scansion/blob/main/paper/SCANSION.pdf)

https://github.com/user-attachments/assets/a731adfb-f17b-4656-88f0-ac0be8573704

**Zero-retrain eukaryotic and prokaryotic gene prediction with zero tuning knobs.**

SCANSION (v1.7.2) predicts protein-coding genes from raw genomic FASTA (`.fa`, `.fna`, `.fa.gz`) with a bundled universal neural model (folded INT8 on CPU, automatic CUDA FP16 with `onnxruntime-gpu`) and a self-calibrating C++20/OpenMP decoder (`pip install scansion`). Pass `--model ab-initio` for training-free or code-6 runs; RNA-seq and protein hints enter the same model.

![SCANSION v1.4.0 Benchmark Overview](figures/fig_v140_benchmarks.png)


## Known issues (1.7.2)

*(Items 3–5 below carry forward earlier v1.4.3–v1.4.5 baseline notes that predate the v1.7.0 tandem-repeat and reversed-DNA reductions summarized below.)*

- **Hard-masked genomes are fixed for long masked blocks (maize, human) and not for dense short ones:** On WindowMasker-masked *F. graminearum* (7.02% `N`, 108,185 ~19-bp runs hitting 92% of genes), v1.4.4 reaches 12.78 exon F1 vs 64.38 unmasked (reverse-complement agreement 0.62 in 1.4.4, now 1.0000 in 1.4.5 via input canonicalization; still near the 1.2-nat splice gate). Prefer unmasked or soft-masked FASTAs for dense short masks.
- **Sites with `N` inside splice WAM windows:** Placing `N` in the splice windows of 50%–90% of reference introns keeps splicing ON (66.32 to 63.25 exon F1), whereas at 100% the Stage-1 gate sits at 1.195 vs 1.2 and flips OFF (7.70 vs 70.06 in 1.4.3, where `N` acted as an intron marker; real masks hit 1%–11% of introns).
- **False genes on non-coding sequence once the Stage-0 gate is bypassed:** Standalone 0-gene results (26 of 35 null files, plus 160 Mb dinucleotide-shuffled DNA) reflect early whole-file exit via the Stage-0 gate (`below_stage0_oof_kraft`), not decoded filtering. Once Stage 0 does not stop the run:
  - Inside intact human `hsapiens_chr19` 0-CDS RepeatMasker LTR blocks (3.50 Mb), SCANSION 1.4.3 calls 41 false genes (11.7/Mb, 1.74% bp) vs. Helixer 0.3.8 at 1 (0.3/Mb) and AUGUSTUS 3.5.0 at 11 (3.1/Mb) (while calling fewer than AUGUSTUS on LINE 2 vs. 13, Satellite 0 vs. 24, and pseudogenes 61 vs. 78; Helixer 1, 1, 57).
  - Spiking 500 kb dinucleotide-shuffled (`gc48`), `rmsk_line`, and `rmsk_ltr` contigs into real *F. graminearum* (`fgraminearum_full`) yields 8 (16.0/Mb), 15 (30.0/Mb), and 7 (14.0/Mb) false genes (1.4.3). Across 5 seeds (`[0, 101, 202, 303, 404]`), 1.4.4 is slightly worse (`[31, 31, 29, 29, 29]` to `[33, 33, 31, 31, 28]`; 6-contig `N`-pattern spike `[24, 24, 22, 24, 22]` to `[25, 25, 24, 25, 24]`) because genome-wide statistics shift when unread `N` bases are excluded.
  - Appending 5, 50, or 160 Mb Markov-1 dinucleotide-matched random contigs to *F. graminearum* yields 57, 329, and 428 false genes in 1.4.3 (and a 7.3% drop in real-contig calls at 160 Mb). On an independent 3-seed draw (`[0, 101, 202]`), 1.4.4 is also slightly worse because genome-wide statistics shift when unread `N` bases are excluded: 5 Mb 48/53/50 to 50/53/50, 50 Mb 288/326/285 to 297/337/286, and 160 Mb 447/447/447 to 471/471/471 (+5.4%).
  - Standalone degraded coding-period arrays trigger EM self-training false positives: `CGGCAG_div30` = 709 (85.9% bp) and `CGGCAG_div50` = 1,284 (83.6% bp) vs. Helixer 0–3 and AUGUSTUS 232–528; `CAG_div50` = 1,228 (80.9% bp) and `GAA_div50` = 601 (79.5% bp) (no incumbent run; on `CAG_div30`/`GAA_div30`, AUGUSTUS calls 496/158 and Helixer 0/0). All four drop to 0 when spiked into *F. graminearum*.
  - Reversed (non-complemented) 5 Mb *F. graminearum* DNA yields 3,045 single-exon calls vs. AUGUSTUS 400 and Helixer 1. Standalone `degraded_real_L1_div15` sits on a Stage-0 knife-edge (original seed 91; 3 fresh seeds 0/0/0; spiked into *F. graminearum* 1).
- **Large fragmented high-TE plant assembly (fixed in v1.6.0):** ACGT-budgeted EM sampling (64 Mb target ACGT) restores fragmented maize `zmays_chr10_152mb_n50_50kb` (152.4 Mb, 3,071 contigs, N50 52.3 kb) from 0.00 / 0.00 in v1.5.0 to 37.83 / 13.05 (`ab-initio`) and 67.82 / 43.72 (`universal`), exceeding Helixer 0.3.8 (39.31 / 22.30).
- **Splicing enabled on an intronless genome:** On intronless kinetoplastid *Leishmania major* Friedlin (`lmajor_full`, 32.9 Mb, 0 reference introns), 1.4.3 erroneously enables splicing (`splicing_enabled=True`), scoring 67.75% exon F1 / 70.06% gene F1.
- **Reverse-complement and contig-order invariance (whole-assembly exact in 1.4.5; residual edit sensitivity):** Whole-assembly reverse-complementation and contig reordering now yield 1.0000 exact-gene agreement (0 differing genes) across all six tested whole genomes (*E. coli*, *S. cerevisiae*, *F. graminearum*, *Z. mays* chr10, *U. maydis*, and *L. major*) as well as active `--rna` and `--proteins` runs via fixed internal contig canonicalization. Because residual inner-step asymmetry remains (uncanonicalized Layer-1 RC agreement: 0.9973 *E. coli*, 0.9762 *S. cerevisiae* vs 0.9935 in 1.4.4, 0.9422 *F. graminearum*, 0.7504 *Z. mays* chr10 vs 0.2903), terminal-base edits that flip a contig's chosen orientation can still move calls (11 genes on *E. coli*, 94 on *S. cerevisiae*; ~5%–6% borderline calls on *F. graminearum* even without flipping). 3-run repeat determinism remains exact (0.0 pp, bit-identical GFF3).
- **Vertebrate 5-seed gene-structure variability:** Across 5 seeds, chicken chr10 flips 30.0% of complete gene models (vs 30.4% in v1.5.0), while exon F1 stays within 84.9–85.3 (3%–4% exon flips).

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
- **Measured trade-offs:** Open-suite Nt F1 dips on *H. sapiens* (−0.80), *A. mellifera* (−0.33), *G. gallus* (−0.25), and *X. tropicalis* (−0.24) while exon/gene rise on all 9/9. Secondary dips occur on *T. gondii* (−4.13/−3.74, Nt −1.47), `amr_plasmid` (−1.00), *L. major* (−0.58), `val_petromyzon` (−0.43 ex, −1.10 Nt; +1.35 gn), chicken N50 Nt (−0.59), forced `--gcode 1` `GAA_div30`/`reversed_yeast`, `append_160mb` (3 to 4), and INT8/FP32 Jaccard (0.971 to 0.966).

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
- **Blind unseen-genus sealed sweep (`gen_2` Slot 2, 16 genomes, 0 overlap):** Sweeps v1.5.0 16/0/0 on Exon (+2.48 pp to **78.98**), Intron (+1.99 to **82.72**), Gene (+5.35 to **46.44**), and speed (1.57x faster, 358.5 s on 8t CPU), and beats H100 Helixer 0.3.8 on **5/5** accuracy metrics (4/5 CI > 0: Exon +5.00, Intron +6.77, Gene +6.25, CDS Ov50 +2.60; Nt +0.44) at 2.69 vs 6.47 GiB RSS.
- **Per-clade sealed wins & zero Markov-1 false genes:** Wins 16/20 clade metrics vs Helixer (5/5 vertebrates, invertebrates, fungi; land-plant Intron +0.37, still trailing −1.65 exon / −7.03 gene after +5.82 / +11.07 jumps over v1.5.0). Calls **0** false genes across 11/11 Markov-1 nulls (up to 160 Mb spikes, turnover 4.8%–18.3%); Nt Sn (−1.20) and CDS Ov50 Sn (−2.57) dip.
- **All 9 open eukaryotes improve (+2.54 exon / +5.74 gene F1):** Mean open eukaryotic F1 climbs 76.15 / 49.43 to **78.69 / 55.17**, beating Helixer 0.3.8 (75.54 / 49.32) by +3.15 / +5.85 (8 non-maize 79.97 / 56.23; human gene F1 +8.83 pp to 44.55, poplar exon 79.45). All 5 held-out validation genomes gain +1.7 to +7.5 pp exon (+1.5 to +12.0 pp gene); yeast hits 88.00 / 89.34.
- **Fragmented maize fixed and `--model ab-initio` preserved:** ACGT-budgeted EM (64 Mb target ACGT) lifts fragmented maize 0.00 / 0.00 to **67.82 / 43.72** (`ab-initio` 37.83 / 13.05; Helixer 39.31 / 22.30). Restored dinucleotide-shuffled decoys (10 Mb ACGT cap) keep `ab-initio` intact on code-6 ciliates (*P. tetraurelia* 70.81 / 46.62, *T. thermophila* 74.89 / 48.64) and *Peromyscus* (65.62 / 9.53).
- **Same-host speed and whole-tree RSS (`--universal-hook`):** Paired 16t runs speed up 1.05x–1.75x (human 594 to 340 s, 250-Mb chr1 1.25x; 8t: 1.29x–1.57x). Large-genome whole-tree RSS stays within run spread (medians −2.3% to −5.8%, per-pair −13.7% to +14.2%; 250-Mb chr1 8.79 to 8.28 GiB; 8t −7.0% to +3.2%); small genomes rise (+30.4% *E. coli*, +13.2% yeast).
- **Grid invariance, validation, and cliffs:** Non-`N` coprime-to-3 grids give 0 diffs under +100 kb `N` on intact genomes (*S. cerevisiae*, *E. coli*, `CAG_div30`, T4, *M. florum*) and +1 `N`, cutting fragmented +100 kb `N` diffs (*F. gram* N50 10 kb 1,513 to 83; chicken 405 to 14 ab-initio; 4 universal). `--gcode` checks `auto`, 1, 4, 6, 11; 8 cliffs remain (+60-bp window / 180-bp offset).
- **Appended stability and null trade-offs:** Appended 5 / 50 / 160 Mb universal extra calls drop 2 / 13 / 30 to **0 / 1 / 3** (Jaccard 0.958 / 0.899 / 0.863; random 2 / 24 / 160 Mb: 0 / 0 / 0). On reversed DNA (`w_body = 0.076`), `reversed_5mb` rises 448 to 2,574 (`ab-initio` 3,045 to 3,213) and `reversed_yeast --gcode 1` 1,344 to 2,114 (15 open nulls excl. `reversed_yeast`: 2,974 to 5,208 auto).
- **Additional minor trades:** Shifts occur on `CGGCAG_div50` (929 to 1,229), `CAG_div50` (1,190 to 1,224), `GAA_div30/50_g1` (381/363 to 411/396; 15 `--gcode 1` nulls 3,718 to 6,015), spikes (1 to 2), 5-seed flips (0.00146 / 0.00778), *S. acidocaldarius* (−0.68), *M. florum* (−0.32), and `ab-initio` (15 nulls drop 7,118 to 6,594; append 5/50 Mb 51/337 to 67/367).

#### Sealed Unseen-Genus Eukaryotic Suite (`gen_2`, v1.6.0 Slot 2; 16 Genomes, 526.9 Mb, 64,326 Loci, 0 Genus Overlap)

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
- **Blind unseen-genus sealed evaluation (`gen_2`, 16 genomes, 0 overlap):** Across 16 unseen-genus eukaryotes (4 vertebrate, 4 invertebrate, 4 land plant, 4 fungi; 526.9 Mb, 64,326 loci, 0 code-6 refusals, 0 internal stops across 66,420 genes), v1.5.0 sweeps v1.4.5 16/0/0 on all 5 metrics and beats H100 Helixer 0.3.8 on 4/5 metrics on 8 CPU threads: Intron +4.78 pp (95% CI +0.57 to +9.77), Exon +2.52 pp (−1.61 to +7.00), Gene +0.89 pp (−6.62 to +7.87), CDS Ov50 +0.48 pp (−2.83 to +3.18); Nucleotide −1.04 pp (−3.91 to +1.45).
- **Per-clade sealed breakdown and nulls:** Beats Helixer on 4/5 vertebrate, 5/5 invertebrate (+10.1 exon / +11.4 gene), and 5/5 fungal metrics (+5.2 exon / +6.2 gene); land plants jump +18.3 to +27.2 pp over v1.4.5 yet trail Helixer (−7.5 exon / −18.1 gene). Sealed shuffle/RC/repeat/standalone nulls call 0 FPs; embedded spikes drop 34 to 1 (10 Mb) and 144 to 2 (160 Mb; turnover 5.2%–25.2%).
- **Open benchmarks and nulls:** On the 9 open genomes, mean exon / gene F1 rises 59.46 / 28.40 to **76.15 / 49.43**, all 5 validation genomes gain +4.7 to +30.6 pp, and *S. cerevisiae* hits 86.39 / 87.93. Open nulls drop 58.2% auto (7,118 to 2,974, counting 2 refused code-6 nulls) and 47.8% (3,718) under `--gcode 1`; appended 5 / 50 / 160 Mb host Jaccard hits 0.959 / 0.889 / 0.844.
- **Streaming memory and GRCh38.p14 scale:** On 16 CPU threads, a 250-Mb human chr1-length run peaks at 7.34 GiB RSS (vs 6.78 GiB `ab-initio`). On pre-split commit `34ed8b5c` (pooled splice weight; identical streaming I/O), whole 3.09 Gb human GRCh38.p14 calls 19,228 genes in 114.2 min on 32 CPU threads (7.24 GiB Python / 19.65 GiB peak RSS).
- **Cutoff and genetic-code scope:** Symmetric Stage-3 shuffled decoys drop ~140x, so the fixed 2.5-nat floor (`coding_nats >= 4.0`) is typically operative (18/27 real open targets). Genetic code 6 is refused loudly with exit 2 and no output file (0 Table-6 training genomes; use `--model ab-initio`, where *P. tetraurelia* scores 70.98 / 46.83 and *T. thermophila* 74.49 / 47.70).
- **Runtime, scratch, and PR #10:** Default universal runs ~8.9x slower than `ab-initio` on 16 CPU threads (up to 18.8x on *T. gondii*) and uses ~10 B/bp `$TMPDIR` scratch (up to ~21–23 B/bp on < 10 Mb genomes). Includes locus-scoped GTF/GFF3 evidence grouping (PR #10) and leaves 7 open constant cliffs.
- **Measured trade-offs:** Small dips occur on Table-4 *M. florum* (95.82 to 95.12 exon F1), Table-4 *M. pneumoniae* (77.06 to 75.11), phage T4 (86.51 to 85.61), `CAG_div30` (22 to 24 false calls), and `GAA_div30` under forced `--gcode 1` (152 to 381).

#### Sealed Unseen-Genus Eukaryotic Suite (`gen_2`, v1.5.0 Slot 1; 16 Genomes, 526.9 Mb, 64,326 Loci, 0 Genus Overlap)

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

## Architecture

SCANSION runs one unified seven-step pipeline across bacteria, archaea, fungi, invertebrates, plants, and vertebrates (steps 1–6 form the `--model ab-initio` core; step 7 adds the default bundled universal neural fusion):

1. **Repeat masking and GC binning:** An order-independent 3-hash saturating 8-bit canonical k-mer counter (k = 15 to 20, 384 MB transient) with packed 7-bit dinucleotide entropy clamping flags dispersed repeats via GC-stratified Poisson thresholds, paired with O(1)-RAM 2048-bp GC binning (3.0 B/bp persistent memory).
2. **Stop-conditioned coding model:** A 3-periodic 2-component 5th-order dicodon coding mixture (Tables 1/11, 4, and 6) is scored against the matched 5th-order interpolated null, composition-aware tandem envelope, and strand-averaged bidirectional 3-state non-coding HMM.
3. **Biophysical boundary potentials:** Universal Turner (2004) RNA duplex stacking affinities (U1, U11, U2 branchpoint, 16S anti-Shine-Dalgarno), WAMs (donor −1:+5 pairing, acceptor AGEZ, −36 to +6 bp start context), and stationary 8-scale bidirectional IIR gradients (3 to 6561 bp) are calibrated via exact Bayes-shifted cross-fitted IRLS and Plackett–Luce start choice.
4. **Exact sparse event-space DP and final-pass FB-MEA:** Separate U2 (GT/GC–AG) and U12 (AT–AC) banks, 6 split-codon phase states, exact stop-bounded semi-Markov exon lists, and monotone hulls drive EM training, followed by a final-pass exact Forward–Backward MEA decoder over Erlang-2, geometric, and 10-term Gamma–Laplace polymer intron kernels.
5. **Out-of-fold regime selection:** Overlap-free 2-fold out-of-fold seed scoring certifies genuine coding signal, stratified 4 Mb ACGT comparison selects the genetic code (Tables 1, 4, and 6), and nested spatially held-out comparison decides whether to enable splicing (note: in 1.4.3 this erroneously enables splicing on intronless *L. major*; see Known issues).
6. **Shuffled-decoy score calibration:** Length-matched Altschul–Erickson dinucleotide-shuffled decoys sampled evenly across all contigs (capped at 10 Mb ACGT) calibrate the final score threshold against `--fdr` on a common coding-plus-boundary scale.
7. **Single-pass universal neural fusion (default `--model universal`):** Over a single child process `--universal-hook`, the bundled 2.31 MB folded INT8 (4.64 MB CUDA FP16) 16.4-kb-context dilated ResNet streams 7-channel body, intron-vs-intergenic, and boundary tracks, fits spatially split 2-fold out-of-fold BIC-gated site weights, biological-exon `w_body = dll_net / (dll_base + dll_net)`, and specificity-gated intron weight `s_int`, and decodes symmetrically on contigs and decoys.

---

## Installation & Quick Start

```bash
pip install scansion
```

Requires a C++20 compiler (`g++` or `clang++`; OpenMP optional for multi-threading) when building from source.

### CLI

```bash
# Default universal mode (zero species flags, automatic genetic-code and splicing detection; add --model ab-initio for fast training-free mode)
scansion predict genome.fa.gz -o predictions.gff3 --gtf predictions.gtf --faa proteins.faa -t 16

# With RNA-seq (GTF/GFF3, 5-column junction TSV, or STAR SJ.out.tab) and/or proteins
scansion predict genome.fa -o predictions.gff3 --rna SJ.out.tab --proteins hits.tsv -t 16

# Explicit genetic code override if desired (--gcode auto|1|4|6|11)
scansion predict mycoplasma.fa -o predictions.gff3 --gcode auto --faa proteins.faa -t 8
```

### Python API

```python
import scansion

res = scansion.annotate(
    "genome.fa.gz",
    output_gff3="predictions.gff3",
    rna="SJ.out.tab",
    proteins="proteins.gff3",
    genetic_code="auto",
    threads=16,
)
print(len(res.genes), res.diagnostics.genetic_code, res.diagnostics.splicing_enabled)
```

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

## Honest Limitations

1. **Human chr21 standalone dip and AUGUSTUS gap:** Standalone *H. sapiens* chr21 exon F1 moved from 24.2 to 21.0 (gene F1 rose 2.3 to 3.1; whole-GRCh38 chr21 rose 26.8 to 26.9). On chr22, *ab initio* SCANSION reaches 50.1 exon F1 vs 62.4 for pretrained AUGUSTUS (72.5 with mouse proteins).
2. **Whole-GRCh38 peak memory and gene-count context:** Full 3.1 Gb GRCh38 peak RSS is 14.55 GiB (+0.01 GiB vs 14.54 GiB in v1.3.0), while wall time drops 1.29x (446.2 s to 345.0 s). *Ab initio* whole-GRCh38 calls 14,166 genes and whole *A. thaliana* calls 36,623 (vs ~27.5k annotated) because *ab initio* decoding splits some long loci without RNA or protein guidance.
3. **Order and strand sensitivity:** Deterministic block sampling and tile-boundary tie-breaking yield 83.9%–99.0% exact-gene Jaccard under contig reordering (*A. fumigatus* dipped from 93.63% to 83.92%) and 81.8%–93.5% under reverse-complementation.
4. **Isolated plasmids:** Small or mosaic standalone plasmids such as 106 kb `NC_016839.1` can exit cleanly at Stage 0 (`termination_reason: below_stage0_oof_kraft`); annotating plasmids with their host chromosome recovers them.
5. **Prokaryote specialist gap:** On the internal standard-code bacterial panel, SCANSION trails Prodigal by 0.2–2.9 gene F1; on the independent set, it trails by 4.16 pp on *P. aeruginosa* PAO1 (86.39 vs. 90.55), 5.21 pp on archaeon *S. acidocaldarius*, 1.62 pp on phage T4, and 8.01 pp on standalone plasmid `p4C141` (on Code-4 *M. genitalium*, SCANSION hits 91.9 vs default Prodigal 17.8 and `-g 4` Prodigal 90.0).
6. **Small dips on evidence-guided *S. pombe* and *B. theta*:** Evidence-guided *S. pombe* (+RNA) dipped slightly from 90.2 to 89.6 exon F1, and *B. thetaiotaomicron* moved from 85.2 to 84.6 gene F1. GeneMark-ES was not benchmarked because it is license-gated.
7. **Zero tuning knobs (not strictly zero constants):** Fixed numerical and regularization constants remain inside the C++ core (listed below). Very short contigs (< 30–100 kb) with fewer than ~20 confident genes return 0 genes; one genetic code and splicing decision is applied per run, emitting one CDS isoform per locus.
8. **Degraded coding-period repeats:** On 500 kb synthetic arrays, AT 65%, AT 72%, AATG 70%, and CAG 75% call 0 genes in both versions. On five degraded coding-period arrays (v1.4.3 vs v1.4.2): CAG 60% 83 vs 95, CAG 65% 46 vs 50, GAA 70% 173 vs 177, CAG 70% 192 vs 137, and CGGCAG 70% 670 vs 28 (the latter two sit near the 0.6757 KL boundary).

<details>
<summary>Fixed internal constants (v1.4.3)</summary>

- Minimum intron length: 25 bp; intron-open probability cap: 0.08; recent-stop operon gate: −6.0 nats.
- 5th-order null Dirichlet shrinkage: 64 / 256 / 1024 / 4096; blend weight: squared non-coding fraction; initial seed-coverage factor: 0.65.
- Tandem EMA false-trigger budget: 1 per 100 kb across 12 periods (with 0.99 saturation guard and 0.995 match-probability ceiling); packed 7-bit dinucleotide entropy repeat clamp; 3-state non-coding HMM dwell: 256 bp; non-coding KL gate: 0.015 nats/bp; atypical coding KL gate: 0.02 nats/codon.
- Calibrator clamps: 10.0 (splice) and 9.5 (start); Plackett–Luce ridge: 40, clamp: ±3.5; FB-MEA posterior keep floor and 10-term Gamma–Laplace polymer SOE kernel; 150 Mb stratified-EM trigger.

</details>

---

## Citation & License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See `CITATION.cff` and `LICENSE`.
