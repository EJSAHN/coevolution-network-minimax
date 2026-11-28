# Coevolution Network Minimax

Reproducible mathematical and empirical analysis code for **Nested host-pathogen networks: monotone-link bounds and the limits of host-mixture protection**.

## Overview

This repository provides a complete, self-contained Python pipeline evaluating **65 experimental quantitative host-pathogen interaction matrices** (47 experimental plant-parasite matrices spanning 16 parasite species, 40 of which include independent biological replicates, plus an 18-matrix single-host *Pseudomonas aeruginosa* PAO1-bacteriophage comparator) alongside **2 published logistic-fit model matrices** (*Podosphaera xanthii* `moury_M10`/`M11`) retained explicitly as empirical negative controls:

1. **Proposition 1 (Monotone-Link Vanishing, Exact Joint Resistant-Frontier Bound, and Conditional Global-Topology Decoupling):** Solves each cross-infection matrix as a two-player zero-sum minimax game via HiGHS linear programming with symmetric two-stage lexicographic tie-breaking (`tol = 1e-12`), computes exact all-pairs two-host mixtures in worst-case `O(P log P)` time via a convex upper-envelope scan, proves `0 <= delta_mix <= m_cross_joint <= m_cross_max` with `delta_mix > 0 iff m_cross_joint > 0`, and verifies conditional off-frontier decoupling against exact counterexamples (`UT4`).
2. **Exact Rank-Crossover Invariance, Monotone-Link-Adjusted Modularity (`Q_mono`), & Nestedness Metric Audit:** Separates strictly scale-invariant 2x2 rank-reversal counts from nonparametric alternating-isotonic (PAVA) monotone-link-adjusted residual modularity (`Q_mono`, matched `max_iter = 35` on observed and permutation draws, balanced zero-main-effect block positive controls, and multi-regime non-exchangeable noise stress tests in `UT2`). Explicitly contrasts standard fill-based WNODF (`vegan::nestednodf`), abundance-based WNODA, literal fill-only `WINE_fillonly` (`bipartite::wine`), and marginal-sum tie-broken `WINE_tiebroken` (`UT1`).
3. **Zero-Singleton Biological Replicate-Split Validation, Variance-Scaling Controls, Matched-Budget Threshold Sweeps & Virulence-Breadth Covariance:** Evaluates cross-replicate `r_mono`, worst-case gain, and mean-disease cost across all `N = 40` biological-unit matrices (`K = 14` species, 100% of retained cells with `min_reps >= 2`, zero singleton reuse) against three matched replicate-noise controls (variance-calibrated Gaussian, additive + residual bootstrap, and monotone-nonlinear + residual bootstrap), strictly disjoint 3-way splits (`min_reps >= 3`), and a full post-hoc `r_mono` cutoff sensitivity curve (`0.00..0.70`), paired with matched unstructured random-GxG controls for outer 50/50 `m_cross_joint` correlations, matched-budget Curveball (`N = 200`) threshold sweeps, and exact virulence-breadth covariance decomposition (`UT5-UT6`).

## Protocol & Revision Transparency

- The species-level pilot/held-out split (`protocol/split_lock.json`, SHA-256 `4a143380e89190daadd550b6bcc58339f96120e020031a2a43daade9149f8db6`) and original pre-analysis plan (`protocol/preanalysis_protocol.json`, SHA-256 `5ae3ccc277d8824a42d9538773fdd94690d286ed9c50c3e396edd88f135f94e1`) were **locally frozen via LF-normalized SHA-256 checksums** before held-out execution (not externally registered on OSF).
- Subsequent methodological revisions were recorded transparently while preserving earlier protocol files unmodified: `protocol/protocol_v2_revision_amendment.json` (`28ef2007d462324197e2c5d7fbbe6b2af8fa4b5d851163897f3e76011a76b774`), `protocol/protocol_v3_revision_amendment.json` (`d97d8327b870f15c4423f4503de31f2d57a4258ad1e285e2a6b60c1604a2b0ec`), and `protocol/protocol_v4_revision_amendment.json` (`94c60eac458b95f2ee4054dce3a1a003e68b325cd93837bb9e1719d54b0ad8ae`).
- `.gitattributes` enforces LF line endings on `protocol/*.json` so checksums remain invariant across operating systems.

## Third-Party Open Data Sources

All data are third-party open-access archives licensed under CC0-1.0 or CC-BY-4.0. Raw archive binaries are excluded from Git history via `.gitignore` and are automatically downloaded and SHA-256 verified against `data/raw/expected_sha256.json` when running `code/00_fetch_sources.py`. Harmonized 67 CSV matrices (`data/processed/matrices/*.csv`), compact biological-unit replicate observations (`data/processed/replicate_observations_N40.csv.gz`, SHA-256 `2ee41c115f89dbbdb1caf58eb60cf3a2bdd76280dcd571d35c3300846267ad53`), provenance classifications (`data_origin_type`), and full trait-directionality audits (`data/processed/TRAIT_DIRECTIONALITY_AUDIT.csv`) are included for complete offline reproduction without network access.

| Study | Primary Paper DOI | Canonical Dataset DOI | Distribution | License |
|---|---|---|---|---|
| Moury et al. (2021) Peer Community Journal 1:e44 | `10.24072/pcjournal.51` | `10.5281/zenodo.5167270` | Auto-fetched + SHA-256 verified (`code/00_fetch_sources.py`) | CC-BY-4.0 |
| Caseys et al. (2021) G3 Genes|Genomes|Genetics 11:jkab175 | `10.1093/g3journal/jkab175` | `10.25338/B8Z91N` | Auto-fetched + SHA-256 verified (`code/00_fetch_sources.py`) | CC0-1.0 |
| Dutta et al. (2021) Evolutionary Applications 14:335-347 | `10.1111/eva.13117` | `10.5061/dryad.j3tx95x9m` | Auto-fetched + SHA-256 verified (`code/00_fetch_sources.py`) | CC0-1.0 |
| Mengistu et al. (2025) Plant Disease 109:2102-2113 | `10.1094/PDIS-10-24-2230-RE` | `10.15482/USDA.ADC/28347167.v1` | Auto-fetched + SHA-256 verified (`code/00_fetch_sources.py`) | CC0-1.0 |
| Blatnik et al. (2022) Plants 11:1319 | `10.3390/plants11101319` | `10.5281/zenodo.5521310` | Auto-fetched + SHA-256 verified (`code/00_fetch_sources.py`) | CC-BY-4.0 |
| Laine & Makinen (2018) Evolution Letters 2:126-133 | `10.1002/evl3.48` | `10.5061/dryad.gh337n5` | Auto-fetched + SHA-256 verified (`code/00_fetch_sources.py`) | CC0-1.0 |
| Ruud et al. (2019) The Plant Genome 12:180105 | `10.3835/plantgenome2018.12.0105` | `10.5061/dryad.307cm0h` | Auto-fetched + SHA-256 verified (`code/00_fetch_sources.py`) | CC0-1.0 |
| Hillung et al. (2014) Evolution 68:2467-2480 | `10.1111/evo.12458` | `10.5061/dryad.h443d` | Auto-fetched + SHA-256 verified (`code/00_fetch_sources.py`) | CC0-1.0 |
| Gurney et al. (2017) Molecular Ecology 26:1764-1777 | `10.1111/mec.14008` | `10.5061/dryad.5dk27` | Auto-fetched + SHA-256 verified (`code/00_fetch_sources.py`) | CC0-1.0 |

## Dependencies

Exact tested package versions are listed in `requirements_versions.txt` (Python 3.10+, `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `openpyxl`, `requests`, `PyMuPDF`).

## Quick Reproduction

**1. Complete offline reproduction directly from verified processed matrices and biological replicate observations** (re-runs `UT1-UT6`, all `N = 40` biological replicate-split analyses from scratch, locked held-out validation, Excel S1, and Figures 1-4 without network access):

```bash
python run_all.py --from-processed
```

**2. Full end-to-end reproduction from third-party raw archives:**

```bash
python run_all.py
```

If raw archives are already present in `data/raw/`, skip downloading with:

```bash
python run_all.py --skip-fetch
```

## Repository Layout

- `code/00_fetch_sources.py`: Downloads and SHA-256 verifies all nine open archives.
- `code/01_harmonize_matrices.py`: Harmonizes all 67 complete matrices and writes trait-directionality, provenance, and exclusion audits.
- `code/02_lock_split.py`, `code/02b_freeze_v2_amendment.py`, `code/02b_freeze_v3_amendment.py`, `code/02b_freeze_v4_amendment.py`: Split lock and immutable protocol/revision documentation.
- `code/03_coevolution_theory_lib.py`: Core implementations of Proposition 1, exact 2x2 crossovers, monotone-link-adjusted `Q_mono`, WNODF/WNODA/`WINE_tiebroken`/`WINE_fillonly`, matched-budget Curveball nulls, lexicographic HiGHS minimax LP, worst-case `O(P log P)` exact 2-mix, leakage-free OOS CV, and covariance decomposition.
- `code/03b_unit_tests_and_pilot.py`: Executes synthetic mathematical, positive-block, multi-regime noise stress, and counterexample unit tests `UT1-UT6`.
- `code/04b_replicate_split_validation.py`: Runs zero-singleton biological replicate-split CV, 3-way disjoint splits, three matched replicate-noise controls, and cutoff sensitivity across all `N = 40` matrices (reads raw archives if present or `data/processed/replicate_observations_N40.csv.gz` offline).
- `code/04_run_locked_validation.py`: Runs primary held-out `K = 12` (`N = 39`) experimental analyses, sensitivity scopes (incl. `K = 13` incl. M10/M11, M21 orientation, and WINE variants), and builds the 17-sheet `results/Supplementary_Data_S1.xlsx`.
- `code/06_generate_figures.py`: Generates vector PDF and 300 DPI PNG multi-panel Figures 1-4 and runs PyMuPDF font/geometry checks.
- `protocol/`: Locally frozen split lock, pre-analysis plan, and revision-history JSONs.
- `data/processed/`: 67 harmonized CSV matrices and SHA-256-verified long-form biological replicate observations (`replicate_observations_N40.csv.gz`).
- `results/`: Machine-readable summary CSV/JSON outputs and 17-sheet `Supplementary_Data_S1.xlsx`.
- `figures/`: Publication-grade vector PDFs and 300 DPI PNGs.

## License

Code in this repository is released under the **MIT License** (`LICENSE`). Third-party datasets retain their original open licenses (CC0-1.0 or CC-BY-4.0) listed above.
