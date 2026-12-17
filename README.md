# Brazilian Full-Blood Wagyu Population Genomics

Analysis scripts and summary outputs for the manuscript *"Unraveling the Genomic Landscape of Full-Blood Wagyu Cattle in Brazil"* (submitted to *Journal of Animal Breeding and Genetics*).

## Contents

- `01_pedigree_and_demographic_ne/` — Studbook demography, genotyped cohort representativeness, and demographic $N_e$ (Hill, Crow & Kimura).
- `02_genomic_qc_and_imputation/` — PLINK ID harmonization, QC, Beagle 5.4 imputation (50K to 100K), and masking validation.
- `03_population_structure_and_relatedness/` — ADMIXTURE ($K = 2\text{–}20$), MDS, $F_{\text{ST}}$, VanRaden GRM, and KING-robust relatedness.
- `04_trio_gametic_ld_and_rarefaction/` — Trio phasing, parent-of-origin gametic assignment, sire rarefaction, and LD decay fitting.
- `05_roh_hmm_hbd_and_temporal_ne/` — Strict ROH calling, 8-state HMM-HBD, ANCOVA, Spearman correlations, and temporal $N_e$ with sire-cluster block bootstrap (plus R validation script).
- `06_autozygosity_islands_and_neutral_drift/` — Empirical ROH islands ($\ge 30\%$ incidence) and Ensembl ARS-UCD1.2 gene annotation.
- `07_publication_figures/` — Scripts to reproduce the main and supplementary figures.
- `data_outputs/` — Aggregate summary tables supporting the manuscript.

## Requirements

- Python 3.12+ (`pip install -r requirements.txt`)
- R 4.3.2 (`tidyverse`, `data.table`, `boot`)
- PLINK v1.9, Beagle 5.4, ADMIXTURE v1.3.0, ENDOG v4.8

## Usage

Set `WAGYU_DATA_DIR` to the directory containing the input files (or place them under `./data`, see `config.py`) and run the scripts sequentially from `01_` to `07_`:

```bash
export WAGYU_DATA_DIR=/path/to/wagyu_data
```

## Data Availability

Individual-level pedigree and genotype data are managed by the Associação Brasileira dos Criadores de Bovinos das Raças Wagyu (ABCBRW) and are available under institutional agreement.
