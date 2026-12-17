# Brazilian Full-Blood Wagyu Population Genomics & Pedigree Analysis

Reproducible analysis scripts and aggregate summary outputs supporting the manuscript:  
**"Unraveling the Genomic Landscape of Full-Blood Wagyu Cattle in Brazil"** (*submitted to Journal of Animal Breeding and Genetics*).

> [!NOTE]
> This repository contains analytical, bioinformatic, statistical, and figure-generation code plus aggregate summary outputs. Individual-level studbook and genotype files are managed by the Associação Brasileira dos Criadores de Bovinos das Raças Wagyu (ABCBRW) and are available under institutional agreement.

---

## Repository Structure

```text
brazilian-wagyu-population-genomics/
├── README.md
├── LICENSE
├── .gitignore
├── config.py
├── utils.py
├── requirements.txt
├── 01_pedigree_and_demographic_ne/
│   ├── 01_studbook_demography.py
│   ├── 02_genotyped_cohort_representativeness.py
│   └── 03_demographic_ne_hill_and_crow_kimura.py
├── 02_genomic_qc_and_imputation/
│   ├── 01_plink_id_harmonization_and_qc.py
│   ├── 02_beagle_imputation_and_masking_validation.py
│   └── 03_beagle54_imputation_runner.py
├── 03_population_structure_and_relatedness/
│   ├── 01_run_admixture_k2_to_k20.sh
│   ├── 02_mds_admixture_and_fst.py
│   └── 03_relatedness_vanraden_grm_and_king.py
├── 04_trio_gametic_ld_and_rarefaction/
│   ├── 01_trio_gametic_ld_and_rarefaction.py
│   └── 02_beagle_trio_phasing_and_ld_decay.py
├── 05_roh_hmm_hbd_and_temporal_ne/
│   ├── 01_plink_roh_and_heterozygosity_qc.py
│   ├── 02_eight_state_hmm_hbd_and_temporal_ne.py
│   ├── 03_ancova_spearman_conditional_hbd_and_block_bootstrap.py
│   └── 04_roh_and_ne_validation.R
├── 06_autozygosity_islands_and_neutral_drift/
│   └── 01_roh_islands_and_ensembl_annotation.py
├── 07_publication_figures/
│   └── generate_revised_figures.py
└── data_outputs/
    ├── relatedness_comparison.csv
    ├── ancova_100k_vs_50k.csv
    ├── correlations_spearman_pearson_eqg.csv
    ├── temporal_ne_block_bootstrap.csv
    ├── snp_reconciliation.txt
    ├── correlations_fped_roh_hmm.csv
    ├── empirical_autozygosity_islands_strict.csv
    └── summary_state_of_the_art.json
```

---

## Software Environment

- **Python:** 3.12+ (`pip install -r requirements.txt`)
- **R:** 4.3.2
- **External CLI tools:** PLINK v1.9, Beagle 5.4, ADMIXTURE v1.3.0, ENDOG v4.8

---

## Usage

1. Install Python dependencies (`pip install -r requirements.txt`) and ensure R 4.3.2, PLINK v1.9, Beagle 5.4, ADMIXTURE v1.3.0, and ENDOG v4.8 are available on `PATH` (or configure paths in `config.py`).
2. Place the restricted ABCBRW pedigree and genotype datasets under `./data` or set `WAGYU_DATA_DIR`:

```bash
export WAGYU_DATA_DIR=/path/to/wagyu_data
```

3. Run the modules sequentially from `01_pedigree_and_demographic_ne/` through `07_publication_figures/`. Summary tables are saved to `data_outputs/` and 300 DPI figures to `figures_out/`.
