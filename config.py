"""Shared generic path configuration for the reproducible analysis package.

Set the environment variable ``WAGYU_DATA_DIR`` to point to your local directory
containing the ABCBRW pedigree and genotype datasets, or place them under ``./data``.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("WAGYU_DATA_DIR", str(REPO_ROOT / "data")))
OUT_DIR = REPO_ROOT / "data_outputs"
FIG_DIR = REPO_ROOT / "figures_out"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Generic input dataset paths (override via WAGYU_DATA_DIR)
PEDIGREE_XLSX = DATA_DIR / "pedigree" / "studbook_pedigree.xlsx"
PEDIGREE_METRICS_CSV = DATA_DIR / "pedigree" / "pedigree_metrics_individual.csv"
MASTER_COHORT_CSV = DATA_DIR / "processed" / "wagyu_master_cohorts.csv"
MASTER_ROH_HMM_CSV = DATA_DIR / "processed" / "individual_roh_and_hmm_master.csv"
PLINK_100K_IMPUTED_PREFIX = DATA_DIR / "genotypes" / "wagyu_100k_imputed"
PLINK_EXE = os.environ.get("PLINK_BIN", "plink")
BEAGLE_JAR = os.environ.get("BEAGLE_JAR", "beagle.jar")
ADMIXTURE_BIN = os.environ.get("ADMIXTURE_BIN", "admixture")
