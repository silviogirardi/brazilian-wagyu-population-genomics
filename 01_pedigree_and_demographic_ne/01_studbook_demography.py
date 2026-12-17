# -*- coding: utf-8 -*-
"""
Stage 01 — National Studbook Demography and Pedigree Depth.

Reproduces Section 3.1 and Table 1 of the manuscript using the ABCBRW
Brazilian full-blood Wagyu studbook (12,610 registered cattle across 52 herds,
1935–2025).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PEDIGREE_XLSX, PEDIGREE_METRICS_CSV, OUT_DIR
from utils import df_to_markdown


def effective_number_of_parents(series: pd.Series) -> float:
    """Compute effective number of parents N_eff = 1 / sum(p_i^2)."""
    counts = series.dropna().value_counts()
    if counts.empty:
        return np.nan
    p = counts / counts.sum()
    return float(1.0 / np.sum(p ** 2))


def summarize_cohort(df: pd.DataFrame, label: str) -> dict:
    """Summarize pedigree depth, completeness, inbreeding, and parent counts."""
    n_animals = len(df)
    eqg_mean, eqg_sd = df["EqG"].mean(), df["EqG"].std()
    pci6_mean = df["PCI_6"].mean() * 100.0 if df["PCI_6"].max() <= 1.0 else df["PCI_6"].mean()
    f_mean, f_sd = df["F_ped"].mean(), df["F_ped"].std()
    f_max = df["F_ped"].max()
    n_sires = df["sire_id"].dropna().nunique()
    n_dams = df["dam_id"].dropna().nunique()
    ns_eff = effective_number_of_parents(df["sire_id"])
    nd_eff = effective_number_of_parents(df["dam_id"])
    return {
        "Period / Metric": label,
        "Registered Animals (N)": f"{n_animals:,}",
        "Mean EqG (SD)": f"{eqg_mean:.2f} ({eqg_sd:.2f})",
        "PCI_6 (%)": f"{pci6_mean:.1f}",
        "Mean F_ped (SD)": f"{f_mean:.3f} ({f_sd:.3f})",
        "Max F_ped": f"{f_max:.3f}",
        "Active Sires / Dams": f"{n_sires:,} / {n_dams:,}",
        "N_s,eff / N_d,eff": f"{ns_eff:.0f} / {nd_eff:.0f}",
    }


def run_pedigree_demography() -> bool:
    print("=" * 80)
    print("STAGE 01: NATIONAL STUDBOOK DEMOGRAPHY (TABLE 1 & SECTION 3.1)")
    print("=" * 80)

    if not PEDIGREE_XLSX.exists() or not PEDIGREE_METRICS_CSV.exists():
        print(f"[INFO] Input files not found under {PEDIGREE_XLSX.parent}.")
        print("       Set WAGYU_DATA_DIR to your local pedigree data directory to run.")
        return False

    print("1. Loading studbook pedigree and individual ENDOG/R metrics...")
    ped = pd.read_excel(PEDIGREE_XLSX, dtype=str)
    pm = pd.read_csv(PEDIGREE_METRICS_CSV, dtype={"SUBJECT": str})
    ped = ped.merge(pm[["SUBJECT", "F_ped", "EqG", "PCI_6"]], on="SUBJECT", how="left")

    # Standardize column names (supports both English and Portuguese raw exports)
    if "birth_year" not in ped.columns and "data_nascimento" in ped.columns:
        ped["birth_year"] = pd.to_numeric(ped["data_nascimento"].str[:4], errors="coerce")
    if "sire_id" not in ped.columns and "registro_pai" in ped.columns:
        ped["sire_id"] = ped["registro_pai"]
    if "dam_id" not in ped.columns and "registro_mae" in ped.columns:
        ped["dam_id"] = ped["registro_mae"]

    ped["EqG"] = pd.to_numeric(ped["EqG"], errors="coerce")
    ped["F_ped"] = pd.to_numeric(ped["F_ped"], errors="coerce")
    ped["PCI_6"] = pd.to_numeric(ped["PCI_6"], errors="coerce")

    sire_counts = ped["sire_id"].dropna().value_counts()
    top10_progeny = int(sire_counts.head(10).sum())
    top10_pct = 100.0 * top10_progeny / max(1, int(sire_counts.sum()))
    print(f"  - Total registered animals: {len(ped):,}")
    print(f"  - Sires with recorded progeny: {len(sire_counts):,}")
    print(f"  - Top 10 sires contribution: {top10_pct:.1f}% ({top10_progeny:,} offspring)")

    rows = [
        summarize_cohort(ped, "All years (1935–2025)"),
        summarize_cohort(ped[ped["birth_year"] < 2000], "Pre-2000"),
        summarize_cohort(ped[(ped["birth_year"] >= 2000) & (ped["birth_year"] <= 2024)], "2000–2024"),
        summarize_cohort(ped[(ped["birth_year"] >= 2018) & (ped["birth_year"] <= 2024)], "Contemporary (2018–2024)"),
    ]
    df_tab1 = pd.DataFrame(rows)

    csv_out = OUT_DIR / "Table1_Studbook_Demography.csv"
    md_out = OUT_DIR / "Table1_Studbook_Demography.md"
    df_tab1.to_csv(csv_out, index=False)
    with open(md_out, "w", encoding="utf-8") as fh:
        fh.write("# Table 1. Demographic and Genealogical Indicators of the Brazilian Full-Blood Wagyu Studbook\n\n")
        fh.write(df_to_markdown(df_tab1))
        fh.write("\n\n*EqG: Equivalent complete generations; PCI_6: Pedigree completeness index at generation 6; N_s,eff / N_d,eff: Effective numbers of sires and dams.*\n")

    print(f"\n2. Exported Table 1 to:\n  - {csv_out}\n  - {md_out}")
    print("STAGE 01 COMPLETED SUCCESSFULLY.")
    return True


if __name__ == "__main__":
    sys.exit(0 if run_pedigree_demography() else 1)
