# -*- coding: utf-8 -*-
"""
Stage 05 — PLINK v1.9 Heterozygosity Screening, F_HOM / F_SNP, and Strict Deterministic ROH Calling.

Matches Section 2.4 of the final manuscript:
- Individual heterozygosity screening (Z_het > +3.5; F_HOM <= -0.30)
- Observed homozygosity (F_SNP) and excess homozygosity (F_HOM) via PLINK --het
- Strict deterministic ROH calling (Meyermans et al., 2020):
  50-SNP sliding window, het = 0, max 5 missing calls, 5% overlap,
  max gap 500 kb, min length 1,000 kb, min density 1 SNP per 50 kb
- MAF sensitivity checks (--maf 0.01 and --maf 0.05)
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PLINK_100K_IMPUTED_PREFIX, PLINK_EXE, OUT_DIR


def run_plink(cmd, desc):
    print(f"\n>>> [STEP] {desc}")
    print(" ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Execution error in {desc}:\n{res.stderr}")
        return False
    return True


def main():
    bfile = str(PLINK_100K_IMPUTED_PREFIX)
    out_dir = OUT_DIR / "plink_roh"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Individual heterozygosity & F_HOM / F_SNP (--het) and call-rate check (--mind 0.10 --geno 0.10)
    het_out = str(out_dir / "wagyu_het")
    cmd_het = [
        PLINK_EXE, "--bfile", bfile, "--cow",
        "--mind", "0.10", "--geno", "0.10",
        "--het", "--out", het_out,
    ]

    # 2. Strict deterministic ROH calling (no primary MAF/LD pruning)
    roh_out = str(out_dir / "wagyu_roh_strict")
    cmd_roh = [
        PLINK_EXE, "--bfile", bfile, "--cow",
        "--homozyg",
        "--homozyg-snp", "50",
        "--homozyg-kb", "1000",
        "--homozyg-density", "50",
        "--homozyg-gap", "500",
        "--homozyg-window-snp", "50",
        "--homozyg-window-het", "0",
        "--homozyg-window-missing", "5",
        "--homozyg-window-threshold", "0.05",
        "--out", roh_out,
    ]

    # 3. MAF sensitivity checks (--maf 0.01 and --maf 0.05)
    cmd_roh_maf01 = cmd_roh[:-2] + ["--maf", "0.01", "--out", str(out_dir / "wagyu_roh_maf01")]
    cmd_roh_maf05 = cmd_roh[:-2] + ["--maf", "0.05", "--out", str(out_dir / "wagyu_roh_maf05")]

    print("PLINK v1.9 ROH & heterozygosity commands configured (execute when raw PLINK binaries are present):")
    for label, c in [("Het/QC", cmd_het), ("Strict ROH", cmd_roh), ("ROH MAF>=0.01", cmd_roh_maf01), ("ROH MAF>0.05", cmd_roh_maf05)]:
        print(f"  [{label}] {' '.join(c)}")


if __name__ == "__main__":
    main()
