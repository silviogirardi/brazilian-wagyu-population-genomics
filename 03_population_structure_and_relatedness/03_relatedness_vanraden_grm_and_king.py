import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PLINK_100K_IMPUTED_PREFIX, MASTER_ROH_HMM_CSV, OUT_DIR

BFILE = str(PLINK_100K_IMPUTED_PREFIX)
DADOS_DIR = str(OUT_DIR)
LOGS_DIR = str(OUT_DIR / "logs")
os.makedirs(DADOS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

log_lines = []
def log(msg=""):
    print(msg)
    log_lines.append(str(msg))

# 1. Read .bed (SNP-major) directly in Python (no external plink.exe needed)
fam = pd.read_csv(BFILE + ".fam", sep=r"\s+", header=None)
bim = pd.read_csv(BFILE + ".bim", sep=r"\s+", header=None)
n_ind = len(fam)
n_snp = len(bim)
bytes_per_snp = (n_ind + 3) // 4

log(f"Computing VanRaden GRM and KING-robust kinship from .bed ({n_ind} individuals x {n_snp} SNPs)...")
with open(BFILE + ".bed", "rb") as f:
    magic = f.read(3)
    assert magic == b"\x6c\x1b\x01", f"Unexpected BED magic: {magic}"
    raw = np.frombuffer(f.read(), dtype=np.uint8).reshape(n_snp, bytes_per_snp)

# PLINK BED encoding: 00 -> 0 (hom A1), 01 -> missing (3), 10 -> 1 (het), 11 -> 2 (hom A2)
lut = np.zeros((256, 4), dtype=np.uint8)
code_map = {0: 0, 1: 3, 2: 1, 3: 2}
for b in range(256):
    for k in range(4):
        lut[b, k] = code_map[(b >> (2 * k)) & 0x3]

n_het_ind = np.zeros(n_ind, dtype=np.int64)
n_aa_aa = np.zeros((n_ind, n_ind), dtype=np.int32)
n_opp_hom = np.zeros((n_ind, n_ind), dtype=np.int32)
grm_num = np.zeros((n_ind, n_ind), dtype=np.float64)
sum_2pq = 0.0

chunk = 5000
for start in range(0, n_snp, chunk):
    end = min(start + chunk, n_snp)
    g = lut[raw[start:end]].reshape(end - start, bytes_per_snp * 4)[:, :n_ind]
    
    # KING-robust counts
    het = (g == 1).astype(np.float32)
    h0 = (g == 0).astype(np.float32)
    h2 = (g == 2).astype(np.float32)
    n_het_ind += het.sum(axis=0).astype(np.int64)
    n_aa_aa += (het.T @ het).astype(np.int32)
    n_opp_hom += ((h0.T @ h2) + (h2.T @ h0)).astype(np.int32)
    
    # VanRaden GRM: Z = X - 2p (with missing set to 0)
    gf = g.astype(np.float32)
    valid = (g != 3)
    p = (np.where(valid, gf, 0.0).sum(axis=1) / (2.0 * valid.sum(axis=1))).astype(np.float32)
    poly = (p > 0) & (p < 1)
    if poly.any():
        Z = np.where(valid[poly], gf[poly] - 2.0 * p[poly, None], 0.0)
        grm_num += (Z.T @ Z).astype(np.float64)
        sum_2pq += float(np.sum(2.0 * p[poly] * (1.0 - p[poly])))

rel_mat = grm_num / sum_2pq
iu = np.triu_indices(n_ind, k=1)
grm_offdiag = rel_mat[iu]
grm_diag = np.diag(rel_mat)

denom = n_het_ind[:, None] + n_het_ind[None, :]
king_mat = (n_aa_aa - 2.0 * n_opp_hom) / denom
king_offdiag = king_mat[iu]
king_2phi = 2.0 * king_offdiag

log("\n=== C1: INBREEDING-ROBUST RELATEDNESS SUMMARY (n_pairs = {:,}) ===".format(len(grm_offdiag)))
for name, arr in [
    ("VanRaden GRM (off-diag)", grm_offdiag),
    ("KING-robust kinship (phi)", king_offdiag),
    ("KING-robust 2*phi (rel)", king_2phi),
]:
    log(f"  {name:26s}: mean={arr.mean():.5f}, sd={arr.std():.5f}, median={np.median(arr):.5f}, "
        f"min={arr.min():.5f}, p95={np.percentile(arr, 95):.5f}, max={arr.max():.5f}")

log(f"\nGRM diagonal (1 + F_GRM): mean={grm_diag.mean():.5f}, sd={grm_diag.std():.5f}, min={grm_diag.min():.5f}, max={grm_diag.max():.5f}")

r_grm_king, _ = stats.pearsonr(grm_offdiag, king_2phi)
rho_grm_king, _ = stats.spearmanr(grm_offdiag, king_2phi)
log(f"VanRaden GRM vs KING 2*phi: Pearson r={r_grm_king:.4f}, Spearman rho={rho_grm_king:.4f}")

# Compare F_GRM = diag(GRM) - 1 with F_ped and F_ROH from master CSV
master = pd.read_csv(MASTER_ROH_HMM_CSV)
fam_df = pd.DataFrame({"IID": fam[1].astype(str), "F_GRM": grm_diag - 1.0})
m_merged = master.merge(fam_df, on="IID", how="inner")
m_clean = m_merged[(m_merged["QC_CLEAN"] == True) & m_merged["F_ped"].notna()]
log(f"F_GRM (n={len(m_clean)} clean pedigreed) mean={(m_clean['F_GRM']).mean():.5f} +/- {(m_clean['F_GRM']).std():.5f}")
log(f"  Corr(F_GRM, F_ped): Pearson r={stats.pearsonr(m_clean['F_GRM'], m_clean['F_ped'])[0]:.4f}, Spearman rho={stats.spearmanr(m_clean['F_GRM'], m_clean['F_ped'])[0]:.4f}")
log(f"  Corr(F_GRM, F_ROH): Pearson r={stats.pearsonr(m_clean['F_GRM'], m_clean['STR_F_ROH'])[0]:.4f}, Spearman rho={stats.spearmanr(m_clean['F_GRM'], m_clean['STR_F_ROH'])[0]:.4f}")

summary_df = pd.DataFrame([
    {"estimator": "VanRaden_GRM_offdiag", "mean": grm_offdiag.mean(), "sd": grm_offdiag.std(), "median": np.median(grm_offdiag), "min": grm_offdiag.min(), "p95": np.percentile(grm_offdiag, 95), "max": grm_offdiag.max()},
    {"estimator": "KING_robust_phi", "mean": king_offdiag.mean(), "sd": king_offdiag.std(), "median": np.median(king_offdiag), "min": king_offdiag.min(), "p95": np.percentile(king_offdiag, 95), "max": king_offdiag.max()},
    {"estimator": "KING_robust_2phi", "mean": king_2phi.mean(), "sd": king_2phi.std(), "median": np.median(king_2phi), "min": king_2phi.min(), "p95": np.percentile(king_2phi, 95), "max": king_2phi.max()},
])
summary_df.to_csv(os.path.join(DADOS_DIR, "relatedness_comparison.csv"), index=False)

# Remove large intermediate .rel / .genome files to keep disk clean, keep summary + logs
for ext in [".rel", ".rel.id", ".genome", ".nosex", ".log"]:
    p = TMP_PREFIX + ext
    if os.path.exists(p):
        os.remove(p)

with open(os.path.join(LOGS_DIR, "c1_relatedness_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))
print("\nSaved C1 outputs and logs.")
