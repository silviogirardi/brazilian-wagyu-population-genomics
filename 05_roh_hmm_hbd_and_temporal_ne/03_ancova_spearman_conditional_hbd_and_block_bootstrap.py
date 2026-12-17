import os
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MASTER_ROH_HMM_CSV, OUT_DIR

MASTER_CSV = str(MASTER_ROH_HMM_CSV)
DADOS_DIR = str(OUT_DIR)
LOGS_DIR = str(OUT_DIR / "logs")
os.makedirs(DADOS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

log_lines = []
def log(msg=""):
    print(msg)
    log_lines.append(str(msg))

df = pd.read_csv(MASTER_CSV)
log("=== SAMPLE SIZE AUDIT ===")
log(f"Total unique genotyped animals: {len(df)}")
log(f"QC_CLEAN == True: {(df['QC_CLEAN'] == True).sum()}")
clean = df[df["QC_CLEAN"] == True].copy()
log(f"QC_CLEAN with non-null F_ped: {clean['F_ped'].notna().sum()}")
log(f"QC_CLEAN with non-null F_ped & EqG >= 2.0: {((clean['F_ped'].notna()) & (clean['EqG'] >= 2.0)).sum()}")
log(f"QC_CLEAN with birth_year 2007-2024: {((clean['birth_year'] >= 2007) & (clean['birth_year'] <= 2024)).sum()}")
cohort = clean[(clean["birth_year"] >= 2007) & (clean["birth_year"] <= 2024)].copy()
log(f"Cohort 2007-2024 with non-null F_ped: {cohort['F_ped'].notna().sum()}")
log(f"Cohort 2007-2024 with EqG >= 2.0: {(cohort['EqG'] >= 2.0).sum()}")
log(f"panel_raw counts in clean (n={len(clean)}):\n{clean['panel_raw'].value_counts(dropna=False).to_string()}")

# ==============================================================================
# C3: ANCOVA (100K vs 50K) adjusting for birth_year and EqG, heterogeneous var
# ==============================================================================
log("\n=== C3: ANCOVA (100K vs 50K) adjusted for birth_year and EqG ===")
anc_df = clean[clean["birth_year"].notna() & clean["EqG"].notna() & clean["panel_raw"].notna()].copy()
anc_df["is_50k"] = (anc_df["panel_raw"] != "100K_Direct").astype(int)
anc_df["birth_c"] = anc_df["birth_year"] - anc_df["birth_year"].mean()
anc_df["eqg_c"] = anc_df["EqG"] - anc_df["EqG"].mean()
log(f"ANCOVA sample size (clean with birth_year & EqG): n={len(anc_df)} (100K={(anc_df['is_50k']==0).sum()}, 50K={(anc_df['is_50k']==1).sum()})")

c3_rows = []
for metric in ["STR_F_ROH", "STR_F_ROH_ge8", "F_HBD_TOTAL", "F_HBD_RECENT", "F_HBD_ANCIENT"]:
    # Unadjusted Welch t-test for reference
    g100 = anc_df.loc[anc_df["is_50k"] == 0, metric]
    g50 = anc_df.loc[anc_df["is_50k"] == 1, metric]
    t_welch, p_welch = stats.ttest_ind(g100, g50, equal_var=False)
    
    # OLS with HC3 (heteroscedasticity-consistent)
    ols_mod = smf.ols(f"{metric} ~ is_50k + birth_c + eqg_c", data=anc_df).fit(cov_type="HC3")
    
    # Group-variance-weighted GLS (2-step WLS allowing different residual variance per platform)
    resid = smf.ols(f"{metric} ~ is_50k + birth_c + eqg_c", data=anc_df).fit().resid
    v0 = resid[anc_df["is_50k"] == 0].var(ddof=4)
    v1 = resid[anc_df["is_50k"] == 1].var(ddof=4)
    weights = np.where(anc_df["is_50k"] == 0, 1.0 / v0, 1.0 / v1)
    wls_mod = smf.wls(f"{metric} ~ is_50k + birth_c + eqg_c", data=anc_df, weights=weights).fit()
    
    row = {
        "metric": metric,
        "n_100k": int((anc_df["is_50k"] == 0).sum()),
        "n_50k": int((anc_df["is_50k"] == 1).sum()),
        "mean_100k": float(g100.mean()),
        "sd_100k": float(g100.std()),
        "mean_50k": float(g50.mean()),
        "sd_50k": float(g50.std()),
        "diff_unadj_50k_minus_100k": float(g50.mean() - g100.mean()),
        "p_welch_unadj": float(p_welch),
        "ancova_hc3_beta_50k": float(ols_mod.params["is_50k"]),
        "ancova_hc3_se": float(ols_mod.bse["is_50k"]),
        "ancova_hc3_p": float(ols_mod.pvalues["is_50k"]),
        "ancova_hetvar_wls_beta_50k": float(wls_mod.params["is_50k"]),
        "ancova_hetvar_wls_se": float(wls_mod.bse["is_50k"]),
        "ancova_hetvar_wls_p": float(wls_mod.pvalues["is_50k"]),
        "beta_birth_year": float(wls_mod.params["birth_c"]),
        "p_birth_year": float(wls_mod.pvalues["birth_c"]),
        "beta_eqg": float(wls_mod.params["eqg_c"]),
        "p_eqg": float(wls_mod.pvalues["eqg_c"]),
    }
    c3_rows.append(row)
    log(f"  {metric}: unadj diff={row['diff_unadj_50k_minus_100k']:+.5f} (p_Welch={p_welch:.4g}) | "
        f"ANCOVA het-var WLS beta_50K={row['ancova_hetvar_wls_beta_50k']:+.5f} (SE={row['ancova_hetvar_wls_se']:.5f}, p={row['ancova_hetvar_wls_p']:.4g})")

pd.DataFrame(c3_rows).to_csv(os.path.join(DADOS_DIR, "ancova_100k_vs_50k.csv"), index=False)

# ==============================================================================
# C4 & C7: Spearman & Pearson correlations with F_ped (overall & EqG-stratified)
#          + Conditional ancient HBD: F_HBD_ANCIENT / (1 - F_HBD_RECENT)
# ==============================================================================
log("\n=== C4 & C7: Spearman/Pearson correlations with F_ped & Conditional Ancient HBD ===")
ped_df = clean[clean["F_ped"].notna() & clean["EqG"].notna()].copy()
ped_df["F_HBD_ANCIENT_COND"] = ped_df["F_HBD_ANCIENT"] / (1.0 - ped_df["F_HBD_RECENT"])
ped_eqg2 = ped_df[ped_df["EqG"] >= 2.0].copy()

log(f"Pedigree-linked clean cattle: n={len(ped_df)} (EqG>=2.0: n={len(ped_eqg2)})")
log(f"F_HBD_ANCIENT_COND mean={ped_df['F_HBD_ANCIENT_COND'].mean():.5f} +/- {ped_df['F_HBD_ANCIENT_COND'].std():.5f}")

metrics_corr = [
    "STR_F_ROH", "STR_F_ROH_1_2", "STR_F_ROH_2_4", "STR_F_ROH_4_8",
    "STR_F_ROH_8_16", "STR_F_ROH_gt16", "STR_F_ROH_ge8",
    "F_HBD_TOTAL", "F_HBD_RECENT", "F_HBD_ANCIENT", "F_HBD_ANCIENT_COND",
    "F_HOM", "F_SNP"
]

# Define EqG strata (quartiles of ped_eqg2 + all)
ped_eqg2["EqG_stratum"] = pd.qcut(ped_eqg2["EqG"], q=4, labels=["Q1 (lowest EqG)", "Q2", "Q3", "Q4 (highest EqG)"])
log("EqG quartile ranges in EqG>=2.0:")
for qname, g in ped_eqg2.groupby("EqG_stratum", observed=False):
    log(f"  {qname}: n={len(g)}, EqG=[{g['EqG'].min():.2f}, {g['EqG'].max():.2f}], mean F_ped={g['F_ped'].mean():.4f}")

c4_rows = []
for subset_name, sub in [("All pedigree-linked (n=1352)", ped_df), ("EqG>=2.0 (n=1351)", ped_eqg2)]:
    for m in metrics_corr:
        r_p, p_p = stats.pearsonr(sub[m], sub["F_ped"])
        r_s, p_s = stats.spearmanr(sub[m], sub["F_ped"])
        c4_rows.append({
            "stratum": subset_name, "n": len(sub), "metric": m,
            "pearson_r": r_p, "pearson_p": p_p,
            "spearman_rho": r_s, "spearman_p": p_s
        })

for qname, g in ped_eqg2.groupby("EqG_stratum", observed=False):
    for m in metrics_corr:
        r_p, p_p = stats.pearsonr(g[m], g["F_ped"])
        r_s, p_s = stats.spearmanr(g[m], g["F_ped"])
        c4_rows.append({
            "stratum": str(qname), "n": len(g), "metric": m,
            "pearson_r": r_p, "pearson_p": p_p,
            "spearman_rho": r_s, "spearman_p": p_s
        })

c4_df = pd.DataFrame(c4_rows)
c4_df.to_csv(os.path.join(DADOS_DIR, "correlations_spearman_pearson_eqg.csv"), index=False)

log("\nSummary (All n=1352):")
for _, r in c4_df[c4_df["stratum"] == "All pedigree-linked (n=1352)"].iterrows():
    log(f"  {r['metric']:20s}: Pearson r={r['pearson_r']:+.4f} (p={r['pearson_p']:.3e}) | Spearman rho={r['spearman_rho']:+.4f} (p={r['spearman_p']:.3e})")

# ==============================================================================
# C5 & C6: Temporal log-linear regression + Sire-cluster block bootstrap + F_ped
# ==============================================================================
log("\n=== C5 & C6: Temporal Log-Linear Regression (Sire-Cluster Block Bootstrap & F_ped) ===")
L_mean = 7.96
L_mat = 5.90
N_BOOT = 2000
rng = np.random.default_rng(42)

# Check sire column
sire_col = "Registro_Pai"
log(f"In cohort 2007-2024 (n={len(cohort)}), missing {sire_col}: {cohort[sire_col].isna().sum()}")
# Assign unique cluster ID for animals with missing sire
cohort["sire_cluster"] = cohort[sire_col].fillna("UNKNOWN_" + cohort["IID"].astype(str)).astype(str)
log(f"Unique sire clusters in cohort 2007-2024: {cohort['sire_cluster'].nunique()}")

def fit_loglin_ne(sub_df, metric, t_col="birth_year"):
    y = -np.log(1.0 - sub_df[metric].values)
    t = sub_df[t_col].values
    t_c = t - t.mean()
    slope, intercept = np.polyfit(t_c, y, 1)
    return slope

def calc_ne(beta, L):
    if beta <= 0:
        return np.inf
    df_gen = 1.0 - np.exp(-beta * L)
    return 1.0 / (2.0 * df_gen)

c5_rows = []
for metric in ["STR_F_ROH", "STR_F_ROH_ge8", "F_HBD_TOTAL", "F_HBD_RECENT", "F_ped"]:
    sub = cohort[cohort[metric].notna()].copy()
    beta_obs = fit_loglin_ne(sub, metric)
    
    # WLS across annual cohort means
    ann = sub.groupby("birth_year").agg(
        n=(metric, "size"),
        mean_y=(metric, lambda s: float(np.mean(-np.log(1.0 - s))))
    ).reset_index()
    wls = smf.wls("mean_y ~ birth_year", data=ann, weights=ann["n"]).fit()
    
    # Individual bootstrap (2000)
    ind_betas = np.empty(N_BOOT)
    n_sub = len(sub)
    y_all = -np.log(1.0 - sub[metric].values)
    t_all = sub["birth_year"].values
    for b in range(N_BOOT):
        idx = rng.integers(0, n_sub, size=n_sub)
        tc = t_all[idx] - t_all[idx].mean()
        # fast OLS slope
        ind_betas[b] = np.dot(tc, y_all[idx] - y_all[idx].mean()) / np.dot(tc, tc)
    
    # Sire-cluster block bootstrap (2000)
    clusters = [g.index.to_numpy() for _, g in sub.groupby("sire_cluster")]
    n_cl = len(clusters)
    cl_y = [-np.log(1.0 - sub.loc[c, metric].values) for c in clusters]
    cl_t = [sub.loc[c, "birth_year"].values for c in clusters]
    blk_betas = np.empty(N_BOOT)
    for b in range(N_BOOT):
        picked = rng.integers(0, n_cl, size=n_cl)
        yb = np.concatenate([cl_y[i] for i in picked])
        tb = np.concatenate([cl_t[i] for i in picked])
        tbc = tb - tb.mean()
        blk_betas[b] = np.dot(tbc, yb - yb.mean()) / np.dot(tbc, tbc)
    
    # Two-sided bootstrap p-value (or proportion <= 0)
    p_blk_1s = float(np.mean(blk_betas <= 0))
    p_blk_2s = float(min(1.0, 2.0 * min(np.mean(blk_betas <= 0), np.mean(blk_betas >= 0))))
    
    b_ind_lo, b_ind_hi = np.percentile(ind_betas, [2.5, 97.5])
    b_blk_lo, b_blk_hi = np.percentile(blk_betas, [2.5, 97.5])
    
    row = {
        "metric": metric,
        "n": int(n_sub),
        "n_sire_clusters": int(n_cl),
        "beta_obs": float(beta_obs),
        "wls_beta": float(wls.params["birth_year"]),
        "wls_p": float(wls.pvalues["birth_year"]),
        "ne_796": float(calc_ne(beta_obs, L_mean)),
        "ind_boot_ci_lo_796": float(calc_ne(b_ind_hi, L_mean)),
        "ind_boot_ci_hi_796": float(calc_ne(b_ind_lo, L_mean)),
        "blk_boot_se": float(blk_betas.std(ddof=1)),
        "blk_boot_p_twosided": p_blk_2s,
        "blk_boot_beta_lo": float(b_blk_lo),
        "blk_boot_beta_hi": float(b_blk_hi),
        "blk_boot_ci_lo_796": float(calc_ne(b_blk_hi, L_mean)),
        "blk_boot_ci_hi_796": float(calc_ne(b_blk_lo, L_mean)),
        "ne_590": float(calc_ne(beta_obs, L_mat)),
        "blk_boot_ci_lo_590": float(calc_ne(b_blk_hi, L_mat)),
        "blk_boot_ci_hi_590": float(calc_ne(b_blk_lo, L_mat)),
    }
    c5_rows.append(row)
    log(f"  {metric:14s} (n={n_sub}, clusters={n_cl}): beta={beta_obs:.5f}/yr | WLS p={row['wls_p']:.4f} | "
        f"Ne(7.96)={row['ne_796']:.1f} [Ind CI: {row['ind_boot_ci_lo_796']:.1f}-{row['ind_boot_ci_hi_796']:.1f}; "
        f"Block CI: {row['blk_boot_ci_lo_796']:.1f}-{row['blk_boot_ci_hi_796']:.1f}, p_blk={p_blk_2s:.4f}]")

pd.DataFrame(c5_rows).to_csv(os.path.join(DADOS_DIR, "temporal_ne_block_bootstrap.csv"), index=False)

with open(os.path.join(LOGS_DIR, "c3_to_c7_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))
print("\nSaved all C3-C7 outputs and logs to:", OUT_DIR)
