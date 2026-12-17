import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MASTER_ROH_HMM_CSV, OUT_DIR, FIG_DIR

MASTER_CSV = str(MASTER_ROH_HMM_CSV)
C5_CSV = str(OUT_DIR / "temporal_ne_block_bootstrap.csv")
C4_CSV = str(OUT_DIR / "correlations_spearman_pearson_eqg.csv")
OUT_FIG = str(FIG_DIR)
os.makedirs(OUT_FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

df = pd.read_csv(MASTER_CSV)
clean = df[df["QC_CLEAN"] == True].copy()
ped = clean[clean["F_ped"].notna() & clean["EqG"].notna()].copy()
ped["F_HBD_ANCIENT_COND"] = ped["F_HBD_ANCIENT"] / (1.0 - ped["F_HBD_RECENT"])

# ==============================================================================
# SUPPLEMENTARY FIGURE S5: Ne estimates across frameworks (single color per framework, full CIs)
# Note: Block bootstrap upper CIs for temporal genomic/F_ped are unbounded (inf)
# because beta CI crosses 0; we plot finite CIs and show open-ended arrows at axis cap
# ==============================================================================
c5 = pd.read_csv(C5_CSV).set_index("metric")

ne_rows = [
    ("Genealogical: Pairwise coancestry (Δc, 2018–2024)", 58.9, 54.2, 64.1, "Genealogical", "#2b8cbe"),
    ("Genealogical: Individual ΔFi (2018–2024)", 53.3, 52.3, 54.4, "Genealogical", "#2b8cbe"),
    ("Genealogical: Individual ΔFi (full studbook)", 50.9, 49.9, 51.8, "Genealogical", "#2b8cbe"),
    ("Demographic: Hill bivariate (all calves, 2000–2024)", 51.5, 37.3, 84.4, "Demographic", "#e66101"),
    ("Demographic: Crow & Kimura univariate (all calves)", 47.7, 35.2, 74.8, "Demographic", "#e66101"),
    ("Demographic: Hill bivariate (breeding progeny)", 45.2, 34.2, 69.1, "Demographic", "#e66101"),
    ("Temporal log-linear: F_ped (2007–2024, block CI)", c5.loc["F_ped", "ne_796"], c5.loc["F_ped", "blk_boot_ci_lo_796"], c5.loc["F_ped", "blk_boot_ci_hi_796"], "Temporal", "#1b9e77"),
    ("Temporal log-linear: F_ROH,total (2007–2024, block CI)", c5.loc["STR_F_ROH", "ne_796"], c5.loc["STR_F_ROH", "blk_boot_ci_lo_796"], c5.loc["STR_F_ROH", "blk_boot_ci_hi_796"], "Temporal", "#1b9e77"),
    ("Temporal log-linear: F_HBD,total (2007–2024, block CI)", c5.loc["F_HBD_TOTAL", "ne_796"], c5.loc["F_HBD_TOTAL", "blk_boot_ci_lo_796"], c5.loc["F_HBD_TOTAL", "blk_boot_ci_hi_796"], "Temporal", "#1b9e77"),
    ("Temporal log-linear: F_HBD,recent (2007–2024, block CI)", c5.loc["F_HBD_RECENT", "ne_796"], c5.loc["F_HBD_RECENT", "blk_boot_ci_lo_796"], c5.loc["F_HBD_RECENT", "blk_boot_ci_hi_796"], "Temporal", "#1b9e77"),
]

fig, ax = plt.subplots(figsize=(8.2, 4.8))
y_pos = np.arange(len(ne_rows))
X_CAP = 120.0

for i, (label, pt, lo, hi, grp, col) in enumerate(ne_rows):
    is_inf = not np.isfinite(hi)
    hi_plot = X_CAP if is_inf else min(hi, X_CAP)
    ax.plot([lo, hi_plot], [i, i], color=col, lw=2.0, zorder=2)
    ax.plot([lo, lo], [i - 0.15, i + 0.15], color=col, lw=1.6, zorder=2)
    if is_inf:
        ax.annotate("", xy=(X_CAP + 4, i), xytext=(X_CAP - 2, i),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.8))
        ax.text(X_CAP + 5.5, i, "∞", va="center", ha="left", color=col, fontsize=11, fontweight="bold")
    else:
        ax.plot([hi_plot, hi_plot], [i - 0.15, i + 0.15], color=col, lw=1.6, zorder=2)
    ax.scatter([pt], [i], color=col, s=55, zorder=3, edgecolors="white", linewidth=0.7)

ax.axvline(50, color="#444444", ls="--", lw=1.3, zorder=1)
ax.text(51.5, -0.75, "FAO critical threshold (Ne = 50; ΔF = 1%/gen)", fontsize=8.5, color="#333333", va="center")
ax.set_yticks(y_pos)
ax.set_yticklabels([r[0] for r in ne_rows], fontsize=8.8)
ax.set_xlim(0, X_CAP + 14)
ax.set_ylim(len(ne_rows) - 0.3, -1.15)
ax.set_xlabel("Effective Population Size (Ne) and 95% Confidence Interval")
fig.tight_layout()
fig.savefig(os.path.join(OUT_FIG, "Supplementary_Figure_S5.png"))
plt.close(fig)

# ==============================================================================
# FIGURE 5: Violin + Boxplot for skewed ROH and HMM-HBD distributions (n=1,595)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6))

roh_cols = ["STR_F_ROH_1_2", "STR_F_ROH_2_4", "STR_F_ROH_4_8", "STR_F_ROH_8_16", "STR_F_ROH_gt16"]
roh_labels = ["1–2 Mb\n(~25–50 gen)", "2–4 Mb\n(~12–25 gen)", "4–8 Mb\n(~6–12 gen)", "8–16 Mb\n(~3–6 gen)", ">16 Mb\n(≤3 gen)"]
roh_long = clean[roh_cols].melt(var_name="Class", value_name="Autozygosity")
roh_long["Class"] = roh_long["Class"].map(dict(zip(roh_cols, roh_labels)))

sns.violinplot(data=roh_long, x="Class", y="Autozygosity", ax=ax1, color="#6baed6", inner=None, cut=0, linewidth=0.8)
sns.boxplot(data=roh_long, x="Class", y="Autozygosity", ax=ax1, width=0.22, showcaps=True,
            boxprops={"facecolor": "white", "edgecolor": "#08519c", "zorder": 3},
            medianprops={"color": "#08519c", "linewidth": 1.6},
            whiskerprops={"color": "#08519c", "linewidth": 1.0},
            flierprops={"marker": ".", "markersize": 2.5, "alpha": 0.35, "color": "#08519c"})
ax1.set_title("(A) Strict ROH Length Classes (n = 1,595)", fontweight="bold", loc="left")
ax1.set_xlabel("ROH Length Class (Approximate Ancestral Age)")
ax1.set_ylabel("Realized Genomic Autozygosity (F_ROH)")
ax1.tick_params(axis="x", labelsize=8.3)

hbd_cols = ["HBD_R2", "HBD_R4", "HBD_R8", "HBD_R16", "HBD_R32", "HBD_R64", "HBD_R128"]
hbd_labels = ["R=2\n(~1 gen)", "R=4\n(~2 gen)", "R=8\n(~4 gen)", "R=16\n(~8 gen)", "R=32\n(~16 gen)", "R=64\n(~32 gen)", "R=128\n(~64 gen)"]
hbd_long = clean[hbd_cols].melt(var_name="Class", value_name="Autozygosity")
hbd_long["Class"] = hbd_long["Class"].map(dict(zip(hbd_cols, hbd_labels)))

pal_hbd = ["#238b45"]*4 + ["#8856a7"]*3
sns.violinplot(data=hbd_long, x="Class", y="Autozygosity", ax=ax2, palette=pal_hbd, hue="Class", legend=False, inner=None, cut=0, linewidth=0.8)
sns.boxplot(data=hbd_long, x="Class", y="Autozygosity", ax=ax2, width=0.22, showcaps=True,
            boxprops={"facecolor": "white", "edgecolor": "#222222", "zorder": 3},
            medianprops={"color": "#222222", "linewidth": 1.6},
            whiskerprops={"color": "#222222", "linewidth": 1.0},
            flierprops={"marker": ".", "markersize": 2.5, "alpha": 0.35, "color": "#222222"})
ax2.axvline(3.5, color="#555555", ls="--", lw=1.0)
ax2.text(1.5, ax2.get_ylim()[1]*0.93, "Recent (R ≤ 16)", ha="center", fontsize=8.5, color="#238b45", fontweight="bold")
ax2.text(5.0, ax2.get_ylim()[1]*0.93, "Ancient (R ≥ 32)", ha="center", fontsize=8.5, color="#8856a7", fontweight="bold")
ax2.set_title("(B) HMM-HBD Exponential Rate Classes (n = 1,595)", fontweight="bold", loc="left")
ax2.set_xlabel("HMM-HBD Class Rate R_k (Approximate Age)")
ax2.set_ylabel("Posterior HBD Probability")
ax2.tick_params(axis="x", labelsize=8.0)

fig.tight_layout()
fig.savefig(os.path.join(OUT_FIG, "Figure_5_revised.png"))
plt.close(fig)

# ==============================================================================
# FIGURE 6: (A) Agreement & Offset (F_HBD,total vs F_ROH) + (B) Disjoint Spearman rho with F_ped
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7))

is100 = clean["panel_raw"] == "100K_Direct"
ax1.scatter(clean.loc[is100, "STR_F_ROH"], clean.loc[is100, "F_HBD_TOTAL"], s=10, alpha=0.45, color="#2b8cbe", label="100K Direct (n = 1,023)")
ax1.scatter(clean.loc[~is100, "STR_F_ROH"], clean.loc[~is100, "F_HBD_TOTAL"], s=10, alpha=0.45, color="#e66101", label="50K Imputed (n = 572)")
lim = [0, max(clean["STR_F_ROH"].max(), clean["F_HBD_TOTAL"].max()) * 1.04]
ax1.plot(lim, lim, color="#333333", ls="--", lw=1.1, label="1:1 identity line")
r_val = stats.pearsonr(clean["STR_F_ROH"], clean["F_HBD_TOTAL"])[0]
rho_val = stats.spearmanr(clean["STR_F_ROH"], clean["F_HBD_TOTAL"])[0]
diff_mean = (clean["F_HBD_TOTAL"] - clean["STR_F_ROH"]).mean()
ax1.text(0.03, 0.95, f"Pearson r = {r_val:.4f}\nSpearman ρ = {rho_val:.4f}\nMean offset = +{diff_mean:.4f}",
         transform=ax1.transAxes, va="top", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))
ax1.set_xlim(lim)
ax1.set_ylim(lim)
ax1.set_xlabel("Strict Deterministic Autozygosity (F_ROH,total)")
ax1.set_ylabel("Probabilistic HMM Autozygosity (F_HBD,total)")
ax1.set_title("(A) Linear Association and Mean Offset (n = 1,595)", fontweight="bold", loc="left")
ax1.legend(loc="lower right", fontsize=8.0, frameon=True)

# Panel B: Disjoint classes + HMM components (Spearman rho with F_ped, n=1,352)
c4 = pd.read_csv(C4_CSV)
sub_c4 = c4[c4["stratum"] == "All pedigree-linked (n=1352)"].set_index("metric")

b_items = [
    ("STR_F_ROH_1_2", "ROH 1–2 Mb", "#6baed6"),
    ("STR_F_ROH_2_4", "ROH 2–4 Mb", "#4292c6"),
    ("STR_F_ROH_4_8", "ROH 4–8 Mb", "#2171b5"),
    ("STR_F_ROH_8_16", "ROH 8–16 Mb", "#08519c"),
    ("STR_F_ROH_gt16", "ROH >16 Mb", "#08306b"),
    ("F_HBD_RECENT", "HMM F_HBD,recent", "#1b9e77"),
    ("F_HBD_ANCIENT", "HMM F_HBD,ancient", "#984ea3"),
    ("F_HBD_ANCIENT_COND", "HMM F_HBD,ancient | non-recent", "#c994c7"),
]

y_b = np.arange(len(b_items))
rhos = [sub_c4.loc[k, "spearman_rho"] for k, _, _ in b_items]
cols_b = [c for _, _, c in b_items]
ax2.barh(y_b, rhos, color=cols_b, height=0.62, edgecolor="none")
ax2.axvline(0, color="#333333", lw=1.0)
ax2.set_yticks(y_b)
ax2.set_yticklabels([lbl for _, lbl, _ in b_items], fontsize=8.6)
ax2.set_xlim(-0.45, 0.88)
ax2.set_xlabel("Spearman Rank Correlation (ρ) with Pedigree F_ped (n = 1,352)")
ax2.set_title("(B) Correlation of Disjoint & HMM Components with F_ped", fontweight="bold", loc="left")
ax2.invert_yaxis()

fig.tight_layout()
fig.savefig(os.path.join(OUT_FIG, "Figure_6_revised.png"))
plt.close(fig)

# ==============================================================================
# FIGURE 7: Temporal accumulation (clean, no duplicate inset box, includes F_ped)
# ==============================================================================
coh = clean[(clean["birth_year"] >= 2007) & (clean["birth_year"] <= 2024)].copy()
ann = coh.groupby("birth_year").agg(
    n=("STR_F_ROH", "size"),
    froh_mean=("STR_F_ROH", "mean"),
    froh_se=("STR_F_ROH", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
    hbd_mean=("F_HBD_RECENT", "mean"),
    hbd_se=("F_HBD_RECENT", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
    fped_mean=("F_ped", "mean"),
    fped_se=("F_ped", lambda s: s.dropna().std(ddof=1) / np.sqrt(s.dropna().size)),
).reset_index()

fig, ax = plt.subplots(figsize=(8.6, 4.8))
ax.errorbar(ann["birth_year"], ann["hbd_mean"], yerr=ann["hbd_se"], fmt="o-", color="#1b9e77", lw=1.5, ms=4.5, capsize=2.5, label="HMM F_HBD,recent (mean ± SE)")
ax.errorbar(ann["birth_year"], ann["froh_mean"], yerr=ann["froh_se"], fmt="s-", color="#2b8cbe", lw=1.5, ms=4.5, capsize=2.5, label="Strict F_ROH,total (mean ± SE)")
ax.errorbar(ann["birth_year"], ann["fped_mean"], yerr=ann["fped_se"], fmt="^--", color="#e66101", lw=1.4, ms=4.5, capsize=2.5, label="Pedigree F_ped (mean ± SE)")

ax.set_xlabel("Birth Year Cohort")
ax.set_ylabel("Mean Inbreeding / Autozygosity (± SE)")
ax.set_xticks(range(2007, 2025, 2))
ax.set_ylim(0, 0.18)
ax.legend(loc="upper left", frameon=True, fontsize=8.8)
fig.tight_layout()
fig.savefig(os.path.join(OUT_FIG, "Figure_7_revised.png"))
plt.close(fig)

# ==============================================================================
# FIGURE 4: Parent-of-Origin Gametic LD Decay (243 trios vs. n = 36 rarefaction)
# ==============================================================================
d_kb = np.linspace(0, 200, 500)
d_mb = d_kb / 1000.0
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True)

ax1.plot(d_kb, (1.0 - d_mb) ** 34.226, color="#2166ac", lw=2.2, label=r"Paternal gametes ($n = 243$; $b_0 = 34.2$, $d_{0.20} = 45.9$ kb)")
ax1.plot(d_kb, (1.0 - d_mb) ** 42.980, color="#b2182b", lw=2.2, label=r"Maternal gametes ($n = 243$; $b_0 = 43.0$, $d_{0.20} = 36.8$ kb)")
ax1.axhline(0.20, color="#777777", ls=":", lw=1.2)
ax1.axvline(45.9, color="#2166ac", ls="--", lw=1.0, alpha=0.6)
ax1.axvline(36.8, color="#b2182b", ls="--", lw=1.0, alpha=0.6)
ax1.scatter([45.9, 36.8], [0.20, 0.20], color=["#2166ac", "#b2182b"], s=45, zorder=5)
ax1.set_title("(A) Full Trio Cohort (n = 243)", fontweight="bold", loc="left")
ax1.set_xlabel("Physical distance (kb)")
ax1.set_ylabel(r"Fitted linkage disequilibrium ($r^2_{\mathrm{adj}} = r^2 - 1/n$)")
ax1.set_xlim(0, 200)
ax1.set_ylim(0, 1.03)
ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

ax2.plot(d_kb, (1.0 - d_mb) ** 40.582, color="#2166ac", lw=2.2, label=r"Paternal ($n = 36$; $b_0 = 40.6$, $d_{0.20} = 38.9 \pm 0.37$ kb)")
ax2.plot(d_kb, (1.0 - d_mb) ** 40.853, color="#b2182b", lw=2.2, label=r"Maternal ($n = 36$; $b_0 = 40.8$, $d_{0.20} = 38.7 \pm 1.00$ kb)")
ax2.axhline(0.20, color="#777777", ls=":", lw=1.2)
ax2.axvspan(38.2, 39.6, ymin=0, ymax=0.25, color="#2166ac", alpha=0.18, label="Paternal 95% interval (38.2–39.6 kb)")
ax2.axvspan(36.7, 40.7, ymin=0, ymax=0.25, color="#b2182b", alpha=0.14, label="Maternal 95% interval (36.7–40.7 kb)")
ax2.scatter([38.9, 38.7], [0.20, 0.20], color=["#2166ac", "#b2182b"], s=45, zorder=5)
ax2.set_title("(B) Balanced Rarefaction (n = 36, 20 iterations)", fontweight="bold", loc="left")
ax2.set_xlabel("Physical distance (kb)")
ax2.set_xlim(0, 200)
ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

fig.tight_layout()
fig.savefig(os.path.join(OUT_FIG, "Figure_4_revised.png"))
plt.close(fig)

print("Generated Figure_4_revised.png, Figure_5_revised.png, Figure_6_revised.png, Figure_7_revised.png, Supplementary_Figure_S5.png in:", OUT_FIG)
