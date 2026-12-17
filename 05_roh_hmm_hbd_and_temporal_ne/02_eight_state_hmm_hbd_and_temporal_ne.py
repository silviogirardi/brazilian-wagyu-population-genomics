# -*- coding: utf-8 -*-
"""
SCIENTIFIC ENGINE:
1) Modelo Oculto de Markov (HMM) Probabilistico Multiclasse de HBD (Druet & Gautier, 2017 - RZooRoH framework)
   with HBD rate classes R_k = {2, 4, 8, 16, 32, 64, 128} via vectorized Forward-Backward + EM.
2) Validacao Pareada Intra-Individual (duplicatas 100K Direto vs 50K Imputado do MESMO bovino).
3) Validacao Estratificada 100K vs 50K (Welch t, Mann-Whitney U, Kolmogorov-Smirnov) em ROH Estrito e HMM-HBD.
4) Regressao Temporal de Autozigose Recente (Falconer & Mackay 1996; Pérez-Enciso 1995; Gutiérrez et al. 2008; Doekes et al. 2018)
   to estimate realized temporal Ne (with 95% CI via 2,000x bootstrap).
5) Correlacoes reais F_ped vs classes ROH vs HMM-HBD vs F_HOM.
6) Ilhas Empiricas de Autozigose anotadas automaticamente via Ensembl BioMart (mart_export.txt) + Simulacao de Deriva Nula.
"""

import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

_ARTIGO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ARTIGO))
from dados_artigo import GENO

t0 = time.time()
DATA_DIR = str(GENO)
OUT_DIR  = str(_ARTIGO / "versao_completa_ROH_Ne" / "resultados_recalculados")

print("=" * 80)
print("STAGE 05: 8-STATE HMM-HBD + 100K/50K VALIDATION + TEMPORAL Ne + ISLANDS")
print("=" * 80)

# Load outputs from Part 1
df_ind = pd.read_csv(f"{OUT_DIR}/individual_roh_strict_master.csv")
bim = pd.read_csv(f"{DATA_DIR}/vcf_100k_final.bim", sep=r'\s+', header=None,
                  names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'])
fam = pd.read_csv(f"{DATA_DIR}/vcf_100k_final.fam", sep=r'\s+', header=None,
                  names=['FID', 'IID', 'PAT', 'MAT', 'SEX', 'PHENO'])
fam['full_id'] = fam['FID'].astype(str) + "_" + fam['IID'].astype(str)

# Load raw BED matrix
n_snps = len(bim)
n_all  = len(fam)
bytes_per_snp = (n_all + 3) // 4
with open(f"{DATA_DIR}/vcf_100k_final.bed", 'rb') as f:
    f.seek(3)
    raw = np.frombuffer(f.read(), dtype=np.uint8).reshape((n_snps, bytes_per_snp))

lut = np.zeros((256, 4), dtype=np.uint8)
for b in range(256):
    for j in range(4):
        c = (b >> (2 * j)) & 3
        lut[b, j] = {0: 0, 1: 3, 2: 1, 3: 2}[c]

G_all = np.empty((n_snps, n_all), dtype=np.uint8)
for s0 in range(0, n_snps, 10000):
    s1 = min(n_snps, s0 + 10000)
    G_all[s0:s1] = lut[raw[s0:s1]].reshape(s1 - s0, -1)[:, :n_all]

uniq_idx = df_ind['fam_idx'].values
G = G_all[:, uniq_idx] # (87475, 1602)
n_ind = G.shape[1]

# Compute exact allele frequencies p_a1 on clean cohort
clean_mask = df_ind['QC_CLEAN'].values.astype(bool)
G_c = G[:, clean_mask]
a1_cnt = (G_c == 0).sum(axis=1, dtype=np.float64) * 2.0 + (G_c == 1).sum(axis=1, dtype=np.float64)
obs_cnt = (G_c < 3).sum(axis=1, dtype=np.float64)
p_a1 = np.clip(a1_cnt / np.maximum(2.0 * obs_cnt, 1.0), 1e-4, 1.0 - 1e-4)
q_a1 = 1.0 - p_a1

# ==============================================================================
# 1. MODELO HMM PROBABILISTICO MULTICLASSE HBD (DRUET & GAUTIER 2017 - RZooRoH)
# ==============================================================================
print("\n[1] Executando Modelo HMM Probabilistico HBD Multiclasse (R_k = 2, 4, 8, 16, 32, 64, 128)...")
t_hmm = time.time()

# States: 0 = Non-HBD (rate R_0 = 128), 1..7 = HBD with R_k = [2, 4, 8, 16, 32, 64, 128]
R_rates = np.array([128.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0], dtype=np.float64)
n_states = len(R_rates) # 8 states
eps = 0.001 # genotyping error rate (Druet & Gautier 2017 standard)

# Emission probabilities per SNP m for genotypes {0: A1A1, 1: A1A2, 2: A2A2, 3: miss}
# Shape: (n_snps, 4, 2) where last dim is [Non-HBD, HBD]
emit_nonhbd = np.ones((n_snps, 4), dtype=np.float64)
emit_nonhbd[:, 0] = p_a1 * p_a1
emit_nonhbd[:, 1] = 2.0 * p_a1 * q_a1
emit_nonhbd[:, 2] = q_a1 * q_a1

emit_hbd = np.ones((n_snps, 4), dtype=np.float64)
emit_hbd[:, 0] = (1.0 - eps) * p_a1 + eps * (p_a1 * p_a1)
emit_hbd[:, 1] = eps * (2.0 * p_a1 * q_a1)
emit_hbd[:, 2] = (1.0 - eps) * q_a1 + eps * (q_a1 * q_a1)

# Precompute chromosome slices and genetic distances d_m (in Morgans: 1 cM/Mb = bp / 1e8)
chr_info = []
for chrom, grp in bim.groupby('CHR', sort=True):
    idx = grp.index.values
    bp = grp['BP'].values.astype(np.float64)
    d_m = np.maximum(np.diff(bp) / 1e8, 1e-7) # Morgans, shape (m-1,)
    # exp(-R_k * d_m): shape (m-1, n_states)
    stay = np.exp(-d_m[:, None] * R_rates[None, :])
    leave = 1.0 - stay
    chr_info.append((idx, stay, leave))

def run_hmm_batch(G_batch, n_em=4):
    """
    Vectorized Forward-Backward + EM over a batch of B individuals simultaneously!
    G_batch shape: (n_snps, B)
    Returns posterior state proportions gamma_mean of shape (B, n_states).
    """
    B = G_batch.shape[1]
    # Initialize mixing weights omega: (B, n_states)
    omega = np.full((B, n_states), 0.02, dtype=np.float64)
    omega[:, 0] = 1.0 - 0.02 * (n_states - 1)
    
    for em_it in range(n_em):
        gamma_sum = np.zeros((B, n_states), dtype=np.float64)
        total_m = 0
        for idx, stay, leave in chr_info:
            m = len(idx)
            total_m += m
            g_c = G_batch[idx] # (m, B)
            # Gather emissions: shape (m, B)
            row_idx = idx[:, None]
            e0 = emit_nonhbd[row_idx, g_c] # (m, B)
            e1 = emit_hbd[row_idx, g_c]    # (m, B)
            
            # Forward pass (scaled to prevent underflow)
            alpha = np.empty((m, B, n_states), dtype=np.float64)
            scale = np.empty((m, B), dtype=np.float64)
            
            # t = 0
            a0 = omega.copy()
            a0[:, 0] *= e0[0]
            a0[:, 1:] *= e1[0, :, None]
            s0 = a0.sum(axis=1, keepdims=True)
            s0 = np.maximum(s0, 1e-300)
            alpha[0] = a0 / s0
            scale[0] = s0[:, 0]
            
            for t in range(1, m):
                prev = alpha[t - 1] # (B, K)
                st = stay[t - 1]    # (K,)
                lv = leave[t - 1]   # (K,)
                # O(K) exact transition!
                jump = (prev * lv[None, :]).sum(axis=1, keepdims=True) # (B, 1)
                cur = prev * st[None, :] + jump * omega
                cur[:, 0] *= e0[t]
                cur[:, 1:] *= e1[t, :, None]
                sc = cur.sum(axis=1, keepdims=True)
                sc = np.maximum(sc, 1e-300)
                alpha[t] = cur / sc
                scale[t] = sc[:, 0]
            
            # Backward pass (scaled with same scale[t])
            beta = np.ones((B, n_states), dtype=np.float64)
            gamma_sum += alpha[m - 1] # since beta[m-1] = 1
            
            for t in range(m - 2, -1, -1):
                st = stay[t]  # (K,)
                lv = leave[t] # (K,)
                # b_e = beta[t+1] * emit[t+1] / scale[t+1]
                be = beta.copy()
                be[:, 0] *= e0[t + 1]
                be[:, 1:] *= e1[t + 1, :, None]
                be /= scale[t + 1][:, None]
                # O(K) exact backward transition:
                # (T @ be)_k = st_k * be_k + lv_k * sum_l(omega_l * be_l)
                w_dot = (omega * be).sum(axis=1, keepdims=True) # (B, 1)
                beta = be * st[None, :] + lv[None, :] * w_dot
                # Accumulate posterior gamma_t = alpha_t * beta_t (normalized)
                g_t = alpha[t] * beta
                g_t /= np.maximum(g_t.sum(axis=1, keepdims=True), 1e-300)
                gamma_sum += g_t
        
        # M-step: update mixing proportions omega
        omega = np.clip(gamma_sum / total_m, 1e-5, 1.0)
        omega /= omega.sum(axis=1, keepdims=True)
        
    return gamma_sum / total_m

# Run HMM in batches of 100 individuals across all 1,602 animals (15 EM iterations for full convergence)
hmm_props = np.zeros((n_ind, n_states), dtype=np.float64)
batch_size = 100
for i0 in range(0, n_ind, batch_size):
    i1 = min(n_ind, i0 + batch_size)
    hmm_props[i0:i1] = run_hmm_batch(G[:, i0:i1], n_em=15)
    print(f"  HMM processed: {i1}/{n_ind} animals ({time.time()-t_hmm:.1f}s)")

# Attach HMM-HBD columns to df_ind
for k, r_val in enumerate([2, 4, 8, 16, 32, 64, 128], start=1):
    df_ind[f'HBD_R{r_val}'] = hmm_props[:, k]
df_ind['F_HBD_TOTAL']  = hmm_props[:, 1:].sum(axis=1)
df_ind['F_HBD_RECENT'] = hmm_props[:, 1:5].sum(axis=1) # R_k <= 16 (<= 8 generations, matching studbook!)
df_ind['F_HBD_ANCIENT'] = hmm_props[:, 5:].sum(axis=1) # R_k >= 32 (>= 16 generations, pre-studbook!)

df_c = df_ind[clean_mask].copy()
print(f"\n[RESUMO HMM-HBD PROBABILISTICO (n={len(df_c)} limpos)]:")
print(f"  F_HBD_TOTAL   = {df_c['F_HBD_TOTAL'].mean():.4f} ± {df_c['F_HBD_TOTAL'].std():.4f}")
print(f"  F_HBD_RECENT  (R<=16, <=8 geracoes) = {df_c['F_HBD_RECENT'].mean():.4f} ± {df_c['F_HBD_RECENT'].std():.4f}")
print(f"  F_HBD_ANCIENT (R>=32, >=16 geracoes)= {df_c['F_HBD_ANCIENT'].mean():.4f} ± {df_c['F_HBD_ANCIENT'].std():.4f}")
print(f"  Correlacao r(F_ROH_strict, F_HBD_TOTAL)  = {np.corrcoef(df_c['STR_F_ROH'], df_c['F_HBD_TOTAL'])[0,1]:.4f}")
print(f"  Correlacao r(F_ROH_ge8,    F_HBD_RECENT) = {np.corrcoef(df_c['STR_F_ROH_ge8'], df_c['F_HBD_RECENT'])[0,1]:.4f}")

# ==============================================================================
# 2. VALIDACAO ESTRATIFICADA 100K DIRETO vs 50K IMPUTADO + DUPLICATAS PAREADAS
# ==============================================================================
print("\n" + "=" * 80)
print("[2] STRATIFIED IMPUTATION VALIDATION (100K DIRECT vs 50K IMPUTED)")
print("=" * 80)

c100 = df_c[df_c['panel_raw'] == '100K_Direct']
c50  = df_c[df_c['panel_raw'] == '50K_Imputed']
print(f"Coortes limpas: 100K Direto n={len(c100)} | 50K Imputado n={len(c50)}")

strat_rows = []
for col, label in [
    ('STR_F_ROH', 'F_ROH Total (Strict)'),
    ('STR_NSEG', 'Total ROH Segments (NSEG)'),
    ('STR_F_ROH_1_2', 'F_ROH 1-2 Mb'),
    ('STR_F_ROH_2_4', 'F_ROH 2-4 Mb'),
    ('STR_F_ROH_4_8', 'F_ROH 4-8 Mb'),
    ('STR_F_ROH_8_16', 'F_ROH 8-16 Mb'),
    ('STR_F_ROH_gt16', 'F_ROH >16 Mb'),
    ('STR_F_ROH_ge8', 'F_ROH >=8 Mb (Recent)'),
    ('F_HBD_TOTAL', 'HMM F_HBD Total'),
    ('F_HBD_RECENT', 'HMM F_HBD Recent (R<=16)')
]:
    v100 = c100[col].values
    v50  = c50[col].values
    t_st, p_t = stats.ttest_ind(v100, v50, equal_var=False)
    u_st, p_u = stats.mannwhitneyu(v100, v50, alternative='two-sided')
    ks_d, p_ks = stats.ks_2samp(v100, v50)
    strat_rows.append({
        'Metric': label,
        'Mean_100K': v100.mean(), 'SD_100K': v100.std(),
        'Mean_50K': v50.mean(), 'SD_50K': v50.std(),
        'Diff': v100.mean() - v50.mean(),
        'Welch_t': t_st, 'p_Welch': p_t,
        'p_MWU': p_u, 'KS_D': ks_d, 'p_KS': p_ks
    })
df_strat = pd.DataFrame(strat_rows)
print(df_strat.to_string(index=False))

# PAIRED INTRA-INDIVIDUAL VALIDATION on biological duplicates (100K_Direct vs 50K_Imputed of the SAME animal!)
print("\n--- Validacao Pareada Intra-Individual (mesmo bovino no chip 100K vs 50K imputado) ---")
ref100 = pd.read_csv(f"{DATA_DIR}/ref_100k.fam", sep=r'\s+', header=None, names=['FID','IID','PAT','MAT','SEX','PHENO'])
tgt50  = pd.read_csv(f"{DATA_DIR}/target_50k.fam", sep=r'\s+', header=None, names=['FID','IID','PAT','MAT','SEX','PHENO'])
ref100_set = set(ref100['FID'].astype(str) + "_" + ref100['IID'].astype(str))
tgt50_set  = set(tgt50['FID'].astype(str) + "_" + tgt50['IID'].astype(str))
fam['panel'] = np.where(fam['full_id'].isin(ref100_set), '100K_Direct', '50K_Imputed')

sub_idx = np.linspace(0, n_snps - 1, 5000, dtype=int)
Gs = G_all[sub_idx]
G0 = (Gs == 0).astype(np.float32); G1 = (Gs == 1).astype(np.float32); G2 = (Gs == 2).astype(np.float32)
m_mat = (G0.T @ G0 + G1.T @ G1 + G2.T @ G2) / len(sub_idx)
np.fill_diagonal(m_mat, 0.0)
pairs = np.argwhere(np.triu(m_mat, k=1) > 0.98)

cross_pairs = []
for a, b in pairs:
    pa, pb = fam.iloc[a]['panel'], fam.iloc[b]['panel']
    if pa != pb:
        idx100 = a if pa == '100K_Direct' else b
        idx50  = b if pa == '100K_Direct' else a
        cross_pairs.append((idx100, idx50, m_mat[a, b]))

print(f"Pares pareados do MESMO animal genotipado em 100K Direto E 50K Imputado: n = {len(cross_pairs)}")
paired_summary = {}
if len(cross_pairs) > 0:
    def fast_strict_roh(G_mat, bim_df):
        L_auto = 2489385.779
        n_s, n_i = G_mat.shape
        kb_tot = np.zeros(n_i); kb_ge8 = np.zeros(n_i)
        for chrom, grp in bim_df.groupby('CHR', sort=True):
            idx = grp.index.values; bp = grp['BP'].values.astype(np.float64); m = len(idx)
            if m < 50: continue
            gc = G_mat[idx]
            het_c = (gc == 1).astype(np.int32); mis_c = (gc == 3).astype(np.int32)
            cs_h = np.vstack([np.zeros((1, n_i), dtype=np.int32), np.cumsum(het_c, axis=0)])
            cs_m = np.vstack([np.zeros((1, n_i), dtype=np.int32), np.cumsum(mis_c, axis=0)])
            n_win = m - 49
            w_ok = ((cs_h[50:] - cs_h[:-50] <= 0) & (cs_m[50:] - cs_m[:-50] <= 5)).astype(np.int32)
            diff = np.zeros((m + 1, n_i), dtype=np.int32)
            diff[:n_win] += w_ok; diff[50:50 + n_win] -= w_ok
            hit = np.cumsum(diff[:-1], axis=0)
            j = np.arange(m)
            tw = np.minimum(np.minimum(j + 1, 50), np.minimum(m - j, n_win))[:, None]
            in_r = hit >= (0.05 * tw - 1e-12)
            bg = np.where(np.diff(bp) / 1000.0 > 500.0)[0]
            for ind in range(n_i):
                col = in_r[:, ind]
                if not col.any(): continue
                pad = np.concatenate(([False], col, [False]))
                sts = np.where(pad[1:] & ~pad[:-1])[0]; ens = np.where(~pad[1:] & pad[:-1])[0] - 1
                for st, en in zip(sts, ens):
                    sg = bg[(bg >= st) & (bg < en)]
                    for sa, sb in zip(np.concatenate(([st], sg + 1)), np.concatenate((sg, [en]))):
                        ns = sb - sa + 1
                        if ns < 50: continue
                        kb = (bp[sb] - bp[sa]) / 1000.0
                        if kb < 1000.0 or (kb / ns) > 50.0 or int(cs_h[sb + 1, ind] - cs_h[sa, ind]) > 0: continue
                        kb_tot[ind] += kb
                        if kb >= 8000.0: kb_ge8[ind] += kb
        return pd.DataFrame({'F_ROH': kb_tot / L_auto, 'F_ROH_ge8': kb_ge8 / L_auto})

    idx_100_arr = np.array([x[0] for x in cross_pairs])
    idx_50_arr  = np.array([x[1] for x in cross_pairs])
    roh_p100 = fast_strict_roh(G_all[:, idx_100_arr], bim)
    roh_p50  = fast_strict_roh(G_all[:, idx_50_arr],  bim)
    hmm_p100 = run_hmm_batch(G_all[:, idx_100_arr], n_em=15)[:, 1:].sum(axis=1)
    hmm_p50  = run_hmm_batch(G_all[:, idx_50_arr],  n_em=15)[:, 1:].sum(axis=1)
    
    r_p_roh = np.corrcoef(roh_p100['F_ROH'], roh_p50['F_ROH'])[0, 1]
    r_p_ge8 = np.corrcoef(roh_p100['F_ROH_ge8'], roh_p50['F_ROH_ge8'])[0, 1]
    r_p_hmm = np.corrcoef(hmm_p100, hmm_p50)[0, 1]
    diff_roh = roh_p50['F_ROH'] - roh_p100['F_ROH']
    diff_hmm = hmm_p50 - hmm_p100
    t_pair_roh, p_pair_roh = stats.ttest_rel(roh_p100['F_ROH'], roh_p50['F_ROH'])
    t_pair_hmm, p_pair_hmm = stats.ttest_rel(hmm_p100, hmm_p50)
    print(f"  Pareado F_ROH Total (n={len(cross_pairs)}): 100K={roh_p100['F_ROH'].mean():.4f} vs 50K={roh_p50['F_ROH'].mean():.4f} | bias={diff_roh.mean():+.4f} | r={r_p_roh:.4f} | paired p={p_pair_roh:.4f}")
    print(f"  Pareado F_ROH >=8Mb (n={len(cross_pairs)}): 100K={roh_p100['F_ROH_ge8'].mean():.4f} vs 50K={roh_p50['F_ROH_ge8'].mean():.4f} | r={r_p_ge8:.4f}")
    print(f"  Pareado HMM F_HBD   (n={len(cross_pairs)}): 100K={hmm_p100.mean():.4f} vs 50K={hmm_p50.mean():.4f} | bias={diff_hmm.mean():+.4f} | r={r_p_hmm:.4f} | paired p={p_pair_hmm:.4f}")
    paired_summary = {
        'n_pairs': len(cross_pairs),
        'mean_100k_roh': float(roh_p100['F_ROH'].mean()), 'mean_50k_roh': float(roh_p50['F_ROH'].mean()),
        'bias_roh': float(diff_roh.mean()), 'r_roh': float(r_p_roh), 'p_roh': float(p_pair_roh),
        'r_roh_ge8': float(r_p_ge8),
        'mean_100k_hmm': float(hmm_p100.mean()), 'mean_50k_hmm': float(hmm_p50.mean()),
        'bias_hmm': float(diff_hmm.mean()), 'r_hmm': float(r_p_hmm), 'p_hmm': float(p_pair_hmm)
    }

# ==============================================================================
# 3. CORRELACOES REAIS F_ped vs ROH POR CLASSE vs HMM-HBD vs F_HOM (EqG >= 2.0)
# ==============================================================================
print("\n" + "=" * 80)
print("[3] CORRELACOES ENTRE F_ped, CLASSES DE ROH, HMM-HBD E F_HOM (EqG >= 2.0)")
print("=" * 80)

ped_sub = df_c[df_c['EqG'] >= 2.0].copy()
print(f"QC-clean animals with deep pedigree (EqG >= 2.0): n = {len(ped_sub)}")

corr_cols = ['F_ped', 'STR_F_ROH', 'STR_F_ROH_1_2', 'STR_F_ROH_2_4', 'STR_F_ROH_4_8',
             'STR_F_ROH_8_16', 'STR_F_ROH_gt16', 'STR_F_ROH_ge8', 'F_HBD_TOTAL',
             'F_HBD_RECENT', 'F_HBD_ANCIENT', 'F_HOM', 'F_SNP']
corr_rows = []
for col in corr_cols[1:]:
    r_p, p_p = stats.pearsonr(ped_sub['F_ped'], ped_sub[col])
    r_s, p_s = stats.spearmanr(ped_sub['F_ped'], ped_sub[col])
    corr_rows.append({'Metric': col, 'Mean': ped_sub[col].mean(), 'SD': ped_sub[col].std(),
                      'Pearson_r_Fped': r_p, 'p_Pearson': p_p, 'Spearman_rho_Fped': r_s})
df_corr_ped = pd.DataFrame(corr_rows)
print(df_corr_ped.to_string(index=False))

# ==============================================================================
# 4. TEMPORAL LOG-LINEAR REGRESSION OF AUTOZYGOSITY -> Ne GENOMICO REALIZADO
# ==============================================================================
print("\n" + "=" * 80)
print("[4] TEMPORAL LOG-LINEAR REGRESSION OF AUTOZYGOSITY (2007-2024) -> Ne GENOMICO")
print("=" * 80)

reg_df = df_c[df_c['birth_year'].between(2007, 2024)].copy()
print(f"Valid temporal cohort (2007-2024, QC-clean): n = {len(reg_df)}")
print(f"  Anos representados: {int(reg_df['birth_year'].min())} a {int(reg_df['birth_year'].max())}")

rng = np.random.default_rng(42)
reg_results = {}
for col, name in [('STR_F_ROH_ge8', 'ROH >= 8 Mb (Strict)'), ('STR_F_ROH', 'ROH Total (Strict)'),
                  ('F_HBD_RECENT', 'HMM HBD Recent (R<=16)'), ('F_HBD_TOTAL', 'HMM HBD Total'),
                  ('F_ped', 'Pedigree F_ped (genotyped)')]:
    sub_r = reg_df[reg_df[col].notna()].copy()
    x = sub_r['birth_year'].values.astype(np.float64)
    y = np.log(1.0 - np.clip(sub_r[col].values, 0.0, 0.99))
    slope, intercept, r_val, p_val, se_slope = stats.linregress(x, y)
    beta = -slope # annual rate of inbreeding accumulation
    
    # Bootstrap 2,000x for CI of beta and Ne(L=7.96) and Ne(L=5.90 maternal/accelerated)
    n_r = len(x)
    betas_b = np.empty(2000)
    for b in range(2000):
        idx_b = rng.integers(0, n_r, n_r)
        xb, yb = x[idx_b], y[idx_b]
        xm, ym = xb.mean(), yb.mean()
        betas_b[b] = -np.sum((xb - xm) * (yb - ym)) / np.sum((xb - xm) ** 2)
    
    # Exact generational inbreeding rate: Delta_F_gen = 1 - exp(-beta * L)
    df_796 = 1.0 - np.exp(-beta * 7.96)
    df_590 = 1.0 - np.exp(-beta * 5.90)
    ne_796 = 1.0 / (2.0 * df_796) if beta > 0 else np.inf
    ne_590 = 1.0 / (2.0 * df_590) if beta > 0 else np.inf
    # Bootstrap CI on Delta_F -> invert
    b_lo, b_hi = np.percentile(betas_b, [2.5, 97.5])
    ne_796_ci = (1.0 / (2.0 * (1.0 - np.exp(-b_hi * 7.96))) if b_hi > 0 else np.inf,
                 1.0 / (2.0 * (1.0 - np.exp(-b_lo * 7.96))) if b_lo > 0 else np.inf)
    ne_590_ci = (1.0 / (2.0 * (1.0 - np.exp(-b_hi * 5.90))) if b_hi > 0 else np.inf,
                 1.0 / (2.0 * (1.0 - np.exp(-b_lo * 5.90))) if b_lo > 0 else np.inf)
    
    print(f"  {name:28s} (n={n_r}): beta={beta:.6f} ± {se_slope:.6f}/yr (p={p_val:.4e}) | "
          f"Ne(L=7.96)={ne_796:.1f} [{ne_796_ci[0]:.1f}-{ne_796_ci[1]:.1f}] | "
          f"Ne(L=5.90)={ne_590:.1f} [{ne_590_ci[0]:.1f}-{ne_590_ci[1]:.1f}]")
    reg_results[col] = {
        'n': int(n_r), 'beta': float(beta), 'se': float(se_slope), 'p': float(p_val),
        'ne_796': float(ne_796), 'ne_796_lo': float(ne_796_ci[0]), 'ne_796_hi': float(ne_796_ci[1]),
        'ne_590': float(ne_590), 'ne_590_lo': float(ne_590_ci[0]), 'ne_590_hi': float(ne_590_ci[1])
    }

# Also compute cohort regression on 2012-2024 (dense sampling cohorts with n >= 20/yr)
print("\n  --- Sensitivity: densely sampled cohorts (2014-2024) ---")
reg_dense = df_c[df_c['birth_year'].between(2014, 2024)].copy()
for col, name in [('STR_F_ROH_ge8', 'ROH >= 8 Mb (2014-2024)'), ('F_HBD_RECENT', 'HMM HBD Recent (2014-2024)'), ('F_ped', 'F_ped (2014-2024)')]:
    sub_r = reg_dense[reg_dense[col].notna()]
    x = sub_r['birth_year'].values.astype(np.float64)
    y = np.log(1.0 - np.clip(sub_r[col].values, 0.0, 0.99))
    slope, intercept, r_val, p_val, se_slope = stats.linregress(x, y)
    beta = -slope
    ne_796 = 1.0 / (2.0 * beta * 7.96) if beta > 0 else np.inf
    print(f"  {name:28s} (n={len(sub_r)}): beta={beta:.6f} ± {se_slope:.6f}/yr (p={p_val:.4e}) | Ne(L=7.96)={ne_796:.1f}")

# ==============================================================================
# 5. ILHAS EMPIRICAS DE AUTOZIGOSE + ANOTACAO AUTOMATIZADA ENSEMBL BIOMART + DERIVA NULA
# ==============================================================================
print("\n" + "=" * 80)
print("[5] ILHAS EMPIRICAS DE AUTOZIGOSE (ROH ESTRITO) & SIMULACAO DE DERIVA NULA")
print("=" * 80)

isl = pd.read_csv(f"{OUT_DIR}/snp_roh_incidence_strict.csv")
p99 = np.percentile(isl['ROH_FREQ_ALL'], 99)
print(f"Incidencia media de ROH por SNP: {isl['ROH_FREQ_ALL'].mean()*100:.2f}% | Percentil 99%: {p99*100:.2f}% | Max: {isl['ROH_FREQ_ALL'].max()*100:.2f}%")

# Identify contiguous islands above 30% (and check top 1%)
thresh_30 = 0.30
mart = pd.read_csv(f"{DATA_DIR}/mart_export.txt")
mart.columns = ['Gene_name', 'Start_bp', 'End_bp', 'CHR', 'Description']
mart['CHR'] = pd.to_numeric(mart['CHR'], errors='coerce')
mart = mart[mart['CHR'].notna() & mart['Gene_name'].notna()].copy()
mart['CHR'] = mart['CHR'].astype(int)

islands_list = []
for chrom, grp in isl.groupby('CHR', sort=True):
    grp = grp.reset_index(drop=True)
    above = grp['ROH_FREQ_ALL'].values >= thresh_30
    if not above.any():
        continue
    padded = np.concatenate(([False], above, [False]))
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends   = np.where(~padded[1:] & padded[:-1])[0] - 1
    # Merge adjacent peaks within 1 Mb
    merged = []
    for s, e in zip(starts, ends):
        if merged and (grp.loc[s, 'BP'] - grp.loc[merged[-1][1], 'BP']) <= 1_000_000:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    for s, e in merged:
        sub = grp.iloc[s:e+1]
        if len(sub) < 5:
            continue
        p_start = int(sub['BP'].min())
        p_end   = int(sub['BP'].max())
        len_mb  = (p_end - p_start) / 1e6
        pk_all  = sub['ROH_FREQ_ALL'].max() * 100
        pk_100k = sub['ROH_FREQ_100K'].max() * 100
        pk_50k  = sub['ROH_FREQ_50K'].max() * 100
        # Find overlapping genes in Ensembl BioMart
        ov = mart[(mart['CHR'] == chrom) & (mart['End_bp'] >= p_start) & (mart['Start_bp'] <= p_end)]
        genes = sorted(ov['Gene_name'].unique().tolist())
        islands_list.append({
            'BTA': int(chrom), 'Start_Mb': round(p_start/1e6, 2), 'End_Mb': round(p_end/1e6, 2),
            'Length_Mb': round(len_mb, 2), 'N_SNPs': int(len(sub)),
            'Peak_All_pct': round(pk_all, 1), 'Peak_100K_pct': round(pk_100k, 1), 'Peak_50K_pct': round(pk_50k, 1),
            'N_Genes': len(genes), 'Positional_Genes': ", ".join(genes[:8])
        })

df_islands = pd.DataFrame(islands_list).sort_values('Peak_All_pct', ascending=False)
print(f"Ilhas empiricas detectadas (>=30% de incidencia no ROH estrito): {len(df_islands)}")
print(df_islands.to_string(index=False))

# Neutral Drift Simulation: Wright-Fisher drift over t=7 generations with exact Hill demographic Ne=45.2 (2Ne = 90 chromosomes)
n_sim = 100_000
two_Ne = int(round(2 * 45.2)) # 90 chromosomes
for p0 in [0.10, 0.15, 0.25, 0.35]:
    p_cur = np.full(n_sim, p0)
    for gen in range(7):
        p_cur = rng.binomial(two_Ne, p_cur) / two_Ne
    hom_exp = p_cur ** 2 # expected HBD/homozygote incidence for a neutral haplotype
    prob_ge30 = (hom_exp >= 0.30).mean() * 100
    prob_ge50 = (hom_exp >= 0.50).mean() * 100
    p99_hom   = np.percentile(hom_exp, 99) * 100
    print(f"  Simulacao Deriva Neutra (Ne=45.2, 7 geracoes, p0={p0:.2f}): "
          f"99o percentil homozigose = {p99_hom:.1f}% | P(>=30%) = {prob_ge30:.2f}% | P(>=50%) = {prob_ge50:.2f}%")

# Save master updated dataframe and summary JSON
df_ind.to_csv(f"{OUT_DIR}/individual_roh_and_hmm_master.csv", index=False)
df_strat.to_csv(f"{OUT_DIR}/stratified_100k_vs_50k_validation.csv", index=False)
df_corr_ped.to_csv(f"{OUT_DIR}/correlations_fped_roh_hmm.csv", index=False)
df_islands.to_csv(f"{OUT_DIR}/empirical_autozygosity_islands_strict.csv", index=False)

summary_json = {
    'n_total_unique': int(n_ind),
    'n_qc_clean': int(clean_mask.sum()),
    'n_het_outliers': int((~clean_mask).sum()),
    'n_100k_clean': int(len(c100)),
    'n_50k_clean': int(len(c50)),
    'paired_validation': paired_summary,
    'temporal_regression': reg_results
}
with open(f"{OUT_DIR}/summary_state_of_the_art.json", "w", encoding="utf-8") as f:
    json.dump(summary_json, f, indent=2)

print(f"\nCONCLUIDO EM {time.time()-t0:.1f}s! Todos os resultados salvos em {OUT_DIR}/")
