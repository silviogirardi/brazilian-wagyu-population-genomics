# -*- coding: utf-8 -*-
"""
Exact Demographic Effective Population Size (Ne) Estimation:
- Hill (1972, 1979; Eq. 17) / Ron-Garrido et al. (2008): Overlapping-generations bivariate model (16*M*L and 16*D*L)
- Crow & Kimura (1970): Separate-sexes univariate model (1/Ne = 1/(4*N_es) + 1/(4*N_ed))
- 2,000-replicate parent-level bootstrap for 95% confidence intervals
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import PEDIGREE_METRICS_CSV, OUT_DIR

df = pd.read_csv(PEDIGREE_METRICS_CSV)
valid_prog = df[df['sexo_animal'].isin(['M', 'F'])].copy()
parents_set = set(df['registro_pai'].dropna()).union(set(df['registro_mae'].dropna()))
prog_breeders = valid_prog[valid_prog['registro'].isin(parents_set)].copy()

sire_first = valid_prog.dropna(subset=['registro_pai', 'ano_nascimento']).groupby('registro_pai')['ano_nascimento'].agg(['min', 'max', 'count'])
dam_first  = valid_prog.dropna(subset=['registro_mae', 'ano_nascimento']).groupby('registro_mae')['ano_nascimento'].agg(['min', 'max', 'count'])

L = 7.96  # Mean generation interval across 4 pathways

def hill_bivariate_ne(ksm, ksf, kdm, kdf, M_gen, F_gen):
    m_sm, m_sf = ksm.mean(), ksf.mean()
    m_dm, m_df = kdm.mean(), kdf.mean()
    if min(m_sm, m_sf, m_dm, m_df) <= 0:
        return np.nan
    v_sm, v_sf = ksm.var(ddof=1), ksf.var(ddof=1)
    v_dm, v_df = kdm.var(ddof=1), kdf.var(ddof=1)
    cov_s = np.cov(ksm, ksf, ddof=1)[0, 1]
    cov_d = np.cov(kdm, kdf, ddof=1)[0, 1]
    ts = (1.0 / (16.0 * M_gen)) * (2.0 + v_sm/(m_sm**2) + 2.0*cov_s/(m_sm*m_sf) + v_sf/(m_sf**2))
    td = (1.0 / (16.0 * F_gen)) * (2.0 + v_dm/(m_dm**2) + 2.0*cov_d/(m_dm*m_df) + v_df/(m_df**2))
    return 1.0 / (ts + td)

def crow_kimura_univariate_ne(ks, kd, M_gen, D_gen):
    ms, vs = ks.mean(), ks.var(ddof=1)
    md, vd = kd.mean(), kd.var(ddof=1)
    if ms <= 0 or md <= 0:
        return np.nan
    Nes = (M_gen * ms - 1.0) / (ms - 1.0 + vs / ms)
    Ned = (D_gen * md - 1.0) / (md - 1.0 + vd / md)
    return (4.0 * Nes * Ned) / (Nes + Ned)

def evaluate_cohort(yr_start, yr_end, mode='all_calves', n_boot=2000, seed=42):
    span = yr_end - yr_start + 1
    s_cohort = sire_first[sire_first['min'].between(yr_start, yr_end)].index
    d_cohort = dam_first[dam_first['min'].between(yr_start, yr_end)].index
    Ns_c, Nd_c = len(s_cohort), len(d_cohort)
    M_yr, F_yr = Ns_c / span, Nd_c / span
    M_gen, F_gen = M_yr * L, F_yr * L

    src = valid_prog if mode == 'all_calves' else prog_breeders
    s_tab = src[src['registro_pai'].isin(s_cohort)].pivot_table(
        index='registro_pai', columns='sexo_animal', values='registro', aggfunc='count', fill_value=0
    ).reindex(s_cohort, fill_value=0)
    d_tab = src[src['registro_mae'].isin(d_cohort)].pivot_table(
        index='registro_mae', columns='sexo_animal', values='registro', aggfunc='count', fill_value=0
    ).reindex(d_cohort, fill_value=0)
    for tab in (s_tab, d_tab):
        for c in ('M', 'F'):
            if c not in tab.columns: tab[c] = 0

    ksm, ksf = s_tab['M'].values.astype(float), s_tab['F'].values.astype(float)
    kdm, kdf = d_tab['M'].values.astype(float), d_tab['F'].values.astype(float)
    ks, kd = ksm + ksf, kdm + kdf

    ne_biv = hill_bivariate_ne(ksm, ksf, kdm, kdf, M_gen, F_gen)
    ne_ck  = crow_kimura_univariate_ne(ks, kd, M_gen, F_gen)

    # Bootstrap over parents (resampling sires and dams independently, keeping M_gen, F_gen fixed to observed cohort size)
    rng = np.random.default_rng(seed)
    b_biv = np.empty(n_boot)
    b_ck  = np.empty(n_boot)
    for b in range(n_boot):
        si = rng.integers(0, Ns_c, Ns_c)
        di = rng.integers(0, Nd_c, Nd_c)
        b_biv[b] = hill_bivariate_ne(ksm[si], ksf[si], kdm[di], kdf[di], M_gen, F_gen)
        b_ck[b]  = crow_kimura_univariate_ne(ks[si], kd[di], M_gen, F_gen)

    biv_lo, biv_hi = np.nanpercentile(b_biv, [2.5, 97.5])
    ck_lo, ck_hi   = np.nanpercentile(b_ck, [2.5, 97.5])

    res = {
        'window': f"{yr_start}-{yr_end}", 'span_yr': span, 'mode': mode,
        'Ns_cohort': Ns_c, 'Nd_cohort': Nd_c,
        'M_yr': round(M_yr, 2), 'F_yr': round(F_yr, 2),
        'M_gen': round(M_gen, 1), 'F_gen': round(F_gen, 1),
        'k_sm_mean': round(float(ksm.mean()), 2), 'k_sm_var': round(float(ksm.var(ddof=1)), 2),
        'k_sf_mean': round(float(ksf.mean()), 2), 'k_sf_var': round(float(ksf.var(ddof=1)), 2),
        'cov_s': round(float(np.cov(ksm, ksf, ddof=1)[0, 1]), 2),
        'k_s_mean': round(float(ks.mean()), 2), 'k_s_var': round(float(ks.var(ddof=1)), 2),
        'k_dm_mean': round(float(kdm.mean()), 2), 'k_dm_var': round(float(kdm.var(ddof=1)), 2),
        'k_df_mean': round(float(kdf.mean()), 2), 'k_df_var': round(float(kdf.var(ddof=1)), 2),
        'cov_d': round(float(np.cov(kdm, kdf, ddof=1)[0, 1]), 2),
        'k_d_mean': round(float(kd.mean()), 2), 'k_d_var': round(float(kd.var(ddof=1)), 2),
        'Ne_biv': round(float(ne_biv), 1), 'Ne_biv_lo': round(float(biv_lo), 1), 'Ne_biv_hi': round(float(biv_hi), 1),
        'Ne_ck': round(float(ne_ck), 1), 'Ne_ck_lo': round(float(ck_lo), 1), 'Ne_ck_hi': round(float(ck_hi), 1)
    }
    print(f"[{yr_start}-{yr_end} | {mode:16s}] Ns={Ns_c} (M*L={M_gen:.1f}), Nd={Nd_c} (F*L={F_gen:.1f}) | "
          f"k_sm={ksm.mean():.2f}, k_sf={ksf.mean():.2f}, Var(ks)={ks.var(ddof=1):.1f} | "
          f"Hill/RG Ne={ne_biv:.1f} ({biv_lo:.1f}-{biv_hi:.1f}) | CK Ne={ne_ck:.1f} ({ck_lo:.1f}-{ck_hi:.1f})")
    return res

results = {}
results['2000_2024_breeding'] = evaluate_cohort(2000, 2024, 'breeding_progeny')
results['2000_2024_all']      = evaluate_cohort(2000, 2024, 'all_calves')
results['2005_2016_all']      = evaluate_cohort(2005, 2016, 'all_calves')
results['2005_2016_breeding'] = evaluate_cohort(2005, 2016, 'breeding_progeny')

# Check Neutral Drift Simulation sensitivity with new exact demographic Ne (~45.2 and ~48.3 and ~51.5)
print("\n=== NEUTRAL WRIGHT-FISHER DRIFT SIMULATION UNDER EXACT Ne ===")
rng = np.random.default_rng(42)
n_sim = 100_000
for ne_val in [45.2, 48.3, 51.5]:
    two_Ne = int(round(2 * ne_val))
    print(f"  Ne = {ne_val} (2Ne = {two_Ne} cromossomos, t = 7 geracoes):")
    for p0 in [0.10, 0.15, 0.25, 0.35]:
        p_cur = np.full(n_sim, p0)
        for _ in range(7):
            p_cur = rng.binomial(two_Ne, p_cur) / two_Ne
        hom = p_cur ** 2
        print(f"    p0={p0:.2f}: 99o pct={np.percentile(hom, 99)*100:.1f}% | P(>=30%)={(hom>=0.30).mean()*100:.2f}% | P(>=50%)={(hom>=0.50).mean()*100:.2f}%")

with open("dados_brutos_locais/demographic_ne_exact_hill_ck.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print("\nSalvo em dados_brutos_locais/demographic_ne_exact_hill_ck.json")

