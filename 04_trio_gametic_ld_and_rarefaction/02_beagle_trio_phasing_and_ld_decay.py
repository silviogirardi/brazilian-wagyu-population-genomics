"""Parent-of-Origin Gametic LD Analysis on the 243 Kinship-Confirmed Complete Trios.

Steps:
1. Extract Beagle-phased haplotypes from genoma_autossomico_fasado.vcf.gz (87,475 autosomal SNPs)
   for the 243 complete trios in trios_418_com_pais_e_sentrix.fam.
   Orient each chromosome/window of each offspring against Mendelian-informative sites from
   the genotyped Sire and Dam, and enforce deterministic Mendelian transmission at all
   informative heterozygous sites.
2. Write paired pseudo-homozygous PLINK files (0->0/0, 1->1/1) for:
   - results/ld_parent_of_origin/gametas_paternos_243.{bed,bim,fam} (N_pat = 243)
   - results/ld_parent_of_origin/gametas_maternos_243.{bed,bim,fam} (N_mat = 243)
3. Run PLINK --r2 (up to 1,000 kb), fit r^2 = (1 - d_Mb)^b0 (raw and r^2 - 1/n),
   compute distance at r^2 = 0.20 and binned decay tables, and plot Figure 6.
"""
from __future__ import annotations

import gzip
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "results" / "ld_parent_of_origin"
OUT.mkdir(parents=True, exist_ok=True)

VCF_PATH = BASE / "genoma_autossomico_fasado.vcf.gz"
TRIOS_FAM = BASE / "results" / "harmonized_pedigree" / "trios_418_com_pais_e_sentrix.fam"
TRIOS_REG_FAM = BASE / "results" / "harmonized_pedigree" / "trios_418_registro.fam"


def orient_offspring_chromosome(
    h0_o: np.ndarray,
    h1_o: np.ndarray,
    g_p: np.ndarray,
    g_m: np.ndarray,
    window_informative: int = 40,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Orient (h0_o, h1_o) into (h_pat, h_mat) on a single chromosome using trio genotypes.

    Uses sliding-window voting over Mendelian-informative heterozygotes to handle any rare
    intra-chromosomal phase switch in Beagle, then sets all deterministic Mendelian sites.
    """
    g_o = h0_o + h1_o
    het = g_o == 1

    # Deterministic paternal allele at Mendelian-informative heterozygous sites:
    # - Sire hom REF (0) and Dam > 0  -> pat = 0
    # - Sire hom ALT (2) and Dam < 2  -> pat = 1
    # - Sire het (1) and Dam hom REF (0) -> pat = 1
    # - Sire het (1) and Dam hom ALT (2) -> pat = 0
    pat_known = np.full(len(g_o), -1, dtype=np.int8)
    pat_known[het & (g_p == 0) & (g_m > 0)] = 0
    pat_known[het & (g_p == 2) & (g_m < 2)] = 1
    pat_known[het & (g_p == 1) & (g_m == 0)] = 1
    pat_known[het & (g_p == 1) & (g_m == 2)] = 0

    info_idx = np.flatnonzero(pat_known >= 0)
    n_info = len(info_idx)

    if n_info == 0:
        return h0_o.copy(), h1_o.copy(), np.nan, 0

    # Global chromosome-wide concordance before switch correction
    m0_global = float((h0_o[info_idx] == pat_known[info_idx]).mean())
    chr_conc = max(m0_global, 1.0 - m0_global)

    # Local smoothing across informative sites to resolve any rare intra-chromosomal phase switch
    agrees_with_h0 = (h0_o[info_idx] == pat_known[info_idx]).astype(np.float64)
    if n_info <= window_informative:
        choose_h0_all = m0_global >= 0.5
        hp = h0_o.copy() if choose_h0_all else h1_o.copy()
        hm = h1_o.copy() if choose_h0_all else h0_o.copy()
    else:
        kernel = np.ones(window_informative, dtype=np.float64) / window_informative
        smooth = np.convolve(agrees_with_h0, kernel, mode="same")
        # Interpolate nearest informative decision to all SNPs on the chromosome
        nearest_pos = np.searchsorted(info_idx, np.arange(len(g_o)))
        nearest_pos = np.clip(nearest_pos, 0, n_info - 1)
        use_h0 = smooth[nearest_pos] >= 0.5
        hp = np.where(use_h0, h0_o, h1_o)
        hm = np.where(use_h0, h1_o, h0_o)

    # Fix all deterministic Mendelian heterozygotes directly
    hp[info_idx] = pat_known[info_idx]
    hm[info_idx] = 1 - pat_known[info_idx]

    return hp, hm, chr_conc, n_info


def write_plink_bed_pseudo_homozygous(H: np.ndarray, bed_path: Path) -> None:
    """Write [n_snps, n_samples] binary haplotype matrix (0/1) as PLINK pseudo-homozygous .bed.

    In PLINK SNP-major .bed encoding:
      00 (0) = homozygous A1/A1 (here: allele 1 in VCF ALT if A1=ALT, or allele 0 if A1=REF)
      11 (3) = homozygous A2/A2
    Since r^2 is invariant to allele swap (00 vs 11), mapping 0 -> 0b00 (0) and 1 -> 0b11 (3)
    produces exact homozygous genotypes without any heterozygotes or missing calls.
    """
    n_snps, n_samples = H.shape
    bpc = (n_samples + 3) // 4
    pad = bpc * 4 - n_samples
    if pad > 0:
        H_pad = np.pad(H, ((0, 0), (0, pad)), mode="constant", constant_values=0)
    else:
        H_pad = H
    # Map 0 -> 0 (0b00), 1 -> 3 (0b11)
    codes = np.where(H_pad == 1, 3, 0).astype(np.uint8)
    packed = (
        codes[:, 0::4]
        | (codes[:, 1::4] << 2)
        | (codes[:, 2::4] << 4)
        | (codes[:, 3::4] << 6)
    )
    with bed_path.open("wb") as f:
        f.write(b"\x6c\x1b\x01")
        f.write(packed.tobytes())


def read_plink_bed_pseudo_homozygous(bed_path: Path, n_snps: int, n_samples: int) -> np.ndarray:
    """Read [n_snps, n_samples] binary matrix (0/1) from PLINK pseudo-homozygous .bed."""
    bpc = (n_samples + 3) // 4
    with bed_path.open("rb") as f:
        magic = f.read(3)
        assert magic == b"\x6c\x1b\x01", "Invalid PLINK .bed magic bytes"
        raw = np.frombuffer(f.read(), dtype=np.uint8).reshape(n_snps, bpc)
    codes = np.empty((n_snps, bpc * 4), dtype=np.uint8)
    codes[:, 0::4] = raw & 3
    codes[:, 1::4] = (raw >> 2) & 3
    codes[:, 2::4] = (raw >> 4) & 3
    codes[:, 3::4] = (raw >> 6) & 3
    return (codes[:, :n_samples] == 3).astype(np.int8)


def compute_genome_ld_arrays(H: np.ndarray, bim_df: pd.DataFrame, max_dist_bp: int = 1_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Exact equivalent of PLINK --r2 --ld-window-kb 1000 --ld-window 99999 --ld-window-r2 0
    for pseudo-homozygous / haploid genotypes without missing data.
    Excludes monomorphic loci in the cohort (where variance == 0, matching PLINK).
    Returns (d_mb, r2) arrays across all 29 autosomes.
    """
    d_all = []
    r2_all = []
    chrs = bim_df[0].to_numpy()
    bps = bim_df[3].to_numpy(dtype=np.int64)

    for chrom in pd.unique(chrs):
        c_mask = chrs == chrom
        H_c = H[c_mask].astype(np.float64)
        bp_c = bps[c_mask]

        # Center and normalize rows; filter monomorphic SNPs (std == 0) as PLINK does
        means = H_c.mean(axis=1, keepdims=True)
        Xc = H_c - means
        norms = np.linalg.norm(Xc, axis=1)
        poly = norms > 1e-12
        Xc = Xc[poly] / norms[poly, None]
        bp_c = bp_c[poly]
        m = len(bp_c)

        # Slide window up to max_dist_bp
        right_idx = np.searchsorted(bp_c, bp_c + max_dist_bp, side="right")
        for i in range(m - 1):
            j_end = right_idx[i]
            if j_end > i + 1:
                dists = bp_c[i + 1 : j_end] - bp_c[i]
                pos_mask = dists > 0
                if np.any(pos_mask):
                    r_vals = Xc[i + 1 : j_end][pos_mask] @ Xc[i]
                    d_all.append(dists[pos_mask] / 1e6)
                    r2_all.append(r_vals * r_vals)

    return np.concatenate(d_all), np.concatenate(r2_all)


def fit_ld_model_from_arrays(d: np.ndarray, r: np.ndarray, n_gametes: int) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Fit r^2 = (1 - d_Mb)^b0 and compute 10-kb and publication interval tables."""
    res = {
        "n_gametes": n_gametes,
        "snp_pairs": int(len(r)),
        "mean_r2_all_1Mb": round(float(r.mean()), 4),
        "mean_r2_le500kb": round(float(r[d <= 0.5].mean()), 4),
        "mean_r2_le100kb": round(float(r[d <= 0.1].mean()), 4),
    }
    for lab, y in (("raw", r), ("adj", r - 1.0 / n_gametes)):
        b, _ = optimize.curve_fit(lambda x, b: (1.0 - x) ** b, d, y, p0=[45.0])
        b_val = float(b[0])
        kb_02 = (1.0 - 0.2 ** (1.0 / b_val)) * 1000.0
        res[f"b0_{lab}"] = round(b_val, 3)
        res[f"kb_r2_0.2_{lab}"] = round(kb_02, 1)

    # 10-kb bins up to 1,000 kb
    bins_10kb = (d * 100).astype(int)
    df_10kb = (
        pd.DataFrame({"bin_kb": bins_10kb * 10, "r2": r})
        .groupby("bin_kb")
        .r2.agg(mean_r2="mean", sd_r2="std", median_r2="median", count="count")
        .reset_index()
    )
    df_10kb["mean_r2_adj"] = df_10kb["mean_r2"] - 1.0 / n_gametes

    # Standard publication intervals (kb)
    edges = [0, 10, 25, 50, 100, 200, 500, 1000]
    labels = ["0-10 kb", "10-25 kb", "25-50 kb", "50-100 kb", "100-200 kb", "200-500 kb", "500-1000 kb"]
    d_kb = d * 1000.0
    cats = pd.cut(d_kb, bins=edges, labels=labels, include_lowest=True)
    df_int = (
        pd.DataFrame({"interval": cats, "r2": r})
        .groupby("interval", observed=False)
        .r2.agg(mean_r2="mean", sd_r2="std", median_r2="median", count="count")
        .reset_index()
    )
    df_int["mean_r2_adj"] = df_int["mean_r2"] - 1.0 / n_gametes
    return res, df_10kb, df_int


def main() -> None:
    print("=== Step 1: Loading 243 Kinship-Confirmed Trios and Phased VCF ===")
    t418 = pd.read_csv(
        TRIOS_FAM,
        sep=r"\s+",
        header=None,
        names=["FID", "IID", "PAT", "MAT", "SEX", "PHE", "Sentrix"],
        dtype=str,
    )
    t418_reg = pd.read_csv(
        TRIOS_REG_FAM,
        sep=r"\s+",
        header=None,
        names=["FID", "IID", "PAT", "MAT", "SEX", "PHE", "Sentrix"],
        dtype=str,
    )
    t418["IID_reg"] = t418_reg["IID"]
    t418["PAT_reg"] = t418_reg["PAT"]
    t418["MAT_reg"] = t418_reg["MAT"]

    trios = t418[(t418["PAT"] != "0") & (t418["MAT"] != "0")].reset_index(drop=True)
    assert len(trios) == 243, f"Expected 243 trios, got {len(trios)}"
    print(f"Trios loaded: {len(trios)} offspring | Unique sires: {trios['PAT'].nunique()} | Unique dams: {trios['MAT'].nunique()}")

    pat_prefix = OUT / "gametas_paternos_243"
    mat_prefix = OUT / "gametas_maternos_243"

    if Path(f"{pat_prefix}.bed").exists() and Path(f"{mat_prefix}.bed").exists():
        print("  Found existing PLINK datasets for paternal and maternal gametes; loading directly...")
        bim_df = pd.read_csv(f"{pat_prefix}.bim", sep="\t", header=None)
        n_snps = len(bim_df)
        n_samples = len(trios)
        H_pat_full = read_plink_bed_pseudo_homozygous(Path(f"{pat_prefix}.bed"), n_snps, n_samples)
        H_mat_full = read_plink_bed_pseudo_homozygous(Path(f"{mat_prefix}.bed"), n_snps, n_samples)
        print(f"  Loaded matrices shape: {H_pat_full.shape} (SNPs x Trios)")
    else:
        # Read VCF chromosome by chromosome
        bim_rows = []
        H_pat_blocks = []
        H_mat_blocks = []
        concordance_records = []

        with gzip.open(VCF_PATH, "rt") as f:
            for line in f:
                if line.startswith("#CHROM"):
                    samples = line.strip().split("\t")[9:]
                    break
            s_idx = {s: i for i, s in enumerate(samples)}
            o_cols = np.array([s_idx[iid] for iid in trios["IID"]], dtype=np.int32)
            p_cols = np.array([s_idx[iid] for iid in trios["PAT"]], dtype=np.int32)
            m_cols = np.array([s_idx[iid] for iid in trios["MAT"]], dtype=np.int32)
            all_needed = np.unique(np.concatenate([o_cols, p_cols, m_cols]))
            col_remap = {c: i for i, c in enumerate(all_needed)}
            o_sub = np.array([col_remap[c] for c in o_cols], dtype=np.int32)
            p_sub = np.array([col_remap[c] for c in p_cols], dtype=np.int32)
            m_sub = np.array([col_remap[c] for c in m_cols], dtype=np.int32)

            cur_chr = None
            chr_h0 = []
            chr_h1 = []

            def flush_chr(chrom: str, h0_list: list, h1_list: list):
                if not h0_list:
                    return
                h0_arr = np.array(h0_list, dtype=np.int8)  # [S_chr, N_needed]
                h1_arr = np.array(h1_list, dtype=np.int8)
                g_arr = h0_arr + h1_arr

                S_chr = h0_arr.shape[0]
                N_trio = len(trios)
                hp_chr = np.empty((S_chr, N_trio), dtype=np.int8)
                hm_chr = np.empty((S_chr, N_trio), dtype=np.int8)

                concs = []
                for j in range(N_trio):
                    oc = o_sub[j]
                    pc = p_sub[j]
                    mc = m_sub[j]
                    hp, hm, c_val, n_inf = orient_offspring_chromosome(
                        h0_arr[:, oc], h1_arr[:, oc], g_arr[:, pc], g_arr[:, mc]
                    )
                    hp_chr[:, j] = hp
                    hm_chr[:, j] = hm
                    if not np.isnan(c_val):
                        concs.append(c_val)
                H_pat_blocks.append(hp_chr)
                H_mat_blocks.append(hm_chr)
                concordance_records.append(
                    {
                        "chr": int(chrom),
                        "n_snps": S_chr,
                        "mean_concordance": round(float(np.mean(concs)), 5),
                        "median_concordance": round(float(np.median(concs)), 5),
                    }
                )
                print(
                    f"  Chr {chrom:>2s}: {S_chr:4d} SNPs | Beagle-Mendel phase concordance mean={np.mean(concs):.4f}, median={np.median(concs):.4f}",
                    flush=True,
                )

            for line in f:
                parts = line.strip().split("\t")
                chrom = parts[0]
                if cur_chr is not None and chrom != cur_chr:
                    flush_chr(cur_chr, chr_h0, chr_h1)
                    chr_h0, chr_h1 = [], []
                cur_chr = chrom
                pos = parts[1]
                snp_id = parts[2] if parts[2] != "." else f"{chrom}:{pos}"
                ref = parts[3]
                alt = parts[4]
                bim_rows.append((chrom, snp_id, "0", pos, alt, ref))
                gts = parts[9:]
                chr_h0.append([0 if gts[c][0] == "0" else 1 for c in all_needed])
                chr_h1.append([0 if gts[c][2] == "0" else 1 for c in all_needed])

            if cur_chr is not None:
                flush_chr(cur_chr, chr_h0, chr_h1)

        H_pat_full = np.vstack(H_pat_blocks)
        H_mat_full = np.vstack(H_mat_blocks)
        print(f"\nTotal phased matrix shape: {H_pat_full.shape} (SNPs x Trios)")

        pd.DataFrame(concordance_records).to_csv(OUT / "beagle_mendel_phase_concordance_by_chr.csv", index=False)

        print("\n=== Step 2: Writing Pseudo-Homozygous PLINK Datasets (Paternal vs Maternal Gametes) ===")
        bim_df = pd.DataFrame(bim_rows)
        fam_gametes = pd.DataFrame(
            {
                "FID": "WAGYU",
                "IID": trios["IID_reg"],
                "PAT": "0",
                "MAT": "0",
                "SEX": trios["SEX"],
                "PHE": "-9",
            }
        )

        for pref, H_mat in ((pat_prefix, H_pat_full), (mat_prefix, H_mat_full)):
            bim_df.to_csv(f"{pref}.bim", sep="\t", header=False, index=False)
            fam_gametes.to_csv(f"{pref}.fam", sep=" ", header=False, index=False)
            write_plink_bed_pseudo_homozygous(H_mat, Path(f"{pref}.bed"))
            print(f"  Saved PLINK dataset: {pref}.{{bed,bim,fam}}")

    print("\n=== Step 3: Computing LD Decay (Exact r^2 up to 1,000 kb across 29 autosomes) ===")
    summary_rows = []
    curves_10kb = {}
    intervals_dict = {}

    for label, H_mat in (("Paternal_Gametes", H_pat_full), ("Maternal_Gametes", H_mat_full)):
        d_arr, r2_arr = compute_genome_ld_arrays(H_mat, bim_df, max_dist_bp=1_000_000)
        res, df_10kb, df_int = fit_ld_model_from_arrays(d_arr, r2_arr, n_gametes=len(trios))
        res["group"] = label
        summary_rows.append(res)
        curves_10kb[label] = df_10kb
        intervals_dict[label] = df_int
        df_10kb.to_csv(OUT / f"ld_decay_10kb_{label}.csv", index=False)
        df_int.to_csv(OUT / f"ld_decay_intervals_{label}.csv", index=False)
        print(f"  {label}: {res}", flush=True)

    df_sum = pd.DataFrame(summary_rows)[
        [
            "group",
            "n_gametes",
            "snp_pairs",
            "mean_r2_le100kb",
            "mean_r2_le500kb",
            "mean_r2_all_1Mb",
            "b0_raw",
            "kb_r2_0.2_raw",
            "b0_adj",
            "kb_r2_0.2_adj",
        ]
    ]
    df_sum.to_csv(OUT / "RESUMO_LD_GAMETICO_243_TRIOS.csv", index=False)
    print("\n=== Summary Table ===")
    print(df_sum.to_string(index=False))

    # Combined intervals comparison table
    p_int = intervals_dict["Paternal_Gametes"].rename(
        columns={"mean_r2": "mean_r2_pat", "median_r2": "median_r2_pat", "mean_r2_adj": "mean_r2_adj_pat", "count": "pairs_pat"}
    )
    m_int = intervals_dict["Maternal_Gametes"].rename(
        columns={"mean_r2": "mean_r2_mat", "median_r2": "median_r2_mat", "mean_r2_adj": "mean_r2_adj_mat", "count": "pairs_mat"}
    )
    comb_int = p_int[["interval", "pairs_pat", "mean_r2_pat", "mean_r2_adj_pat"]].merge(
        m_int[["interval", "pairs_mat", "mean_r2_mat", "mean_r2_adj_mat"]], on="interval"
    )
    comb_int["delta_r2_pat_minus_mat"] = comb_int["mean_r2_pat"] - comb_int["mean_r2_mat"]
    comb_int["pct_diff_pat_vs_mat"] = 100.0 * comb_int["delta_r2_pat_minus_mat"] / comb_int["mean_r2_mat"]
    comb_int.to_csv(OUT / "TABELA_INTERVALOS_PAT_VS_MAT_243_TRIOS.csv", index=False)
    print("\n=== Binned Intervals Table ===")
    print(comb_int.round(4).to_string(index=False))

    # Step 4: Balanced sire-family rarefaction (20 random iterations, n = 36 trios without repeating dams)
    print("\n=== Step 4: Balanced Rarefaction (20 iterations, 36 unique sires x 36 unique dams) ===")
    rng = np.random.default_rng(42)
    sire_groups = {}
    for idx, row in trios.iterrows():
        sire_groups.setdefault(row["PAT_reg"], []).append((idx, row["MAT_reg"]))

    pat_kbs, mat_kbs, pat_b0s, mat_b0s = [], [], [], []
    for rep in range(20):
        used_dams = set()
        picked = []
        for s in sorted(sire_groups.keys(), key=lambda k: len(set(d for _, d in sire_groups[k]))):
            avail = [(i, d) for i, d in sire_groups[s] if d not in used_dams]
            if not avail:
                raise RuntimeError(f"No unused dam available for sire {s} in iteration {rep}")
            i_pick, d_pick = avail[rng.integers(0, len(avail))]
            used_dams.add(d_pick)
            picked.append(i_pick)
        picked = np.array(picked)
        assert len(picked) == len(used_dams) == 36
        dp, r2p = compute_genome_ld_arrays(H_pat_full[:, picked], bim_df, max_dist_bp=1_000_000)
        rp, _, _ = fit_ld_model_from_arrays(dp, r2p, n_gametes=36)
        dm, r2m = compute_genome_ld_arrays(H_mat_full[:, picked], bim_df, max_dist_bp=1_000_000)
        rm, _, _ = fit_ld_model_from_arrays(dm, r2m, n_gametes=36)
        pat_kbs.append(rp["kb_r2_0.2_adj"]); pat_b0s.append(rp["b0_adj"])
        mat_kbs.append(rm["kb_r2_0.2_adj"]); mat_b0s.append(rm["b0_adj"])

    sens_df = pd.DataFrame([
        {
            "Cohort": "36 Trios (Balanced Rarefaction, 20 reps)",
            "Gamete": "Paternal",
            "N_gametes": 36,
            "N_unique_parents": 36,
            "N_eff_parents": 36.0,
            "kb_r2_0.20_adj": round(float(np.mean(pat_kbs)), 1),
            "b0_adj": round(float(np.mean(pat_b0s)), 3),
            "kb_r2_0.20_sd": round(float(np.std(pat_kbs, ddof=1)), 2),
        },
        {
            "Cohort": "36 Trios (Balanced Rarefaction, 20 reps)",
            "Gamete": "Maternal",
            "N_gametes": 36,
            "N_unique_parents": 36,
            "N_eff_parents": 36.0,
            "kb_r2_0.20_adj": round(float(np.mean(mat_kbs)), 1),
            "b0_adj": round(float(np.mean(mat_b0s)), 3),
            "kb_r2_0.20_sd": round(float(np.std(mat_kbs, ddof=1)), 2),
        },
    ])
    sens_df.to_csv(OUT / "sensitivity_ld_36_trios.csv", index=False)
    print(sens_df.to_string(index=False))


if __name__ == "__main__":
    main()

