"""03. Impute the 50K animals onto the observed 100K panel, within breed.

Beagle is seeded. A seeded rerun is repeatable. It still may not match the
frozen atlas if that file was produced with another seed. Use --mode frozen-atlas
or --mode article-files when the goal is the published genotype matrix.
"""

from config import BEAGLE, BEAGLE_HEAP, BEAGLE_SEED, BEAGLE_THREADS, OUT
from common import load_state, plink, run, save_state


def main():
    state = load_state()
    chip50 = state["chip_50k"]
    chip100 = state["chip_100k"]
    out = OUT / "03_imputation"
    out.mkdir(parents=True, exist_ok=True)

    plink(["--bfile", chip100, "--recode", "vcf-iid", "--out", str(out / "reference_100k")])
    plink(["--bfile", chip50, "--recode", "vcf-iid", "--out", str(out / "target_50k")])

    phased = out / "reference_100k_phased"
    if not Path_exists(phased):
        run([
            "java", f"-Xmx{BEAGLE_HEAP}", "-jar", str(BEAGLE),
            f"gt={out / 'reference_100k.vcf'}",
            f"out={phased}",
            f"nthreads={BEAGLE_THREADS}",
            f"seed={BEAGLE_SEED}",
        ])
    imputed = out / "imputed_50k"
    run([
        "java", f"-Xmx{BEAGLE_HEAP}", "-jar", str(BEAGLE),
        f"gt={out / 'target_50k.vcf'}",
        f"ref={phased}.vcf.gz",
        f"out={imputed}",
        f"nthreads={BEAGLE_THREADS}",
        f"seed={BEAGLE_SEED}",
    ])
    plink([
        "--vcf", str(imputed.with_suffix(".vcf.gz")),
        "--double-id", "--make-bed", "--out", str(out / "imputed_50k"),
    ])
    save_state({"imputed_50k": str(out / "imputed_50k"), "beagle_seed": BEAGLE_SEED})
    print("Imputed 50K animals are in", out / "imputed_50k")


def Path_exists(prefix):
    from pathlib import Path
    return Path(str(prefix) + ".vcf.gz").exists()
