# === PART 1: INPUT VERIFICATION ===

"""01. Confirm the raw chip files, sex table, and software."""

from config import (
    ADMIXTURE,
    BEAGLE,
    BIRTH_CSV,
    PLINK,
    PUBLISHED,
    RAW_100K,
    RAW_50K,
    SEX_FAM,
)
from common import read_fam, save_state, sex_counts


def main():
    missing = []
    for path in (RAW_50K.with_suffix(".bed"), RAW_100K.with_suffix(".bed"), SEX_FAM, PLINK, BEAGLE, ADMIXTURE):
        if not path.exists():
            missing.append(str(path))
    if missing:
        raise SystemExit("Missing inputs:\n" + "\n".join(missing))

    raw50 = read_fam(RAW_50K.with_suffix(".fam"))
    raw100 = read_fam(RAW_100K.with_suffix(".fam"))
    sex = read_fam(SEX_FAM)
    ids50 = {f"{r[0]}_{r[1]}" for r in raw50}
    ids100 = {f"{r[0]}_{r[1]}" for r in raw100}
    sex_ids = {r[1] for r in sex}
    if ids50 & ids100:
        raise SystemExit("A sample is in both chip files. The pipeline expects disjoint 50K and 100K sets.")
    if (ids50 | ids100) - sex_ids:
        raise SystemExit("Sex table all_50k.fam does not cover every raw FID_IID.")

    n50, n100 = len(raw50), len(raw100)
    males, females, unknown = sex_counts(sex)
    print(f"50K originals: {n50} animals")
    print(f"100K originals: {n100} animals")
    print(f"Sex table: {len(sex)} animals, {males} males, {females} females, {unknown} unrecorded")
    print(f"Birth table: {BIRTH_CSV} exists={BIRTH_CSV.exists()}")
    if n50 != PUBLISHED["n_raw_50k"] or n100 != PUBLISHED["n_raw_100k"]:
        print("WARNING: raw counts differ from the manuscript (613 and 1,055).")
    save_state({"n_raw_50k": n50, "n_raw_100k": n100, "mode_checked": True})


# === PART 2: ID HARMONIZATION ===

"""02. Rename samples to FID_IID, the identifier used in the atlas."""

from config import OUT, RAW_100K, RAW_50K
from common import atlas_id, copy_bfile, read_fam, save_state, write_fam


def harmonize(src, dest):
    rows = read_fam(src.with_suffix(".fam"))
    renamed = []
    for fid, iid, pat, mat, sex, pheno in rows:
        new = atlas_id(fid, iid)
        renamed.append([new, new, "0", "0", sex, pheno])
    copy_bfile(src, dest)
    write_fam(dest.with_suffix(".fam"), renamed)
    return {atlas_id(r[0], r[1]) for r in rows}


def main():
    out50 = OUT / "02_harmonized" / "chip_50k"
    out100 = OUT / "02_harmonized" / "chip_100k"
    ids50 = harmonize(RAW_50K, out50)
    ids100 = harmonize(RAW_100K, out100)
    (OUT / "02_harmonized").mkdir(parents=True, exist_ok=True)
    (OUT / "02_harmonized" / "ids_100k.txt").write_text("\n".join(sorted(ids100)) + "\n", encoding="utf-8")
    save_state({
        "chip_50k": str(out50),
        "chip_100k": str(out100),
        "ids_100k": sorted(ids100),
        "n_50k": len(ids50),
        "n_100k": len(ids100),
    })
    print(f"Harmonized {len(ids50)} 50K and {len(ids100)} 100K animals")


# === PART 3: DUPLICATE DETECTION & DEDUPLICATION (PI_HAT > 0.98) ===

"""05. Drop technical duplicates (PI_HAT > 0.98) from the imputed atlas.

The comparison uses only the SNPs typed on the 50K chip, the markers measured
before imputation. Imputed 100K-only sites are not part of this test. The
genotypes themselves stay the ones already in the imputed matrix: this step
does not run Beagle again. Keep rule, as stated in the manuscript: if the two
chips differ, keep the 100K record; if the density is the same, keep the higher
call rate. Ties break on the sample id.
"""

from collections import defaultdict
from pathlib import Path

from config import DUPLICATE_PI_HAT, GENO_DESCRIPTIVE, OUT, PANEL_1602, PANEL_1668, RAW_50K
from common import load_state, plink, read_fam, save_state


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def call_rates(prefix, dest):
    plink(["--bfile", str(prefix), "--missing", "--out", str(dest)])
    rates = {}
    for line in dest.with_suffix(".imiss").read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 6:
            rates[parts[1]] = float(parts[5])
    return rates


def choose_keep(members, ids_100k, fmiss):
    members = list(members)
    on_100k = [m for m in members if m in ids_100k]
    if on_100k and len(on_100k) != len(members):
        pool = on_100k
    else:
        pool = members
    pool.sort(key=lambda m: (fmiss.get(m, 1.0), m))
    return pool[0]


def ids_on_100k(path) -> set[str]:
    ids = set()
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            ids.add(f"{parts[0]}_{parts[1]}")
    return ids


def snps_typed_on_50k(dest: Path) -> Path:
    """Markers on the original 50K chip. Both arrays measured these; the rest are imputed."""
    names = []
    for line in RAW_50K.with_suffix(".bim").read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            names.append(parts[1])
    dest.write_text("\n".join(names) + "\n", encoding="utf-8")
    return dest


def records_to_remove(atlas, ids_100k, work) -> list[str]:
    """Pairs with PI_HAT above the manuscript cutoff, one record removed each.

    IBD is calculated on the 50K SNPs. Imputed 100K-only sites are not used.
    work is the directory for the PLINK genome and missingness files.
    """
    work.mkdir(parents=True, exist_ok=True)
    plink([
        "--bfile", str(atlas),
        "--extract", str(snps_typed_on_50k(work / "snps_no_chip_50k.txt")),
        "--genome", "--min", str(DUPLICATE_PI_HAT),
        "--out", str(work / "duplicates"),
    ])
    fmiss = call_rates(atlas, work / "missing")
    uf = UnionFind()
    genome = (work / "duplicates.genome").read_text(encoding="utf-8", errors="replace").splitlines()
    header = genome[0].split()
    i1, i2, ip = header.index("IID1"), header.index("IID2"), header.index("PI_HAT")
    for line in genome[1:]:
        parts = line.split()
        if not parts or float(parts[ip]) <= DUPLICATE_PI_HAT:
            continue
        uf.union(parts[i1], parts[i2])
    groups = defaultdict(set)
    for iid in list(uf.parent):
        groups[uf.find(iid)].add(iid)
    remove = []
    for members in groups.values():
        if len(members) < 2:
            continue
        keep = choose_keep(members, ids_100k, fmiss)
        remove.extend(iid for iid in members if iid != keep)
    return sorted(set(remove))


def write_descriptive_panel(atlas):
    """Call-rate filter. The manuscript applies it after imputation, on the unique animals."""
    cleaned = OUT / "05_duplicates" / "cleaned"
    cleaned.parent.mkdir(parents=True, exist_ok=True)
    plink([
        "--bfile", str(atlas),
        "--chr", "1-29",
        "--geno", str(GENO_DESCRIPTIVE),
        "--make-bed",
        "--out", str(cleaned),
    ])
    save_state({"cleaned": str(cleaned)})
    print("Descriptive panel:", cleaned)
    return cleaned


def screen_existing_atlas(state):
    atlas = state["atlas"]
    out = OUT / "05_duplicates"
    ids_100k = set(state.get("ids_100k") or [])
    if not ids_100k:
        ids_path = OUT / "02_harmonized" / "ids_100k.txt"
        if ids_path.exists():
            ids_100k = set(ids_path.read_text(encoding="utf-8").split())

    atlas_path = Path(atlas)
    if atlas_path.resolve() == PANEL_1668.resolve():
        ref_100k = PANEL_1668.parent / "ref_100k.fam"
        if ref_100k.exists():
            ids_100k = ids_on_100k(ref_100k)
    remove = records_to_remove(atlas, ids_100k, out)
    genome_lines = (out / "duplicates.genome").read_text(encoding="utf-8", errors="replace").splitlines()
    n_pairs = sum(1 for line in genome_lines[1:] if line.strip())
    fam = {row[1]: row[0] for row in read_fam(str(atlas) + ".fam")}
    remove_text = "".join(f"{fam[iid]} {iid}\n" for iid in remove)
    remove_path = out / "remove_duplicates.txt"
    remove_path.write_text(remove_text, encoding="utf-8")
    if atlas_path.resolve() == PANEL_1668.resolve():
        article_remove = PANEL_1668.parent / "remove_duplicates.txt"
        article_remove.write_text(remove_text, encoding="utf-8")
        plink([
            "--bfile", str(PANEL_1668), "--remove", str(article_remove),
            "--make-bed", "--out", str(PANEL_1602),
        ])

    dedup = out / "deduplicated"
    if remove:
        plink(["--bfile", atlas, "--remove", str(remove_path), "--make-bed", "--out", str(dedup)])
    else:
        from common import copy_bfile
        copy_bfile(atlas, dedup)

    save_state({
        "n_duplicate_pairs": n_pairs,
        "n_removed_duplicates": len(remove),
    })
    print(f"Duplicate pairs above {DUPLICATE_PI_HAT}: {n_pairs}")
    print(f"Records removed: {len(remove)}")
    write_descriptive_panel(dedup)


def main():
    state = load_state()
    if not state.get("atlas"):
        raise SystemExit("Duplicate step reads the imputed atlas. It does not run Beagle.")
    screen_existing_atlas(state)
