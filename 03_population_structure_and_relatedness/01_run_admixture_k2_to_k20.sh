#!/bin/bash
# Stage 03 — Unsupervised ADMIXTURE Analysis (K = 2 to K = 20, 5-fold CV)
# LD-pruned autosomal panel: 5,453 SNPs (r^2 < 0.05; 50-SNP windows, 10-SNP steps)

ADMIXTURE_BIN="${ADMIXTURE_BIN:-admixture}"
INPUT_FILE="${1:-./data/processed/admixture_input.bed}"
OUT_DIR="${2:-./data_outputs/admixture}"
mkdir -p "$OUT_DIR"
cd "$OUT_DIR" || exit 1

for K in $(seq 2 20); do
    echo "--- Running ADMIXTURE K=$K (5-fold CV) ---"
    $ADMIXTURE_BIN --cv=5 "$INPUT_FILE" "$K" -j5 | tee "log${K}.out"
done

grep -h "CV error" log*.out > cv_errors.txt
echo "ADMIXTURE (K=2..20) completed. CV errors saved to cv_errors.txt"
