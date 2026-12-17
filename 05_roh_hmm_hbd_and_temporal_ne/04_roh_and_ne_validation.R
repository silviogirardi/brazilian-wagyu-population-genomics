# ==============================================================================
# R VALIDATION SCRIPT: STRICT ROH AND TEMPORAL LOG-LINEAR Ne
# Project: Full-Blood Brazilian Wagyu Population Genomics
# ==============================================================================

suppressPackageStartupMessages({
  library(tidyverse)
  library(data.table)
  library(boot)
})

cat("Starting R validation pipeline for strict ROH and temporal Ne\n")

# ------------------------------------------------------------------------------
# 1. STRATIFIED VALIDATION: 100K DIRECT vs. 50K IMPUTED
# ------------------------------------------------------------------------------
validate_imputation_roh <- function(roh_indiv_file, sample_info_file) {
  cat("[1/4] Running stratified platform validation (100K Direct vs. 50K Imputed)...\n")
  roh_df <- fread(roh_indiv_file)
  info_df <- fread(sample_info_file)

  df <- inner_join(roh_df, info_df, by = "IID") %>%
    mutate(Platform = ifelse(Platform == "100K", "100K_Direct", "50K_Imputed"))

  autosomal_kb <- 2489385.779
  df <- df %>%
    mutate(F_ROH = KB / autosomal_kb, Mean_ROH_Len_Mb = (KB / NSEG) / 1000)

  summary_stats <- df %>%
    group_by(Platform) %>%
    summarise(
      N = n(),
      Mean_NSEG = mean(NSEG, na.rm = TRUE), SD_NSEG = sd(NSEG, na.rm = TRUE),
      Mean_KB = mean(KB, na.rm = TRUE), SD_KB = sd(KB, na.rm = TRUE),
      Mean_FROH = mean(F_ROH, na.rm = TRUE), SD_FROH = sd(F_ROH, na.rm = TRUE),
      Median_FROH = median(F_ROH, na.rm = TRUE), IQR_FROH = IQR(F_ROH, na.rm = TRUE)
    )
  print(summary_stats)

  ks_froh <- ks.test(df$F_ROH[df$Platform == "100K_Direct"], df$F_ROH[df$Platform == "50K_Imputed"])
  w_froh  <- wilcox.test(F_ROH ~ Platform, data = df)
  cat(sprintf("  -> KS Test (F_ROH): D = %.4f, p-value = %.4e\n", ks_froh$statistic, ks_froh$p.value))
  cat(sprintf("  -> Wilcoxon Test (F_ROH): W = %.1f, p-value = %.4e\n", w_froh$statistic, w_froh$p.value))
  return(df)
}

# ------------------------------------------------------------------------------
# 2. ROH LENGTH CLASS DECOMPOSITION (APPROXIMATE ANCESTRAL HORIZONS)
# ------------------------------------------------------------------------------
decompose_roh_classes <- function(roh_hom_file, total_n_samples) {
  cat("[2/4] Computing strict ROH length classes (1-2, 2-4, 4-8, 8-16, >16 Mb)...\n")
  roh <- fread(roh_hom_file)
  autosomal_kb <- 2489385.779

  roh <- roh %>%
    mutate(
      MB = KB / 1000,
      Class = case_when(
        MB >= 1  & MB < 2  ~ "1-2 Mb (~25-50 gen)",
        MB >= 2  & MB < 4  ~ "2-4 Mb (~12-25 gen)",
        MB >= 4  & MB < 8  ~ "4-8 Mb (~6-12 gen)",
        MB >= 8  & MB < 16 ~ "8-16 Mb (~3-6 gen)",
        MB >= 16           ~ ">16 Mb (<=3 gen)"
      )
    ) %>%
    filter(!is.na(Class))

  class_summary <- roh %>%
    group_by(Class) %>%
    summarise(Total_Segments = n(), Mean_KB_Per_Animal = sum(KB) / total_n_samples, Mean_FROH = (sum(KB) / total_n_samples) / autosomal_kb) %>%
    arrange(match(Class, c("1-2 Mb (~25-50 gen)", "2-4 Mb (~12-25 gen)", "4-8 Mb (~6-12 gen)", "8-16 Mb (~3-6 gen)", ">16 Mb (<=3 gen)")))

  print(class_summary)
  return(class_summary)
}

# ------------------------------------------------------------------------------
# 3. LOG-LINEAR TEMPORAL REGRESSION (PEREZ-ENCISO 1995; DOEKES ET AL. 2018)
# ------------------------------------------------------------------------------
estimate_temporal_ne <- function(indiv_roh_file, birth_year_file, L_years = 7.96) {
  cat("[3/4] Estimating temporal Ne via log-linear regression...\n")
  df <- fread(indiv_roh_file)
  yrs <- fread(birth_year_file)

  merged <- inner_join(df, yrs, by = "IID") %>%
    filter(!is.na(Birth_Year) & Birth_Year >= 2007 & Birth_Year <= 2024) %>%
    mutate(neg_log_1_minus_F = -log(1 - F_ROH_total))

  mod <- lm(neg_log_1_minus_F ~ Birth_Year, data = merged)
  beta <- coef(mod)["Birth_Year"]
  se_beta <- summary(mod)$coefficients["Birth_Year", "Std. Error"]
  p_val <- summary(mod)$coefficients["Birth_Year", "Pr(>|t|)"]

  delta_f <- 1 - exp(-beta * L_years)
  ne_est <- 1 / (2 * delta_f)

  cat(sprintf("  -> Annual slope (beta): %.5f (SE: %.5f; p = %.4f)\n", beta, se_beta, p_val))
  cat(sprintf("  -> Generation interval (L): %.2f yr | Temporal Ne: %.1f\n\n", L_years, ne_est))
  return(list(model = mod, Ne = ne_est, beta = beta))
}

# ------------------------------------------------------------------------------
# 4. EMPIRICAL ROH ISLANDS (>=30% INCIDENCE & 99TH PERCENTILE)
# ------------------------------------------------------------------------------
detect_roh_islands <- function(hom_summary_file, total_n_samples) {
  cat("[4/4] Mapping empirical ROH islands...\n")
  summ <- fread(hom_summary_file) %>% mutate(Freq = UNAFF / total_n_samples)
  p99 <- quantile(summ$Freq, probs = 0.99, na.rm = TRUE)
  cat(sprintf("  -> 99th percentile incidence: %.2f%%\n", p99 * 100))
  islands <- summ %>% filter(Freq >= 0.30) %>% arrange(CHR, BP)
  cat(sprintf("  -> SNPs >= 30.0%% incidence: %d markers\n", nrow(islands)))
  return(islands)
}

cat("R validation pipeline loaded successfully.\n")
