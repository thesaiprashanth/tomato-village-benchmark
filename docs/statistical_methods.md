# Statistical Methodology & Methodological Caveats

This document specifies the exact statistical tests implemented in `evaluation/statistical_analysis.py` and `evaluation/extra_rigor_checks.py`, together with their assumptions and verification status.

## 1. Avoiding Independence Fallacy in Repeated Grouped CV
Across 4 architectures × 5 outer folds × 3 training seeds (`60` baseline runs), the 15 fold–seed runs per model share overlapping 3-fold training sets and are **not** 15 independent test sets. Therefore:
- **Fold-level summary:** Seeds (`42, 123, 2026`) are averaged *within* each outer fold first; fold mean ± SD is reported across the $n = 5$ held-out folds alongside inter-seed SD and raw 15-run min/max (`evaluation/metrics/architecture_test_summary.csv`). Note that $n=5$ fold SD reflects between-fold variability rather than an independent-sample normal CI.
- **Pooled out-of-fold (OOF) seed ensemble:** Because every image in `manifests/cleaned_dataset.csv` (`n = 2,094`) appears in exactly one outer test fold, stacking out-of-fold test predictions gives a complete $2,094$-image evaluation set (`1,970` clusters). Softmax probabilities are averaged across the 3 seeds per image prior to computing the 3-seed OOF ensemble predictions (`seed_ens`).

## 2. Cluster-Bootstrap 95% Confidence Intervals
Implemented in `cluster_bootstrap_ci` and `paired_cluster_bootstrap_diffs` (`B = 2,000` bootstrap replicates, `seed = 42`):
- **Sampling unit:** `conservative_group_id` ($G = 1,970$ independent clusters), not individual images, so burst captures from the same session are resampled together with replacement.
- **Outputs:** Percentile 95% CIs (`2.5th–97.5th`) for Accuracy, Balanced Accuracy, Macro F1, per-class F1, and all paired metric differences ($\Delta\text{Acc}$, $\Delta\text{BalAcc}$, $\Delta\text{Macro F1}$, and minority-class recall/F1 deltas).

## 3. Obuchowski (1998) Cluster-Adjusted McNemar Test & Assumptions
Implemented in `obuchowski_clustered_mcnemar(c1, c2, groups)` in `evaluation/extra_rigor_checks.py` for paired binary correctness $c_{1,gj}, c_{2,gj} \in \{0, 1\}$:
- Let $d_{gj} = c_{1,gj} - c_{2,gj} \in \{-1, 0, +1\}$, cluster sum $D_g = \sum_{j \in g} d_{gj}$, grand sum $D_{\text{total}} = \sum_{g=1}^{G} D_g$, and cluster mean $\bar{D} = D_{\text{total}} / G$.
- Cluster variance estimator:
  $$\widehat{\text{Var}}_{\text{clust}}(D_{\text{total}}) = \frac{G}{G - 1} \sum_{g=1}^{G} (D_g - \bar{D})^2$$
- Test statistic (with optional continuity correction):
  $$\chi^2_{\text{Ob}} = \frac{\left(\max(0, |D_{\text{total}}| - 1)\right)^2}{\widehat{\text{Var}}_{\text{clust}}(D_{\text{total}})}, \quad p_{\text{Ob}} = P(\chi^2_1 \ge \chi^2_{\text{Ob}})$$
- Empirical design effect: $\text{DEFF} = \widehat{\text{Var}}_{\text{clust}} / (n_{10} + n_{01})$.

**Important Statistical Caveats (Required Disclosure):**
1. **Unconditional vs. Conditional Variance Estimator:** As implemented, $\widehat{\text{Var}}_{\text{clust}}$ uses the sample variance of cluster sums $D_g$ around $\bar{D}$ (matching the classic survey/Obuchowski formulation) together with a continuity correction `(|D_total| - 1)^2` and a 1-df $\chi^2$ reference distribution. For comparison, naive unclustered continuity-corrected McNemar `p_raw_mcnemar` is always reported alongside `p_obuchowski` in `evaluation/statistical_tests/pairwise_all6_obuchowski.csv`.
2. **Boundary Behavior:** On small discordant counts ($n_{10} + n_{01} < 25$), naive McNemar switches to exact binomial (`binomtest`), whereas `obuchowski_clustered_mcnemar` uses the large-cluster $\chi^2$ approximation ($G=1,970$ is large, though discordant clusters can be sparse for individual small-delta comparisons). This implementation passes software and mathematical scaling unit tests (`evaluation/test_statistical_methods.py`, verifying that duplicating clusters $3\times$ scales DEFF $\approx 3\times$ without inflating $\chi^2$), **and should not be regarded as externally peer-certified beyond the documented formulation above**.
3. **OOF Dependence:** Pooling predictions across 5 folds means different folds were trained on overlapping subsets (60% training data each). Thus OOF p-values characterize ensemble out-of-fold error on the fixed `2,094`-image cohort rather than strictly disjoint 3-way splits.

## 4. Multiple Comparisons & Logit-Adjustment Selection
- **Holm–Bonferroni (`holm_bonferroni`):** Applied across all $m = 6$ pairwise architecture comparisons (`pairwise_all6_obuchowski.csv`) and across models in imbalance testing at family-wise $\alpha = 0.05$.
- **Leakage-Free $\tau^*$ Selection:** For post-hoc logit prior adjustment ($z'_c = z_c - \tau \log \pi_{k,c}$), $\pi_k$ is computed strictly from fold $k$'s training partition and $\tau^* \in [0.00, 1.50]$ (step `0.05`) is selected strictly on **fold $k$'s own validation partition** (`select_fold_val_taus`) before touching fold $k$'s held-out test logits.
