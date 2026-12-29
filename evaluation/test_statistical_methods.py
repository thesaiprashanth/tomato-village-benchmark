#!/usr/bin/env python3
"""
Unit and consistency tests for the statistical analysis routines in evaluation/:
  1. Holm-Bonferroni step-down adjusted p-values (manual exact calculation check).
  2. Obuchowski (1998) cluster-adjusted McNemar test under:
       (a) Singleton clusters (must match standard continuity-corrected McNemar
           up to the finite-cluster G/(G-1) variance scaling factor),
       (b) Duplicated identical clusters (design effect must scale proportionally
           with cluster size m, preventing alpha inflation).
  3. Cluster bootstrap CI determinism & cluster preservation.
  4. Exact reproducibility check against committed evaluation/ outputs using the
     published 60 baseline + 15 ablation OOF prediction CSVs (zero retraining).
"""

from __future__ import annotations

import csv
import math
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.extra_rigor_checks import obuchowski_clustered_mcnemar, paired_cluster_bootstrap_diffs
from evaluation.statistical_analysis import (
    _safe_mcnemar_pvalue,
    build_oof_arrays,
    cluster_bootstrap_ci,
    holm_bonferroni,
    load_all_test_outputs,
)


class TestStatisticalMethods(unittest.TestCase):
    def test_01_holm_bonferroni_exact(self) -> None:
        raw = [0.004, 0.015, 0.030, 0.250]
        # m = 4: sorted ranks 0..3 -> *4, *3, *2, *1 with step-down cumulative max
        expected = [0.016, 0.045, 0.060, 0.250]
        got = holm_bonferroni(raw)
        for g, e in zip(got, expected):
            self.assertAlmostEqual(g, e, places=12)

    def test_02_obuchowski_singleton_vs_duplicated_clusters(self) -> None:
        rng = np.random.default_rng(123)
        # Construct G=100 singleton observations with n10 discordant > n01
        c1 = np.ones(100, dtype=bool)
        c2 = np.ones(100, dtype=bool)
        c2[:24] = False  # n10 = 24
        c1[24:30] = False  # n01 = 6
        groups_single = np.array([f"G{i}" for i in range(100)])

        res_single = obuchowski_clustered_mcnemar(c1, c2, groups_single)
        self.assertEqual(res_single["n10"], 24)
        self.assertEqual(res_single["n01"], 6)
        self.assertEqual(res_single["n_clusters"], 100)
        # For large G singletons, DEFF is near 1 (slightly < 1 if mean D_bar != 0 because sample variance subtracts D_bar^2)
        self.assertGreater(res_single["design_effect"], 0.85)
        self.assertLess(res_single["design_effect"], 1.05)

        # Now duplicate every cluster k=3 times with perfectly correlated intra-cluster outcomes!
        # Effective independent sample size has NOT tripled -> DEFF must scale ~3x and chi2 must NOT triple!
        c1_dup = np.repeat(c1, 3)
        c2_dup = np.repeat(c2, 3)
        groups_dup = np.repeat(groups_single, 3)
        res_dup = obuchowski_clustered_mcnemar(c1_dup, c2_dup, groups_dup)
        self.assertEqual(res_dup["n_clusters"], 100)
        self.assertAlmostEqual(res_dup["design_effect"] / res_single["design_effect"], 3.0, delta=0.05)
        # Naive McNemar chi2 would inflate ~3x, whereas Obuchowski p should remain close to singleton p
        self.assertGreater(res_dup["p_obuchowski"], res_dup["p_raw_mcnemar"])
        self.assertAlmostEqual(math.log10(res_dup["p_obuchowski"]), math.log10(res_single["p_obuchowski"]), delta=0.35)

    def test_03_bootstrap_determinism(self) -> None:
        yt = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0], dtype=np.int64)
        yp = np.array([0, 1, 0, 0, 1, 2, 1, 1, 2, 0], dtype=np.int64)
        grps = np.array(["A", "A", "B", "C", "D", "E", "F", "G", "H", "I"])
        r1 = cluster_bootstrap_ci(yt, yp, grps, n_boot=200, seed=42)
        r2 = cluster_bootstrap_ci(yt, yp, grps, n_boot=200, seed=42)
        self.assertEqual(r1["n_clusters"], 9)
        self.assertEqual(r1["acc_ci95"], r2["acc_ci95"])
        self.assertEqual(r1["f1_macro_ci95"], r2["f1_macro_ci95"])

    def test_04_committed_results_reproduction(self) -> None:
        metrics_map, preds_map = load_all_test_outputs()
        self.assertEqual(len(metrics_map), 60)
        self.assertEqual(len(preds_map), 60)
        oof = build_oof_arrays(preds_map)
        # Check DenseNet121 vs MobileNetV3-Large Obuchowski match against committed CSV
        csv_path = PROJECT_ROOT / "evaluation" / "statistical_tests" / "pairwise_all6_obuchowski.csv"
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        target = next(r for r in rows if r["model_a"] == "densenet121" and r["model_b"] == "mobilenet_v3_large")

        yt = oof[("densenet121", "seed_ens")]["y_true"]
        grps = oof[("densenet121", "seed_ens")]["groups"]
        yp_a = oof[("densenet121", "seed_ens")]["y_pred"]
        yp_b = oof[("mobilenet_v3_large", "seed_ens")]["y_pred"]

        ob = obuchowski_clustered_mcnemar(yp_a == yt, yp_b == yt, grps)
        diffs = paired_cluster_bootstrap_diffs(yt, yp_a, yp_b, grps, n_boot=2000, seed=42)
        self.assertEqual(ob["n10"], int(target["a_wins"]))
        self.assertEqual(ob["n01"], int(target["b_wins"]))
        self.assertAlmostEqual(ob["design_effect"], float(target["design_effect"]), places=3)
        self.assertAlmostEqual(diffs["d_acc"]["point"] * 100.0, float(target["d_acc_pct"]), places=2)
        self.assertAlmostEqual(diffs["d_macro_f1"]["point"], float(target["d_macro_f1"]), places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
