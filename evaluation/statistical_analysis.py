"""
Statistical analysis for the 60-run Experiment V2 held-out test evaluation.

Computes:
1. Fold-averaged (n=5 folds, seeds averaged within fold first) + 15-run test metrics
   and inter-seed SD for all 4 architectures.
2. Per-class Precision, Recall, F1, OvR ROC-AUC (fold-averaged and pooled OOF).
3. Pooled out-of-fold (n=2,094 images across 1,970 burst clusters) cluster-bootstrap
   95% CIs (B=2,000 over conservative_group_id) per seed and seed-ensemble.
4. Pairwise McNemar tests across all 6 architecture pairs with Holm-Bonferroni
   correction (alpha=0.05), plus cluster-level paired permutation tests.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import PLANNED_TRAINING_SEEDS
from training.data import PRIMARY_CLASSES
from training.models import MODEL_SPECS, SUPPORTED_MODELS
DISPLAY_NAMES = {m: MODEL_SPECS[m]["display_name"] for m in SUPPORTED_MODELS}

RUNS_ROOT = PROJECT_ROOT / "results" / "metrics"
CE_DIR = RUNS_ROOT / "ce"
ANALYSIS_DIR = PROJECT_ROOT / "evaluation"
CLASS_TO_IDX = {c: i for i, c in enumerate(PRIMARY_CLASSES)}


def _safe_mcnemar_pvalue(b: int, c: int) -> Tuple[float, float]:
    """Return (statistic, exact_or_edwards_chi2_pvalue) using scipy."""
    n = b + c
    if n == 0:
        return 0.0, 1.0
    if n < 25:
        pval = float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)
        stat = float(min(b, c))
        return stat, pval
    stat = ((abs(b - c) - 1.0) ** 2) / float(n)
    pval = float(chi2.sf(stat, df=1))
    return float(stat), pval


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def load_all_test_outputs():
    metrics_map: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    preds_map: Dict[Tuple[str, int, int], List[Dict[str, str]]] = {}

    for m in SUPPORTED_MODELS:
        for f in [1, 2, 3, 4, 5]:
            for s in PLANNED_TRAINING_SEEDS:
                rdir = CE_DIR / m / f"fold_{f}" / f"seed_{s}"
                metrics_map[(m, f, s)] = json.loads((rdir / "test_metrics.json").read_text(encoding="utf-8"))
                with (rdir / "test_predictions.csv").open("r", encoding="utf-8") as fh:
                    preds_map[(m, f, s)] = list(csv.DictReader(fh))
    return metrics_map, preds_map


def build_oof_arrays(preds_map) -> Dict[Tuple[str, Any], Dict[str, np.ndarray]]:
    """
    Build aligned pooled OOF arrays (ordered by image_id) for each (model, seed)
    and for (model, 'seed_mean_prob').
    """
    oof: Dict[Tuple[str, Any], Dict[str, np.ndarray]] = {}
    prob_cols = [f"prob__{c}" for c in PRIMARY_CLASSES]

    ref_order: List[str] = []
    for m in SUPPORTED_MODELS:
        for s in PLANNED_TRAINING_SEEDS:
            rows = []
            for f in [1, 2, 3, 4, 5]:
                rows.extend(preds_map[(m, f, s)])
            rows.sort(key=lambda r: r["image_id"])
            img_ids = [r["image_id"] for r in rows]
            if not ref_order:
                ref_order = img_ids
            elif img_ids != ref_order:
                raise RuntimeError(f"OOF image_id alignment mismatch for {(m, s)}")

            y_true = np.array([CLASS_TO_IDX[r["true_class"]] for r in rows], dtype=np.int64)
            y_pred = np.array([CLASS_TO_IDX[r["predicted_class"]] for r in rows], dtype=np.int64)
            y_prob = np.array([[float(r[c]) for c in prob_cols] for r in rows], dtype=np.float64)
            groups = np.array([r["conservative_group_id"] for r in rows], dtype=object)
            oof[(m, s)] = {
                "y_true": y_true,
                "y_pred": y_pred,
                "y_prob": y_prob,
                "groups": groups,
            }

        # Seed-mean probability OOF ensemble (averaging 3 seeds per image)
        probs_stack = np.mean([oof[(m, s)]["y_prob"] for s in PLANNED_TRAINING_SEEDS], axis=0)
        y_true = oof[(m, PLANNED_TRAINING_SEEDS[0])]["y_true"]
        groups = oof[(m, PLANNED_TRAINING_SEEDS[0])]["groups"]
        y_pred_ens = np.argmax(probs_stack, axis=1)
        oof[(m, "seed_ens")] = {
            "y_true": y_true,
            "y_pred": y_pred_ens,
            "y_prob": probs_stack,
            "groups": groups,
        }
    return oof


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bootstrap over unique conservative_group_id clusters (B=2000)."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    grp_to_indices: Dict[str, np.ndarray] = defaultdict(list)
    for idx, g in enumerate(groups):
        grp_to_indices[g].append(idx)
    grp_arrays = [np.array(grp_to_indices[g], dtype=np.int64) for g in unique_groups]
    n_clusters = len(grp_arrays)

    labels = list(range(len(PRIMARY_CLASSES)))
    boot_acc = np.empty(n_boot, dtype=np.float64)
    boot_bacc = np.empty(n_boot, dtype=np.float64)
    boot_f1 = np.empty(n_boot, dtype=np.float64)
    boot_cls_f1 = np.empty((n_boot, len(PRIMARY_CLASSES)), dtype=np.float64)

    for b in range(n_boot):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([grp_arrays[c] for c in chosen])
        yt = y_true[idx]
        yp = y_pred[idx]
        boot_acc[b] = accuracy_score(yt, yp)
        boot_bacc[b] = balanced_accuracy_score(yt, yp)
        boot_f1[b] = f1_score(yt, yp, labels=labels, average="macro", zero_division=0)
        boot_cls_f1[b] = f1_score(yt, yp, labels=labels, average=None, zero_division=0)

    def ci(arr: np.ndarray) -> Tuple[float, float]:
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    return {
        "n_images": int(len(y_true)),
        "n_clusters": int(n_clusters),
        "n_boot": int(n_boot),
        "point_acc": float(accuracy_score(y_true, y_pred)),
        "acc_ci95": ci(boot_acc),
        "point_bacc": float(balanced_accuracy_score(y_true, y_pred)),
        "bacc_ci95": ci(boot_bacc),
        "point_f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_macro_ci95": ci(boot_f1),
        "per_class_f1": {
            PRIMARY_CLASSES[i]: {
                "point": float(f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)[i]),
                "ci95": ci(boot_cls_f1[:, i]),
            }
            for i in range(len(PRIMARY_CLASSES))
        },
    }


def main() -> int:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_map, preds_map = load_all_test_outputs()
    oof = build_oof_arrays(preds_map)

    # 1. Architecture summary (fold-averaged n=5 folds + 15-run summary)
    arch_rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []
    pooled_cms: Dict[str, Any] = {}

    for m in SUPPORTED_MODELS:
        fold_means = defaultdict(list)
        all_15 = defaultdict(list)
        inter_seed_f1_sds = []
        fold_pc = {c: defaultdict(list) for c in PRIMARY_CLASSES}

        for f in [1, 2, 3, 4, 5]:
            s_vals = defaultdict(list)
            s_pc = {c: defaultdict(list) for c in PRIMARY_CLASSES}
            for s in PLANNED_TRAINING_SEEDS:
                d = metrics_map[(m, f, s)]
                met = d["metrics"]
                for k in ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc_macro_ovr"]:
                    s_vals[k].append(float(met[k]))
                    all_15[k].append(float(met[k]))
                s_vals["val_f1_macro"].append(float(d["checkpoint_best_val_f1_macro"]))
                for pc in met["per_class"]:
                    c = pc["disease_class"]
                    for pk in ["precision", "recall", "f1", "roc_auc_ovr"]:
                        s_pc[c][pk].append(float(pc[pk]))

            for k, vs in s_vals.items():
                fold_means[k].append(statistics.mean(vs))
            inter_seed_f1_sds.append(statistics.stdev(s_vals["f1_macro"]))
            for c in PRIMARY_CLASSES:
                for pk in ["precision", "recall", "f1", "roc_auc_ovr"]:
                    fold_pc[c][pk].append(statistics.mean(s_pc[c][pk]))

        # Pooled OOF seed-mean + pooled across all 3 seeds (6,282 predictions summed for normalized CM)
        oof_ens = oof[(m, "seed_ens")]
        y_true_ens, y_pred_ens, y_prob_ens = oof_ens["y_true"], oof_ens["y_pred"], oof_ens["y_prob"]
        labels = list(range(len(PRIMARY_CLASSES)))
        cm_ens = confusion_matrix(y_true_ens, y_pred_ens, labels=labels)
        cm_all3 = sum(
            confusion_matrix(oof[(m, s)]["y_true"], oof[(m, s)]["y_pred"], labels=labels)
            for s in PLANNED_TRAINING_SEEDS
        )
        pooled_cms[m] = {
            "classes": PRIMARY_CLASSES,
            "cm_sum_15runs_or_3seeds": cm_all3.tolist(),
            "cm_seed_ensemble_2094": cm_ens.tolist(),
        }

        arch_rows.append(
            {
                "model_name": m,
                "display_name": DISPLAY_NAMES[m],
                "fold_val_f1_mean": round(statistics.mean(fold_means["val_f1_macro"]), 4),
                "fold_val_f1_sd": round(statistics.stdev(fold_means["val_f1_macro"]), 4),
                "fold_test_f1_mean": round(statistics.mean(fold_means["f1_macro"]), 4),
                "fold_test_f1_sd": round(statistics.stdev(fold_means["f1_macro"]), 4),
                "fold_test_acc_mean": round(statistics.mean(fold_means["accuracy"]), 6),
                "fold_test_acc_sd": round(statistics.stdev(fold_means["accuracy"]), 6),
                "fold_test_bacc_mean": round(statistics.mean(fold_means["balanced_accuracy"]), 6),
                "fold_test_bacc_sd": round(statistics.stdev(fold_means["balanced_accuracy"]), 6),
                "fold_test_prec_mean": round(statistics.mean(fold_means["precision_macro"]), 4),
                "fold_test_prec_sd": round(statistics.stdev(fold_means["precision_macro"]), 4),
                "fold_test_rec_mean": round(statistics.mean(fold_means["recall_macro"]), 4),
                "fold_test_rec_sd": round(statistics.stdev(fold_means["recall_macro"]), 4),
                "fold_test_wf1_mean": round(statistics.mean(fold_means["f1_weighted"]), 4),
                "fold_test_wf1_sd": round(statistics.stdev(fold_means["f1_weighted"]), 4),
                "fold_test_auc_mean": round(statistics.mean(fold_means["roc_auc_macro_ovr"]), 4),
                "fold_test_auc_sd": round(statistics.stdev(fold_means["roc_auc_macro_ovr"]), 4),
                "run15_test_f1_min": round(min(all_15["f1_macro"]), 4),
                "run15_test_f1_max": round(max(all_15["f1_macro"]), 4),
                "mean_inter_seed_f1_sd": round(statistics.mean(inter_seed_f1_sds), 4),
                "oof_seed_ens_f1_macro": round(float(f1_score(y_true_ens, y_pred_ens, labels=labels, average="macro")), 4),
                "oof_seed_ens_acc": round(float(accuracy_score(y_true_ens, y_pred_ens)), 6),
                "oof_seed_ens_bacc": round(float(balanced_accuracy_score(y_true_ens, y_pred_ens)), 6),
                "oof_seed_ens_auc": round(float(roc_auc_score(y_true_ens, y_prob_ens, labels=labels, multi_class="ovr", average="macro")), 4),
            }
        )

        # Per-class fold-averaged + support
        total_supports = np.bincount(y_true_ens, minlength=len(PRIMARY_CLASSES))
        p_e, r_e, f_e, _ = precision_recall_fscore_support(y_true_ens, y_pred_ens, labels=labels, average=None, zero_division=0)
        for c_idx, c in enumerate(PRIMARY_CLASSES):
            per_class_rows.append(
                {
                    "model_name": m,
                    "display_name": DISPLAY_NAMES[m],
                    "disease_class": c,
                    "support_total": int(total_supports[c_idx]),
                    "fold_prec_mean": round(statistics.mean(fold_pc[c]["precision"]), 4),
                    "fold_prec_sd": round(statistics.stdev(fold_pc[c]["precision"]), 4),
                    "fold_rec_mean": round(statistics.mean(fold_pc[c]["recall"]), 4),
                    "fold_rec_sd": round(statistics.stdev(fold_pc[c]["recall"]), 4),
                    "fold_f1_mean": round(statistics.mean(fold_pc[c]["f1"]), 4),
                    "fold_f1_sd": round(statistics.stdev(fold_pc[c]["f1"]), 4),
                    "fold_auc_mean": round(statistics.mean(fold_pc[c]["roc_auc_ovr"]), 4),
                    "fold_auc_sd": round(statistics.stdev(fold_pc[c]["roc_auc_ovr"]), 4),
                    "oof_ens_f1": round(float(f_e[c_idx]), 4),
                    "oof_ens_prec": round(float(p_e[c_idx]), 4),
                    "oof_ens_rec": round(float(r_e[c_idx]), 4),
                }
            )

    # 2. Cluster-bootstrap 95% CIs (per seed + seed-ensemble)
    boot_rows: List[Dict[str, Any]] = []
    boot_full: Dict[str, Any] = {}
    for m in SUPPORTED_MODELS:
        for s_tag in [*PLANNED_TRAINING_SEEDS, "seed_ens"]:
            arrs = oof[(m, s_tag)]
            res = cluster_bootstrap_ci(
                arrs["y_true"], arrs["y_pred"], arrs["groups"], n_boot=2000, seed=42
            )
            key = f"{m}__{s_tag}"
            boot_full[key] = res
            boot_rows.append(
                {
                    "model_name": m,
                    "seed_or_ens": str(s_tag),
                    "n_images": res["n_images"],
                    "n_clusters": res["n_clusters"],
                    "acc": round(res["point_acc"], 4),
                    "acc_ci95_lo": round(res["acc_ci95"][0], 4),
                    "acc_ci95_hi": round(res["acc_ci95"][1], 4),
                    "bacc": round(res["point_bacc"], 4),
                    "bacc_ci95_lo": round(res["bacc_ci95"][0], 4),
                    "bacc_ci95_hi": round(res["bacc_ci95"][1], 4),
                    "f1_macro": round(res["point_f1_macro"], 4),
                    "f1_macro_ci95_lo": round(res["f1_macro_ci95"][0], 4),
                    "f1_macro_ci95_hi": round(res["f1_macro_ci95"][1], 4),
                }
            )

    # 3. Pairwise McNemar tests (all 6 model pairs, per seed + seed-ensemble) with Holm-Bonferroni
    mcnemar_rows: List[Dict[str, Any]] = []
    for s_tag in [*PLANNED_TRAINING_SEEDS, "seed_ens"]:
        pair_results = []
        raw_pvals = []
        for m1, m2 in itertools.combinations(SUPPORTED_MODELS, 2):
            c1 = oof[(m1, s_tag)]["y_pred"] == oof[(m1, s_tag)]["y_true"]
            c2 = oof[(m2, s_tag)]["y_pred"] == oof[(m2, s_tag)]["y_true"]
            n11 = int(np.sum(c1 & c2))
            n10 = int(np.sum(c1 & ~c2))
            n01 = int(np.sum(~c1 & c2))
            n00 = int(np.sum(~c1 & ~c2))
            stat, pval = _safe_mcnemar_pvalue(n10, n01)
            raw_pvals.append(pval)
            pair_results.append((m1, m2, n11, n10, n01, n00, stat, pval))
        adj_pvals = holm_bonferroni(raw_pvals)
        for (m1, m2, n11, n10, n01, n00, stat, pval), padj in zip(pair_results, adj_pvals):
            mcnemar_rows.append(
                {
                    "seed_or_ens": str(s_tag),
                    "model_a": m1,
                    "model_b": m2,
                    "both_correct": n11,
                    "a_only_correct": n10,
                    "b_only_correct": n01,
                    "both_wrong": n00,
                    "acc_diff_a_minus_b_pct": round((n10 - n01) / len(c1) * 100.0, 2),
                    "statistic": round(stat, 4),
                    "p_raw": pval,
                    "p_holm": padj,
                    "significant_0_05": padj < 0.05,
                }
            )

    def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    for d in ["metrics", "bootstrap", "statistical_tests", "confusion_matrices"]:
        (ANALYSIS_DIR / d).mkdir(parents=True, exist_ok=True)
    tables_dir = PROJECT_ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    write_csv(ANALYSIS_DIR / "metrics" / "architecture_test_summary.csv", arch_rows)
    write_csv(ANALYSIS_DIR / "metrics" / "per_class_test_summary.csv", per_class_rows)
    write_csv(ANALYSIS_DIR / "bootstrap" / "cluster_bootstrap_ci.csv", boot_rows)
    write_csv(ANALYSIS_DIR / "statistical_tests" / "pairwise_mcnemar_holm.csv", mcnemar_rows)
    write_csv(tables_dir / "architecture_test_summary.csv", arch_rows)
    write_csv(tables_dir / "per_class_test_summary.csv", per_class_rows)
    write_csv(tables_dir / "cluster_bootstrap_ci.csv", boot_rows)
    write_csv(tables_dir / "pairwise_mcnemar_holm.csv", mcnemar_rows)
    (ANALYSIS_DIR / "confusion_matrices" / "pooled_confusion_matrices.json").write_text(json.dumps(pooled_cms, indent=2), encoding="utf-8")
    (ANALYSIS_DIR / "bootstrap" / "cluster_bootstrap_full.json").write_text(json.dumps(boot_full, indent=2), encoding="utf-8")

    print("=== ARCHITECTURE TEST SUMMARY (n=5 Folds) ===")
    for r in arch_rows:
        print(
            f"{r['display_name']:18s} | ValF1={r['fold_val_f1_mean']:.4f}+/-{r['fold_val_f1_sd']:.4f} | "
            f"TestF1={r['fold_test_f1_mean']:.4f}+/-{r['fold_test_f1_sd']:.4f} | "
            f"Acc={r['fold_test_acc_mean']*100:.2f}%+/-{r['fold_test_acc_sd']*100:.2f}% | "
            f"BalAcc={r['fold_test_bacc_mean']*100:.2f}%+/-{r['fold_test_bacc_sd']*100:.2f}% | "
            f"AUC={r['fold_test_auc_mean']:.4f} | OOF_Ens_F1={r['oof_seed_ens_f1_macro']:.4f}"
        )
    print("\n=== PAIRWISE MCNEMAR (seed_ens) ===")
    for r in mcnemar_rows:
        if r["seed_or_ens"] == "seed_ens":
            print(
                f"{r['model_a']:18s} vs {r['model_b']:18s} | a_only={r['a_only_correct']:3d} b_only={r['b_only_correct']:3d} | "
                f"diff={r['acc_diff_a_minus_b_pct']:+.2f}% | p_raw={r['p_raw']:.4g} | p_holm={r['p_holm']:.4g} | sig={r['significant_0_05']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
