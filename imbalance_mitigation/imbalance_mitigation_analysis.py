"""
Controlled Class-Imbalance Mitigation Analysis for Experiment V2.

Evaluates two complementary class-imbalance strategies on the identical 5-fold
StratifiedGroupKFold leakage-free benchmark (n=2,094 OOF images across 1,970 clusters):
  1. Training-time Effective-Number Class-Balanced Cross-Entropy ('effective_ce',
     beta=0.999, Cui et al. CVPR 2019) across all 5 outer folds x 3 seeds (15 runs)
     on ResNet18, compared directly against the 15-run unweighted CE baseline.
  2. Post-hoc Logit Prior Adjustment (Menon et al. ICLR 2021) applied to all 60
     frozen unweighted-CE checkpoints (4 architectures x 5 folds x 3 seeds), at:
       - Per-fold validation-tuned tau* (selected strictly on fold k's own
         validation split maximizing Macro F1; zero fold-k test leakage),
       - Fixed damped prior scaling (tau=0.50),
       - Canonical Bayes balanced-error prior scaling (tau=1.00).

Outputs CSV tables and JSON summaries with fold-averaged Mean +/- SD, 3-seed OOF
ensemble metrics, B=2,000 cluster-bootstrap 95% CIs, paired McNemar tests, and
per-class Precision/Recall/F1 (highlighting Early Blight, Late Blight, and Nitrogen Def.).
"""

from __future__ import annotations

import csv
import gc
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    CV_SPLITS_CSV,
    DATASET_DIR,
    ExperimentConfig,
    PLANNED_TRAINING_SEEDS,
    PRIMARY_MANIFEST_CSV,
)
from training.data import PRIMARY_CLASSES, load_and_verify_outer_fold_records
from evaluation.evaluate import evaluate_checkpoint
from training.models import MODEL_SPECS, SUPPORTED_MODELS

CE_DIR = PROJECT_ROOT / "results" / "metrics" / "ce"
ABLATION_ROOT = PROJECT_ROOT / "imbalance_mitigation"
EFF_RESNET_DIR = ABLATION_ROOT / "effective_number_loss" / "resnet18"
ANALYSIS_DIR = ABLATION_ROOT / "logit_adjustment"
PAPER_TABLES_DIR = PROJECT_ROOT / "results" / "tables"

CLASS_TO_IDX = {c: i for i, c in enumerate(PRIMARY_CLASSES)}
PROB_COLS = [f"prob__{c}" for c in PRIMARY_CLASSES]
TAU_GRID = np.round(np.arange(0.0, 1.51, 0.05), 2)


def _safe_mcnemar_pvalue(b: int, c: int) -> Tuple[float, float]:
    n = b + c
    if n == 0:
        return 0.0, 1.0
    if n < 25:
        pval = float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)
        return float(min(b, c)), pval
    stat = ((abs(b - c) - 1.0) ** 2) / float(n)
    return float(stat), float(chi2.sf(stat, df=1))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        running_max = max(running_max, min(1.0, p * (m - rank)))
        adj[orig_idx] = running_max
    return adj


def ensure_ablation_test_evaluations() -> None:
    """Evaluate any frozen effective_ce ResNet18 checkpoints lacking test_predictions.csv."""
    for f in [1, 2, 3, 4, 5]:
        for s in PLANNED_TRAINING_SEEDS:
            cfg = ExperimentConfig(
                model_name="resnet18",
                outer_fold=f,
                seed=s,
                imbalance_strategy="effective_ce",
                runs_dir=str(ABLATION_ROOT),  # Note: pretrained ablation outputs stored under effective_number_loss/
                dataset_dir=str(DATASET_DIR),
                primary_manifest_csv=str(PRIMARY_MANIFEST_CSV),
                cv_splits_csv=str(CV_SPLITS_CSV),
                device_preference="mps" if torch.backends.mps.is_available() else "cpu",
            )
            rdir = EFF_RESNET_DIR / f"fold_{f}" / f"seed_{s}"
            if not (rdir / "test_predictions.csv").is_file() or not (rdir / "test_metrics.json").is_file():
                evaluate_checkpoint(
                    cfg=cfg,
                    checkpoint_path=rdir / "best_model.pth",
                    partition="test",
                    output_dir=rdir,
                    benchmark_latency=False,
                    allow_unfrozen=False,
                )
                gc.collect()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()


def compute_fold_priors() -> Dict[int, np.ndarray]:
    priors: Dict[int, np.ndarray] = {}
    if Path(DATASET_DIR).is_dir():
        for f in [1, 2, 3, 4, 5]:
            parts = load_and_verify_outer_fold_records(
                dataset_dir=DATASET_DIR,
                primary_manifest_csv=PRIMARY_MANIFEST_CSV,
                cv_splits_csv=CV_SPLITS_CSV,
                outer_fold=f,
            )
            cnt = Counter(r["disease_class"] for r in parts["train"])
            arr = np.array([cnt[c] for c in PRIMARY_CLASSES], dtype=np.float64)
            priors[f] = arr / arr.sum()
        return priors

    with Path(CV_SPLITS_CSV).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for f in [1, 2, 3, 4, 5]:
        cnt = Counter(
            r["disease_class"]
            for r in rows
            if int(r["outer_fold"]) == f and r["partition"] == "train"
        )
        arr = np.array([cnt[c] for c in PRIMARY_CLASSES], dtype=np.float64)
        priors[f] = arr / arr.sum()
    return priors


def load_model_fold_predictions(base_dir: Path, f: int, partition: str) -> Dict[str, Any]:
    rows_by_seed: Dict[int, List[Dict[str, str]]] = {}
    for s in PLANNED_TRAINING_SEEDS:
        p = base_dir / f"fold_{f}" / f"seed_{s}" / f"{partition}_predictions.csv"
        with p.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        rows.sort(key=lambda r: r["image_id"])
        rows_by_seed[s] = rows

    ref_ids = [r["image_id"] for r in rows_by_seed[PLANNED_TRAINING_SEEDS[0]]]
    for s in PLANNED_TRAINING_SEEDS[1:]:
        if [r["image_id"] for r in rows_by_seed[s]] != ref_ids:
            raise RuntimeError(f"Aligned image_id mismatch in {base_dir} fold {f} seed {s}")

    y_true = np.array([CLASS_TO_IDX[r["true_class"]] for r in rows_by_seed[PLANNED_TRAINING_SEEDS[0]]], dtype=np.int64)
    groups = np.array([r["conservative_group_id"] for r in rows_by_seed[PLANNED_TRAINING_SEEDS[0]]], dtype=object)
    probs_by_seed = {
        s: np.array([[float(r[c]) for c in PROB_COLS] for r in rows_by_seed[s]], dtype=np.float64)
        for s in PLANNED_TRAINING_SEEDS
    }
    prob_ens = np.mean([probs_by_seed[s] for s in PLANNED_TRAINING_SEEDS], axis=0)
    return {
        "image_ids": ref_ids,
        "y_true": y_true,
        "groups": groups,
        "probs_by_seed": probs_by_seed,
        "prob_ens": prob_ens,
    }


def apply_logit_adjustment(probs: np.ndarray, prior: np.ndarray, tau: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Post-hoc logit prior adjustment (Menon et al. 2021):
      z'_c = log(p_c) - tau * log(pi_c)
      p'_c = softmax(z')
    """
    if abs(tau) < 1e-12:
        return np.argmax(probs, axis=1), probs
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    adj_logits = log_p - tau * np.log(prior)[None, :]
    adj_logits -= np.max(adj_logits, axis=1, keepdims=True)
    exp_l = np.exp(adj_logits)
    adj_probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    return np.argmax(adj_logits, axis=1), adj_probs


def select_fold_val_taus(
    val_folds: Dict[int, Dict[str, Any]],
    priors: Dict[int, np.ndarray],
) -> Dict[int, float]:
    """Select tau*_k strictly from outer fold k's own validation split (zero test/train overlap)."""
    val_tuned_taus: Dict[int, float] = {}
    for f in [1, 2, 3, 4, 5]:
        val_yt = val_folds[f]["y_true"]
        val_logp = np.log(np.clip(val_folds[f]["prob_ens"], 1e-12, 1.0))
        val_logpi = np.tile(np.log(priors[f]), (len(val_yt), 1))
        best_tau, best_vf1 = 0.0, -1.0
        for tau in TAU_GRID:
            vp = np.argmax(val_logp - float(tau) * val_logpi, axis=1)
            vf1 = float(f1_score(val_yt, vp, average="macro", zero_division=0))
            if vf1 > best_vf1:
                best_vf1 = vf1
                best_tau = float(tau)
        val_tuned_taus[f] = best_tau
    return val_tuned_taus


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    grp_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        grp_to_indices[g].append(idx)
    grp_arrays = [np.array(grp_to_indices[g], dtype=np.int64) for g in np.unique(groups)]
    n_clusters = len(grp_arrays)
    labels = list(range(len(PRIMARY_CLASSES)))

    boot_acc = np.empty(n_boot, dtype=np.float64)
    boot_bacc = np.empty(n_boot, dtype=np.float64)
    boot_f1 = np.empty(n_boot, dtype=np.float64)
    boot_cls_rec = np.empty((n_boot, len(PRIMARY_CLASSES)), dtype=np.float64)
    boot_cls_f1 = np.empty((n_boot, len(PRIMARY_CLASSES)), dtype=np.float64)

    for b in range(n_boot):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx_arr = np.concatenate([grp_arrays[c] for c in chosen])
        yt_b = y_true[idx_arr]
        yp_b = y_pred[idx_arr]
        boot_acc[b] = accuracy_score(yt_b, yp_b)
        boot_bacc[b] = balanced_accuracy_score(yt_b, yp_b)
        _, rec_b, f1_b, _ = precision_recall_fscore_support(yt_b, yp_b, labels=labels, zero_division=0)
        boot_cls_rec[b] = rec_b
        boot_cls_f1[b] = f1_b
        boot_f1[b] = float(np.mean(f1_b))

    def ci(arr: np.ndarray) -> List[float]:
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "accuracy_ci95": ci(boot_acc),
        "balanced_accuracy_ci95": ci(boot_bacc),
        "f1_macro_ci95": ci(boot_f1),
        "per_class_recall_ci95": {c: ci(boot_cls_rec[:, i]) for i, c in enumerate(PRIMARY_CLASSES)},
        "per_class_f1_ci95": {c: ci(boot_cls_f1[:, i]) for i, c in enumerate(PRIMARY_CLASSES)},
    }


def summarize_strategy(
    yt_oof: np.ndarray,
    yp_oof: np.ndarray,
    prob_oof: np.ndarray,
    groups_oof: np.ndarray,
    fold_metrics: List[Dict[str, float]],
    base_correct_oof: np.ndarray | None = None,
) -> Dict[str, Any]:
    acc = float(accuracy_score(yt_oof, yp_oof))
    bacc = float(balanced_accuracy_score(yt_oof, yp_oof))
    mf1 = float(f1_score(yt_oof, yp_oof, average="macro", zero_division=0))
    auc = float(roc_auc_score(yt_oof, prob_oof, multi_class="ovr", average="macro"))
    prec, rec, f1, sup = precision_recall_fscore_support(yt_oof, yp_oof, labels=range(len(PRIMARY_CLASSES)), zero_division=0)
    ci = cluster_bootstrap_ci(yt_oof, yp_oof, groups_oof, n_boot=2000, seed=42)

    mcnemar = None
    if base_correct_oof is not None:
        corr = yt_oof == yp_oof
        b = int(np.sum(corr & (~base_correct_oof)))
        c = int(np.sum((~corr) & base_correct_oof))
        stat, p_raw = _safe_mcnemar_pvalue(b, c)
        mcnemar = {
            "method_wins": b,
            "baseline_wins": c,
            "delta_acc": float(np.mean(corr) - np.mean(base_correct_oof)),
            "mcnemar_stat": stat,
            "p_raw": p_raw,
        }

    fold_summary = {}
    for k in ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc"]:
        vals = [fm[k] for fm in fold_metrics]
        fold_summary[f"fold_{k}_mean"] = float(statistics.mean(vals))
        fold_summary[f"fold_{k}_sd"] = float(statistics.stdev(vals))

    per_class = {}
    for i, c in enumerate(PRIMARY_CLASSES):
        per_class[c] = {
            "support": int(sup[i]),
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "recall_ci95": ci["per_class_recall_ci95"][c],
            "f1_ci95": ci["per_class_f1_ci95"][c],
        }

    return {
        **fold_summary,
        "oof_accuracy": acc,
        "oof_accuracy_ci95": ci["accuracy_ci95"],
        "oof_balanced_accuracy": bacc,
        "oof_balanced_accuracy_ci95": ci["balanced_accuracy_ci95"],
        "oof_f1_macro": mf1,
        "oof_f1_macro_ci95": ci["f1_macro_ci95"],
        "oof_roc_auc_macro_ovr": auc,
        "mcnemar_vs_ce": mcnemar,
        "per_class": per_class,
    }


def main() -> int:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Ensuring all 15 ResNet18 effective_ce test evaluations exist...")
    ensure_ablation_test_evaluations()
    priors = compute_fold_priors()

    results: Dict[str, Any] = {
        "effective_ce_resnet18": {},
        "logit_adjustment_all_models": {},
    }
    summary_rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Part A: ResNet18 CE (15 runs) vs ResNet18 Effective-CE (15 runs)
    # ------------------------------------------------------------------
    print("2. Analyzing ResNet18 CE vs. Effective-CE (beta=0.999, 5 folds x 3 seeds)...")
    ce_folds = {f: load_model_fold_predictions(CE_DIR / "resnet18", f, "test") for f in [1, 2, 3, 4, 5]}
    eff_folds = {f: load_model_fold_predictions(EFF_RESNET_DIR, f, "test") for f in [1, 2, 3, 4, 5]}

    def assemble_strategy(folds_dict, tau: float = 0.0):
        yt_all, yp_all, prob_all, grp_all = [], [], [], []
        fold_stats = []
        for f in [1, 2, 3, 4, 5]:
            fd = folds_dict[f]
            yt = fd["y_true"]
            # Fold-level average across 3 seeds first (per statistical protocol)
            seed_accs, seed_baccs, seed_f1s, seed_aucs = [], [], [], []
            for s in PLANNED_TRAINING_SEEDS:
                sp = fd["probs_by_seed"][s]
                yp_s, adj_sp = apply_logit_adjustment(sp, priors[f], tau)
                seed_accs.append(float(accuracy_score(yt, yp_s)))
                seed_baccs.append(float(balanced_accuracy_score(yt, yp_s)))
                seed_f1s.append(float(f1_score(yt, yp_s, average="macro", zero_division=0)))
                seed_aucs.append(float(roc_auc_score(yt, adj_sp, multi_class="ovr", average="macro")))
            fold_stats.append({
                "accuracy": statistics.mean(seed_accs),
                "balanced_accuracy": statistics.mean(seed_baccs),
                "f1_macro": statistics.mean(seed_f1s),
                "roc_auc": statistics.mean(seed_aucs),
            })
            yp_ens, adj_ens = apply_logit_adjustment(fd["prob_ens"], priors[f], tau)
            yt_all.append(yt)
            yp_all.append(yp_ens)
            prob_all.append(adj_ens)
            grp_all.append(fd["groups"])
        return (
            np.concatenate(yt_all),
            np.concatenate(yp_all),
            np.concatenate(prob_all),
            np.concatenate(grp_all),
            fold_stats,
        )

    yt_ce, yp_ce, prob_ce, grp_ce, fstats_ce = assemble_strategy(ce_folds, tau=0.0)
    base_corr_res = yt_ce == yp_ce
    res_ce_summary = summarize_strategy(yt_ce, yp_ce, prob_ce, grp_ce, fstats_ce, None)

    yt_eff, yp_eff, prob_eff, grp_eff, fstats_eff = assemble_strategy(eff_folds, tau=0.0)
    res_eff_summary = summarize_strategy(yt_eff, yp_eff, prob_eff, grp_eff, fstats_eff, base_corr_res)

    results["effective_ce_resnet18"] = {
        "ce_baseline": res_ce_summary,
        "effective_ce_beta_0.999": res_eff_summary,
    }

    # ------------------------------------------------------------------
    # Part B: Post-hoc Logit Prior Adjustment across all 4 CNNs (60 runs)
    # ------------------------------------------------------------------
    print("3. Analyzing Post-Hoc Logit Prior Adjustment (Menon et al. 2021) across all 4 architectures...")
    nested_pvals = []
    nested_models = []

    for m in SUPPORTED_MODELS:
        val_folds = {f: load_model_fold_predictions(CE_DIR / m, f, "val") for f in [1, 2, 3, 4, 5]}
        te_folds = {f: load_model_fold_predictions(CE_DIR / m, f, "test") for f in [1, 2, 3, 4, 5]}

        # Strictly select tau*_f from fold f's own validation split (zero test-fold overlap)
        val_tuned_taus = select_fold_val_taus(val_folds, priors)
        print(f"  {MODEL_SPECS[m]['display_name']:18s} val-tuned tau* by fold: {val_tuned_taus}")

        yt_b, yp_b, prob_b, grp_b, fstats_b = assemble_strategy(te_folds, tau=0.0)
        base_corr = yt_b == yp_b
        base_sum = summarize_strategy(yt_b, yp_b, prob_b, grp_b, fstats_b, None)

        # Validation-tuned tau*
        yt_n, yp_n, prob_n, grp_n, fstats_n = [], [], [], [], []
        for f in [1, 2, 3, 4, 5]:
            fd = te_folds[f]
            yt = fd["y_true"]
            tau_f = val_tuned_taus[f]
            seed_accs, seed_baccs, seed_f1s, seed_aucs = [], [], [], []
            for s in PLANNED_TRAINING_SEEDS:
                yp_s, adj_sp = apply_logit_adjustment(fd["probs_by_seed"][s], priors[f], tau_f)
                seed_accs.append(float(accuracy_score(yt, yp_s)))
                seed_baccs.append(float(balanced_accuracy_score(yt, yp_s)))
                seed_f1s.append(float(f1_score(yt, yp_s, average="macro", zero_division=0)))
                seed_aucs.append(float(roc_auc_score(yt, adj_sp, multi_class="ovr", average="macro")))
            fstats_n.append({
                "accuracy": statistics.mean(seed_accs),
                "balanced_accuracy": statistics.mean(seed_baccs),
                "f1_macro": statistics.mean(seed_f1s),
                "roc_auc": statistics.mean(seed_aucs),
            })
            yp_e, adj_e = apply_logit_adjustment(fd["prob_ens"], priors[f], tau_f)
            yt_n.append(yt)
            yp_n.append(yp_e)
            prob_n.append(adj_e)
            grp_n.append(fd["groups"])
        val_tuned_sum = summarize_strategy(
            np.concatenate(yt_n),
            np.concatenate(yp_n),
            np.concatenate(prob_n),
            np.concatenate(grp_n),
            fstats_n,
            base_corr,
        )
        val_tuned_sum["val_tuned_taus_by_fold"] = val_tuned_taus

        yt_05, yp_05, prob_05, grp_05, fstats_05 = assemble_strategy(te_folds, tau=0.50)
        sum_05 = summarize_strategy(yt_05, yp_05, prob_05, grp_05, fstats_05, base_corr)

        yt_10, yp_10, prob_10, grp_10, fstats_10 = assemble_strategy(te_folds, tau=1.00)
        sum_10 = summarize_strategy(yt_10, yp_10, prob_10, grp_10, fstats_10, base_corr)

        results["logit_adjustment_all_models"][m] = {
            "ce_baseline": base_sum,
            "logit_adj_val_tuned": val_tuned_sum,
            "logit_adj_tau_0.50": sum_05,
            "logit_adj_tau_1.00": sum_10,
        }
        nested_models.append(m)
        nested_pvals.append(val_tuned_sum["mcnemar_vs_ce"]["p_raw"])

        for strat_label, s_obj in [
            ("CE Baseline", base_sum),
            ("Logit-Adj (val tau*)", val_tuned_sum),
            ("Logit-Adj (tau=0.50)", sum_05),
            ("Logit-Adj (tau=1.00)", sum_10),
        ]:
            pc = s_obj["per_class"]
            summary_rows.append({
                "model_name": m,
                "display_name": MODEL_SPECS[m]["display_name"],
                "strategy": strat_label,
                "oof_accuracy": s_obj["oof_accuracy"],
                "oof_balanced_accuracy": s_obj["oof_balanced_accuracy"],
                "oof_f1_macro": s_obj["oof_f1_macro"],
                "oof_roc_auc": s_obj["oof_roc_auc_macro_ovr"],
                "eb_recall": pc["Early_blight"]["recall"],
                "eb_precision": pc["Early_blight"]["precision"],
                "eb_f1": pc["Early_blight"]["f1"],
                "lb_recall": pc["Late_blight"]["recall"],
                "lb_precision": pc["Late_blight"]["precision"],
                "lb_f1": pc["Late_blight"]["f1"],
                "n_recall": pc["Nitrogen Deficiency"]["recall"],
                "n_precision": pc["Nitrogen Deficiency"]["precision"],
                "n_f1": pc["Nitrogen Deficiency"]["f1"],
                "healthy_f1": pc["Healthy"]["f1"],
                "mcnemar_p_raw": s_obj["mcnemar_vs_ce"]["p_raw"] if s_obj["mcnemar_vs_ce"] else 1.0,
            })

    # Also append ResNet18 Effective-CE row
    pc_eff = res_eff_summary["per_class"]
    summary_rows.append({
        "model_name": "resnet18",
        "display_name": "ResNet18",
        "strategy": "Effective-CE (beta=0.999)",
        "oof_accuracy": res_eff_summary["oof_accuracy"],
        "oof_balanced_accuracy": res_eff_summary["oof_balanced_accuracy"],
        "oof_f1_macro": res_eff_summary["oof_f1_macro"],
        "oof_roc_auc": res_eff_summary["oof_roc_auc_macro_ovr"],
        "eb_recall": pc_eff["Early_blight"]["recall"],
        "eb_precision": pc_eff["Early_blight"]["precision"],
        "eb_f1": pc_eff["Early_blight"]["f1"],
        "lb_recall": pc_eff["Late_blight"]["recall"],
        "lb_precision": pc_eff["Late_blight"]["precision"],
        "lb_f1": pc_eff["Late_blight"]["f1"],
        "n_recall": pc_eff["Nitrogen Deficiency"]["recall"],
        "n_precision": pc_eff["Nitrogen Deficiency"]["precision"],
        "n_f1": pc_eff["Nitrogen Deficiency"]["f1"],
        "healthy_f1": pc_eff["Healthy"]["f1"],
        "mcnemar_p_raw": res_eff_summary["mcnemar_vs_ce"]["p_raw"],
    })

    holm_adj = holm_bonferroni(nested_pvals)
    for m, p_h in zip(nested_models, holm_adj):
        results["logit_adjustment_all_models"][m]["logit_adj_val_tuned"]["mcnemar_vs_ce"]["p_holm"] = p_h

    out_json = ANALYSIS_DIR / "imbalance_mitigation_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    out_csv = ANALYSIS_DIR / "imbalance_mitigation_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    paper_csv = PAPER_TABLES_DIR / "imbalance_mitigation_summary.csv"
    paper_csv.write_text(out_csv.read_text(encoding="utf-8"), encoding="utf-8")

    print("\n=== SUMMARY TABLE (3-SEED OOF ENSEMBLE, n=2,094) ===")
    for row in summary_rows:
        print(
            f"{row['display_name']:18s} | {row['strategy']:25s} | "
            f"Acc={row['oof_accuracy']*100:5.2f}% BalAcc={row['oof_balanced_accuracy']*100:5.2f}% "
            f"F1={row['oof_f1_macro']:.4f} AUC={row['oof_roc_auc']:.4f} | "
            f"EB(R={row['eb_recall']*100:4.1f}% F1={row['eb_f1']:.3f}) "
            f"LB(R={row['lb_recall']*100:4.1f}% F1={row['lb_f1']:.3f}) "
            f"N(R={row['n_recall']*100:4.1f}% F1={row['n_f1']:.3f})"
        )
    print(f"\nSaved -> {out_json}\nSaved -> {out_csv}\nSaved -> {paper_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
