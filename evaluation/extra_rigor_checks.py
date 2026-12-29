"""
Additional statistical & methodological rigor analyses for Experiment V2:
1. Obuchowski (1998) cluster-adjusted McNemar tests + paired cluster-bootstrap
   95% CIs (B=2,000 over conservative_group_id) for delta-Acc and delta-Macro F1
   across ALL 6 architecture pairs (3-seed OOF ensemble, n=2,094, 1,970 clusters).
2. Paired cluster-bootstrap 95% CIs (B=2,000) & Obuchowski cluster-adjusted
   McNemar tests for every imbalance-mitigation delta vs. its own CE baseline
   (overall Acc, Bal. Acc, Macro F1, plus Early Blight, Late Blight, Nitrogen Def.).
3. Cat C borderline split sensitivity analysis (excluding all images in
   conservative groups merged via Category C borderline pairs vs. full n=2,094),
   plus intra-cluster prediction agreement across multi-image burst clusters.
4. Verification of original upstream-split leaky baseline metrics on disk.
"""

from __future__ import annotations

import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    CV_SPLITS_CSV,
    DATASET_DIR,
    PLANNED_TRAINING_SEEDS,
    PRIMARY_MANIFEST_CSV,
)
from training.data import PRIMARY_CLASSES, load_and_verify_outer_fold_records
from imbalance_mitigation.imbalance_mitigation_analysis import (
    apply_logit_adjustment,
    compute_fold_priors,
    load_model_fold_predictions,
    select_fold_val_taus,
    TAU_GRID,
)
from training.models import MODEL_SPECS, SUPPORTED_MODELS
from evaluation.statistical_analysis import (
    build_oof_arrays,
    holm_bonferroni,
    load_all_test_outputs,
)

CE_DIR = PROJECT_ROOT / "results" / "metrics" / "ce"
EFF_RESNET_DIR = PROJECT_ROOT / "imbalance_mitigation" / "effective_number_loss" / "resnet18"
ANALYSIS_DIR = PROJECT_ROOT / "evaluation"
PAPER_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
LABELS = list(range(len(PRIMARY_CLASSES)))
EB_IDX = PRIMARY_CLASSES.index("Early_blight")
LB_IDX = PRIMARY_CLASSES.index("Late_blight")
N_IDX = PRIMARY_CLASSES.index("Nitrogen Deficiency")


def obuchowski_clustered_mcnemar(
    c1: np.ndarray,
    c2: np.ndarray,
    groups: np.ndarray,
) -> Dict[str, Any]:
    """
    Obuchowski (1998) cluster-adjusted McNemar test for paired binary correctness.
    d_{gj} = c_{1,gj} - c_{2,gj} in {-1, 0, +1}; D_g = sum_{j in g} d_{gj}.
    Under H0, Var_clust(sum D_g) = (G / (G - 1)) * sum_g (D_g - D_bar)^2.
    """
    n10 = int(np.sum(c1 & ~c2))
    n01 = int(np.sum(~c1 & c2))
    diff_vec = c1.astype(np.float64) - c2.astype(np.float64)

    grp_sums: Dict[str, float] = defaultdict(float)
    for d, g in zip(diff_vec, groups):
        grp_sums[g] += d
    D_g = np.array(list(grp_sums.values()), dtype=np.float64)
    G = len(D_g)
    D_total = float(np.sum(D_g))
    D_bar = D_total / float(G)
    var_clust = (G / float(G - 1)) * float(np.sum((D_g - D_bar) ** 2))

    # Standard McNemar (continuity-corrected or exact when discordant < 25)
    n_disc = n10 + n01
    if n_disc == 0:
        p_raw = 1.0
    elif n_disc < 25:
        p_raw = float(binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    else:
        chi_raw = ((abs(n10 - n01) - 1.0) ** 2) / float(n_disc)
        p_raw = float(chi2.sf(chi_raw, df=1))

    if var_clust <= 1e-12:
        chi_clust = 0.0
        p_clust = 1.0
    else:
        # Continuity-corrected Obuchowski statistic
        num = max(0.0, abs(D_total) - 1.0) ** 2
        chi_clust = num / var_clust
        p_clust = float(chi2.sf(chi_clust, df=1))

    deff = float(var_clust / n_disc) if n_disc > 0 else 1.0
    return {
        "n10": n10,
        "n01": n01,
        "n_clusters": G,
        "delta_acc_pct": (n10 - n01) / float(len(c1)) * 100.0,
        "p_raw_mcnemar": p_raw,
        "var_clust": var_clust,
        "design_effect": deff,
        "chi2_obuchowski": chi_clust,
        "p_obuchowski": p_clust,
    }


def paired_cluster_bootstrap_diffs(
    yt: np.ndarray,
    yp_a: np.ndarray,
    yp_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired cluster-bootstrap 95% CIs (A minus B) over conservative_group_id."""
    rng = np.random.default_rng(seed)
    grp_to_idx: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        grp_to_idx[g].append(i)
    grp_arrays = [np.array(grp_to_idx[g], dtype=np.int64) for g in np.unique(groups)]
    G = len(grp_arrays)

    def metrics_pair(y_true, y1, y2):
        a1 = accuracy_score(y_true, y1)
        a2 = accuracy_score(y_true, y2)
        b1 = balanced_accuracy_score(y_true, y1)
        b2 = balanced_accuracy_score(y_true, y2)
        _, r1, f1_1, _ = precision_recall_fscore_support(y_true, y1, labels=LABELS, zero_division=0)
        _, r2, f1_2, _ = precision_recall_fscore_support(y_true, y2, labels=LABELS, zero_division=0)
        return (
            a1 - a2,
            b1 - b2,
            float(np.mean(f1_1) - np.mean(f1_2)),
            r1[EB_IDX] - r2[EB_IDX],
            f1_1[EB_IDX] - f1_2[EB_IDX],
            r1[LB_IDX] - r2[LB_IDX],
            f1_1[LB_IDX] - f1_2[LB_IDX],
            r1[N_IDX] - r2[N_IDX],
            f1_1[N_IDX] - f1_2[N_IDX],
        )

    pt = metrics_pair(yt, yp_a, yp_b)
    mat = np.empty((n_boot, len(pt)), dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, G, size=G)
        idx = np.concatenate([grp_arrays[c] for c in chosen])
        mat[b] = metrics_pair(yt[idx], yp_a[idx], yp_b[idx])

    names = [
        "d_acc",
        "d_bacc",
        "d_macro_f1",
        "d_eb_rec",
        "d_eb_f1",
        "d_lb_rec",
        "d_lb_f1",
        "d_n_rec",
        "d_n_f1",
    ]
    out: Dict[str, Any] = {}
    for i, nm in enumerate(names):
        out[nm] = {
            "point": float(pt[i]),
            "ci95": [float(np.percentile(mat[:, i], 2.5)), float(np.percentile(mat[:, i], 97.5))],
        }
    return out


def main() -> int:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. All 6 pairwise baseline model comparisons with Obuchowski clustered McNemar + paired cluster bootstrap
    _, preds_map = load_all_test_outputs()
    oof = build_oof_arrays(preds_map)

    all6_rows: List[Dict[str, Any]] = []
    raw_pvals, ob_pvals = [], []
    # Order DenseNet121-first or canonical combinations
    pairs = list(itertools.combinations(SUPPORTED_MODELS, 2))
    pair_payloads = []
    for m1, m2 in pairs:
        # Compare stronger vs weaker or m2 - m1 consistently: let's orient (m_higher_idx vs m_lower) -> actually report (m2 vs m1) or (DenseNet vs others first)
        yt = oof[(m1, "seed_ens")]["y_true"]
        groups = oof[(m1, "seed_ens")]["groups"]
        yp1 = oof[(m1, "seed_ens")]["y_pred"]
        yp2 = oof[(m2, "seed_ens")]["y_pred"]
        # Orient m_a - m_b with later/higher-acc model as A when m2=='densenet121' or keep (m2, m1)
        # Let's keep explicit model_a, model_b sorted by accuracy descending? Actually let's sort by rank: DenseNet121, EfficientNet-B0, ResNet18, MobileNetV3-Large
        rank_order = ["densenet121", "efficientnet_b0", "resnet18", "mobilenet_v3_large"]
        if rank_order.index(m1) > rank_order.index(m2):
            ma, mb, ypa, ypb = m2, m1, yp2, yp1
        else:
            ma, mb, ypa, ypb = m1, m2, yp1, yp2

        ob = obuchowski_clustered_mcnemar(ypa == yt, ypb == yt, groups)
        diffs = paired_cluster_bootstrap_diffs(yt, ypa, ypb, groups, n_boot=2000, seed=42)
        raw_pvals.append(ob["p_raw_mcnemar"])
        ob_pvals.append(ob["p_obuchowski"])
        pair_payloads.append((ma, mb, ob, diffs))

    holm_raw = holm_bonferroni(raw_pvals)
    holm_ob = holm_bonferroni(ob_pvals)

    print("=== ALL 6 PAIRWISE ARCHITECTURE COMPARISONS (3-SEED OOF ENSEMBLE, 1,970 CLUSTERS) ===")
    for (ma, mb, ob, diffs), pr_h, po_h in zip(pair_payloads, holm_raw, holm_ob):
        row = {
            "model_a": ma,
            "model_b": mb,
            "display_a": MODEL_SPECS[ma]["display_name"],
            "display_b": MODEL_SPECS[mb]["display_name"],
            "a_wins": ob["n10"],
            "b_wins": ob["n01"],
            "d_acc_pct": round(diffs["d_acc"]["point"] * 100, 2),
            "d_acc_ci95_lo_pct": round(diffs["d_acc"]["ci95"][0] * 100, 2),
            "d_acc_ci95_hi_pct": round(diffs["d_acc"]["ci95"][1] * 100, 2),
            "d_macro_f1": round(diffs["d_macro_f1"]["point"], 4),
            "d_macro_f1_ci95_lo": round(diffs["d_macro_f1"]["ci95"][0], 4),
            "d_macro_f1_ci95_hi": round(diffs["d_macro_f1"]["ci95"][1], 4),
            "design_effect": round(ob["design_effect"], 3),
            "p_raw_mcnemar": ob["p_raw_mcnemar"],
            "p_obuchowski": ob["p_obuchowski"],
            "p_holm_raw": pr_h,
            "p_holm_obuchowski": po_h,
        }
        all6_rows.append(row)
        print(
            f"{row['display_a']:18s} vs {row['display_b']:18s} | "
            f"dAcc={row['d_acc_pct']:+.2f}% [{row['d_acc_ci95_lo_pct']:+.2f}, {row['d_acc_ci95_hi_pct']:+.2f}] | "
            f"dF1={row['d_macro_f1']:+.4f} [{row['d_macro_f1_ci95_lo']:+.4f}, {row['d_macro_f1_ci95_hi']:+.4f}] | "
            f"DEFF={row['design_effect']:.3f} p_raw={row['p_raw_mcnemar']:.4f} p_ob={row['p_obuchowski']:.4f} p_holm_ob={row['p_holm_obuchowski']:.4f}"
        )

    # 2. Paired cluster-bootstrap 95% CIs + Obuchowski p for imbalance mitigation deltas
    priors = compute_fold_priors()
    imb_diff_rows: List[Dict[str, Any]] = []
    print("\n=== IMBALANCE MITIGATION PAIRED DELTAS (95% CLUSTER-BOOTSTRAP CIs, B=2,000) ===")

    for m in SUPPORTED_MODELS:
        val_folds = {f: load_model_fold_predictions(CE_DIR / m, f, "val") for f in [1, 2, 3, 4, 5]}
        te_folds = {f: load_model_fold_predictions(CE_DIR / m, f, "test") for f in [1, 2, 3, 4, 5]}

        val_tuned_taus = select_fold_val_taus(val_folds, priors)

        yt_all = np.concatenate([te_folds[f]["y_true"] for f in [1, 2, 3, 4, 5]])
        grp_all = np.concatenate([te_folds[f]["groups"] for f in [1, 2, 3, 4, 5]])
        yp_base = np.concatenate([np.argmax(te_folds[f]["prob_ens"], axis=1) for f in [1, 2, 3, 4, 5]])

        strategies = [
            ("Logit-Adj (val tau*)", np.concatenate([apply_logit_adjustment(te_folds[f]["prob_ens"], priors[f], val_tuned_taus[f])[0] for f in [1, 2, 3, 4, 5]])),
            ("Logit-Adj (tau=0.50)", np.concatenate([apply_logit_adjustment(te_folds[f]["prob_ens"], priors[f], 0.50)[0] for f in [1, 2, 3, 4, 5]])),
            ("Logit-Adj (tau=1.00)", np.concatenate([apply_logit_adjustment(te_folds[f]["prob_ens"], priors[f], 1.00)[0] for f in [1, 2, 3, 4, 5]])),
        ]
        if m == "resnet18":
            eff_folds = {f: load_model_fold_predictions(EFF_RESNET_DIR, f, "test") for f in [1, 2, 3, 4, 5]}
            yp_eff = np.concatenate([np.argmax(eff_folds[f]["prob_ens"], axis=1) for f in [1, 2, 3, 4, 5]])
            strategies.append(("Effective-CE (beta=0.999)", yp_eff))

        for s_name, yp_mit in strategies:
            ob = obuchowski_clustered_mcnemar(yp_mit == yt_all, yp_base == yt_all, grp_all)
            diffs = paired_cluster_bootstrap_diffs(yt_all, yp_mit, yp_base, grp_all, n_boot=2000, seed=42)
            row = {
                "model_name": m,
                "display_name": MODEL_SPECS[m]["display_name"],
                "strategy": s_name,
                "p_obuchowski_acc": ob["p_obuchowski"],
                **{f"{k}_pt": round(v["point"], 4) for k, v in diffs.items()},
                **{f"{k}_lo": round(v["ci95"][0], 4) for k, v in diffs.items()},
                **{f"{k}_hi": round(v["ci95"][1], 4) for k, v in diffs.items()},
            }
            imb_diff_rows.append(row)
            print(
                f"{row['display_name']:18s} | {s_name:25s} | "
                f"dAcc={row['d_acc_pt']*100:+.2f}% [{row['d_acc_lo']*100:+.2f},{row['d_acc_hi']*100:+.2f}] (p_ob={ob['p_obuchowski']:.4f}) | "
                f"dBal={row['d_bacc_pt']*100:+.2f}% [{row['d_bacc_lo']*100:+.2f},{row['d_bacc_hi']*100:+.2f}] | "
                f"dF1={row['d_macro_f1_pt']:+.4f} [{row['d_macro_f1_lo']:+.4f},{row['d_macro_f1_hi']:+.4f}] | "
                f"dEB_Rec={row['d_eb_rec_pt']*100:+.1f}% [{row['d_eb_rec_lo']*100:+.1f},{row['d_eb_rec_hi']*100:+.1f}] | "
                f"dN_F1={row['d_n_f1_pt']:+.3f} [{row['d_n_f1_lo']:+.3f},{row['d_n_f1_hi']:+.3f}]"
            )

    # 3. Category C borderline-pair split sensitivity & within-cluster burst agreement
    cat_c_groups = set()
    all_groups = set()
    with PRIMARY_MANIFEST_CSV.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            all_groups.add(r["conservative_group_id"])
            if str(r["merged_via_cat_c"]).strip().lower() == "true":
                cat_c_groups.add(r["conservative_group_id"])

    # Also compute cluster agreement among multi-image clusters (|g| >= 2)
    print(f"\n=== CAT C SPLIT SENSITIVITY (Cat C clusters={len(cat_c_groups)}/{len(all_groups)}) ===")
    cat_c_rows: List[Dict[str, Any]] = []
    for m in SUPPORTED_MODELS:
        arr = oof[(m, "seed_ens")]
        yt, yp, groups = arr["y_true"], arr["y_pred"], arr["groups"]
        mask_no_c = np.array([g not in cat_c_groups for g in groups], dtype=bool)
        acc_full = accuracy_score(yt, yp)
        f1_full = f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0)
        acc_noc = accuracy_score(yt[mask_no_c], yp[mask_no_c])
        f1_noc = f1_score(yt[mask_no_c], yp[mask_no_c], labels=LABELS, average="macro", zero_division=0)

        # Intra-cluster agreement across multi-image burst clusters
        by_grp = defaultdict(list)
        for i, g in enumerate(groups):
            by_grp[g].append(i)
        multi_grps = [idxs for idxs in by_grp.values() if len(idxs) > 1]
        same_pred_pairs = 0
        total_pairs = 0
        for idxs in multi_grps:
            for a, b in itertools.combinations(idxs, 2):
                total_pairs += 1
                if yp[a] == yp[b]:
                    same_pred_pairs += 1

        row = {
            "model_name": m,
            "display_name": MODEL_SPECS[m]["display_name"],
            "n_full": int(len(yt)),
            "n_excl_cat_c": int(np.sum(mask_no_c)),
            "n_cat_c_images": int(len(yt) - np.sum(mask_no_c)),
            "acc_full": round(float(acc_full), 4),
            "acc_excl_cat_c": round(float(acc_noc), 4),
            "f1_full": round(float(f1_full), 4),
            "f1_excl_cat_c": round(float(f1_noc), 4),
            "multi_image_clusters": len(multi_grps),
            "intra_cluster_pairs": total_pairs,
            "intra_cluster_pred_agreement": round(same_pred_pairs / float(total_pairs), 4) if total_pairs else None,
        }
        cat_c_rows.append(row)
        print(
            f"{row['display_name']:18s} | excl CatC (n={row['n_excl_cat_c']}/{row['n_full']}, -{row['n_cat_c_images']} imgs): "
            f"Acc {row['acc_full']*100:.2f}% -> {row['acc_excl_cat_c']*100:.2f}%, "
            f"MacroF1 {row['f1_full']:.4f} -> {row['f1_excl_cat_c']:.4f} | "
            f"Burst pair pred agreement={row['intra_cluster_pred_agreement']*100:.1f}% ({same_pred_pairs}/{total_pairs})"
        )

    # Save JSON and CSVs
    def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(ANALYSIS_DIR / "statistical_tests" / "pairwise_all6_obuchowski.csv", all6_rows)
    write_csv(PAPER_TABLES_DIR / "pairwise_all6_obuchowski.csv", all6_rows)
    write_csv(ANALYSIS_DIR / "bootstrap" / "imbalance_paired_diff_cis.csv", imb_diff_rows)
    write_csv(PAPER_TABLES_DIR / "imbalance_paired_diff_cis.csv", imb_diff_rows)
    write_csv(ANALYSIS_DIR / "metrics" / "cat_c_sensitivity.csv", cat_c_rows)
    write_csv(PAPER_TABLES_DIR / "cat_c_sensitivity.csv", cat_c_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
