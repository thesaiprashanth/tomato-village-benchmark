"""
Generate publication-quality (300 DPI PDF + PNG) figures for the Springer Nature
(Journal of Plant Diseases and Protection) manuscript from verified Experiment V2 outputs.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import PLANNED_TRAINING_SEEDS
from training.data import PRIMARY_CLASSES
from training.models import MODEL_SPECS, SUPPORTED_MODELS

RUNS_ROOT = PROJECT_ROOT / "results" / "metrics"
CE_DIR = RUNS_ROOT / "ce"
ANALYSIS_DIR = PROJECT_ROOT / "evaluation"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

SHORT_CLASSES = [
    "Early Blight",
    "Healthy",
    "Late Blight",
    "Leaf Miner",
    "Mg Def.",
    "N Def.",
    "Spotted Wilt",
]

PALETTE = {
    "mobilenet_v3_large": "#1b9e77",
    "efficientnet_b0": "#d95f02",
    "resnet18": "#7570b3",
    "densenet121": "#e7298a",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_training_curves() -> None:
    epochs = np.arange(1, 16)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    for m in SUPPORTED_MODELS:
        val_f1_mat = np.zeros((15, 15))
        val_loss_mat = np.zeros((15, 15))
        r_idx = 0
        for f in [1, 2, 3, 4, 5]:
            for s in PLANNED_TRAINING_SEEDS:
                p = CE_DIR / m / f"fold_{f}" / f"seed_{s}" / "training_history.csv"
                with p.open("r", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                val_f1_mat[r_idx] = [float(r["val_f1_macro"]) for r in rows]
                val_loss_mat[r_idx] = [float(r["val_loss"]) for r in rows]
                r_idx += 1

        lbl = MODEL_SPECS[m]["display_name"]
        c = PALETTE[m]
        for ax, mat in zip(axes, [val_f1_mat, val_loss_mat]):
            mu = mat.mean(axis=0)
            sd = mat.std(axis=0, ddof=1)
            ax.plot(epochs, mu, label=lbl, color=c, linewidth=2.0, marker="o", markersize=3.5)
            ax.fill_between(epochs, mu - sd, mu + sd, color=c, alpha=0.14)

    for ax, ylabel, title in zip(
        axes,
        ["Validation Macro F1-Score", "Validation Cross-Entropy Loss"],
        ["(a) Validation Macro F1 Dynamics (15 Runs/Model)", "(b) Validation Loss Dynamics (15 Runs/Model)"],
    ):
        ax.axvline(5.5, color="#444444", linestyle="--", linewidth=1.2)
        ax.text(5.35, ax.get_ylim()[1] if ylabel.endswith("Loss") else 0.72, "Phase 1\n(Frozen)", ha="right", va="top", fontsize=7.8, color="#444444")
        ax.text(5.65, ax.get_ylim()[1] if ylabel.endswith("Loss") else 0.72, "Phase 2\n(Fine-Tune)", ha="left", va="top", fontsize=7.8, color="#444444")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(epochs)
        ax.grid(True, linestyle=":", alpha=0.45)

    axes[0].legend(loc="lower right", frameon=True)
    axes[1].legend(loc="upper right", frameon=True)
    fig.tight_layout()
    _save(fig, "fig1_training_curves")


def plot_fig2_confusion_matrices() -> None:
    cms = json.loads((ANALYSIS_DIR / "confusion_matrices" / "pooled_confusion_matrices.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 10.0), constrained_layout=True)
    axes_flat = axes.ravel()

    im = None
    for ax, m in zip(axes_flat, SUPPORTED_MODELS):
        cm = np.array(cms[m]["cm_seed_ensemble_2094"], dtype=np.int64)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = cm / np.clip(row_sums, 1, None)
        im = ax.imshow(cm_norm, cmap="YlGnBu", vmin=0.0, vmax=1.0)
        ax.set_title(MODEL_SPECS[m]["display_name"], fontweight="bold", pad=8)
        ax.set_xticks(np.arange(7))
        ax.set_yticks(np.arange(7))
        ax.set_xticklabels(SHORT_CLASSES, rotation=32, ha="right")
        ax.set_yticklabels(SHORT_CLASSES)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")

        for i in range(7):
            for j in range(7):
                pct = cm_norm[i, j] * 100.0
                cnt = cm[i, j]
                txt_color = "white" if cm_norm[i, j] > 0.55 else "#111111"
                ax.text(j, i, f"{pct:.1f}%\n({cnt})", ha="center", va="center", fontsize=6.8, color=txt_color)

    cbar = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.02)
    cbar.set_label("Row-Normalized Recall Rate")
    fig.suptitle("Pooled Out-of-Fold Held-Out Test Confusion Matrices (Seed-Averaged Ensemble, n = 2,094)", fontsize=11.5, fontweight="bold")
    _save(fig, "fig2_confusion_matrices")


def plot_fig3_per_class_f1() -> None:
    with (ANALYSIS_DIR / "metrics" / "per_class_test_summary.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    lookup = {(r["model_name"], r["disease_class"]): r for r in rows}
    supports = [int(lookup[(SUPPORTED_MODELS[0], c)]["support_total"]) for c in PRIMARY_CLASSES]

    x = np.arange(len(PRIMARY_CLASSES))
    width = 0.20
    fig, ax = plt.subplots(figsize=(11.5, 5.0))

    for idx, m in enumerate(SUPPORTED_MODELS):
        vals = [float(lookup[(m, c)]["fold_f1_mean"]) for c in PRIMARY_CLASSES]
        sds = [float(lookup[(m, c)]["fold_f1_sd"]) for c in PRIMARY_CLASSES]
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset, vals, width, yerr=sds, capsize=2.5,
            label=MODEL_SPECS[m]["display_name"], color=PALETTE[m], edgecolor="#222222", linewidth=0.5, alpha=0.9
        )
        for b, v, sd in zip(bars, vals, sds):
            ax.text(b.get_x() + b.get_width() / 2.0, v + sd + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{sc}\n(n={sp})" for sc, sp in zip(SHORT_CLASSES, supports)])
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Fold-Averaged Test F1-Score")
    ax.set_title("Per-Class Held-Out Test F1-Score Across All Four Architectures (5-Fold Mean ± SD)", fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=4, loc="upper right", frameon=True)
    fig.tight_layout()
    _save(fig, "fig3_per_class_f1")


def plot_fig4_roc_curves() -> None:
    prob_cols = [f"prob__{c}" for c in PRIMARY_CLASSES]
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    fpr_grid = np.linspace(0.0, 1.0, 400)

    for m in SUPPORTED_MODELS:
        rows = []
        for s in PLANNED_TRAINING_SEEDS:
            seed_rows = []
            for f in [1, 2, 3, 4, 5]:
                with (CE_DIR / m / f"fold_{f}" / f"seed_{s}" / "test_predictions.csv").open("r", encoding="utf-8") as fh:
                    seed_rows.extend(list(csv.DictReader(fh)))
            seed_rows.sort(key=lambda r: r["image_id"])
            rows.append(seed_rows)

        y_true = np.array([PRIMARY_CLASSES.index(r["true_class"]) for r in rows[0]], dtype=np.int64)
        probs = np.mean(
            [np.array([[float(r[c]) for c in prob_cols] for r in sr], dtype=np.float64) for sr in rows],
            axis=0,
        )

        tprs = []
        cls_aucs = []
        for c_i in range(7):
            y_bin = (y_true == c_i).astype(np.int32)
            fpr, tpr, _ = roc_curve(y_bin, probs[:, c_i])
            cls_aucs.append(auc(fpr, tpr))
            interp = np.interp(fpr_grid, fpr, tpr)
            interp[0] = 0.0
            tprs.append(interp)
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        macro_auc = float(np.mean(cls_aucs))
        ax.plot(
            fpr_grid, mean_tpr, color=PALETTE[m], linewidth=2.1,
            label=f"{MODEL_SPECS[m]['display_name']} (Macro OvR AUC = {macro_auc:.4f})"
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Random Chance (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Macro One-vs-Rest ROC Curves on Pooled Held-Out Test Predictions (n = 2,094)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    _save(fig, "fig4_roc_curves")


def plot_fig5_efficiency_pareto() -> None:
    with (ANALYSIS_DIR / "metrics" / "architecture_test_summary.csv").open("r", encoding="utf-8") as fh:
        perf = {r["model_name"]: r for r in csv.DictReader(fh)}
    with (PROJECT_ROOT / "benchmarking" / "computational_complexity" / "latency_and_complexity.csv").open("r", encoding="utf-8") as fh:
        lat = {r["model_name"]: r for r in csv.DictReader(fh)}

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7))
    offsets_a = {
        "mobilenet_v3_large": (-24, 60),
        "resnet18": (12, -14),
        "efficientnet_b0": (12, 12),
        "densenet121": (-72, 12),
    }
    offsets_b = {
        "mobilenet_v3_large": (8, -42),
        "efficientnet_b0": (8, 10),
        "resnet18": (8, 8),
        "densenet121": (-58, 14),
    }

    from decimal import Decimal, ROUND_HALF_UP

    for m in SUPPORTED_MODELS:
        p = perf[m]
        l = lat[m]
        f1 = float(p["fold_test_f1_mean"])
        f1_sd = float(p["fold_test_f1_sd"])
        e2e_ms = float(l["mps_e2e_median_ms"])
        fwd_str = str(Decimal(str(l["mps_b1_median_ms"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        gflops = float(l["gflops_224"])
        size_mb = float(l["checkpoint_disk_mib"])
        params_m = float(l["total_params"]) / 1e6
        lbl = f"{MODEL_SPECS[m]['display_name']} ({params_m:.2f}M, {size_mb:.1f} MiB)"

        axes[0].errorbar(
            e2e_ms, f1, yerr=f1_sd, fmt="o", color=PALETTE[m], markersize=6 + params_m * 0.85,
            capsize=3, label=lbl
        )
        axes[0].annotate(MODEL_SPECS[m]["display_name"], (e2e_ms, f1), textcoords="offset points", xytext=offsets_a[m], fontsize=8.2)

        axes[1].errorbar(
            gflops, f1, yerr=f1_sd, fmt="s", color=PALETTE[m], markersize=6 + params_m * 0.85,
            capsize=3, label=f"{MODEL_SPECS[m]['display_name']} (Fwd={fwd_str} ms)"
        )
        axes[1].annotate(MODEL_SPECS[m]["display_name"], (gflops, f1), textcoords="offset points", xytext=offsets_b[m], fontsize=8.2)

    axes[0].set_xlim(2.5, 15.2)
    axes[0].set_ylim(0.568, 0.688)
    axes[0].set_xlabel("End-to-End Single-Image MPS Latency (Median ms, b=1)")
    axes[0].set_ylabel("Fold-Averaged Held-Out Test Macro F1")
    axes[0].set_title("(a) Macro F1 vs. End-to-End Inference Latency", fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=7.5, frameon=True)

    axes[1].set_xlim(0.0, 6.3)
    axes[1].set_ylim(0.568, 0.688)
    axes[1].set_xlabel("Compute Complexity (GFLOPs at 224×224)")
    axes[1].set_ylabel("Fold-Averaged Held-Out Test Macro F1")
    axes[1].set_title("(b) Macro F1 vs. Floating-Point Operations", fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(loc="lower right", fontsize=7.5, frameon=True)

    fig.tight_layout()
    _save(fig, "fig5_efficiency_pareto")


def main() -> int:
    plot_fig1_training_curves()
    plot_fig2_confusion_matrices()
    plot_fig3_per_class_f1()
    plot_fig4_roc_curves()
    plot_fig5_efficiency_pareto()
    print(f"Generated figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
