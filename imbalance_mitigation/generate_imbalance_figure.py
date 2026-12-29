"""
Generate publication-quality 300-DPI Figure 7 illustrating Class-Imbalance Mitigation
across all 4 architectures (Post-Hoc Logit Prior Adjustment) and ResNet18 retraining
(Effective-Number Cross-Entropy, beta=0.999) from imbalance_mitigation_results.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.models import MODEL_SPECS, SUPPORTED_MODELS

ANALYSIS_JSON = PROJECT_ROOT / "imbalance_mitigation" / "logit_adjustment" / "imbalance_mitigation_results.json"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def main() -> int:
    data = json.loads(ANALYSIS_JSON.read_text(encoding="utf-8"))
    logit_d = data["logit_adjustment_all_models"]
    eff_d = data["effective_ce_resnet18"]["effective_ce_beta_0.999"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): DenseNet121 & ResNet18 target-minority Recall & F1 across strategies
    ax = axes[0]
    groups = [
        ("Early Blight\n(n=62)", "Early_blight"),
        ("Late Blight\n(n=113)", "Late_blight"),
        ("Nitrogen Def.\n(n=45)", "Nitrogen Deficiency"),
    ]
    series = [
        ("ResNet18 CE", [logit_d["resnet18"]["ce_baseline"]["per_class"][c]["recall"] * 100 for _, c in groups], "#8c96c6", "//"),
        ("ResNet18 Eff-CE", [eff_d["per_class"][c]["recall"] * 100 for _, c in groups], "#41ab5d", None),
        (r"ResNet18 Logit ($\tau^*$)", [logit_d["resnet18"]["logit_adj_val_tuned"]["per_class"][c]["recall"] * 100 for _, c in groups], "#6a51a3", None),
        ("DenseNet121 CE", [logit_d["densenet121"]["ce_baseline"]["per_class"][c]["recall"] * 100 for _, c in groups], "#f768a1", "//"),
        (r"DenseNet121 Logit ($\tau^*$)", [logit_d["densenet121"]["logit_adj_val_tuned"]["per_class"][c]["recall"] * 100 for _, c in groups], "#ae017e", None),
        (r"DenseNet121 Logit ($\tau{=}1$)", [logit_d["densenet121"]["logit_adj_tau_1.00"]["per_class"][c]["recall"] * 100 for _, c in groups], "#7a0177", ".."),
    ]

    x = np.arange(len(groups))
    n_s = len(series)
    w = 0.13
    for i, (label, vals, color, hatch) in enumerate(series):
        offset = (i - (n_s - 1) / 2.0) * w
        bars = ax.bar(
            x + offset,
            vals,
            width=w,
            label=label,
            color=color,
            edgecolor="black",
            linewidth=0.5,
            hatch=hatch,
            alpha=0.92,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.2,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("Out-of-Fold Test Recall (%)")
    ax.set_ylim(0, 96)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title("(a) Target Minority Recall Under Imbalance Mitigation")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.0)

    # Panel (b): Balanced Accuracy vs Overall Accuracy trajectories across all 4 models + Effective-CE
    ax2 = axes[1]
    palette = {
        "mobilenet_v3_large": "#1b9e77",
        "efficientnet_b0": "#d95f02",
        "resnet18": "#7570b3",
        "densenet121": "#e7298a",
    }

    for m in SUPPORTED_MODELS:
        c = palette[m]
        name = MODEL_SPECS[m]["display_name"]
        pts = [
            ("CE", logit_d[m]["ce_baseline"], "o", 55),
            ("tau*", logit_d[m]["logit_adj_val_tuned"], "^", 70),
            ("tau=1", logit_d[m]["logit_adj_tau_1.00"], "s", 55),
        ]
        xs = [p[1]["oof_accuracy"] * 100 for p in pts]
        ys = [p[1]["oof_balanced_accuracy"] * 100 for p in pts]
        ax2.plot(xs, ys, color=c, linewidth=1.6, alpha=0.75, zorder=2)
        for tag, obj, marker, sz in pts:
            lbl = name if tag == "tau*" else None
            ax2.scatter(
                obj["oof_accuracy"] * 100,
                obj["oof_balanced_accuracy"] * 100,
                color=c,
                marker=marker,
                s=sz,
                edgecolor="black",
                linewidth=0.7,
                label=lbl,
                zorder=4,
            )

    # Plot ResNet18 Effective-CE (beta=0.999) separately with dashed link from ResNet18 CE
    rx0 = logit_d["resnet18"]["ce_baseline"]["oof_accuracy"] * 100
    ry0 = logit_d["resnet18"]["ce_baseline"]["oof_balanced_accuracy"] * 100
    rx1 = eff_d["oof_accuracy"] * 100
    ry1 = eff_d["oof_balanced_accuracy"] * 100
    ax2.plot([rx0, rx1], [ry0, ry1], color="#41ab5d", linestyle="--", linewidth=1.6, zorder=2)
    ax2.scatter(rx1, ry1, color="#41ab5d", marker="D", s=65, edgecolor="black", linewidth=0.8, label="ResNet18 Eff-CE", zorder=5)

    # Clean non-overlapping annotations for DenseNet121 & ResNet18 points
    dn_ce = logit_d["densenet121"]["ce_baseline"]
    dn_nt = logit_d["densenet121"]["logit_adj_val_tuned"]
    dn_t1 = logit_d["densenet121"]["logit_adj_tau_1.00"]
    ax2.annotate(r"CE ($\tau{=}0$)", (dn_ce["oof_accuracy"]*100, dn_ce["oof_balanced_accuracy"]*100),
                 xytext=(81.9, 63.3), fontsize=7.0, fontweight="bold", color="#e7298a")
    ax2.annotate(r"Val-tuned $\tau^*$", (dn_nt["oof_accuracy"]*100, dn_nt["oof_balanced_accuracy"]*100),
                 xytext=(80.4, 69.2), fontsize=7.0, fontweight="bold", color="#e7298a")
    ax2.annotate(r"$\tau{=}1.0$", (dn_t1["oof_accuracy"]*100, dn_t1["oof_balanced_accuracy"]*100),
                 xytext=(77.2, 71.1), fontsize=7.0, fontweight="bold", color="#e7298a")
    ax2.annotate("Eff-CE", (rx1, ry1), xytext=(77.7, 66.85), fontsize=7.0, fontweight="bold", color="#238b45",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85),
                 ha="right", va="center", zorder=6)

    # Marker legend
    from matplotlib.lines import Line2D
    marker_handles = [
        Line2D([0], [0], marker="o", color="gray", linestyle="None", markersize=6, label=r"CE ($\tau{=}0$)"),
        Line2D([0], [0], marker="^", color="gray", linestyle="None", markersize=6.5, label=r"Logit-Adj (val $\tau^*$)"),
        Line2D([0], [0], marker="s", color="gray", linestyle="None", markersize=6, label=r"Logit-Adj ($\tau{=}1.0$)"),
        Line2D([0], [0], marker="D", color="#41ab5d", markeredgecolor="black", linestyle="None", markersize=6, label=r"Eff-CE ($\beta{=}0.999$)"),
    ]
    leg1 = ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.0, title="Architecture", title_fontsize=7.3)
    ax2.add_artist(leg1)
    ax2.legend(handles=marker_handles, loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8, title="Mitigation", title_fontsize=7.1)

    ax2.set_xlabel("Overall OOF Test Accuracy (%)")
    ax2.set_ylabel("OOF Test Balanced Accuracy (%)")
    ax2.set_xlim(68.0, 84.2)
    ax2.set_ylim(59.0, 73.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.set_title("(b) Accuracy vs. Balanced Accuracy Trade-Off (n = 2,094)")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig7_imbalance_mitigation.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig7_imbalance_mitigation.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig7_imbalance_mitigation (.png & .pdf)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
