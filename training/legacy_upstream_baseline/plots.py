"""
Publication-quality visualization utilities for training curves, confusion matrices,
and comparative benchmarks suitable for IEEE conference papers.
"""

import os
from typing import Dict, List, Any
import matplotlib.pyplot as plt
import numpy as np


# IEEE Conference visual styling setup
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def plot_training_curves(history: Dict[str, List[float]], save_path: str, model_name: str = "Model") -> None:
    """
    Plots and saves training and validation Loss & Accuracy curves over epochs.

    Args:
        history (Dict[str, List[float]]): History dictionary containing 'train_loss', 'val_loss', 'train_acc', 'val_acc'.
        save_path (str): File path for saving the PNG plot.
        model_name (str): Display name of the model.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # Loss subplot
    ax1.plot(epochs, history["train_loss"], "o-", color="#1f77b4", linewidth=2, label="Train Loss")
    ax1.plot(epochs, history["val_loss"], "s--", color="#d62728", linewidth=2, label="Val Loss")
    ax1.set_title(f"{model_name} - CrossEntropy Loss", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Loss", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9)

    # Accuracy subplot
    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], "o-", color="#2ca02c", linewidth=2, label="Train Accuracy")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], "s--", color="#ff7f0e", linewidth=2, label="Val Accuracy")
    ax2.set_title(f"{model_name} - Classification Accuracy (%)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray, class_names: List[str], save_path: str, title: str = "Confusion Matrix"
) -> None:
    """
    Plots an annotated confusion matrix with raw counts and normalized percentages.

    Args:
        cm (np.ndarray): 2D confusion matrix array.
        class_names (List[str]): List of target class labels.
        save_path (str): File path for saving the PNG image.
        title (str): Plot title.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 8), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Tick marks
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names, fontsize=9)

    # Annotate counts and percentages
    thresh = cm.max() / 2.0
    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype("float"), cm_sum, out=np.zeros_like(cm, dtype=float), where=cm_sum != 0)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100.0
            text_str = f"{val}\n({pct:.1f}%)"
            text_color = "white" if val > thresh else "black"
            ax.text(j, i, text_str, ha="center", va="center", color=text_color, fontsize=8)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("True Class", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    plt.tight_layout()

    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_comparative_curves(all_histories: Dict[str, Dict[str, List[float]]], save_path: str) -> None:
    """
    Plots overlaid validation loss and validation accuracy curves for all 4 compared CNN architectures.

    Args:
        all_histories (Dict[str, Dict[str, List[float]]]): Mapping of model_name -> history dict.
        save_path (str): Target output file path.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), dpi=300)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    markers = ["o", "s", "^", "D"]

    for idx, (m_name, hist) in enumerate(all_histories.items()):
        epochs = range(1, len(hist["val_loss"]) + 1)
        color = colors[idx % len(colors)]
        marker = markers[idx % len(markers)]

        ax1.plot(epochs, hist["val_loss"], marker=marker, linestyle="-", color=color, linewidth=2, label=m_name)
        ax2.plot(epochs, [a * 100 for a in hist["val_acc"]], marker=marker, linestyle="-", color=color, linewidth=2, label=m_name)

    ax1.set_title("Validation Loss Comparison", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Validation Loss", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9)

    ax2.set_title("Validation Accuracy Comparison (%)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_comparative_bar_chart(metrics_list: List[Dict[str, Any]], save_path: str) -> None:
    """
    Generates a multi-metric comparative bar chart comparing Accuracy, Precision, Recall, Macro F1, and Latency.

    Args:
        metrics_list (List[Dict[str, Any]]): Evaluation metrics for each model.
        save_path (str): Target output plot path.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    models = [m.get("model_display_name", m.get("model_name", "Model")) for m in metrics_list]
    f1_scores = [m["f1_macro"] * 100 for m in metrics_list]
    accuracies = [m["accuracy"] * 100 for m in metrics_list]
    precisions = [m["precision_macro"] * 100 for m in metrics_list]
    recalls = [m["recall_macro"] * 100 for m in metrics_list]

    x = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)

    rects1 = ax.bar(x - 1.5 * width, accuracies, width, label="Accuracy", color="#1f77b4")
    rects2 = ax.bar(x - 0.5 * width, precisions, width, label="Precision (Macro)", color="#ff7f0e")
    rects3 = ax.bar(x + 0.5 * width, recalls, width, label="Recall (Macro)", color="#2ca02c")
    rects4 = ax.bar(x + 1.5 * width, f1_scores, width, label="Macro F1-Score", color="#d62728")

    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Comparative Benchmark across Pretrained CNN Architectures", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4, axis="y")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")

    # Add numeric labels above bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=7)

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    autolabel(rects4)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
