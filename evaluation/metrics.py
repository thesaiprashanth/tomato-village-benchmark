"""
Evaluation metrics, per-image prediction export, and synchronized hardware latency
benchmarking utilities for Experiment V2.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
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


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    class_names: List[str],
) -> Dict[str, Any]:
    """
    Compute Accuracy, Macro Precision/Recall/F1, Weighted F1, Balanced Accuracy,
    per-class metrics, confusion matrix, and statistically valid One-vs-Rest ROC-AUC.
    """
    num_classes = len(class_names)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec_macro = float(
        precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    rec_macro = float(
        recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )
    f1_weighted = float(
        f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    p_cls, r_cls, f_cls, s_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class: List[Dict[str, Any]] = []
    for idx, cls_name in enumerate(class_names):
        per_class.append(
            {
                "class_idx": idx,
                "disease_class": cls_name,
                "precision": float(p_cls[idx]),
                "recall": float(r_cls[idx]),
                "f1": float(f_cls[idx]),
                "support": int(s_cls[idx]),
            }
        )

    roc_auc_macro_ovr: Optional[float] = None
    roc_auc_note: str = "Probabilities not provided."
    per_class_ovr_auc: Dict[str, Optional[float]] = {c: None for c in class_names}

    if y_prob is not None:
        if y_prob.shape != (len(y_true), num_classes):
            roc_auc_note = (
                f"Invalid probability shape {y_prob.shape}; expected ({len(y_true)}, {num_classes})."
            )
        elif not np.all(np.isfinite(y_prob)):
            roc_auc_note = "Non-finite values found in predicted probabilities."
        else:
            unique_present = set(np.unique(y_true).tolist())
            if len(unique_present) < num_classes:
                missing = [class_names[i] for i in labels if i not in unique_present]
                roc_auc_note = (
                    f"Skipped Macro OvR ROC-AUC because classes {missing} have zero support in this split."
                )
            else:
                # Require positive & negative support for every class
                try:
                    y_prob_norm = y_prob / np.clip(y_prob.sum(axis=1, keepdims=True), 1e-12, None)
                    roc_auc_macro_ovr = float(
                        roc_auc_score(
                            y_true,
                            y_prob_norm,
                            labels=labels,
                            multi_class="ovr",
                            average="macro",
                        )
                    )
                    for idx, cls_name in enumerate(class_names):
                        y_bin = (y_true == idx).astype(np.int32)
                        if 0 < y_bin.sum() < len(y_bin):
                            per_class_ovr_auc[cls_name] = float(
                                roc_auc_score(y_bin, y_prob_norm[:, idx])
                            )
                    roc_auc_note = "Computed One-vs-Rest Macro ROC-AUC across all 7 classes."
                except Exception as exc:
                    roc_auc_note = f"Could not compute OvR ROC-AUC: {exc}"
                    logging.warning(roc_auc_note)

    for item in per_class:
        item["roc_auc_ovr"] = per_class_ovr_auc[item["disease_class"]]

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "roc_auc_macro_ovr": roc_auc_macro_ovr,
        "roc_auc_note": roc_auc_note,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def measure_synchronized_latency(
    model: nn.Module,
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 1,
    num_warmup: int = 25,
    num_runs: int = 100,
) -> Dict[str, float]:
    """
    Measure synchronized device forward-pass latency in milliseconds.
    Properly synchronizes CUDA and Apple MPS devices before timing boundaries.
    """
    model.eval()
    model.to(device)
    dummy = torch.randn(batch_size, 3, img_size, img_size, device=device)

    for _ in range(num_warmup):
        _ = model(dummy)
    _synchronize_device(device)

    batch_ms: List[float] = []
    for _ in range(num_runs):
        _synchronize_device(device)
        t0 = time.perf_counter()
        _ = model(dummy)
        _synchronize_device(device)
        t1 = time.perf_counter()
        batch_ms.append((t1 - t0) * 1000.0)

    per_sample_ms = np.array(batch_ms, dtype=np.float64) / float(batch_size)
    return {
        "batch_size": float(batch_size),
        "num_warmup": float(num_warmup),
        "num_runs": float(num_runs),
        "mean_ms_per_sample": float(np.mean(per_sample_ms)),
        "std_ms_per_sample": float(np.std(per_sample_ms, ddof=1)) if num_runs > 1 else 0.0,
        "median_ms_per_sample": float(np.median(per_sample_ms)),
        "p95_ms_per_sample": float(np.percentile(per_sample_ms, 95)),
        "iqr_ms_per_sample": float(
            np.percentile(per_sample_ms, 75) - np.percentile(per_sample_ms, 25)
        ),
    }


def save_predictions_csv(
    path: Path,
    records: List[Dict[str, Any]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    model_name: str,
    fold: int,
    seed: int,
    imbalance_strategy: str,
) -> None:
    """Save per-image predictions and full 7-class probabilities for downstream statistical tests."""
    if len(records) != len(y_true) or len(records) != len(y_pred) or len(records) != len(y_prob):
        raise ValueError("Length mismatch while exporting per-image predictions CSV.")

    path.parent.mkdir(parents=True, exist_ok=True)
    prob_cols = [f"prob__{c}" for c in class_names]
    fieldnames = [
        "image_id",
        "image_path",
        "conservative_group_id",
        "true_class",
        "predicted_class",
        "correct",
        "confidence",
        "true_class_prob",
        "model",
        "fold",
        "seed",
        "imbalance_strategy",
        *prob_cols,
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, rec in enumerate(records):
            t_idx = int(y_true[idx])
            p_idx = int(y_pred[idx])
            probs = y_prob[idx]
            row = {
                "image_id": rec["image_id"],
                "image_path": rec["relative_path"],
                "conservative_group_id": rec["conservative_group_id"],
                "true_class": class_names[t_idx],
                "predicted_class": class_names[p_idx],
                "correct": int(t_idx == p_idx),
                "confidence": f"{float(probs[p_idx]):.8f}",
                "true_class_prob": f"{float(probs[t_idx]):.8f}",
                "model": model_name,
                "fold": fold,
                "seed": seed,
                "imbalance_strategy": imbalance_strategy,
            }
            for c_idx, c_name in enumerate(class_names):
                row[f"prob__{c_name}"] = f"{float(probs[c_idx]):.8f}"
            writer.writerow(row)


def save_per_class_metrics_csv(path: Path, per_class: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["class_idx", "disease_class", "support", "precision", "recall", "f1", "roc_auc_ovr"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in per_class:
            writer.writerow(item)


def save_confusion_matrix_csv(
    path: Path, cm: List[List[int]], class_names: List[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *class_names])
        for cls_name, row_vals in zip(class_names, cm):
            writer.writerow([cls_name, *row_vals])


def save_metrics_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
