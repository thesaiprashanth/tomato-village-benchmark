"""
Utility routines for reproducibility, metric computations, early stopping,
device management, logging, misclassified image exports, and LaTeX table generation.
"""

import json
import logging
import os
import random
import time
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)


def seed_everything(seed: int = 42) -> None:
    """
    Sets global seed for Python, NumPy, PyTorch, and CUDNN backends to ensure complete reproducibility.

    Args:
        seed (int): Random seed. Defaults to 42.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """
    Detects and returns the optimal available hardware acceleration device.

    Returns:
        torch.device: CUDA GPU, Apple Silicon MPS, or CPU device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def setup_logger(log_file: Optional[str] = None) -> logging.Logger:
    """
    Sets up a thread-safe logger with standard formatting.

    Args:
        log_file (Optional[str]): File path to save logs.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger("TomatoClassifier")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console Handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File Handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


class EarlyStopping:
    """
    Early stopping monitor based on Validation Macro F1-Score. Saves the best model checkpoint.
    """

    def __init__(self, patience: int = 5, delta: float = 1e-4, checkpoint_path: str = "best_model.pth"):
        """
        Args:
            patience (int): How many epochs to wait after last time validation Macro F1 improved.
            delta (float): Minimum change in monitored metric to qualify as an improvement.
            checkpoint_path (str): File path to save best model checkpoint.
        """
        self.patience = patience
        self.delta = delta
        self.checkpoint_path = checkpoint_path
        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False
        self.best_f1 = 0.0

    def __call__(self, val_f1: float, model: nn.Module, epoch: int, extra_meta: Optional[Dict[str, Any]] = None) -> bool:
        score = val_f1

        if self.best_score is None:
            self.best_score = score
            self.best_f1 = score
            self.save_checkpoint(model, epoch, extra_meta)
            return True
        elif score < self.best_score + self.delta:
            self.counter += 1
            logging.info(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
            return False
        else:
            self.best_score = score
            self.best_f1 = score
            self.save_checkpoint(model, epoch, extra_meta)
            self.counter = 0
            return True

    def save_checkpoint(self, model: nn.Module, epoch: int, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        """Saves model state dict and metadata when validation Macro F1 score improves."""
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
        checkpoint = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "best_val_f1": self.best_f1,
            "metadata": extra_meta or {}
        }
        torch.save(checkpoint, self.checkpoint_path)
        logging.info(f"Validation Macro F1 improved. Saved checkpoint to '{self.checkpoint_path}' (Val F1: {self.best_f1:.4f})")


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """
    Computes classification evaluation metrics: Accuracy, Precision (Macro), Recall (Macro), F1-Score (Macro),
    ROC-AUC (Macro OvR), and Confusion Matrix.

    Args:
        y_true (np.ndarray): True target labels.
        y_pred (np.ndarray): Predicted class labels.
        y_prob (Optional[np.ndarray]): Softmax probabilities for each class.

    Returns:
        Dict[str, Any]: Dictionary containing scalar metrics and confusion matrix array.
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred)

    roc_auc_val: Optional[float] = None
    if y_prob is not None:
        try:
            # Multi-class OvR Macro ROC-AUC
            num_classes = y_prob.shape[1]
            present_classes = np.unique(y_true)
            if len(present_classes) == num_classes:
                roc_auc_val = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except Exception as e:
            logging.warning(f"Could not compute ROC-AUC score: {e}")
            roc_auc_val = None

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "roc_auc_macro": roc_auc_val,
        "confusion_matrix": cm
    }


def measure_inference_latency(
    model: nn.Module, dataloader: DataLoader, device: torch.device, num_warmup: int = 2, num_runs: int = 5
) -> float:
    """
    Measures average inference latency per image sample in milliseconds.

    Args:
        model (nn.Module): PyTorch model in eval mode.
        dataloader (DataLoader): DataLoader for evaluation.
        device (torch.device): Inference device.
        num_warmup (int): Warmup passes before timing.
        num_runs (int): Number of timing iterations.

    Returns:
        float: Average latency per sample in milliseconds (ms/sample).
    """
    model.eval()
    model.to(device)

    # Gather a batch for benchmarking
    inputs, _ = next(iter(dataloader))
    inputs = inputs.to(device)
    batch_size = inputs.size(0)

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(inputs)

    # Synchronize if CUDA
    if device.type == "cuda":
        torch.cuda.synchronize()

    timings = []
    with torch.no_grad():
        for _ in range(num_runs):
            start_time = time.perf_counter()
            _ = model(inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            timings.append((end_time - start_time) / batch_size)

    avg_latency_ms = (sum(timings) / len(timings)) * 1000.0
    return avg_latency_ms


def save_misclassified_images(
    dataset: Any,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_dir: str = "outputs/misclassified"
) -> int:
    """
    Exports misclassified test samples into output_dir with formatted filenames:
    true_<class>_pred_<class>_<index>.jpg

    Args:
        dataset (ImageFolder or Dataset): Test dataset.
        y_true (np.ndarray): True target indices.
        y_pred (np.ndarray): Predicted class indices.
        class_names (List[str]): List of class names.
        output_dir (str): Destination folder path.

    Returns:
        int: Number of misclassified images saved.
    """
    os.makedirs(output_dir, exist_ok=True)
    misclassified_indices = np.where(y_true != y_pred)[0]

    count = 0
    for idx in misclassified_indices:
        try:
            img_path, _ = dataset.samples[idx]
            true_cls = class_names[y_true[idx]].replace(" ", "_")
            pred_cls = class_names[y_pred[idx]].replace(" ", "_")
            fname = f"true_{true_cls}_pred_{pred_cls}_{idx}.jpg"

            # Copy or re-save image
            img = Image.open(img_path).convert("RGB")
            img.save(os.path.join(output_dir, fname))
            count += 1
        except Exception as e:
            logging.warning(f"Failed to save misclassified image at index {idx}: {e}")

    logging.info(f"Saved {count} misclassified test images to '{output_dir}'.")
    return count


def export_latex_table(metrics_list: List[Dict[str, Any]], output_path: str = "outputs/comparison_table.tex") -> None:
    """
    Generates a publication-ready IEEE conference LaTeX comparison table for model evaluation results.

    Columns: Model | Accuracy | Precision | Recall | F1 | Parameters | Model Size | Inference Time

    Args:
        metrics_list (List[Dict[str, Any]]): List of metric dictionaries for each model.
        output_path (str): File path for saving the .tex file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    latex_code = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Performance Comparison of Deep Learning Architectures on Tomato-Village Dataset}",
        "\\label{tab:model_comparison}",
        "\\begin{tabular}{lcccccc}",
        "\\hline",
        "\\textbf{Model} & \\textbf{Accuracy (\\%)} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{Macro F1} & \\textbf{Parameters (M)} & \\textbf{Size (MB)} & \\textbf{Latency (ms)} \\\\",
        "\\hline"
    ]

    for m in metrics_list:
        model_name = m.get("model_display_name", m.get("model_name", "Unknown"))
        acc = m["accuracy"] * 100.0
        prec = m["precision_macro"]
        rec = m["recall_macro"]
        f1 = m["f1_macro"]
        params_m = m.get("total_params", 0) / 1e6
        size_mb = m.get("model_size_mb", 0.0)
        latency = m.get("latency_ms_per_sample", 0.0)

        row = f"{model_name} & {acc:.2f}\\% & {prec:.4f} & {rec:.4f} & \\textbf{{{f1:.4f}}} & {params_m:.2f}M & {size_mb:.2f} & {latency:.2f} ms \\\\"
        latex_code.append(row)

    latex_code.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table*}"
    ])

    tex_content = "\n".join(latex_code)
    with open(output_path, "w") as f:
        f.write(tex_content)

    logging.info(f"Generated LaTeX comparison table at '{output_path}'.")
