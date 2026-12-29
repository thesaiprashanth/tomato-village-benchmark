"""
Master Evaluation & Benchmarking Script for Tomato-Village 8-Class Plant Disease Classification.

Loads trained best model checkpoints, evaluates them on the independent test set split,
computes IEEE conference paper metrics (Accuracy, Precision, Recall, Macro F1, ROC-AUC, Latency),
exports misclassified samples, and generates publication-quality comparative plots and LaTeX tables.
"""

import argparse
import csv
import json
import logging
import os
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from dataset import get_data_loaders
from models import get_model, count_parameters, estimate_model_size_mb, SUPPORTED_MODELS
from utils import (
    seed_everything,
    get_device,
    setup_logger,
    compute_metrics,
    measure_inference_latency,
    save_misclassified_images,
    export_latex_table,
)
from plots import (
    plot_confusion_matrix,
    plot_comparative_curves,
    plot_comparative_bar_chart,
)


@torch.no_grad()
def evaluate_model_on_test_set(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs model inference over the entire test set dataset.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: (y_true, y_pred, y_prob)
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    for images, labels in tqdm(test_loader, desc="Testing Inference", leave=False):
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def evaluate_single_model(
    model_name: str,
    data_dir: str = "dataset",
    checkpoint_dir: str = "checkpoints",
    batch_size: int = 32,
    num_workers: int = 0
) -> Dict[str, Any]:
    """
    Evaluates a single model architecture on the test split.

    Args:
        model_name (str): Canonical model identifier.
        data_dir (str): Root dataset folder.
        checkpoint_dir (str): Directory containing saved .pth checkpoints.
        batch_size (int): Evaluation batch size.
        num_workers (int): DataLoader workers.

    Returns:
        Dict[str, Any]: Complete test evaluation metrics and metadata.
    """
    device = get_device()
    checkpoint_path = os.path.join(checkpoint_dir, f"{model_name}_best.pth")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found at '{checkpoint_path}'. Train the model first.")

    # Load Data
    _, _, test_loader, class_names, _ = get_data_loaders(
        data_dir=data_dir, batch_size=batch_size, num_workers=num_workers
    )

    # Reconstruct Model architecture
    model, display_name = get_model(
        model_name=model_name,
        num_classes=len(class_names),
        pretrained=False,
        freeze_backbone_flag=False
    )

    # Load trained checkpoint weights
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    trainable_p, total_p = count_parameters(model)
    model_size_mb = estimate_model_size_mb(model)

    logging.info(f"--- Evaluating {display_name} on Test Set ---")
    y_true, y_pred, y_prob = evaluate_model_on_test_set(model, test_loader, device)

    # Calculate metrics
    metrics = compute_metrics(y_true, y_pred, y_prob)

    # Measure inference latency (ms/sample)
    latency_ms = measure_inference_latency(model, test_loader, device)

    # Package summary dictionary
    result_dict = {
        "model_name": model_name,
        "model_display_name": display_name,
        "accuracy": metrics["accuracy"],
        "precision_macro": metrics["precision_macro"],
        "recall_macro": metrics["recall_macro"],
        "f1_macro": metrics["f1_macro"],
        "roc_auc_macro": metrics["roc_auc_macro"],
        "trainable_params": trainable_p,
        "total_params": total_p,
        "model_size_mb": model_size_mb,
        "latency_ms_per_sample": latency_ms,
        "best_val_f1_saved": checkpoint.get("best_val_f1", None)
    }

    logging.info(
        f"[{display_name}] Test Acc: {metrics['accuracy']*100:.2f}% | "
        f"Macro F1: {metrics['f1_macro']:.4f} | Macro Prec: {metrics['precision_macro']:.4f} | "
        f"Macro Rec: {metrics['recall_macro']:.4f} | Latency: {latency_ms:.2f} ms/sample"
    )
    if metrics['roc_auc_macro'] is not None:
        logging.info(f"[{display_name}] Macro OvR ROC-AUC: {metrics['roc_auc_macro']:.4f}")

    # Plot & Save Confusion Matrix
    cm_path = os.path.join("plots", f"{model_name}_confusion_matrix.png")
    plot_confusion_matrix(
        cm=metrics["confusion_matrix"],
        class_names=class_names,
        save_path=cm_path,
        title=f"{display_name} - Test Confusion Matrix"
    )

    # Save Misclassified Images for error analysis
    save_misclassified_images(
        dataset=test_loader.dataset,
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        output_dir=os.path.join("outputs", "misclassified", model_name)
    )

    return result_dict


def save_master_results_csv(results_list: List[Dict[str, Any]], output_path: str = "outputs/evaluation_results.csv") -> None:
    """
    Saves master evaluation benchmarking metrics across models into CSV format.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fieldnames = [
        "model_name",
        "model_display_name",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "roc_auc_macro",
        "total_params",
        "model_size_mb",
        "latency_ms_per_sample"
    ]

    with open(output_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for res in results_list:
            filtered_row = {k: res.get(k, "") for k in fieldnames}
            writer.writerow(filtered_row)

    logging.info(f"Master evaluation metrics saved to '{output_path}'.")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Trained PyTorch CNN Checkpoints on Test Set")
    parser.add_argument("--model", type=str, default="mobilenet_v3_large", choices=SUPPORTED_MODELS, help="CNN model to evaluate")
    parser.add_argument("--all", action="store_true", help="Evaluate all trained models and generate comparison reports")
    parser.add_argument("--dataset_dir", type=str, default="dataset", help="Path to dataset directory")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Path to checkpoints folder")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for test inference")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader num_workers")
    parser.add_argument("--seed", type=int, default=42, help="Seed")
    args = parser.parse_args()

    seed_everything(args.seed)
    setup_logger(os.path.join("outputs", "evaluation.log"))

    models_to_eval = SUPPORTED_MODELS if args.all else [args.model]

    results_list = []
    all_histories = {}

    for m_name in models_to_eval:
        try:
            res = evaluate_single_model(
                model_name=m_name,
                data_dir=args.dataset_dir,
                checkpoint_dir=args.checkpoint_dir,
                batch_size=args.batch_size,
                num_workers=args.num_workers
            )
            results_list.append(res)

            # Read training history for comparative curves
            hist_path = os.path.join("outputs", f"training_history_{m_name}.csv")
            if os.path.exists(hist_path):
                hist = {"val_loss": [], "val_acc": []}
                with open(hist_path, "r") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        hist["val_loss"].append(float(row["val_loss"]))
                        hist["val_acc"].append(float(row["val_acc"]))
                all_histories[res["model_display_name"]] = hist

        except Exception as e:
            logging.error(f"Failed to evaluate model '{m_name}': {e}")

    if len(results_list) > 0:
        # Save master CSV metrics table
        save_master_results_csv(results_list, os.path.join("outputs", "evaluation_results.csv"))

        # Generate IEEE LaTeX Table
        export_latex_table(results_list, os.path.join("outputs", "comparison_table.tex"))

        # Generate comparative bar chart
        plot_comparative_bar_chart(results_list, os.path.join("plots", "comparative_performance.png"))

        # Generate comparative loss/accuracy curves if histories are present
        if len(all_histories) > 1:
            plot_comparative_curves(all_histories, os.path.join("plots", "comparative_training_curves.png"))

        logging.info("\n========================================================")
        logging.info("            EVALUATION BENCHMARK SUMMARY")
        logging.info("========================================================")
        for r in results_list:
            logging.info(
                f"{r['model_display_name']:<20} | Acc: {r['accuracy']*100:6.2f}% | "
                f"F1: {r['f1_macro']:.4f} | Prec: {r['precision_macro']:.4f} | Rec: {r['recall_macro']:.4f} | "
                f"Params: {r['total_params']/1e6:5.2f}M | Size: {r['model_size_mb']:5.2f}MB | Latency: {r['latency_ms_per_sample']:5.2f}ms"
            )


if __name__ == "__main__":
    main()
