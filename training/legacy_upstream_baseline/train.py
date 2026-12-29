"""
Master Training Script for Tomato-Village 8-Class Plant Disease Classification.

Executes 2-phase transfer learning (frozen backbone initial epochs + full model fine-tuning)
with Adam optimizer, CosineAnnealingLR scheduler, automatic mixed precision, and early stopping
monitoring Validation Macro F1-score.
"""

import argparse
import json
import logging
import os
import time
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset import get_data_loaders
from models import get_model, unfreeze_backbone, count_parameters, estimate_model_size_mb, SUPPORTED_MODELS
from utils import (
    seed_everything,
    get_device,
    setup_logger,
    EarlyStopping,
    compute_metrics,
)
from plots import plot_training_curves


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    use_amp: bool = False
) -> Tuple[float, float]:
    """
    Trains the model for one epoch.

    Returns:
        Tuple[float, float]: (average_loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Training Batch", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data).item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, Dict[str, Any]]:
    """
    Evaluates the model on validation or test dataset split.

    Returns:
        Tuple[float, Dict[str, Any]]: (average_loss, metrics_dict)
    """
    model.eval()
    running_loss = 0.0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []

    for images, labels in tqdm(dataloader, desc="Validation Batch", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        probs = torch.softmax(outputs, dim=1)

        running_loss += loss.item() * images.size(0)
        total += labels.size(0)

        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    epoch_loss = running_loss / total
    metrics = compute_metrics(
        y_true=np.array(all_labels),
        y_pred=np.array(all_preds),
        y_prob=np.array(all_probs)
    )

    return epoch_loss, metrics


def train_model(
    model_name: str,
    data_dir: str = "dataset",
    epochs: int = 15,
    frozen_epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    fine_tune_lr: float = 1e-4,
    seed: int = 42,
    num_workers: int = 0
) -> Dict[str, Any]:
    """
    Full 2-Phase training workflow for a given architecture.

    Args:
        model_name (str): Identifier of the CNN model.
        data_dir (str): Path to dataset folder.
        epochs (int): Total epochs.
        frozen_epochs (int): Epochs to keep backbone frozen.
        batch_size (int): DataLoader batch size.
        lr (float): Initial learning rate for head.
        fine_tune_lr (float): Fine-tuning learning rate.
        seed (int): Global seed.
        num_workers (int): Parallel worker threads.

    Returns:
        Dict[str, Any]: Training run summary and history.
    """
    seed_everything(seed)
    device = get_device()
    logging.info(f"Using compute device: {device}")

    # Setup directories
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    # Load dataset loaders
    train_loader, val_loader, _, class_names, _ = get_data_loaders(
        data_dir=data_dir, batch_size=batch_size, num_workers=num_workers
    )

    # Instantiate model with frozen backbone
    model, display_name = get_model(
        model_name=model_name,
        num_classes=len(class_names),
        pretrained=True,
        freeze_backbone_flag=True
    )
    model.to(device)

    trainable_p, total_p = count_parameters(model)
    size_mb = estimate_model_size_mb(model)
    logging.info(
        f"--- Training {display_name} --- | Initial Trainable Params: {trainable_p:,} / Total: {total_p:,} ({size_mb:.2f} MB)"
    )

    criterion = nn.CrossEntropyLoss()

    # Phase 1 Optimizer: Only trainable parameters (classifier head)
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=frozen_epochs, eta_min=1e-6)

    # Mixed precision setup (CUDA only)
    use_amp = (device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # Early stopping monitoring Validation Macro F1-score
    checkpoint_path = os.path.join("checkpoints", f"{model_name}_best.pth")
    early_stopping = EarlyStopping(patience=5, checkpoint_path=checkpoint_path)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "val_precision": [],
        "val_recall": []
    }

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # Phase 2 Transition: Unfreeze backbone after frozen_epochs
        if epoch == frozen_epochs + 1:
            logging.info(f"--- Epoch {epoch}: Transitioning to Phase 2 (Unfreezing entire backbone for fine-tuning) ---")
            unfreeze_backbone(model)
            trainable_p, total_p = count_parameters(model)
            logging.info(f"Updated Trainable Params for fine-tuning: {trainable_p:,}")

            # Reconfigure optimizer & scheduler for full network with fine-tuning LR
            optimizer = Adam(model.parameters(), lr=fine_tune_lr)
            remaining_epochs = max(1, epochs - frozen_epochs)
            scheduler = CosineAnnealingLR(optimizer, T_max=remaining_epochs, eta_min=1e-7)

        # Execute training and evaluation loops
        tr_loss, tr_acc = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp
        )

        v_loss, v_metrics = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device
        )

        scheduler.step()

        # Record metrics
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_metrics["accuracy"])
        history["val_f1"].append(v_metrics["f1_macro"])
        history["val_precision"].append(v_metrics["precision_macro"])
        history["val_recall"].append(v_metrics["recall_macro"])

        logging.info(
            f"Epoch [{epoch:02d}/{epochs:02d}] - "
            f"Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc*100:.2f}% | "
            f"Val Loss: {v_loss:.4f} | Val Acc: {v_metrics['accuracy']*100:.2f}% | "
            f"Val Macro F1: {v_metrics['f1_macro']:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

        # Early stopping based on Validation Macro F1-score
        meta = {
            "model_name": model_name,
            "display_name": display_name,
            "epoch": epoch,
            "val_f1": v_metrics["f1_macro"],
            "val_acc": v_metrics["accuracy"]
        }
        early_stopping(val_f1=v_metrics["f1_macro"], model=model, epoch=epoch, extra_meta=meta)

        if early_stopping.early_stop:
            logging.info(f"Early stopping triggered at epoch {epoch}.")
            break

    total_time_min = (time.time() - start_time) / 60.0
    logging.info(f"Finished training {display_name} in {total_time_min:.2f} minutes. Best Val Macro F1: {early_stopping.best_f1:.4f}")

    # Save training history CSV
    history_csv_path = os.path.join("outputs", f"training_history_{model_name}.csv")
    with open(history_csv_path, "w") as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc,val_f1,val_precision,val_recall\n")
        for ep_idx in range(len(history["train_loss"])):
            f.write(
                f"{ep_idx+1},{history['train_loss'][ep_idx]:.6f},{history['train_acc'][ep_idx]:.6f},"
                f"{history['val_loss'][ep_idx]:.6f},{history['val_acc'][ep_idx]:.6f},"
                f"{history['val_f1'][ep_idx]:.6f},{history['val_precision'][ep_idx]:.6f},"
                f"{history['val_recall'][ep_idx]:.6f}\n"
            )

    # Save training curves plot
    plot_path = os.path.join("plots", f"{model_name}_training_curves.png")
    plot_training_curves(history, save_path=plot_path, model_name=display_name)

    # Save hyperparameter config
    config_data = {
        "model_name": model_name,
        "display_name": display_name,
        "epochs": epochs,
        "frozen_epochs": frozen_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "fine_tune_lr": fine_tune_lr,
        "seed": seed,
        "training_time_minutes": total_time_min,
        "best_val_f1": early_stopping.best_f1,
        "total_parameters": total_p,
        "model_size_mb": size_mb
    }
    with open(os.path.join("outputs", f"config_{model_name}.json"), "w") as f:
        json.dump(config_data, f, indent=4)

    return {
        "model_name": model_name,
        "display_name": display_name,
        "history": history,
        "config": config_data
    }


def main():
    parser = argparse.ArgumentParser(description="Train PyTorch CNNs on Tomato-Village Dataset")
    parser.add_argument("--model", type=str, default="mobilenet_v3_large", choices=SUPPORTED_MODELS, help="CNN architecture to train")
    parser.add_argument("--all", action="store_true", help="Sequentially train all 4 compared architectures")
    parser.add_argument("--epochs", type=int, default=15, help="Total training epochs")
    parser.add_argument("--frozen_epochs", type=int, default=5, help="Initial epochs with frozen backbone")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate for classifier head")
    parser.add_argument("--fine_tune_lr", type=float, default=1e-4, help="Fine-tuning learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--dataset_dir", type=str, default="dataset", help="Path to dataset directory")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of data loader workers")
    args = parser.parse_args()

    setup_logger(os.path.join("outputs", "training.log"))

    # Print environment diagnostics for reproducibility
    import sys
    import torchvision
    device = get_device()
    logging.info("=" * 60)
    logging.info("         ENVIRONMENT DIAGNOSTICS")
    logging.info("=" * 60)
    logging.info(f"Python version   : {sys.version.split()[0]}")
    logging.info(f"PyTorch version  : {torch.__version__}")
    logging.info(f"Torchvision ver  : {torchvision.__version__}")
    logging.info(f"CUDA available   : {torch.cuda.is_available()}")
    logging.info(f"MPS available    : {hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()}")
    logging.info(f"Selected device  : {device}")
    logging.info("=" * 60)

    models_to_train = SUPPORTED_MODELS if args.all else [args.model]

    for m_name in models_to_train:
        logging.info(f"\n========================================================")
        logging.info(f"          STARTING TRAINING: {m_name}")
        logging.info(f"========================================================\n")
        train_model(
            model_name=m_name,
            data_dir=args.dataset_dir,
            epochs=args.epochs,
            frozen_epochs=args.frozen_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            fine_tune_lr=args.fine_tune_lr,
            seed=args.seed,
            num_workers=args.num_workers
        )


if __name__ == "__main__":
    main()
