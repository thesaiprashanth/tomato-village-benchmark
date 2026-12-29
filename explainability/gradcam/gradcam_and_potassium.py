"""
Zero-training exploratory analyses using the frozen Experiment V2 checkpoints:
1. Potassium Deficiency Exploratory Stress Test (8 clusters / 9 original images):
   (a) Closed-set 7-class misrouting and confidence calibration under unmodeled deficiency.
   (b) Leave-One-Cluster-Out (LOCO, 8 folds) cosine-similarity nearest-centroid evaluation
       using penultimate embeddings from the frozen Fold 1..5 models across all 4 CNNs.
2. Grad-CAM Explainability & Leaf-Foreground Attention Audit on held-out Fold-1 test images
   (correct vs. misclassified samples across key agronomic pairs) + paper-ready figures.
"""

from __future__ import annotations

import csv
import gc
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    CV_SPLITS_CSV,
    DATASET_DIR,
    ExperimentConfig,
    POTASSIUM_EXPLORATORY_CSV,
    PRIMARY_MANIFEST_CSV,
)
from training.data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PRIMARY_CLASSES,
    TomatoManifestDataset,
    build_transforms,
    load_and_verify_outer_fold_records,
)
from training.models import MODEL_SPECS, SUPPORTED_MODELS, build_model

RUNS_ROOT = PROJECT_ROOT / "results" / "metrics"
CE_DIR = RUNS_ROOT / "ce"
ANALYSIS_DIR = PROJECT_ROOT / "explainability" / "gradcam"
OPEN_SET_DIR = PROJECT_ROOT / "open_set_evaluation" / "potassium_deficiency"
GRADCAM_DIR = PROJECT_ROOT / "explainability" / "gradcam" / "local_visuals"


def _load_potassium_records() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with POTASSIUM_EXPLORATORY_CSV.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            full = DATASET_DIR / r["relative_path"]
            if not full.is_file():
                raise FileNotFoundError(f"Missing exploratory image: {full}")
            rows.append({**r, "abs_path": str(full)})
    return rows


def _penultimate_module(model: torch.nn.Module, model_name: str) -> torch.nn.Module:
    if model_name == "mobilenet_v3_large":
        return model.classifier[3]
    if model_name in ("efficientnet_b0", "densenet121"):
        return model.classifier
    if model_name == "resnet18":
        return model.fc
    raise ValueError(model_name)


def _gradcam_target_layer(model: torch.nn.Module, model_name: str) -> torch.nn.Module:
    if model_name in ("mobilenet_v3_large", "efficientnet_b0"):
        return model.features[-1]
    if model_name == "resnet18":
        return model.layer4[-1]
    if model_name == "densenet121":
        return model.features.norm5
    raise ValueError(model_name)


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    model_name: str,
    records: List[Dict[str, str]],
    eval_transform,
    device: torch.device,
    is_primary: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (L2-normalized penultimate embeddings, softmax probabilities)."""
    model.eval().to(device)
    captured: List[torch.Tensor] = []

    def pre_hook(_mod, inputs):
        captured.append(inputs[0].detach())

    handle = _penultimate_module(model, model_name).register_forward_pre_hook(pre_hook)
    embs, probs = [], []
    try:
        batch_imgs = []
        for idx, rec in enumerate(records):
            with Image.open(rec["abs_path"]) as im:
                t = eval_transform(im.convert("RGB"))
            batch_imgs.append(t)
            if len(batch_imgs) == 16 or idx == len(records) - 1:
                xb = torch.stack(batch_imgs, dim=0).to(device)
                captured.clear()
                logits = model(xb)
                p = torch.softmax(logits, dim=1).cpu().numpy()
                e = F.normalize(captured[0], dim=1).cpu().numpy()
                embs.append(e)
                probs.append(p)
                batch_imgs.clear()
    finally:
        handle.remove()
    return np.concatenate(embs, axis=0), np.concatenate(probs, axis=0)


def run_potassium_exploratory(device: torch.device) -> Dict[str, Any]:
    pot_records = _load_potassium_records()
    cfg = ExperimentConfig(
        model_name="mobilenet_v3_large",
        outer_fold=1,
        seed=42,
        dataset_dir=str(DATASET_DIR),
        primary_manifest_csv=str(PRIMARY_MANIFEST_CSV),
        cv_splits_csv=str(CV_SPLITS_CSV),
    )
    _, eval_transform = build_transforms(cfg)

    all_8_classes = [*PRIMARY_CLASSES, "Potassium Deficiency"]
    pot_idx = 7

    summary: Dict[str, Any] = {"num_potassium_images": len(pot_records), "num_clusters": 8, "models": {}}

    for m in SUPPORTED_MODELS:
        misroute_counts: Counter = Counter()
        confs: List[float] = []
        loco_pot_recalls: List[float] = []
        loco_all_macro_f1s: List[float] = []
        loco_all_accs: List[float] = []
        top_misroute_examples = []

        for fold in [1, 2, 3, 4, 5]:
            ckpt_path = CE_DIR / m / f"fold_{fold}" / "seed_42" / "best_model.pth"
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model, _ = build_model(m, num_classes=7, pretrained=False, freeze_backbone_flag=False, dropout_p=0.3)
            model.load_state_dict(ckpt["state_dict"], strict=True)

            parts = load_and_verify_outer_fold_records(DATASET_DIR, PRIMARY_MANIFEST_CSV, CV_SPLITS_CSV, fold)
            train_recs = parts["train"]
            test_recs = parts["test"]

            tr_emb, _ = extract_embeddings(model, m, train_recs, eval_transform, device)
            te_emb, _ = extract_embeddings(model, m, test_recs, eval_transform, device)
            po_emb, po_prob = extract_embeddings(model, m, pot_records, eval_transform, device)

            # 1) Closed-set 7-class misrouting on Potassium images
            for i, rec in enumerate(pot_records):
                pred_c = PRIMARY_CLASSES[int(np.argmax(po_prob[i]))]
                conf = float(np.max(po_prob[i]))
                misroute_counts[pred_c] += 1
                confs.append(conf)
                if fold == 1:
                    top_misroute_examples.append(
                        {
                            "image_id": rec["image_id"],
                            "cluster": rec["conservative_group_id"],
                            "pred_class": pred_c,
                            "confidence": round(conf, 4),
                        }
                    )

            # 2) Build 7 training-class L2-normalized centroids (strictly from training fold)
            tr_y = np.array([PRIMARY_CLASSES.index(r["disease_class"]) for r in train_recs])
            te_y = np.array([PRIMARY_CLASSES.index(r["disease_class"]) for r in test_recs])
            centroids_7 = []
            for c_i in range(7):
                c_vec = tr_emb[tr_y == c_i].mean(axis=0)
                c_vec = c_vec / max(np.linalg.norm(c_vec), 1e-12)
                centroids_7.append(c_vec)
            centroids_7 = np.stack(centroids_7, axis=0)  # (7, D)

            # Evaluate 8-class LOCO over the 8 Potassium burst clusters
            pot_clusters = sorted({r["conservative_group_id"] for r in pot_records})
            pot_hits = 0
            pot_total = 0
            fold_preds_8 = []
            fold_trues_8 = []

            # Precompute test similarity to 7 centroids
            te_sim7 = te_emb @ centroids_7.T  # (N_test, 7)

            for cl in pot_clusters:
                sup_idx = [i for i, r in enumerate(pot_records) if r["conservative_group_id"] != cl]
                qry_idx = [i for i, r in enumerate(pot_records) if r["conservative_group_id"] == cl]
                pot_cent = po_emb[sup_idx].mean(axis=0)
                pot_cent = pot_cent / max(np.linalg.norm(pot_cent), 1e-12)

                centroids_8 = np.vstack([centroids_7, pot_cent[None, :]])  # (8, D)
                q_pred = np.argmax(po_emb[qry_idx] @ centroids_8.T, axis=1)
                pot_hits += int(np.sum(q_pred == pot_idx))
                pot_total += len(qry_idx)

                # Also score test set against full 8 centroids on this LOCO round
                te_sim_pot = te_emb @ pot_cent
                te_sim8 = np.concatenate([te_sim7, te_sim_pot[:, None]], axis=1)
                te_pred8 = np.argmax(te_sim8, axis=1)
                fold_preds_8.extend(te_pred8.tolist())
                fold_trues_8.extend(te_y.tolist())
                fold_preds_8.extend(q_pred.tolist())
                fold_trues_8.extend([pot_idx] * len(qry_idx))

            # Macro F1 on 8 classes for this fold
            yt_np = np.array(fold_trues_8)
            yp_np = np.array(fold_preds_8)
            cls_f1s = []
            for c_i in range(8):
                tp = int(np.sum((yt_np == c_i) & (yp_np == c_i)))
                fp = int(np.sum((yt_np != c_i) & (yp_np == c_i)))
                fn = int(np.sum((yt_np == c_i) & (yp_np != c_i)))
                denom = 2 * tp + fp + fn
                cls_f1s.append((2 * tp / denom) if denom > 0 else 0.0)
            loco_pot_recalls.append(pot_hits / pot_total)
            loco_all_macro_f1s.append(float(np.mean(cls_f1s)))
            loco_all_accs.append(float(np.mean(yt_np == yp_np)))

            del model, ckpt
            gc.collect()
            if device.type == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()

        summary["models"][m] = {
            "display_name": MODEL_SPECS[m]["display_name"],
            "closed_set_misrouting_45preds": dict(misroute_counts),
            "closed_set_mean_false_confidence": round(float(np.mean(confs)), 4),
            "closed_set_min_max_confidence": [round(float(np.min(confs)), 4), round(float(np.max(confs)), 4)],
            "fold1_examples": top_misroute_examples,
            "loco_8class_potassium_recall_mean": round(float(np.mean(loco_pot_recalls)), 4),
            "loco_8class_potassium_recall_sd": round(float(np.std(loco_pot_recalls, ddof=1)), 4),
            "loco_8class_macro_f1_mean": round(float(np.mean(loco_all_macro_f1s)), 4),
            "loco_8class_overall_acc_mean": round(float(np.mean(loco_all_accs)), 4),
        }
        print(
            f"[Potassium Exploratory] {MODEL_SPECS[m]['display_name']:18s} | "
            f"MeanFalseConf={summary['models'][m]['closed_set_mean_false_confidence']*100:.1f}% | "
            f"TopMisroute={misroute_counts.most_common(2)} | "
            f"LOCO_Pot_Recall={summary['models'][m]['loco_8class_potassium_recall_mean']*100:.1f}% | "
            f"8cls_MacroF1={summary['models'][m]['loco_8class_macro_f1_mean']:.4f}"
        )

    out_path = OPEN_SET_DIR / "potassium_exploratory_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def compute_gradcam(
    model: torch.nn.Module,
    model_name: str,
    x: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """Compute 224x224 normalized Grad-CAM map for a single (1, 3, 224, 224) tensor."""
    if model_name == "densenet121":
        model.zero_grad(set_to_none=True)
        feat = model.features(x)
        out_relu = F.relu(feat, inplace=False)
        out_relu.retain_grad()
        pooled = F.adaptive_avg_pool2d(out_relu, (1, 1))
        logits = model.classifier(torch.flatten(pooled, 1))
        logits[0, target_class].backward()
        act = out_relu.detach()[0]
        grad = out_relu.grad.detach()[0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu(torch.sum(weights * act, dim=0))
        if cam.max() > 0:
            cam = cam / cam.max()
        return F.interpolate(
            cam.unsqueeze(0).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()

    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []
    layer = _gradcam_target_layer(model, model_name)

    def fwd_hook(_mod, _inp, out):
        activations.append(out)

    def bwd_hook(_mod, _gin, gout):
        gradients.append(gout[0])

    h1 = layer.register_forward_hook(fwd_hook)
    h2 = layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        score = logits[0, target_class]
        score.backward()
        act = activations[0].detach()[0]   # (C, H, W)
        grad = gradients[0].detach()[0]    # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu(torch.sum(weights * act, dim=0))
        if cam.max() > 0:
            cam = cam / cam.max()
        return F.interpolate(
            cam.unsqueeze(0).unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()
    finally:
        h1.remove()
        h2.remove()


def _denorm_rgb(x_cpu: torch.Tensor) -> np.ndarray:
    mean = np.array(IMAGENET_MEAN).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD).reshape(1, 1, 3)
    img = x_cpu[0].permute(1, 2, 0).numpy() * std + mean
    return np.clip(img, 0.0, 1.0)


def _estimate_leaf_mask(rgb01: np.ndarray) -> np.ndarray:
    """Identify non-white-paper leaf foreground pixels (low chroma + high brightness = paper)."""
    max_c = rgb01.max(axis=2)
    min_c = rgb01.min(axis=2)
    chroma = max_c - min_c
    mean_c = rgb01.mean(axis=2)
    white_paper = (mean_c > 0.62) & (chroma < 0.14)
    return ~white_paper


def run_gradcam_audit(device: torch.device) -> Dict[str, Any]:
    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig(
        model_name="densenet121",
        outer_fold=1,
        seed=42,
        dataset_dir=str(DATASET_DIR),
        primary_manifest_csv=str(PRIMARY_MANIFEST_CSV),
        cv_splits_csv=str(CV_SPLITS_CSV),
    )
    _, eval_transform = build_transforms(cfg)
    partitions = load_and_verify_outer_fold_records(DATASET_DIR, PRIMARY_MANIFEST_CSV, CV_SPLITS_CSV, 1)
    test_recs = partitions["test"]

    # Load Fold 1 Seed 42 predictions for DenseNet121 to select representative cases + quantify leaf CAM share
    with (CE_DIR / "densenet121" / "fold_1" / "seed_42" / "test_predictions.csv").open("r", encoding="utf-8") as fh:
        dn_preds = {r["image_id"]: r for r in csv.DictReader(fh)}

    # 1) Quantitative foreground-vs-backdrop Grad-CAM energy over all 419 Fold-1 test images across all 4 models
    fg_audit: Dict[str, Any] = {}
    rec_by_id = {r["image_id"]: r for r in test_recs}

    for m in SUPPORTED_MODELS:
        ckpt_path = CE_DIR / m / "fold_1" / "seed_42" / "best_model.pth"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model, _ = build_model(m, num_classes=7, pretrained=False, freeze_backbone_flag=False, dropout_p=0.3)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval().to(device)

        with (CE_DIR / m / "fold_1" / "seed_42" / "test_predictions.csv").open("r", encoding="utf-8") as fh:
            pred_rows = {r["image_id"]: r for r in csv.DictReader(fh)}

        fg_shares_correct, fg_shares_wrong, enrich_correct, enrich_wrong = [], [], [], []
        for rec in test_recs:
            with Image.open(rec["abs_path"]) as im:
                x_cpu = eval_transform(im.convert("RGB")).unsqueeze(0)
            rgb = _denorm_rgb(x_cpu)
            leaf_mask = _estimate_leaf_mask(rgb)
            leaf_frac = float(np.mean(leaf_mask))
            if leaf_frac < 0.03:
                continue
            pr = pred_rows[rec["image_id"]]
            pred_idx = PRIMARY_CLASSES.index(pr["predicted_class"])
            cam = compute_gradcam(model, m, x_cpu.to(device), pred_idx)
            total_mass = float(np.sum(cam))
            if total_mass <= 1e-8:
                continue
            fg_share = float(np.sum(cam[leaf_mask]) / total_mass)
            enrich = fg_share / leaf_frac
            if pr["correct"] in ("1", "True", "true"):
                fg_shares_correct.append(fg_share)
                enrich_correct.append(enrich)
            else:
                fg_shares_wrong.append(fg_share)
                enrich_wrong.append(enrich)

        fg_audit[m] = {
            "display_name": MODEL_SPECS[m]["display_name"],
            "n_correct": len(fg_shares_correct),
            "n_wrong": len(fg_shares_wrong),
            "mean_leaf_cam_share_correct": round(float(np.mean(fg_shares_correct)), 4),
            "mean_leaf_cam_share_wrong": round(float(np.mean(fg_shares_wrong)), 4) if fg_shares_wrong else None,
            "mean_enrichment_correct": round(float(np.mean(enrich_correct)), 3),
            "mean_enrichment_wrong": round(float(np.mean(enrich_wrong)), 3) if enrich_wrong else None,
        }
        print(
            f"[Grad-CAM FG Audit] {MODEL_SPECS[m]['display_name']:18s} | "
            f"LeafShare(Correct)={fg_audit[m]['mean_leaf_cam_share_correct']*100:.1f}% "
            f"(Enrich={fg_audit[m]['mean_enrichment_correct']:.2f}x) | "
            f"LeafShare(Wrong)={fg_audit[m]['mean_leaf_cam_share_wrong']*100:.1f}% "
            f"(Enrich={fg_audit[m]['mean_enrichment_wrong']:.2f}x)"
        )
        del model, ckpt
        gc.collect()
        if device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

    # 2) Save visual comparison grid using DenseNet121 + MobileNetV3-Large on 6 curated Fold-1 test cases:
    #    3 correct (Early_blight, Leaf Miner, Spotted Wilt Virus) + 3 misclassified (Healthy/Leaf Miner, Late_blight/Early_blight, Magnesium/Spotted Wilt)
    chosen_ids: List[Tuple[str, str]] = []
    for target_cls in ["Early_blight", "Leaf Miner", "Spotted Wilt Virus"]:
        cands = [
            r for r in dn_preds.values()
            if r["true_class"] == target_cls and r["predicted_class"] == target_cls
        ]
        cands.sort(key=lambda x: float(x["confidence"]), reverse=True)
        if cands:
            chosen_ids.append((cands[len(cands)//4]["image_id"], "Correct"))

    wrong_cands = [r for r in dn_preds.values() if r["true_class"] != r["predicted_class"]]
    # Prefer distinct confusion pairs
    seen_pairs = set()
    for r in sorted(wrong_cands, key=lambda x: float(x["confidence"]), reverse=True):
        pair = (r["true_class"], r["predicted_class"])
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            chosen_ids.append((r["image_id"], "Misclassified"))
        if len(chosen_ids) >= 6:
            break

    # Load DenseNet121 and MobileNetV3-Large for visual comparison grid
    vis_models = {}
    for vm in ["densenet121", "mobilenet_v3_large"]:
        ckpt = torch.load(CE_DIR / vm / "fold_1" / "seed_42" / "best_model.pth", map_location="cpu", weights_only=False)
        mod, _ = build_model(vm, num_classes=7, pretrained=False, freeze_backbone_flag=False, dropout_p=0.3)
        mod.load_state_dict(ckpt["state_dict"], strict=True)
        mod.eval().to(device)
        vis_models[vm] = mod

    fig, axes = plt.subplots(len(chosen_ids), 3, figsize=(10.5, 3.0 * len(chosen_ids)), dpi=220)
    if len(chosen_ids) == 1:
        axes = axes[None, :]
    panel_records = []

    for row_i, (img_id, status_tag) in enumerate(chosen_ids):
        rec = rec_by_id[img_id]
        with Image.open(rec["abs_path"]) as im:
            x_cpu = eval_transform(im.convert("RGB")).unsqueeze(0)
        rgb = _denorm_rgb(x_cpu)

        axes[row_i, 0].imshow(rgb)
        axes[row_i, 0].set_title(f"Row {row_i + 1}: True = {rec['disease_class']}", fontsize=9, fontweight="bold")
        axes[row_i, 0].axis("off")

        for col_i, vm in enumerate(["densenet121", "mobilenet_v3_large"], start=1):
            mod = vis_models[vm]
            with torch.no_grad():
                probs = torch.softmax(mod(x_cpu.to(device)), dim=1)[0].cpu().numpy()
            pred_i = int(np.argmax(probs))
            pred_lbl = PRIMARY_CLASSES[pred_i]
            conf = float(probs[pred_i])
            outcome_tag = "Correct" if pred_lbl == rec["disease_class"] else "Wrong"
            cam = compute_gradcam(mod, vm, x_cpu.to(device), pred_i)
            axes[row_i, col_i].imshow(rgb)
            axes[row_i, col_i].imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
            axes[row_i, col_i].set_title(
                f"{MODEL_SPECS[vm]['display_name']} [{outcome_tag}]\nPred: {pred_lbl} ({conf*100:.1f}%)",
                fontsize=8.5,
            )
            axes[row_i, col_i].axis("off")
            panel_records.append(
                {
                    "image_id": img_id,
                    "status": status_tag,
                    "true_class": rec["disease_class"],
                    "model": vm,
                    "pred_class": pred_lbl,
                    "confidence": round(conf, 4),
                }
            )

    plt.tight_layout()
    grid_path = GRADCAM_DIR / "gradcam_fold1_comparison.png"
    fig.savefig(grid_path, dpi=300, bbox_inches="tight")
    fig_dir = GRADCAM_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig6_gradcam_audit.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "fig6_gradcam_audit.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    for vm in list(vis_models.keys()):
        del vis_models[vm]
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()

    out = {"foreground_cam_audit": fg_audit, "panel_samples": panel_records, "grid_path": str(grid_path)}
    (ANALYSIS_DIR / "gradcam_audit_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> int:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pot_out = OPEN_SET_DIR / "potassium_exploratory_results.json"
    if not pot_out.is_file():
        run_potassium_exploratory(device)
    run_gradcam_audit(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
