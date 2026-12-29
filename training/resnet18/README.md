# ResNet18 Training Configuration

All four CNN architectures share the unified training entrypoint `training/train.py`.

## Architecture-Specific Details
- **Model identifier:** `resnet18` (`ResNet18`)
- **Pretrained weights:** `ResNet18_Weights.IMAGENET1K_V1`
- **Classifier head:** `Sequential(Dropout(0.3), Linear(512, 7))`
- **Parameters:** `11,180,103` total | `3,591` Phase-1 trainable.
- **Compute / Checkpoint size:** `3.6271` GFLOPs (`1.8136` GMACs), `42.72 MiB` `.pth` (`42.65 MB` FP32 weights).

## Commands to Reproduce Baseline & Effective-Number Ablation (Fold 1, Seed 42)
```bash
# Primary unweighted cross-entropy baseline
python training/train.py --model resnet18 --fold 1 --seed 42 --imbalance_strategy ce

# Effective-number class-balanced cross-entropy ablation (beta=0.999)
python training/train.py --model resnet18 --fold 1 --seed 42 --imbalance_strategy effective_ce
```
Baseline outputs are under `results/metrics/ce/resnet18/` and ablation outputs are under `imbalance_mitigation/effective_number_loss/resnet18/`.
