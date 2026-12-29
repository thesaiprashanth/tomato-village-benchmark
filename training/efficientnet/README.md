# EfficientNet-B0 Training Configuration

All four CNN architectures share the unified training entrypoint `training/train.py`.

## Architecture-Specific Details
- **Model identifier:** `efficientnet_b0` (`EfficientNet-B0`)
- **Pretrained weights:** `EfficientNet_B0_Weights.IMAGENET1K_V1`
- **Classifier head:** `Sequential(Dropout(0.3), Linear(1280, 7))`
- **Parameters:** `4,016,515` total | `8,967` Phase-1 trainable.
- **Compute / Checkpoint size:** `0.7691` GFLOPs (`0.3845` GMACs), `15.60 MiB` `.pth` (`15.32 MB` FP32 weights).

## Command to Reproduce Fold 1, Seed 42
```bash
python training/train.py --model efficientnet_b0 --fold 1 --seed 42 --imbalance_strategy ce
```
Run outputs (without `.pth` weights) are archived in `results/metrics/ce/efficientnet_b0/fold_{1..5}/seed_{42,123,2026}/`.
