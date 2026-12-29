# DenseNet121 Training Configuration

All four CNN architectures share the unified training entrypoint `training/train.py`.

## Architecture-Specific Details
- **Model identifier:** `densenet121` (`DenseNet121`)
- **Pretrained weights:** `DenseNet121_Weights.IMAGENET1K_V1`
- **Classifier head:** `Sequential(Dropout(0.3), Linear(1024, 7))`
- **Parameters:** `6,961,031` total | `7,175` Phase-1 trainable.
- **Compute / Checkpoint size:** `5.6663` GFLOPs (`2.8331` GMACs), `27.12 MiB` `.pth` (`26.55 MB` FP32 weights).

## Command to Reproduce Fold 1, Seed 42
```bash
python training/train.py --model densenet121 --fold 1 --seed 42 --imbalance_strategy ce
```
Run outputs (without `.pth` weights) are archived in `results/metrics/ce/densenet121/fold_{1..5}/seed_{42,123,2026}/`.
