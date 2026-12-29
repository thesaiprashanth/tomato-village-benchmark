# MobileNetV3-Large Training Configuration

All four CNN architectures share the unified training entrypoint `training/train.py` (orchestrated sequentially by `training/run_primary_experiment.py`) so every split, optimizer, scheduler, learning rate, and early-stopping criterion is held fixed.

## Architecture-Specific Details & Recorded Asymmetry
- **Model identifier:** `mobilenet_v3_large` (`MobileNetV3-Large`)
- **Pretrained weights:** `MobileNet_V3_Large_Weights.IMAGENET1K_V2` *(Note: torchvision provides IMAGENET1K_V2 for MobileNetV3-Large, whereas the other three architectures use V1)*
- **Classifier head:** Retains canonical projection `classifier[0..2]` (`Linear(960->1280) + Hardswish + Dropout(0.2)`) and replaces `classifier[3]` with `Dropout(0.3) + Linear(1280, 7)`.
- **Parameters:** `4,210,999` total | `1,239,047` Phase-1 trainable (`~29.4%` due to the retained 960->1280 projection head).
- **Compute / Checkpoint size:** `0.4306` GFLOPs (`0.2153` GMACs), `16.26 MiB` `.pth` (`16.06 MB` FP32 weights).

## Command to Reproduce Fold 1, Seed 42 (after placing dataset under `./dataset`)
```bash
python training/train.py --model mobilenet_v3_large --fold 1 --seed 42 --imbalance_strategy ce
```
Run outputs (without `.pth` weights) are archived in `results/metrics/ce/mobilenet_v3_large/fold_{1..5}/seed_{42,123,2026}/`.
