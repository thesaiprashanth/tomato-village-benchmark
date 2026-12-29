# Code, Dependencies & Checkpoint Availability

## 1. Software Licensing (`LICENSE`)
- **Original Benchmark Code** (`configs/`, `training/`, `evaluation/`, `imbalance_mitigation/`, `explainability/`, `benchmarking/`, `manifests/generate_leakage_free_splits.py`, `manifests/verify_leakage.py`, `supplementary/`): licensed under the **MIT License**.
- **Derived Audit & Experimental Metadata** (`dataset_audit/`, `manifests/*.csv`, `results/`, `docs/`, JSON summaries): licensed under **CC BY 4.0**.
- **Pretrained Backbone Weights:** Loaded dynamically via `torchvision.models` (`MobileNet_V3_Large_Weights.IMAGENET1K_V2`, `EfficientNet_B0_Weights.IMAGENET1K_V1`, `ResNet18_Weights.IMAGENET1K_V1`, `DenseNet121_Weights.IMAGENET1K_V1`), governed by TorchVision's BSD-3-Clause license and ImageNet terms of use.

## 2. Exclusion of `.pth` Checkpoints from Git
This repository intentionally omits the `75` trained binary `.pth` checkpoint files (`~1.8 GB` total: `60` primary `ce` checkpoints + `15` ResNet18 `effective_ce` checkpoints) to avoid bloating Git history and exceeding GitHub's file-size limits. Instead:
- Every run directory under `results/metrics/ce/` and `imbalance_mitigation/effective_number_loss/` commits complete per-run `config.json`, `training_history.csv`, `training.log`, `training_complete.json` (containing **per-checkpoint SHA-256 checksums**), `run_status.json`, `val_*`, and `test_*` (including full **per-image softmax probability CSVs**).
- Independent researchers can reproduce all tables, CIs, Obuchowski tests, imbalance ablations, and Figures 1–5 & 7 directly from those committed outputs, or retrain any run deterministically from `training/train.py`.

## 3. Repository URL & Citation
- **GitHub:** `https://github.com/thesaiprashanth/tomato-village-benchmark`
- **Citation Metadata:** `CITATION.cff`
