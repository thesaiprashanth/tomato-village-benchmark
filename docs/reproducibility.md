# Reproducibility Matrix & Scope

This matrix distinguishes what can be reproduced directly from a clean Git clone versus what requires downloading `Tomato-Village` and/or retraining or using Apple Silicon hardware.

| Workflow Component | Reproducibility Status | Requirements & Notes |
|---|---|---|
| Manifest counts (`2,094` + `9` = `2,103`), `2,422` excluded variants, & 5-fold group split checks (`manifests/verify_leakage.py`) | **Fully Reproduced** (clean clone) | Uses committed `manifests/` and `dataset_audit/` CSVs/JSONs. |
| Pipeline & statistical unit tests (`evaluation/test_statistical_methods.py`, unit half of `training/tests/test_pipeline.py`) | **Fully Reproduced** (clean clone) | Dataset-backed integration tests skip loudly until `./dataset` is placed locally. |
| Pooled OOF metrics, $B=2,000$ cluster-bootstrap CIs, Obuchowski McNemar, Cat C sensitivity (`evaluation/*.py`) | **Fully Reproduced** (clean clone) | Recomputed deterministically from committed per-image `test_predictions.csv` (`60` baseline + `15` ablation). |
| Logit prior adjustment ($\tau^*$, $0.50$, $1.00$) & `effective_ce` summary (`imbalance_mitigation/`) | **Fully Reproduced** (clean clone) | Recomputed from committed validation and test prediction logits/probabilities. |
| Manuscript Figures 1–5 & Figure 7 (`supplementary/`, `imbalance_mitigation/`) | **Fully Reproduced** (clean clone) | Deterministic `Agg` Matplotlib rendering to `results/figures/*.{pdf,png}`. |
| Full 60-run + 15-run model training & checkpoint `.pth` regeneration | **Requires Raw Data & Compute** | Requires downloading `Tomato-Village` (`docs/data_availability.md`) + GPU/MPS (~2.75 hours total for 60 runs on Apple M5 Pro, FP32; single-run smoke paths can run in seconds). Exact bit-for-bit weights vary slightly across PyTorch versions/GPU backends (`M5 PyTorch 2.16.0` vs `M2 PyTorch 2.13.0` vs CUDA). |
| Grad-CAM visual maps (`fig6`), foreground metrics, & Potassium LOCO embeddings | **Requires Raw Data + `.pth` Checkpoints** | Quantitative JSON outputs (`gradcam_audit_results.json`, `potassium_exploratory_results.json`) are committed; regenerating embeddings or overlays requires local checkpoints & images. |
| Apple Silicon MPS/CPU latency benchmarks | **Requires Original Hardware** | Exact timings (`3.18–11.89 ms` MPS fwd) are specific to Apple Silicon M2 Air + macOS 26.5.1 + PyTorch 2.16.0 (`benchmarking/latency/`). |
