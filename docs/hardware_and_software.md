# Hardware and Software Environments

## 1. Execution Hardware
- **Primary 60-Run Benchmark (`results/metrics/ce/`):** Apple MacBook Pro (`Mac17,2`, Apple M5, 16 GB Unified Memory, macOS 26.4.1, `arm64`), executed sequentially on Apple Metal Performance Shaders (`mps`) in FP32. Total pure training time: `165.88 min` across `60` runs (`1.60 min/run` MobileNetV3-Large, `2.71` EfficientNet-B0, `1.95` ResNet18, `4.80` DenseNet121).
- **Effective-CE ResNet18 Ablation (`imbalance_mitigation/effective_number_loss/`):** Apple MacBook Air (`M2`, 8 GB Unified Memory, macOS 26.3, `arm64`), executed sequentially on `mps` FP32 across 15 runs (`5 folds × 3 seeds`).
- **Centralized Evaluation, Statistical Analysis, Grad-CAM, LOCO & Latency Benchmarking:** Apple M2 MacBook Air (8 GB Unified Memory, macOS 26.5.1, `arm64`), Python `3.12.6`, PyTorch `2.16.0` (`mps` available: `True`, `FP32`), Torchvision `0.29.2`.

> **Hardware Disclosure:** Because the 60 baseline runs were trained on M5 (`PyTorch 2.16.0`) and the 15 `effective_ce` ablation runs were trained on M2 Air (`PyTorch 2.13.0`), minor floating-point library differences between training hosts are explicitly disclosed as a hardware limitation, though **all 75 checkpoints were re-evaluated under a unified `PyTorch 2.16.0` environment** prior to statistical comparisons.

## 2. Software Dependency Stack (`requirements.txt`)
Verified evaluation & reproduction environment:
- `Python`: `3.12.6`
- `torch`: `2.16.0` | `torchvision`: `0.29.2`
- `numpy`: `2.5.5` | `scipy`: `1.18.1` | `scikit-learn`: `1.10.0` | `pandas`: `3.1.2`
- `matplotlib`: `3.11.2` | `pillow`: `13.0.0` | `tqdm`: `4.70.2`

## 3. Edge Latency & Complexity Benchmarking Protocol (`benchmarking/latency/latency_and_complexity.py`)
- **Hardware / Device:** Apple M2 MacBook Air (`mps` and `cpu`, single-process FP32, `torch.mps.synchronize()` before every timer boundary).
- **Single-Image Forward Pass (`batch_size=1`):** `25` warm-up / `200` timed iterations on MPS; `15` warm-up / `100` timed iterations on CPU (`torch.randn(1, 3, 224, 224)`).
- **End-to-End (E2E) Inference (`batch_size=1`):** Measures actual JPEG disk open (`PIL.Image.open`) + RGB conversion + deterministic resize/crop/normalize (`Resize(256) -> CenterCrop(224) -> Normalize`) + tensor transfer + forward pass over real Fold-1 test images (`25`/`100` warm-up/runs on MPS; `15`/`100` on CPU).
- **Batch Throughput (`batch_size=32`):** `15` warm-up / `60` timed iterations on MPS (`images/sec`).
- **Scope Caveat:** Reported timings characterize **Apple Silicon MPS/CPU desktop execution**, not dedicated mobile Android NNAPI or iOS CoreML NPU deployment without separate conversion and on-device profiling.
