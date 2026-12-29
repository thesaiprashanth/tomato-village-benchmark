# Hardware Feasibility Preflight Report (Apple M2 Air, 8 GB Unified Memory)

**Preflight Date:** 2026-12-25  
**Target Protocol:** Locked Experiment V2 (`experiment_v2/LOCKED_EXPERIMENT_CONFIG.md`) — MPS, FP32, `224×224`, `batch_size = 16`, Phase 1 (frozen backbone + BatchNorm `eval()`) and Phase 2 (full fine-tuning + BatchNorm `train()`).  
**Safety Compliance:** Zero full epochs executed; zero held-out `test` partitions accessed (used Fold 1 `train` and `val` subsets strictly read-only); zero locked configuration or experiment files modified.

---

## 1. Executive Summary & Sequential 60-Run Feasibility Verdict

| Architecture | Phase-2 Peak MPS Allocated | Phase-2 Peak MPS Driver | Phase-2 Min Free Memory Pressure | Phase-2 Mean / Median Batch Time (`b=16`) | Verdict |
|---|---:|---:|---:|---:|---|
| **MobileNetV3-Large** | 86.27 MiB | 1,198.16 MiB (1.17 GiB) | 23% free *(under concurrent desktop load)* | 2,470.7 / 762.5 ms | **`batch size 16 safe`** |
| **EfficientNet-B0** | 92.73 MiB | 2,586.22 MiB (2.53 GiB) | 37% free | 1,095.2 / 1,105.4 ms | **`batch size 16 safe`** |
| **ResNet18** | 223.24 MiB | 1,172.13 MiB (1.14 GiB) | 37% free | 322.0 / 306.7 ms | **`batch size 16 safe`** |
| **DenseNet121** | 128.02 MiB | **3,289.72 MiB (3.21 GiB)** | **26% free (`7,675 / 8,192 MiB` swap)** | 1,325.5 / 1,301.4 ms | **`batch size 8 recommended`** *(or `b=16` only on clean desktop)* |

### Can the 60-Run Experiment Execute Sequentially on This Machine?
**YES — feasible in chunked sequential runs (~14–19 hours total for the 60-run `ce` baseline), with mandatory operational safeguards; NOT recommended as a single unattended 60-run loop while desktop apps/browsers are open.**

- All four architectures completed Phase 1 and Phase 2 forward/backward/Adam steps at `batch_size = 16` without any MPS out-of-memory errors (`error = null`), and explicit cleanup (`del`, `gc.collect()`, `torch.mps.empty_cache()`) successfully reclaimed `mps_allocated_mib` to `0.00 MiB` and `mps_driver_mib` down to `29.6–103.6 MiB` between models.
- However, this machine has **8.00 GiB total unified memory** (`5,461.34 MiB` / `5.33 GiB` PyTorch MPS recommended upper limit). When macOS + Chrome + IDE processes occupy `~4.5–5.0 GiB` in the background, **`DenseNet121` at `batch_size = 16` (`3.21 GiB` MPS driver allocation)** pushed macOS encrypted swap to `7,675.06 MiB / 8,192.00 MiB` (`93.7%` of swap capacity, only `516.94 MiB` free) and triggered memory compression/paging. At `batch_size = 8`, `DenseNet121` peak MPS driver memory dropped **61.8%** to `1,257.72 MiB` (`1.23 GiB`), and `EfficientNet-B0` dropped **53.5%** to `1,202.22 MiB` (`1.17 GiB`).

---

## 2. Measured Hardware & Baseline Environment

- **Chip & Memory:** Apple M2 (`8.00 GiB` unified RAM; `524,288` pages × `16,384` bytes/page)
- **PyTorch MPS Ceiling (`torch.mps.recommended_max_memory()`):** `5,461.34 MiB` (`5.33 GiB`)
- **Software Stack:** Python `3.12.6`, PyTorch `2.13.0`, Apple Silicon MPS (`FP32`)
- **Fold 1 Loader Sizes (`batch_size = 16`, `num_workers = 0`):** `1,256` train images (`79` batches/epoch), `419` val images (`27` batches/epoch)
- **Pre-Test Desktop State:** `32%` free memory pressure; `5,000.38 MiB / 6,144.00 MiB` swap already in use by concurrent macOS / Chrome / Antigravity processes.

---

## 3. Detailed Architecture-by-Architecture Measurements (`batch_size = 16`, FP32, MPS)

Each architecture ran `2` warmup + `6` timed training batches and `1` warmup + `3` timed validation batches in **Phase 1** (frozen backbone + BatchNorm `eval()`, `Adam(lr=1e-3)`), followed by **Phase 2** (full fine-tuning + BatchNorm `train()`, fresh `Adam(lr=1e-4)`), using `torch.mps.synchronize()` at timing boundaries.

### 3.1 Phase 1 (Frozen Backbone + BatchNorm `eval()`)
| Architecture | Mean / Median ms per Batch | Min–Max ms per Batch | Peak MPS Allocated | Peak MPS Driver | Process RSS | Free Mem Pressure | Errors |
|---|---:|---:|---:|---:|---:|---:|---|
| `MobileNetV3-Large` | 77.3 / 75.8 ms | 75.2–81.3 ms | 62.41 MiB | 1,082.83 MiB | 331.8 MiB | 29% | None |
| `EfficientNet-B0` | 210.2 / 209.0 ms | 192.4–231.3 ms | 27.58 MiB | 1,091.83 MiB | 156.9 MiB | 27% | None |
| `ResNet18` | 46.1 / 46.2 ms | 45.1–47.0 ms | 51.97 MiB | 1,213.64 MiB | 591.9 MiB | 43% | None |
| `DenseNet121` | 392.7 / 391.7 ms | 255.2–534.5 ms | 37.26 MiB | 1,163.64 MiB | 484.8 MiB | 33% | None |

*(Validation Phase-1 batch medians: MobileNetV3-Large `77.5 ms`, EfficientNet-B0 `236.7 ms`, ResNet18 `46.6 ms`, DenseNet121 `354.5 ms`.)*

### 3.2 Phase 2 (Full Unfrozen Fine-Tuning + BatchNorm `train()`)
| Architecture | Mean / Median ms per Batch | Min–Max ms per Batch | Peak MPS Allocated | Peak MPS Driver | Driver % of 5.33 GiB Limit | Free Mem Pressure | Swap Used / Total | Errors |
|---|---:|---:|---:|---:|---:|---:|---|
| `MobileNetV3-Large` | 2,470.7 / 762.5 ms | 289.1–10,504.9 ms | 86.27 MiB | 1,198.16 MiB | 21.9% | 23% | 6,350 / 7,168 MiB | None |
| `EfficientNet-B0` | 1,095.2 / 1,105.4 ms | 907.8–1,249.2 ms | 92.73 MiB | 2,586.22 MiB | 47.4% | 37% | 7,340 / 8,192 MiB | None |
| `ResNet18` | 322.0 / 306.7 ms | 260.6–453.8 ms | 223.24 MiB | 1,172.13 MiB | 21.5% | 37% | 6,876 / 8,192 MiB | None |
| `DenseNet121` | 1,325.5 / 1,301.4 ms | 1,246.7–1,496.7 ms | 128.02 MiB | **3,289.72 MiB** | **60.2%** | **26%** | **7,675 / 8,192 MiB** | None |

*(Validation Phase-2 batch medians: MobileNetV3-Large `95.3 ms`, EfficientNet-B0 `220.2 ms`, ResNet18 `86.8 ms`, DenseNet121 `446.7 ms`.)*

### 3.3 Cleanup & Memory Release Verification Between Sequential Models
| Transition After Model | Post-Cleanup MPS Allocated | Post-Cleanup MPS Driver | Post-Cleanup Process RSS | Post-Cleanup Free Mem Pressure |
|---|---:|---:|---:|---:|
| `MobileNetV3-Large` | 0.00 MiB | 67.63 MiB | 456.0 MiB | 44% |
| `EfficientNet-B0` | 0.00 MiB | 103.63 MiB | 481.9 MiB | 57% |
| `ResNet18` | 0.00 MiB | 59.63 MiB | 482.7 MiB | 55% |
| `DenseNet121` | 0.00 MiB | 53.63 MiB | 689.1 MiB | 61% |

- **Observation on `MobileNetV3-Large` Phase-2 Spike (`max = 10,504.9 ms`):** Five of six batches ran near `289–763 ms` with low tensor (`86.3 MiB`) and driver (`1,198 MiB`) footprints, while one batch stalled to `10.50 s` as macOS expanded swap from `6,144 MiB` to `7,168 MiB` under concurrent desktop RAM pressure (`23%` free).
- **Observation on `DenseNet121` Driver Footprint:** Although DenseNet121 has fewer parameters (`6.96M`) than ResNet18 (`11.18M`), dense feature concatenation across 121 layers requires caching many intermediate activation maps for Phase-2 backpropagation, expanding Metal/MPS driver buffers to **`3,289.72 MiB` (`3.21 GiB`)**.

---

## 4. Follow-Up `batch_size = 8` Verification (`EfficientNet-B0` & `DenseNet121`)

Because `EfficientNet-B0` (`2.53 GiB`) and `DenseNet121` (`3.21 GiB`) accounted for the highest MPS driver usage, both were additionally measured at `batch_size = 8` in an isolated read-only check (`79` -> `157` train batches/epoch):

| Architecture (`b=8`) | Phase-2 Mean / Median ms per Batch | Phase-2 Peak MPS Allocated | Phase-2 Peak MPS Driver (`b=8` vs `b=16`) | Free Mem Pressure | Swap Used / Total |
|---|---:|---:|---|---:|---|
| `EfficientNet-B0` | 702.7 / 568.9 ms | 85.94 MiB | **1,202.22 MiB** *(-53.5% vs 2,586.22 MiB)* | 29% | 6,591 / 8,192 MiB |
| `DenseNet121` | 1,196.4 / 978.9 ms | 160.45 MiB | **1,257.72 MiB** *(-61.8% vs 3,289.72 MiB)* | 27% | 6,853 / 8,192 MiB |

---

## 5. Per-Architecture Recommendations & Protocol Trade-Off

1. **`MobileNetV3-Large` — `batch size 16 safe`:** Driver footprint (`1.17 GiB`) leaves wide headroom on 8 GB unified memory. Close heavy browsers/IDEs before running to eliminate swap-induced latency spikes.
2. **`ResNet18` — `batch size 16 safe`:** Lowest driver footprint (`1.14 GiB`) and fastest Phase-2 execution (`322 ms/batch` mean); runs with high stability and zero swap growth.
3. **`EfficientNet-B0` — `batch size 16 safe`:** Completed reliably in the prior 15-epoch run and preflight (`2.53 GiB` driver, `37%` free memory pressure) with comfortable headroom once desktop applications are closed.
4. **`DenseNet121` — `batch size 8 recommended`:** At `batch_size = 16`, `3.21 GiB` of MPS driver allocation saturates 8 GB unified memory + swap (`7.68 / 8.19 GiB` swap used under concurrent desktop apps), risking macOS swap exhaustion or forced process termination on long 15-epoch runs (consistent with the prior incomplete Epoch-9 DenseNet121 checkpoint). Halving to `batch_size = 8` reduces peak MPS driver memory by **61.8%** (`1.23 GiB`).

> **Experimental Fairness Warning Before Modifying Batch Size:**  
> `LOCKED_EXPERIMENT_CONFIG.md` specifies an identical `batch_size = 16` across all four models. Do **not** silently drop only `DenseNet121` to `batch_size = 8` without deciding one of three approved options:
> - **Option A (Keep locked `batch_size = 16` across all 4 models):** Close all browsers/IDEs/background servers (~`3+ GiB` RAM freed), run `DenseNet121` in isolated per-fold/per-seed subprocesses so driver memory starts near `0 MiB`, and verify swap stays well below cap.
> - **Option B (Uniform `batch_size = 8` for all 4 models):** Explicitly approve changing `batch_size` from `16` to `8` uniformly across all 4 models for equal `BatchNorm2d` batch statistics and zero memory risk (adds ~40% wall-clock time on `DenseNet121`).
> - **Option C (Gradient Accumulation `micro_batch = 8, accum_steps = 2` for DenseNet121):** Preserves effective optimizer batch size `16` with `1.23 GiB` peak driver RAM, though BatchNorm statistics still reflect `N = 8` per forward pass and require pipeline code approval.

---

## 6. Projected Wall-Clock Runtime for the 60-Run Experiment (`ce` Baseline)

Projected strictly from measured `batch_size = 16` mean batch durations (`5 × (79·train_p1 + 27·val_p1) + 10 × (79·train_p2 + 27·val_p2)` per 15-epoch run; **15 runs per model = 5 folds × 3 seeds**):

| Architecture | Projected Time per 15-Epoch Run (`b=16`) | Projected Total (15 Runs) | Notes |
|---|---:|---:|---|
| `ResNet18` | ~5.0 min | ~1.3 hours | Fastest and lowest variance |
| `MobileNetV3-Large` | ~11.2 min *(median Phase-2 basis)* | ~2.8 hours | Can extend if swap spikes recur |
| `EfficientNet-B0` | ~17.3 min | ~4.3 hours | Steady ~1.1 s/batch in Phase 2 |
| `DenseNet121` | ~22.7 min | ~5.7 hours | Highest memory & thermal load (~32.9 min/run if changed to `b=8`) |
| **Total (60 Primary `ce` Runs)** | **~14.1 hours compute** | **~16–19 hours wall-clock** | Including ~15–25% fanless M2 Air thermal throttling margin |

*(Running the separate 60-run `effective_ce` ablation doubles total compute time to ~30–38 hours.)*

---

## 7. Required Operational Checklist Before Starting Sequential Runs

1. **Free Unified RAM First:** Quit Chrome, Antigravity/VS Code renderers, and idle background servers (e.g., local Uzhavu inference daemon) to recover ~`2.5–3.5 GiB` of wired/active RAM before launching MPS training.
2. **Run in Subprocess Chunks (Never One Monolithic 60-Run Process):** Execute one `(model, fold)` or `model` block per fresh Python command (`--model <arch> --fold <k> --all_seeds`) so macOS reclaims all Metal/swap allocations cleanly between blocks and completed checkpoints remain safe.
3. **Thermal & Power Management:** Keep the M2 MacBook Air on AC power on a hard, ventilated surface (`caffeinate -i`) to minimize fanless thermal throttling across 16–19 hours of execution.
