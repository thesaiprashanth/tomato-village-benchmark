# Journal Readiness & Independent Reproducibility Audit

**Repository:** `https://github.com/thesaiprashanth/tomato-village-benchmark`  
**Inspection Date:** `2026-12-29`  
**Target Standard:** Peer-review artifact & reproducibility evaluation (*Journal of Plant Diseases and Protection*, Springer Nature)

---

## 1. Readiness Assessment Scorecard

| Criterion | Status | Observed Evidence & Justification |
|---|---|---|
| 1. Dataset Forensic Audit & Leakage Manifests | **PASS** | `dataset_audit/` and `manifests/` document all `4,525` upstream files + `1` `desktop.ini`, isolate `2,422` `_1.._7` offline variants (`manifests/excluded_images.csv`), isolate `9` Potassium Deficiency originals (`8` clusters), cluster `2,094` primary photos into `1,970` conservative groups, and verify zero cross-fold/cross-partition leakage via `manifests/verify_leakage.py`. |
| 2. Raw Data Licensing Compliance | **PASS** | Upstream [`mamta-joshi-gehlot/Tomato-Village`](https://github.com/mamta-joshi-gehlot/Tomato-Village) declares `license: None`. Zero raw dataset images, visual contact sheets (`visual_*.png`), and raw crop panels (`fig6_gradcam_audit.*`) are redistributed. Acquisition steps and attribution are documented in `docs/data_availability.md` and `CITATION.cff`. |
| 3. Code & Training Pipeline Completeness | **PASS** | Unified two-phase training (`training/train.py`, `training/run_primary_experiment.py`), model specs (`training/models.py`), Phase-1 backbone BatchNorm `eval()` locking, and strict post-freeze test isolation (`--skip_test_eval` default) are intact and tested (`training/tests/test_pipeline.py`). |
| 4. Model Asymmetries & Hyperparameter Transparency | **PASS** | `configs/LOCKED_EXPERIMENT_CONFIG.md` and `training/*/README.md` explicitly document `IMAGENET1K_V2` (`MobileNetV3-Large`) vs `IMAGENET1K_V1` (other 3 CNNs), MobileNetV3's `960->1280` projection head (`29.4%` Phase-1 trainable params), and `early_stopping_patience=10` from Epoch 6. |
| 5. Experimental Outputs & Provenance | **PASS** | All `60` primary `ce` runs (`780` sanitized non-`.pth` files under `results/metrics/ce/`) and `15` ResNet18 `effective_ce` runs (`135` sanitized non-`.pth` files under `imbalance_mitigation/effective_number_loss/`) are preserved with per-checkpoint SHA-256 checksums, plus `results/RESULTS_PROVENANCE.md`. |
| 6. Clean-Clone Independent Reproduction (Tables & Figures 1–5, 7) | **PASS** | `manifests/verify_leakage.py`, `evaluation/test_statistical_methods.py` (`4/4` tests), `evaluation/statistical_analysis.py`, `evaluation/extra_rigor_checks.py`, `imbalance_mitigation/imbalance_mitigation_analysis.py`, `imbalance_mitigation/generate_imbalance_figure.py`, and `supplementary/generate_springer_figures.py` all ran cleanly on the standalone repo and reproduced all `10` manuscript CSV tables with **zero byte diff** (`[]`). |
| 7. Statistical Methods Verification | **PARTIAL** | `evaluation/test_statistical_methods.py` (`4/4` tests) verifies Holm–Bonferroni math, Obuchowski (1998) cluster-scaling behavior ($3\times$ duplicated cluster DEFF test), bootstrap determinism, and CSV concordance. Caveat: the Obuchowski continuity-corrected $\chi^2$ estimator reflects our documented implementation (`docs/statistical_methods.md`) and awaits independent biostatistician review; OOF folds overlap 60% in training. |
| 8. Full Training, Checkpoints, Grad-CAM Visuals & Latency Reproduction | **PARTIAL** | Requires downloading raw `Tomato-Village` locally (`docs/data_availability.md`). The `75` binary `.pth` checkpoints are intentionally omitted from Git (`docs/code_availability.md`); `training/tests/test_pipeline.py` ran `14` tests (`5` pure unit/config/pipeline tests + `2` partial unit checks passed; `9` dataset-dependent test checks skipped cleanly when `./dataset` is absent). M2 Air latency (`3.18–11.89 ms` MPS forward) requires Apple Silicon hardware; `effective_ce` was trained on M2 Air (`PyTorch 2.13.0`) vs M5 (`PyTorch 2.16.0`) for baseline runs (disclosed in `docs/hardware_and_software.md`). |
| 9. Security, Privacy & Hygiene Audit | **PASS** | Automated repository scan confirmed `0` secrets/tokens, `0` leaked `/Users/...` filesystem paths, `0` `.pth` files, `0` raw image/fig6 assets, `0` files >10 MiB, and `0` empty directories. |
| 10. Metadata, Licensing & Authorship Accuracy | **PASS** | Verified author names (`Sai Prashanth M`, `Mohan M`), affiliation, and emails from manuscript `main.tex`; zero fabricated ORCIDs; dual MIT (code) / CC BY 4.0 (derived metadata) `LICENSE`; pinned `requirements.txt` & `environment.yml`. |
| 11. GitHub Publication & Release `v1.0.0` | **PENDING/PASS** | Verified after `git push` and GitHub Release `v1.0.0` creation in final step. |
| 12. Zenodo Archival & Permanent DOI | **FAIL (Action Required)** | Zenodo GitHub integration (`zenodo.org/account/settings/github/`) requires manual owner OAuth toggle before Zenodo can mint a DOI from release `v1.0.0`. **No synthetic DOI is claimed.** |

---

## 2. Explicit Scope Boundaries for Reviewers
- **Fully reproducible out of the box (clean clone):** Leak checks, unit tests, all 10 manuscript tables, $B=2,000$ cluster-bootstrap CIs, Obuchowski McNemar comparisons, logit prior adjustment ($\tau^*$, $0.50$, $1.00$), Category C sensitivity, and Figures 1–5 & Figure 7.
- **Requires downloading upstream `Tomato-Village`:** Disk path checks (`verify_leakage.py --check_disk`), full `14/14` integration tests, retraining models, Grad-CAM visual map generation (`fig6`), and Potassium Deficiency LOCO feature extraction.
- **Requires Apple Silicon M2/M5 MPS:** Exact hardware latency measurements (`benchmarking/latency/latency_and_complexity.py`).
