# Reproduction Guide

Follow these steps to reproduce analyses from a clean clone of `tomato-village-benchmark`.

## Step 1: Environment Setup
```bash
git clone https://github.com/thesaiprashanth/tomato-village-benchmark.git
cd tomato-village-benchmark
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Step 2: Clean-Clone Verification (No Dataset Images or Checkpoints Needed)
These commands run directly against the committed manifests, run prediction CSVs, and statistical summaries:
```bash
# 1. Verify all 2,103 original records, 2,422 excluded variants, 1,970 clusters, and 0 split leakage
python manifests/verify_leakage.py

# 2. Verify statistical unit tests (Holm-Bonferroni, Obuchowski DEFF scaling, OOF concordance)
python evaluation/test_statistical_methods.py

# 3. Run software test suite (dataset-dependent integration tests skip loudly if ./dataset is absent)
python -m unittest discover -s training/tests -v

# 4. Recompute pooled OOF tables, B=2,000 cluster-bootstrap CIs, and pairwise McNemar CSVs
python evaluation/statistical_analysis.py

# 5. Recompute All-6 Obuchowski McNemar, imbalance paired delta CIs, and Cat C sensitivity
python evaluation/extra_rigor_checks.py

# 6. Recompute logit prior adjustment (fold-k val tau*, 0.50, 1.00) & Effective-CE comparison
python imbalance_mitigation/imbalance_mitigation_analysis.py

# 7. Regenerate Figures 1-5 and Figure 7 into results/figures/
python supplementary/generate_springer_figures.py
python imbalance_mitigation/generate_imbalance_figure.py
```

## Step 3: Full Image-Backed Reproduction & Training (Requires Raw `Tomato-Village`)
After placing raw `Tomato-Village` images under `./dataset/{train,val,test}/` (see `docs/data_availability.md`):
```bash
# Verify every image path on disk and run all 14 pipeline tests (including real data & subprocess tests)
python manifests/verify_leakage.py --check_disk
python -m unittest discover -s training/tests -v

# Train single run (e.g., DenseNet121, Fold 1, Seed 42) — held-out test eval skipped by default
python training/train.py --model densenet121 --fold 1 --seed 42 --imbalance_strategy ce

# Or run all 60 baseline runs sequentially with subprocess isolation & safe resume
python training/run_primary_experiment.py

# Explicit held-out test evaluation ONLY after checkpoint is frozen
python evaluation/evaluate.py --model densenet121 --fold 1 --seed 42 --imbalance_strategy ce

# ResNet18 Effective-CE ablation (example Fold 1, Seed 42)
python training/train.py --model resnet18 --fold 1 --seed 42 --imbalance_strategy effective_ce
```

## Step 4: Grad-CAM, Open-Set Potassium LOCO & Hardware Latency
With `./dataset` and frozen checkpoints present locally:
```bash
python explainability/gradcam/gradcam_and_potassium.py
python benchmarking/latency/latency_and_complexity.py
```
Note that raw Grad-CAM crop grids are written locally to `explainability/gradcam/local_visuals/` so pixel crops remain outside tracked Git files.
