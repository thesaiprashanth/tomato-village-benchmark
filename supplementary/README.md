# Supplementary Scripts & Artifacts

This directory contains helper scripts used to render publication figures for the manuscript:

- `generate_springer_figures.py`: Regenerates Figures 1–5 (`fig1_training_curves`, `fig2_confusion_matrices`, `fig3_per_class_f1`, `fig4_roc_curves`, `fig5_efficiency_pareto`) directly from the committed run outputs (`results/metrics/ce/`), evaluation tables (`evaluation/`), and latency CSV (`benchmarking/computational_complexity/latency_and_complexity.csv`) into `results/figures/` without requiring model retraining or raw dataset images.

Run from the repository root:
```bash
python supplementary/generate_springer_figures.py
```

Note on Figure 6 (`fig6_gradcam_audit`) and visual audit crops:
Grad-CAM qualitative overlay grids and dataset duplicate-pair contact sheets contain pixel data derived from the upstream `Tomato-Village` images and are therefore excluded from public redistribution (see `docs/data_availability.md`). Quantitative Grad-CAM measurements are committed in `explainability/gradcam/gradcam_audit_results.json`.
