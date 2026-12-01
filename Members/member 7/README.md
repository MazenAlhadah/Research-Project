# Member 7 — Feature Selection, Feature Extraction, and Dimensionality Reduction Synthesis

- **Responsibility:** Cross-paradigm synthesis of Feature Selection (Filter, Wrapper, Embedded) vs. Feature Extraction (`PCA`, `LDA`, `t-SNE`, `Modified LLE`), Curse of Dimensionality analysis (distance concentration, sparsity, computational cost, overfitting), training-only $n \times d \rightarrow n \times k$ matrix transformations, leak-free `Pipeline` CV comparison, and unified synthesis of Members 1–6.
- **Main Notebook:** [`notebook/member7_dimensionality_reduction.ipynb`](notebook/member7_dimensionality_reduction.ipynb)
- **Input Data:** `data/raw/diabetes_prediction_dataset.csv` (or `data/processed/member6/cleaned_dataset.csv`, verified against `data/processed/member6/` arrays).
- **Generated Outputs:** Saved under `outputs/` (and shared synthesis artifacts in `results/dimensionality_reduction/`):
  - `curse_of_dimensionality_distance_concentration.png`
  - `shape_transformations_comparison.png`
  - `feature_space_2d_comparison.png`
  - `members_1_to_6_synthesis_comparison.png`
  - `shape_transformations_summary.csv`, `cross_method_performance_comparison.csv`, `members_1_to_6_synthesis_table.csv`
- **Report:** [`reports/MEMBER_7_IMPLEMENTATION_REPORT.md`](reports/MEMBER_7_IMPLEMENTATION_REPORT.md)
- **Execution:** Run `notebook/member7_dimensionality_reduction.ipynb` with the project Python / `ml_env` kernel from either the project root or `Members/member 7/notebook/`.
