# Member 6 — t-SNE and Local/Global Manifold Methods

- **Responsibility:** Nonlinear local manifold visualization (`TSNE` across `perplexity = [5, 15, 30, 50, 100]`, `Modified LLE` across `n_neighbors = [10, 15, 30, 50]`), `trustworthiness(k=15)` evaluation, clinical feature overlays, and comparison against PCA (Member 4) and LDA (Member 5).
- **Main Notebook:** `notebook/member6_tsne_local_global.ipynb`
- **Input Data:** Loads preprocessed training data exclusively from `data/processed/member6/` (never touches `X_test` or raw CSV).
- **Generated Outputs:** 14 PNG plots in `visualizations/` and implementation report at `reports/MEMBER_6_IMPLEMENTATION_REPORT.md`.
- **Execution:** Run `notebook/member6_tsne_local_global.ipynb` with the `ml_env` kernel.
