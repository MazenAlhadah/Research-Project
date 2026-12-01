# Member 4 — Principal Component Analysis (PCA)

- **Responsibility:** Unsupervised linear feature extraction, manual covariance eigendecomposition (`scipy.linalg.eigh`) verification against `sklearn.decomposition.PCA`, 95% variance component selection (`12/15` PCs = `96.19%`), loadings heatmap, and 2D PCA projection (`5,000` training samples).
- **Main Notebook:** `notebook/member4_pca.ipynb` (renamed from `member4_pca (1).ipynb`).
- **Input Data:** `data/raw/diabetes_prediction_dataset.csv` (resolved via `PROJECT_ROOT`).
- **Generated Outputs:** Saved under `results/dimensionality_reduction/` (`pca_explained_variance.csv`, `pca_explained_variance.png`, `pca_loadings.png`, `pca_2d_projection.png`).
- **Execution:** Run `notebook/member4_pca.ipynb` with the `ml_env` kernel.
