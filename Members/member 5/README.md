# Member 5 — Linear Discriminant Analysis (LDA)

- **Responsibility:** Supervised linear dimensionality reduction maximizing Fisher's criterion, manual computation of $S_W$ and $S_B$ scatter matrices, `LD1` extraction (`1` component for binary `diabetes`), 1D density projection, and aligned `LogisticRegression` 5-fold CV / Test F1 evaluation (`Mean CV F1 = 0.7001`, `Test F1 = 0.7000`).
- **Main Notebook:** `notebook/member5_.ipynb` (canonical executed version; unexecuted duplicate was removed).
- **Input Data:** `data/raw/diabetes_prediction_dataset.csv` (resolved via `PROJECT_ROOT`).
- **Generated Outputs:** Saved under `results/dimensionality_reduction/lda_1d_projection.png`.
- **Execution:** Run `notebook/member5_.ipynb` with the `ml_env` kernel.
