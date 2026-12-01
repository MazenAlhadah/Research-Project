# Member 2 — Wrapper Methods

- **Responsibility:** Model-dependent feature subset selection (`RFECV` with `LogisticRegression(max_iter=2000, solver='liblinear', random_state=42)` and 5-fold Stratified CV F1-score). Forward Selection and Backward Elimination are covered conceptually in Markdown.
- **Main Notebook:** `notebook/Wrapper_Methods.ipynb`
- **Input Data:** `data/raw/diabetes_prediction_dataset.csv` (resolved via `PROJECT_ROOT`).
- **Generated Outputs:** Inline CV/Test F1 tables (`Mean CV F1 = 0.7298`, `Test F1 = 0.7362`, all 15 encoded features selected) and RFE feature ranking bar plot.
- **Execution:** Run `notebook/Wrapper_Methods.ipynb` with the `ml_env` kernel.
