# Member 1 — Filter Methods

- **Responsibility:** Univariate and information-theoretic feature ranking (Chi-Square for categoricals, ANOVA F-test for numerics, Mutual Information for mixed features) plus exploratory variance/correlation analysis.
- **Main Notebook:** `notebook/Filter_Methods.ipynb`
- **Input Data:** `data/raw/diabetes_prediction_dataset.csv` (resolved via `PROJECT_ROOT`).
- **Generated Outputs:** Saved under `results/feature_selection/` (`feature_rankings.csv`, `selected_features.csv`, `chi_square.png`, `anova.png`, `mutual_information.png`, `variance.png`, `correlation_heatmap.png`, `target_distribution.png`, `numerical_distributions.png`).
- **Execution:** Run `notebook/Filter_Methods.ipynb` with the `ml_env` kernel from either the project root or `Members/member 1/notebook/`.
