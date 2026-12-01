# Member 8 — Feature Scaling, Imbalanced Data Handling, and Support Vector Machines (SVM)

- **Responsibility:** Controlled zero-leakage evaluation (`imblearn.pipeline.Pipeline`) of Feature Scaling (`None` vs. `StandardScaler` vs. `MinMaxScaler`), Class Imbalance handling (`None` vs. `SMOTE` vs. `class_weight='balanced'`), and SVM Kernels (`LinearSVC`, `SVC` Linear / Polynomial / RBF) aligned with `paper/ML_Research_Project_Presentation.pptx` (`E1`–`E7` + Kernel/Scaling Ablation).
- **Main Notebook:** [`notebook/member8_scaling_imbalance_svm.ipynb`](notebook/member8_scaling_imbalance_svm.ipynb)
- **Input Data:** `data/raw/diabetes_prediction_dataset.csv` (or `data/processed/member6/cleaned_dataset.csv`, verified against `data/processed/member6/` arrays).
- **Generated Outputs:** Saved under `outputs/` (and shared evaluation tables/charts in `results/model_evaluation/`):
  - `class_distribution_smote_train.png`
  - `svm_experiments_metrics_comparison.png`
  - `confusion_matrices_grid.png`
  - `roc_pr_curves_comparison.png`
  - `svm_2d_decision_boundary.png`
  - `svm_cv_results.csv`, `svm_test_results.csv`
- **Report:** [`reports/MEMBER_8_IMPLEMENTATION_REPORT.md`](reports/MEMBER_8_IMPLEMENTATION_REPORT.md)
- **Execution:** Run `notebook/member8_scaling_imbalance_svm.ipynb` with the project Python / `ml_env` kernel (requires `imbalanced-learn`).
