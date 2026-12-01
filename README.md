# The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization

## 1. Project Description
This university Machine Learning research project investigates how data cleaning, categorical encoding, feature scaling, class imbalance, feature selection, and dimensionality reduction affect feature-space geometry, local/global neighborhood structure, and downstream classification generalization on an imbalanced clinical dataset.

## 2. Research Objectives
1. Establish a leakage-free preprocessing protocol (deduplication before splitting, stratified 80/20 split, fit-on-train-only transformations).
2. Compare univariate **Filter** methods (Chi-Square, ANOVA F-test, Mutual Information) and model-based **Wrapper** selection (`RFECV`) against baseline models.
3. Compare **Global Linear** feature extraction (**PCA** unsupervised variance, **LDA** supervised discriminant) against **Nonlinear Local Manifold** methods (**t-SNE**, **Modified LLE**).
4. Evaluate local neighborhood preservation (`trustworthiness`) alongside downstream `LogisticRegression` F1 generalization.

## 3. Dataset Description & Location
- **Raw Dataset:** [`data/raw/diabetes_prediction_dataset.csv`](data/raw/diabetes_prediction_dataset.csv)
- **Raw Shape:** `100,000` rows × `9` columns (`0` NaNs, `3,854` exact duplicates).
- **Cleaned Shape:** `96,146` rows (`76,916` training / `19,230` test via stratified 80/20 split, `random_state=42`).
- **Target (`diabetes`):** Binary (`0` = No Diabetes `91.18%`, `1` = Diabetes `8.82%`).
- **Shared Processed Artifacts:** [`data/processed/member6/`](data/processed/member6/) (see [`data/README.md`](data/README.md)).

## 4. Member Responsibilities
| Member | Assigned Focus | Canonical Notebook / Status |
| :---: | :--- | :--- |
| **Member 1** | Filter Methods (Chi2, ANOVA, MI) | [`Members/member 1/notebook/Filter_Methods.ipynb`](Members/member%201/notebook/Filter_Methods.ipynb) — Executed |
| **Member 2** | Wrapper Methods (`RFECV`) | [`Members/member 2/notebook/Wrapper_Methods.ipynb`](Members/member%202/notebook/Wrapper_Methods.ipynb) — Executed |
| **Member 3** | Embedded Methods *(currently holds merged Filter+RFECV)* | [`Members/member 3/notebook/member3_mypart3.ipynb`](Members/member%203/notebook/member3_mypart3.ipynb) — Renamed from `.py`; Embedded Methods pending |
| **Member 4** | PCA (Unsupervised Linear) | [`Members/member 4/notebook/member4_pca.ipynb`](Members/member%204/notebook/member4_pca.ipynb) — Executed |
| **Member 5** | LDA (Supervised Linear) | [`Members/member 5/notebook/member5_.ipynb`](Members/member%205/notebook/member5_.ipynb) — Executed |
| **Member 6** | **t-SNE & Local/Global Methods (`TSNE`, `LLE`)** | [`Members/member 6/notebook/member6_tsne_local_global.ipynb`](Members/member%206/notebook/member6_tsne_local_global.ipynb) — Executed |
| **Member 7** | Feature Selection / Extraction / DR Synthesis | Pending (`Members/member 7/`) |
| **Member 8** | Scaling, Imbalanced Data (`SMOTE`), and `SVM` | Pending (`Members/member 8/`) |

## 5. Project Directory Structure
```text
Research-Project/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/diabetes_prediction_dataset.csv
│   ├── processed/member6/          # Shared leakage-free train/test numpy & joblib artifacts
│   └── README.md
├── Members/
│   ├── member 1/ ... member 6/     # Per-member notebooks, visualizations, reports, READMEs
│   ├── member 7/, member 8/        # Placeholders for pending members
├── results/
│   ├── feature_selection/          # Filter CSVs & plots
│   └── dimensionality_reduction/   # PCA & LDA CSVs & plots
├── docs/                           # Project overview, methodology, execution order, audit/cleanup reports
└── paper/                          # Research briefing presentation (.pptx)
```

## 6. Environment Setup
Use the verified Conda environment `ml_env` (Python `3.10.20`):
```bash
conda activate ml_env
pip install -r requirements.txt  # if setting up a fresh environment
```
*(Note: System Python `3.14` lacks `seaborn`; always run notebooks with `ml_env`.)*

## 7. Recommended Notebook Execution Order
See [`docs/execution_order.md`](docs/execution_order.md) for full details:
1. `Members/member 1/notebook/Filter_Methods.ipynb`
2. `Members/member 2/notebook/Wrapper_Methods.ipynb`
3. `Members/member 4/notebook/member4_pca.ipynb`
4. `Members/member 5/notebook/member5_.ipynb`
5. `Members/member 6/notebook/member6_tsne_local_global.ipynb`

All notebooks use `pathlib.Path` project-root discovery, so they run cleanly from either the project root or their own `notebook/` directory.

## 8. Shared Preprocessing Methodology
1. Remove `3,854` exact duplicates (`drop_duplicates()`) and drop missing targets (`96,146` rows).
2. Stratified 80/20 `train_test_split(..., stratify=y, random_state=42)` -> `76,916` train / `19,230` test.
3. Fit `ColumnTransformer` on **`X_train` only**: `StandardScaler` on 6 numeric/binary features (`age`, `hypertension`, `heart_disease`, `bmi`, `HbA1c_level`, `blood_glucose_level`) + `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` on `gender` and `smoking_history` -> **15 aligned features**.

## 9. Where to Find Generated Results
- **Feature Selection CSVs & Plots:** [`results/feature_selection/`](results/feature_selection/)
- **PCA & LDA CSVs & Plots:** [`results/dimensionality_reduction/`](results/dimensionality_reduction/)
- **Member 6 t-SNE, LLE, Trustworthiness & Overlay Plots:** [`Members/member 6/visualizations/`](Members/member%206/visualizations/)
- **Member 6 Implementation Report:** [`Members/member 6/reports/MEMBER_6_IMPLEMENTATION_REPORT.md`](Members/member%206/reports/MEMBER_6_IMPLEMENTATION_REPORT.md)
- **Full Technical Audit:** [`PROJECT_TECHNICAL_AUDIT.md`](PROJECT_TECHNICAL_AUDIT.md)

## 10. How to Execute Member 6
Ensure `data/processed/member6/` exists, activate `ml_env`, and run [`Members/member 6/notebook/member6_tsne_local_global.ipynb`](Members/member%206/notebook/member6_tsne_local_global.ipynb) (`Run All`). It loads pre-split training arrays directly from `data/processed/member6/` without touching `X_test` or reloading raw CSVs.

## 11. Known Limitations & Unresolved Issues
- **Member 3 Scope:** `member3_mypart3.ipynb` (originally misnamed `member3 mypart3.py`) merges Filter + RFECV; Lasso/Ridge/Tree Embedded Methods are not yet implemented.
- **Member 4 vs. Member 5 Scaling:** `member4_pca.ipynb` scales all 15 columns (including one-hot dummies), whereas Members 2/3/5 and `data/processed/member6/` scale only the 6 numeric/binary columns.
- **Pending Members:** Members 7 (cross-paradigm synthesis) and 8 (`MinMaxScaler`, `SMOTE`, `SVC` experiments `E1`–`E7`) are not yet implemented.
