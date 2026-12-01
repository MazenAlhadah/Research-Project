# Shared Preprocessing Methodology

## Canonical Pipeline (Aligned Across Members 2, 3, 5, and 6)
1. **Deduplication:** `df = df_raw.drop_duplicates().dropna(subset=['diabetes']).copy()` (`100,000 -> 96,146` rows; `3,854` exact duplicates removed to prevent identical records spanning train and test) from `data/raw/diabetes_prediction_dataset.csv`.
2. **Stratified Split:** `train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)` (`76,916` train / `19,230` test).
3. **Encoding & Scaling (`ColumnTransformer` fitted on `X_train` only):**
   - **Numeric/Binary (`6` cols):** `age`, `hypertension`, `heart_disease`, `bmi`, `HbA1c_level`, `blood_glucose_level` -> `StandardScaler()`.
   - **Nominal (`2` cols):** `gender`, `smoking_history` -> `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` (without `drop='first'`), yielding `9` indicator columns and `15` total features.

## Documented Methodological Divergence
- **Member 4 (`member4_pca.ipynb`):** Applies `pd.get_dummies` first and then `StandardScaler()` to **all 15 columns** (including the 9 one-hot dummies). This inflates rare category variance, causing `PC1` and `PC2` (`27.63%` variance) to be dominated by `gender` and `smoking_history`.
- **Member 6 (`member6_tsne_local_global.ipynb`):** Reuses Member 5's canonical `ColumnTransformer` saved in `data/processed/member6/` and operates exclusively on a stratified `5,000`-row training sample (`X_test` remains sealed).
