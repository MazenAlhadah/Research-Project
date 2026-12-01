# Member 6 — Implementation Report: t-SNE and Local/Global Manifold Methods

**Project:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization*  
**Notebook:** [`Members/member 6/member6_tsne_local_global.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Members/member%206/member6_tsne_local_global.ipynb)  
**Environment:** Conda `ml_env` (Python `3.10.20`, `scikit-learn 1.7.2`, `numpy 2.2.6`, `pandas 2.3.3`, `matplotlib 3.10.9`, `seaborn 0.13.2`, `joblib 1.5.3`)  
**Execution Date:** 2026-12-01  

---

## 1. Previous-Member Execution Summary

All unique previous-member implementations were verified and executed in dependency order using the `ml_env` kernel against `DATA/diabetes_prediction_dataset.csv`:

| Order | File | Member / Method | Execution Status | Runtime | Key Verified Outputs & Artifacts |
| :---: | :--- | :--- | :---: | :---: | :--- |
| 1 | [`Filter_Methods.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Filter_Methods.ipynb) | Member 1 (Chi2, ANOVA, MI) | **Success** | 5.52s | Raw `100,000 × 9` -> `96,146` clean (`76,916` train / `19,230` test); Chi2 top: `hypertension` (`2810.28`); ANOVA top: `blood_glucose_level` (`16762.24`); MI top: `HbA1c_level` (`0.1336`). Generated `feature_rankings.csv`, `selected_features.csv`, and 7 PNGs in `visualizations/`. |
| 2 | [`Wrapper_Methods.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Wrapper_Methods.ipynb) | Member 2 / Wrapper (`RFECV`) | **Success** | 8.33s | `RFECV` (`LogisticRegression`, 5-fold CV F1) retained all `15` encoded features; Mean CV F1 = `0.729811 ± 0.011169`; Held-out Test F1 = `0.7362` (`diabetes=1` precision `0.87`, recall `0.64`, F1 `0.74`). |
| 3 | `member3_mypart3_temp.ipynb` *(temp copy of [`member3 mypart3.py`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/member3%20mypart3.py))* | Merged Filter + RFECV | **Success** *(via temp `.ipynb` copy; original `.py` untouched)* | 11.28s | Reproduced Filter + RFECV (`Test F1 = 0.7362`). Section 9 top-4 CV F1 comparison: All 15 (`0.729811`), ANOVA top-4 (`0.722013`), MI top-4 (`0.722013`), Chi2 top-4 (`0.071586`). *(Note: contains no Embedded Methods.)* |
| 4 | [`member4_pca (1).ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/member4_pca%20(1).ipynb) | Member 4 (`PCA`) | **Success** | 2.92s | Standardized all `15` one-hot features; `12/15` PCs capture `96.19%` variance (`PC1=14.06%`, `PC2=13.56%`, `PC14=PC15=0.0000`). Manual `scipy.linalg.eigh` matches `sklearn` (`True`). Saved `pca_explained_variance.csv` and 3 PNGs in `visualizations/`. |
| 5 | [`member5_.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/member5_.ipynb) | Member 5 (`LDA`) | **Success** | 7.31s | Aligned 15-feature `ColumnTransformer`; `LD1` `explained_variance_ratio = 1.0000`; `LDA (LD1) + LogisticRegression` Mean CV F1 = `0.7001 ± 0.0128`, Held-out Test F1 = `0.7000` (vs `0.7362` baseline). Saved `visualizations/lda_1d_projection.png`. |

*(Note: [`Members/member 5/member5_.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Members/member%205/member5_.ipynb) is an identical duplicate of `member5_.ipynb` and was not executed redundantly.)*

---

## 2. Dataset Cleaning and Preprocessing Results

- **Raw Dataset (`DATA/diabetes_prediction_dataset.csv`):** `100,000` rows × `9` columns (`0` NaNs).
- **Deduplication (`drop_duplicates()` + `dropna(subset=['diabetes'])`):** Removed `3,854` exact duplicate rows -> **`96,146` cleaned rows**.
- **Stratified 80/20 Split (`random_state=42`):**
  - Training split: **`76,916` rows** (`70,130` class `0` [91.18%], `6,786` class `1` [8.82%]).
  - Test split (sealed, never used for fitting): **`19,230` rows** (`17,534` class `0` [91.18%], `1,696` class `1` [8.82%]).
- **Canonical Preprocessor Choice & Disagreement Documented:**
  - Members 2, 3, and 5 use `ColumnTransformer` with `StandardScaler` on the `6` numeric/binary columns (`age`, `hypertension`, `heart_disease`, `bmi`, `HbA1c_level`, `blood_glucose_level`) and `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` on `gender` and `smoking_history`, leaving the `9` one-hot indicators unscaled (`0`/`1`) -> **`15` encoded features**.
  - Member 4 (`member4_pca (1).ipynb`) used `pd.get_dummies` then `StandardScaler` on all `15` columns, which inflated categorical dummy variance.
  - **Chosen Convention:** Member 5's verified `ColumnTransformer` (`15` features) was preserved in `data/processed/member6/`, fitted strictly on `X_train` and applied via `.transform()` to `X_test`.

---

## 3. Processed Dataset Artifact Details (`data/processed/member6/`)

| Artifact | Format / Shape | Purpose |
| :--- | :--- | :--- |
| `X_train_processed.npy` | `float64`, `(76916, 15)` | Training features fitted & transformed on `X_train` only |
| `X_test_processed.npy` | `float64`, `(19230, 15)` | Held-out test features transformed with training preprocessor (sealed) |
| `y_train.npy` | `int64`, `(76916,)` | Training target labels |
| `y_test.npy` | `int64`, `(19230,)` | Test target labels |
| `feature_names.json` | JSON list (`15` names) | Exact Member 5 encoded feature ordering |
| `preprocessor.joblib` | Serialized `ColumnTransformer` | Fitted `StandardScaler` + `OneHotEncoder` (also used to recover unscaled clinical values via `inverse_transform`) |
| `metadata.json` | JSON | Row counts, duplicates removed, split sizes, class distributions, feature lists, seed (`42`), and methodology |
| `cleaned_dataset.csv` | CSV, `(96146, 9)` | Deduplicated dataset prior to split |

---

## 4. t-SNE Experiments and Actual Results

Executed on a reproducible stratified training subsample of **`N = 5,000`** (`4,559` class `0`, `441` class `1` = `8.82%`), using `n_components=2`, `init='pca'`, `learning_rate='auto'`, `max_iter=1000`, `metric='euclidean'`, `method='barnes_hut'`, `random_state=42`:

| Perplexity | Status | Runtime (s) | KL Divergence | `n_iter_` | Trustworthiness (`k=15`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `5` | Success | 6.386 | 0.9763 | 999 | 0.9923 |
| `15` | Success | 6.422 | 0.8890 | 999 | **0.9955** |
| `30` | Success | 7.390 | **0.8864** | 999 | 0.9954 |
| `50` | Success | 8.431 | 0.9036 | 999 | 0.9953 |
| `100` | Success | 12.215 | 0.9312 | 999 | 0.9939 |

- **Observed Visual Behavior:** `perplexity=5` fragments points into a diffuse circular cloud of tiny micro-clusters; `perplexity=15`–`50` form cohesive, well-defined islands with a concentrated diabetic (`1`) cluster in the center and upper edges of two right-hand islands.

---

## 5. LLE Experiments and Actual Results

Executed on the same `N = 5,000` sample with `LocallyLinearEmbedding(n_components=2, method='modified', random_state=42)`:

| `n_neighbors` | Status | Warnings | Runtime (s) | Reconstruction Error | Trustworthiness (`k=15`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `10` | Success | None | 5.310 | 0.000000 | 0.7094 |
| `15` | Success | None | 6.459 | 0.000575 | 0.7070 |
| `30` | Success | None | 10.935 | 0.010588 | 0.8074 |
| `50` | Success | None | 15.900 | 0.075822 | **0.8181** |

- **Observed Visual Behavior:** At `k=10` and `k=15`, Modified LLE collapses most points onto degenerate vertices/lines (`Trust ≈ 0.71`), likely due to discrete binary/one-hot feature ties creating flat local neighborhoods. At `k=30` and `k=50`, it spreads slightly into 3–4 corner clusters (`Trust = 0.8074`–`0.8181`), though still far more compressed than t-SNE.

---

## 6. Trustworthiness Comparison (`n_neighbors=15`, `N = 5,000`)

- **2D PCA Baseline (`X_sub`):** `0.7929` (`0.001s`)
- **Modified LLE (`k=10..50`):** `0.7070` (`k=15`) to `0.8181` (`k=50`)
- **t-SNE (`perplexity=5..100`):** `0.9923` (`p=5`) to **`0.9955`** (`p=15`, with `p=30` at `0.9954`)

t-SNE preserves 15D local neighborhoods dramatically better than both 2D PCA and Modified LLE.

---

## 7. PCA / LDA Comparison

| Method | Linear / Nonlinear | Supervision | Structure Preserved | Measured Result on Project Data |
| :--- | :---: | :---: | :--- | :--- |
| **PCA (Member 4)** | Linear | Unsupervised | Global maximum variance | Full train (all-15 scaled): `12/15` PCs = `96.19%` var (`PC1+PC2 = 27.63%`). On `X_sub` (M5 scaling): `PC1+PC2 = 39.2%` var, Trust `0.7929`. |
| **LDA (Member 5)** | Linear | Supervised | Global between/within-class scatter | `1` component (`LD1`), `explained_variance_ratio = 1.0000`; `LD1 + LogisticRegression` Mean CV F1 = `0.7001`, Test F1 = `0.7000`. |
| **Modified LLE (Member 6)** | Nonlinear | Unsupervised | Local affine patch geometry | Trust `0.7070`–`0.8181` on `N=5,000`; sensitive to discrete binary/one-hot ties at small `k`. |
| **t-SNE (Member 6)** | Nonlinear | Unsupervised | Local probabilistic neighborhoods | Trust `0.9923`–`0.9955` on `N=5,000`; clinical overlays confirm `HbA1c_level` & `blood_glucose_level` peaks align with diabetic pockets, while `age` forms smooth intra-cluster gradients. |

---

## 8. Generated Visualizations (`Members/member 6/visualizations/`)

All 14 PNG figures were generated and verified on disk:
- `tsne_perplexity_5.png`, `tsne_perplexity_15.png`, `tsne_perplexity_30.png`, `tsne_perplexity_50.png`, `tsne_perplexity_100.png`
- `tsne_perplexity_grid.png`
- `lle_neighbors_10.png`, `lle_neighbors_15.png`, `lle_neighbors_30.png`, `lle_neighbors_50.png`
- `lle_neighbors_grid.png`
- `trustworthiness_comparison.png`
- `clinical_feature_overlays.png`
- `pca_lda_lle_tsne_comparison.png`

---

## 9. Limitations and Unresolved Project Issues

1. **Non-parametric nature of t-SNE:** `sklearn.manifold.TSNE` provides no `.transform()` method and cannot be used inside a supervised test-set classification pipeline; visual cluster separation does not guarantee downstream predictive accuracy, and global inter-cluster distances/sizes should not be over-interpreted.
2. **Subsampling (`N = 5,000`):** Used for computational efficiency and visual clarity over `76,916` training points (stratified to preserve `8.82%` positive rate).
3. **Unresolved Upstream Project Gaps (Outside Member 6 Scope):** `member3 mypart3.py` remains a misnamed `.ipynb` JSON file with no Embedded Methods (Lasso/Ridge/Tree Importance), and Member 7 / Member 8 implementations remain absent.

---

## 10. Final Execution Status

- **Previous Members (1, 2, 3-temp, 4, 5):** **Executed and verified** in `ml_env`.
- **Shared Cleaned Dataset (`data/processed/member6/`):** **Generated and validated** (`8` artifacts, zero test leakage).
- **Member 6 Notebook (`Members/member 6/member6_tsne_local_global.ipynb`):** **Executed end-to-end (`93.31s`) with zero errors**, all tables populated from real runs, and all `14` visualizations saved.
