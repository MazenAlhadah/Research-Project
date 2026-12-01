# Cross-Validation Preprocessing Leakage Fix Report

**Project:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization*  
**Date:** 2026-12-01  
**Environment:** Conda `ml_env` (`Python 3.10.20`, `scikit-learn 1.7.2`)

---

## 1. Affected Notebooks and Cells

1. [`Members/member 2/notebook/Wrapper_Methods.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Members/member%202/notebook/Wrapper_Methods.ipynb) — **Cell 2** (imports), **Cell 10** (`full_cv_scores`, `selected_cv_scores`).
2. [`Members/member 3/notebook/member3_mypart3.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Members/member%203/notebook/member3_mypart3.ipynb) — **Cell 2** (imports), **Cell 20** (`full_cv_scores`, `selected_cv_scores`), **Cell 26** (`cv_f1_mask`).
3. [`Members/member 5/notebook/member5_.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Members/member%205/notebook/member5_.ipynb) — **Cell 3** (imports), **Cell 9** (`base_cv_f1`, `lda_cv_f1`).

---

## 2. Previous vs. Corrected Implementation

### Previous Implementation (Pre-CV Fit on Full `X_train`)
All three notebooks fitted `preprocessor` (`ColumnTransformer` with `StandardScaler` + `OneHotEncoder`) once on the entire `X_train` (`76,916` rows) to produce `X_train_encoded`, and then passed `X_train_encoded` into `cross_val_score(..., cv=StratifiedKFold(5))`. Consequently, each CV validation fold used scaling means/variances influenced by the other folds.

### Corrected Implementation (`sklearn.pipeline.Pipeline` on Raw `X_train`)
Every `cross_val_score` evaluation now receives **raw, unprocessed `X_train`** and wraps `clone(preprocessor)` inside an `sklearn.pipeline.Pipeline`:

- **Wrapper & Merged Notebooks (`Wrapper_Methods.ipynb` Cell 10, `member3_mypart3.ipynb` Cell 20):**
  - `full_pipeline = Pipeline([('preprocessor', clone(preprocessor)), ('clf', make_model())])`
  - `selected_pipeline = Pipeline([('preprocessor', clone(preprocessor)), ('select', FunctionTransformer(lambda X: X[:, selector.support_])), ('clf', make_model())])`
  - Evaluated via `cross_val_score(..., X_train, y_train, cv=cv, scoring='f1', n_jobs=-1)`.
- **Cross-Method Mask Comparison (`member3_mypart3.ipynb` Cell 26):**
  - `cv_f1_mask(mask)` wraps `Pipeline([('preprocessor', clone(preprocessor)), ('select', FunctionTransformer(lambda X, m=mask: X[:, m])), ('clf', make_model())])` and calls `cross_val_score(pipe, X_train, y_train, ...)`.
- **Member 5 LDA Notebook (`member5_.ipynb` Cell 9):**
  - `base_pipeline = Pipeline([('preprocessor', clone(preprocessor)), ('clf', make_model())])`
  - `lda_pipeline = Pipeline([('preprocessor', clone(preprocessor)), ('lda', LinearDiscriminantAnalysis(n_components=1)), ('clf', make_model())])`
  - Both evaluated via `cross_val_score(..., X_train, y_train, cv=cv, scoring='f1', n_jobs=-1)`.

Standalone `X_train_encoded`, `X_test_encoded`, `X_train_lda`, and `X_test_lda` (fitted on `X_train` only, never `X_test`) were preserved for the ranking tables, visualizations, and single held-out test evaluations.

---

## 3. CV Results Before vs. After

| Notebook | Evaluation | Mean CV F1 (Before) | Mean CV F1 (After `Pipeline`) | Std CV F1 (Before -> After) | Held-Out Test F1 (Unchanged) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Wrapper_Methods.ipynb` | All encoded features (`15`) | `0.729811` | **`0.729873`** | `0.011169` -> `0.011135` | `0.7362` |
| `Wrapper_Methods.ipynb` | RFECV selected (`15`) | `0.729811` | **`0.729873`** | `0.011169` -> `0.011135` | `0.7362` |
| `member3_mypart3.ipynb` | All encoded / RFECV (`15`) | `0.729811` | **`0.729873`** | `0.011169` -> `0.011135` | `0.7362` |
| `member3_mypart3.ipynb` | Chi-Square top-4 (`11` cols) | `0.071586` | **`0.071586`** | — | — |
| `member3_mypart3.ipynb` | ANOVA / MI top-4 (`4` cols) | `0.722013` | **`0.722013`** | — | — |
| `member5_.ipynb` | Baseline (`15` features) | `0.7298` | **`0.7299`** | `0.0112` -> `0.0111` | `0.7362` |
| `member5_.ipynb` | LDA (`LD1`, `1` comp) | `0.7001` | **`0.7001`** | `0.0128` -> `0.0128` | `0.7000` |

*Observation:* Because `X_train` is large (`76,916` rows, `~61,533` per training fold), fold-wise scaling statistics are very stable, so Mean CV F1 shifted only slightly (`+0.000062` on the 15-feature Logistic Regression baseline).

---

## 4. Per-Fold Independence & Test-Set Isolation Confirmation

- **Per-Fold Independence:** Using `clone(preprocessor)` inside `sklearn.pipeline.Pipeline` and passing raw `X_train` to `cross_val_score` guarantees `StandardScaler` and `OneHotEncoder` are `.fit()` independently on each training fold's `4/5` slice and `.transform()`-ed on that fold's `1/5` validation slice.
- **Test-Set Isolation:** `X_test` and `y_test` are never passed to `cross_val_score`, `RFECV`, `preprocessor.fit()`, or `lda.fit()`; the held-out test set is evaluated once at the end.
- **Valid JSON:** All three updated notebooks executed cleanly (`9.61s`, `12.60s`, `7.53s`) and saved valid `.ipynb` JSON.

---

## 5. Unresolved / Remaining Issues

1. **`RFECV` Internal CV (`Wrapper_Methods.ipynb` Cell 8, `member3_mypart3.ipynb` Cell 18):** `sklearn.feature_selection.RFECV` validates `X` via `check_X_y` *before* calling `estimator.fit`, so passing raw `X_train` (containing string `object` columns `gender`, `smoking_history`) raises `ValueError: could not convert string to float`. Consequently, `RFECV` itself still operates on `X_train_encoded` (ranking all 15 encoded features, and retaining all 15). All downstream `cross_val_score` evaluations are leak-free via `Pipeline`.
2. **Member 3 Scope:** `member3_mypart3.ipynb` still contains Filter + RFECV rather than Embedded Methods (Lasso, Ridge, Tree Importance).
