# Nested Cross-Validation Results for RFECV Feature Selection

**Project:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization*  
**Date:** 2026-12-01  
**Environment:** Conda `ml_env` (`Python 3.10.20`, `scikit-learn 1.7.2`)  
**Notebooks Updated & Executed:**
- [`Members/member 2/notebook/Wrapper_Methods.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Members/member%202/notebook/Wrapper_Methods.ipynb) (`36.61s` total; `27.67s` Nested CV)
- [`Members/member 3/notebook/member3_mypart3.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Members/member%203/notebook/member3_mypart3.ipynb) (`39.32s` total; `27.42s` Nested CV)

---

## 1. Methodology & Implementation Details

1. **Input Data:** Raw `X_train` (`76,916 × 8` unprocessed DataFrame) and `y_train` (`76,916`). Held-out `X_test` (`19,230`) and `y_test` remain completely untouched throughout nested CV.
2. **Outer Loop:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` partitions raw `X_train` into `X_out_tr` (`~61,533` rows) and untouched `X_out_val` (`~15,383` rows).
3. **Inner Loop:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` partitions `X_out_tr` into `X_in_tr` (`~49,226` rows) and `X_in_val` (`~12,307` rows).
4. **Strict Per-Fold Isolation:**
   - Inside every inner fold, `clone(preprocessor)` (`StandardScaler` on 6 numeric/binary features + `OneHotEncoder(handle_unknown='ignore')` on 2 nominal features) is fitted **only** on `X_in_tr` and applied to `X_in_val`.
   - `RFE(estimator=LogisticRegression(max_iter=2000, solver='liblinear', random_state=42), n_features_to_select=1, step=1)` is fitted **only** on `X_in_tr_enc` to rank features `1..d_in`.
   - Each candidate subset size `k = 1..d_in` is trained on `X_in_tr_enc[:, ranks <= k]` and scored on `X_in_val_enc[:, ranks <= k]` using F1.
   - Optimal `k*` maximizes mean inner CV F1 (tie-break: smallest `k` for parsimony).
5. **Outer Refit & Evaluation:** On `X_out_tr`, a fresh `clone(preprocessor)`, `RFE(n_features_to_select=k*)`, and `LogisticRegression` are fitted and evaluated **once** on `X_out_val`.

---

## 2. Measured Outer-Fold Results (Identical Across Both Notebooks)

| Outer Fold | Inner Best `k*` | Best Mean Inner CV F1 | Outer Val F1 | Selected Features |
| :---: | :---: | :---: | :---: | :--- |
| 1 | `15` | `0.732626` | `0.713546` | All `15` features |
| 2 | `15` | `0.728871` | `0.729220` | All `15` features |
| 3 | `15` | `0.730610` | `0.723916` | All `15` features |
| 4 | `15` | `0.725132` | `0.746555` | All `15` features |
| 5 | `15` | `0.727253` | `0.736129` | All `15` features |

- **Aggregated Nested CV Outer F1:** **Mean = `0.729873`**, **Std = `0.011135`**
- **Feature-Count Stability:** **`k* = 15` selected in 5 / 5 outer folds (100% stability)**.

---

## 3. Comparison with Exploratory RFECV Results

| Evaluation Method | Mean CV F1 | Std CV F1 | Held-Out Test F1 | Scientific Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Exploratory `RFECV` + `Pipeline` CV** *(pre-selected `15` features)* | `0.729873` | `0.011135` | `0.7362` | Valid as **exploratory** feature ranking on `X_train`; `RFECV` itself ran on `X_train_encoded`. |
| **Unbiased 5×5 Nested CV** *(per-fold preprocessing & RFE)* | **`0.729873`** | **`0.011135`** | *(untouched)* | **Unbiased** estimate of `Preprocessing -> RFE -> LogisticRegression`. |

**Why They Match:** Because inner CV independently selected `k* = 15` (all encoded features) in every single outer fold, the outer-fold models coincide with the 15-feature `Pipeline`, confirming that retaining all 15 features is genuinely optimal for `LogisticRegression` F1 here and not an artifact of preprocessing or selection leakage.

---

## 4. Runtime & Limitations

- **Runtime:** `27.67s` (`Wrapper_Methods.ipynb`) and `27.42s` (`member3_mypart3.ipynb`) for the 5×5 nested CV block (`380` fast `liblinear` fits).
- **Limitations:**
  - `RFECV` (with `LogisticRegression` linear coefficients) only evaluates linear importance; nonlinear feature interactions are not captured without nonlinear estimators (e.g., tree ensembles or RBF SVM).
  - Running the nested CV in both `Wrapper_Methods.ipynb` and `member3_mypart3.ipynb` keeps each notebook self-contained, at a modest `~27.5s` cost per notebook.
