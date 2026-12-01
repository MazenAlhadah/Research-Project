# Scientific Review: RFECV Cross-Validation & Feature-Selection Leakage

**Project:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization*  
**Reviewed Notebooks:**
- [`Members/member 2/notebook/Wrapper_Methods.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Members/member%202/notebook/Wrapper_Methods.ipynb) (Cells 6, 8, 10, 12)
- [`Members/member 3/notebook/member3_mypart3.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Members/member%203/notebook/member3_mypart3.ipynb) (Cells 17, 18, 20, 22, 26)

**Status:** Review & Proposed Architecture Only (notebooks not modified; awaiting approval).

---

## 1. Current Implementation and Its Limitations

In both `Wrapper_Methods.ipynb` and `member3_mypart3.ipynb`:
1. **Pre-RFECV Full-`X_train` Preprocessing (`Cell 6` / `Cell 17`):** `preprocessor` (`ColumnTransformer` with `StandardScaler` on 6 numeric/binary features + `OneHotEncoder` on 2 nominal features) is fitted on the **entire** `X_train` (`76,916` rows) to create `X_train_encoded`.
2. **RFECV Selection (`Cell 8` / `Cell 18`):** `RFECV(estimator=LogisticRegression(...), cv=StratifiedKFold(5), scoring='f1')` is fitted on `X_train_encoded` (`selector.fit(X_train_encoded, y_train)`), retaining all `15` encoded features.
3. **Downstream Evaluation (`Cell 10` / `Cell 20` & `Cell 26`):** `cross_val_score` now uses `Pipeline([('preprocessor', clone(preprocessor)), ('select', FunctionTransformer(lambda X: X[:, selector.support_])), ('clf', ...)])` on raw `X_train` (and `X_test` is evaluated once in `Cell 12` / `Cell 22`).

### Limitations
Although the downstream `cross_val_score` calls now fit `preprocessor` inside each CV fold and `X_test` remains strictly sealed, **two distinct leakage paths remain** in the overall feature-selection evaluation.

---

## 2. Exact Leakage Paths

### Path A — Preprocessing Leakage Inside `RFECV`'s Internal CV
When `selector.fit(X_train_encoded, y_train)` runs, `RFECV` splits `X_train_encoded` into 5 internal folds. Because `X_train_encoded` was standardized and encoded using **all `76,916` rows of `X_train`**, each internal validation fold's features were transformed using `StandardScaler` means/variances (and `OneHotEncoder` categories) computed partly from that validation fold itself.

### Path B — Feature-Selection Leakage Between Selection and Downstream CV
In `Cell 10` / `Cell 20` (`selected_cv_scores`), `selector.support_` was **already learned using all `76,916` rows of `X_train`** (all 5 CV folds) before `cross_val_score` evaluates the selected subset on those same 5 folds. Even though `selector` happened to select all `15` features here (`Mean CV F1 = 0.729873`), in general:
- Evaluating a pre-selected `selector.support_` on the same data used to select it produces an **optimistically biased** CV estimate of the selection procedure (Ambroise & McLachlan, 2002; Cawley & Talbot, 2010).
- It does not measure the variance/stability of `RFECV` across different training folds.

---

## 3. Can Current RFECV Results Remain in the Research Report?

**Yes — with explicit qualification:**
- **Valid as:** *Exploratory feature-ranking / feature-selection results* on `X_train` (showing that `RFECV` with `LogisticRegression` assigns rank `1` to all `15` encoded features, achieving `Test F1 = 0.7362` on the sealed `X_test`).
- **Not valid as:** An *unbiased cross-validated generalization estimate* of the complete `Preprocessing -> RFECV -> Classifier` pipeline. For that claim, **nested cross-validation** is required.

---

## 4. Why `Pipeline` Outside `RFECV` Is Not Enough (and `sklearn` Compatibility)

1. **Why `RFECV` Cannot Wrap `Pipeline` Directly in `sklearn 1.7.2`:**
   `RFECV.fit(X, y)` calls `validate_data(self, X, y)` *before* delegating to `estimator.fit()`. Passing a raw `pandas.DataFrame` containing `object` string columns (`gender`, `smoking_history`) to `RFECV(Pipeline([('preprocessor', ...), ('clf', ...)]))` fails immediately with `ValueError: could not convert string to float`.
2. **Why `Pipeline([('preprocessor', clone(preprocessor)), ('rfecv', RFECV(...))])` Still Leaks Inner Folds:**
   Placing `preprocessor` before `RFECV` inside an outer `cross_val_score(..., X_train, y_train, cv=outer_cv)` isolates the **outer validation fold** from both `preprocessor` and `RFECV` (giving an unbiased outer CV score for the outer fold). **However**, inside `RFECV.fit(X_outer_train_encoded, y_outer_train)`, `RFECV`'s **inner** 5-fold CV still sees `X_outer_train_encoded` scaled on all of `X_outer_train`.

---

## 5. Recommended Nested Cross-Validation Architecture

To eliminate **both** outer-fold and inner-fold leakage while preserving `X_test` untouched:

```text
X_train (76,916 raw rows)  [X_test (19,230) stays SEALED]
 │
 └── Outer CV: StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
      ├── Outer Train (4/5 = ~61,533 raw rows)
      │    │
      │    ├── Inner CV: StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
      │    │    ├── Inner Train (4/5 of Outer Train = ~49,226 raw rows)
      │    │    │    ├── Fit clone(preprocessor) on Inner Train ONLY
      │    │    │    ├── Transform Inner Train & Inner Val
      │    │    │    └── Fit RFE ranking on Inner Train_enc; score k = 1..15 on Inner Val_enc
      │    │    └── Select k* maximizing mean Inner Val F1
      │    │
      │    └── Refit clone(preprocessor) + RFE(n_features_to_select=k*) + LogisticRegression on Outer Train
      │
      └── Outer Val (1/5 = ~15,383 raw rows)
           └── Transform with Outer Train preprocessor & mask -> compute unbiased Outer Fold F1
```

### Key Properties of This Design
1. **Zero Outer-Fold Leakage:** Outer validation folds never influence `StandardScaler`, `OneHotEncoder`, `k*`, RFE feature masks, or `LogisticRegression` weights.
2. **Zero Inner-Fold Leakage:** Inner validation folds never influence `StandardScaler` or `OneHotEncoder` during `k*` selection.
3. **Diagnostic Stability Output:** Recording `k*` and selected features across all 5 outer folds directly quantifies feature-selection stability.
4. **Test-Set Preservation:** `X_test` is never touched during nested CV; the exploratory full-`X_train` `RFECV` + `X_test` evaluation (`0.7362`) remains preserved separately for comparison.

---

## 6. Expected Computational Cost

- **Outer folds:** `5`
- **Inner folds per outer fold:** `5` (`25` total inner train/val splits)
- **Feature counts per inner fold:** Fitting `RFE(LogisticRegression(max_iter=2000, solver='liblinear'), step=1, n_features_to_select=1)` once per inner fold yields the full elimination path `k = 1..15` (`15` `LogisticRegression` fits per inner fold, `375` fits across `25` inner folds, plus `5` outer refits = `380` fast `liblinear` fits on `15` features).
- **Estimated Runtime in `ml_env`:** Based on observed `Wrapper_Methods.ipynb` runtime (`~8.9s` for 75 `LogisticRegression` fits), full leak-free nested CV is expected to run in roughly **`~35–55 seconds`** (and can be parallelized across outer/inner folds).

---

## 7. Approved Pseudocode & Implementation Design

```text
INPUT: Raw X_train (76,916 x 8), y_train (76,916), unfitted preprocessor_template,
       outer_cv = StratifiedKFold(5, shuffle=True, random_state=42),
       inner_cv = StratifiedKFold(5, shuffle=True, random_state=42)
NOTE:  X_test and y_test are NEVER accessed inside this procedure.

outer_scores = []
outer_details = []

FOR outer_fold, (tr_out_idx, val_out_idx) IN enumerate(outer_cv.split(X_train, y_train), 1):
    X_out_tr, y_out_tr   = X_train.iloc[tr_out_idx], y_train.iloc[tr_out_idx]
    X_out_val, y_out_val = X_train.iloc[val_out_idx], y_train.iloc[val_out_idx]

    inner_scores_by_k = defaultdict(list)

    # Inner CV: selects optimal feature count k* using ONLY X_out_tr
    FOR inner_fold, (tr_in_idx, val_in_idx) IN enumerate(inner_cv.split(X_out_tr, y_out_tr), 1):
        X_in_tr, y_in_tr   = X_out_tr.iloc[tr_in_idx], y_out_tr.iloc[tr_in_idx]
        X_in_val, y_in_val = X_out_tr.iloc[val_in_idx], y_out_tr.iloc[val_in_idx]

        # 1. Fit preprocessing strictly on inner training fold
        prep_in = clone(preprocessor_template)
        X_in_tr_enc  = prep_in.fit_transform(X_in_tr)
        X_in_val_enc = prep_in.transform(X_in_val)
        d_in = X_in_tr_enc.shape[1]

        # 2. Fit RFE ranking down to 1 feature strictly on inner training fold
        rfe_in = RFE(estimator=make_model(), n_features_to_select=1, step=1)
        rfe_in.fit(X_in_tr_enc, y_in_tr)
        ranks = rfe_in.ranking_  # 1 = most important, d_in = least important

        # 3. Evaluate nested subsets k = 1..d_in on untouched inner validation fold
        FOR k IN 1 .. d_in:
            mask_k = (ranks <= k)
            clf_k = make_model().fit(X_in_tr_enc[:, mask_k], y_in_tr)
            preds_k = clf_k.predict(X_in_val_enc[:, mask_k])
            inner_scores_by_k[k].append(f1_score(y_in_val, preds_k))

    # Select k* maximizing mean inner CV F1 (tie-break: smallest k for parsimony)
    mean_inner_f1 = {k: mean(scores) for k, scores in inner_scores_by_k.items() if len(scores) == 5}
    k_star = min(k for k, v in mean_inner_f1.items() if v == max(mean_inner_f1.values()))

    # Refit preprocessing + RFE(k*) + classifier on complete outer training fold
    prep_out = clone(preprocessor_template)
    X_out_tr_enc  = prep_out.fit_transform(X_out_tr)
    X_out_val_enc = prep_out.transform(X_out_val)

    rfe_out = RFE(estimator=make_model(), n_features_to_select=k_star, step=1)
    rfe_out.fit(X_out_tr_enc, y_out_tr)

    clf_out = make_model().fit(X_out_tr_enc[:, rfe_out.support_], y_out_tr)
    val_preds = clf_out.predict(X_out_val_enc[:, rfe_out.support_])
    outer_f1 = f1_score(y_out_val, val_preds)

    outer_scores.append(outer_f1)
    outer_details.append({outer_fold, k_star, mean_inner_f1[k_star], outer_f1, selected_names})

REPORT mean(outer_scores), std(outer_scores), and per-fold k* / selected features.
```

### Design Verification Notes
- **Number of Features vs. Feature Subset:** Matching `RFECV`, the inner CV selects the **optimal number of features $k^*$** (via mean inner-fold F1 across $k = 1 \dots d_{\text{in}}$), and the outer training fold then fits `RFE(n_features_to_select=k*)` on `X_out_tr_enc` to determine the specific $k^*$ features for that outer fold.
- **Tie-Breaking:** If multiple $k$ values achieve the exact maximum mean inner CV F1, the **smallest $k$** is selected (parsimony preference, identical to `np.argmax` in `sklearn.feature_selection.RFECV`).
- **Strict Isolation:** Neither `X_in_val` nor `X_out_val` is ever passed to `preprocessor.fit()`, `RFE.fit()`, or `LogisticRegression.fit()`. `X_test` and `y_test` are never touched.

---

## 8. Implementation Status

- **Approved & Implemented:** Added as a dedicated **Nested Cross-Validation (Unbiased Evaluation)** section in both `Wrapper_Methods.ipynb` and `member3_mypart3.ipynb`, preserving all exploratory `RFECV` outputs and historical metrics. See [`docs/RFECV_NESTED_CV_RESULTS.md`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/docs/RFECV_NESTED_CV_RESULTS.md) for measured results.
