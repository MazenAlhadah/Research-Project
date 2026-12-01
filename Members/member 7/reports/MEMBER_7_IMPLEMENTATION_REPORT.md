# Member 7 — Implementation Report: Feature Selection, Feature Extraction, and Dimensionality Reduction Synthesis

**Project:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization*  
**Notebook:** [`Members/member 7/notebook/member7_dimensionality_reduction.ipynb`](../notebook/member7_dimensionality_reduction.ipynb)  
**Zero-Leakage Verification:** Stratified 80/20 split (`76,916` train / `19,230` test, `random_state=42`) verified bit-for-bit against `data/processed/member6/`. All transformations and `Pipeline` CV evaluations fit strictly on training data/folds only.

---

## 1. Matrix Shape Transformations ($n \times d \rightarrow n \times k$)

| Method | Paradigm | Train Shape | Test Shape | Retained / Constructed Axes |
| :--- | :--- | :---: | :---: | :--- |
| Raw Input | Baseline | `76,916 x 8` | `19,230 x 8` | `8` raw predictors (`6` num/bin + `2` string nominal) |
| Canonical Encoded | Baseline | `76,916 x 15` | `19,230 x 15` | `15` encoded cols (`6` scaled + `9` one-hot) |
| `SelectKBest` (ANOVA, `k=4`) | Filter Selection | `76,916 x 4` | `19,230 x 4` | `age`, `bmi`, `HbA1c_level`, `blood_glucose_level` |
| `SelectKBest` (MI, `k=4`) | Filter Selection | `76,916 x 4` | `19,230 x 4` | `age`, `bmi`, `HbA1c_level`, `blood_glucose_level` |
| `RFE` (`LogReg`, `k=4`) | Wrapper Selection | `76,916 x 4` | `19,230 x 4` | `HbA1c_level`, `blood_glucose_level`, `gender_Female`, `gender_Male` |
| `SelectFromModel` (L1, median) | Embedded Selection | `76,916 x 8` | `19,230 x 8` | `age`, `hypertension`, `heart_disease`, `bmi`, `HbA1c_level`, `blood_glucose_level`, `gender_Female`, `smoking_history_No Info` |
| `PCA` (`95%` var, M5 scaling) | Linear Extraction | `76,916 x 9` | `19,230 x 9` | `9` PCs (`97.05%` variance) |
| `PCA` (`95%` var, M4 all-15 scaling) | Linear Extraction | `76,916 x 12` | `19,230 x 12` | `12` PCs (`96.19%` variance) |
| `PCA` (`k=2`, M5 scaling) | Linear Extraction | `76,916 x 2` | `19,230 x 2` | `PC1 + PC2` (`39.05%` variance) |
| `LDA` (`n_components=1`) | Supervised Extraction | `76,916 x 1` | `19,230 x 1` | `LD1` (binary max $C - 1 = 1$) |

---

## 2. Leak-Free 5-Fold CV & Held-Out Test Comparison (`LogisticRegression`)

| Method | $k$ | Mean CV F1 | Std CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline: All Encoded | `15` | `0.7299` | `0.0111` | `0.9596` | `0.8692` | `0.6386` | `0.7362` | `0.9599` | `0.8174` |
| Filter: `SelectKBest` ANOVA | `4` | `0.7220` | `0.0135` | `0.9594` | `0.8842` | `0.6215` | `0.7299` | `0.9578` | `0.8124` |
| Filter: `SelectKBest` MI | `4` | `0.7220` | `0.0135` | `0.9594` | `0.8842` | `0.6215` | `0.7299` | `0.9578` | `0.8124` |
| Filter: `Chi2` Categorical-Only | `11` | `0.0716` | `0.0151` | `0.9094` | `0.3357` | `0.0283` | `0.0522` | `0.7022` | `0.1996` |
| Wrapper: `RFE` `LogReg` | `4` | `0.6627` | `0.0160` | `0.9524` | `0.8539` | `0.5548` | `0.6726` | `0.9249` | `0.7476` |
| Wrapper: `RFECV` `LogReg` | `15` | `0.7299` | `0.0111` | `0.9596` | `0.8692` | `0.6386` | `0.7362` | `0.9599` | `0.8174` |
| Embedded: L1 `SelectFromModel` | `8` | `0.7296` | `0.0117` | **`0.9597`** | `0.8699` | **`0.6386`** | **`0.7365`** | `0.9598` | `0.8172` |
| Extraction: `PCA` (`k=2`) | `2` | `0.7075` | `0.0122` | `0.9559` | `0.8538` | `0.6026` | `0.7065` | `0.9510` | `0.7823` |
| Extraction: `PCA` (`k=4`) | `4` | `0.7103` | `0.0135` | `0.9564` | `0.8499` | `0.6144` | `0.7132` | `0.9550` | `0.7968` |
| Extraction: `PCA` (`95%` var) | `9` | `0.7297` | `0.0118` | `0.9597` | `0.8711` | `0.6374` | `0.7361` | `0.9598` | `0.8174` |
| Extraction: `LDA` (`LD1`) | `1` | `0.7001` | `0.0128` | `0.9550` | `0.8500` | `0.5949` | `0.7000` | `0.9518` | `0.7802` |

---

## 3. Key Scientific Conclusions

1. **Why Dimensionality Reduction Does Not Improve Overall F1 Here:** With $n = 76,916$ training rows and only $d = 15$ encoded features ($n/d > 5,100$), there is no $d \gg n$ sparsity crisis. Aggressive compression (`PCA-2`, `PCA-4`, `LDA-1`) discards discriminative signal (`Test F1` drops from `0.7362` to `0.7000–0.7132`).
2. **Member 4 vs. Member 5 Scaling Reconciliation:** Scaling all 15 columns including one-hot dummies (`Member 4`) inflates categorical variance and requires `12` PCs for 95% variance (`PC1+PC2 = 27.63%`), whereas scaling only the 6 numeric/binary features (`Member 5` canonical) achieves 97.05% variance in `9` PCs (`PC1+PC2 = 39.05%`).
3. **Best Parsimonious Representation:** Embedded L1 selection (`8` original features, `Test F1 = 0.7365`, `PR-AUC = 0.8172`) matches the full 15-feature baseline while retaining full clinical interpretability.

---

## 4. Saved Outputs (`Members/member 7/outputs/` & `results/dimensionality_reduction/`)

- `curse_of_dimensionality_distance_concentration.png`
- `shape_transformations_comparison.png`
- `feature_space_2d_comparison.png`
- `members_1_to_6_synthesis_comparison.png` *(also copied to `results/dimensionality_reduction/`)*
- `shape_transformations_summary.csv`
- `cross_method_performance_comparison.csv` *(also copied as `results/dimensionality_reduction/member7_cross_paradigm_comparison.csv`)*
- `members_1_to_6_synthesis_table.csv`
