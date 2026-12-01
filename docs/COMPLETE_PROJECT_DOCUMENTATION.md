# Complete Project Documentation: End-to-End Technical & Scientific Guide

**Project Title:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization*  
**Dataset:** `diabetes_prediction_dataset.csv` (`100,000` raw records $\rightarrow$ `96,146` deduplicated clinical records; binary target `diabetes`)  
**Repository Architecture:** 8 Coordinated Research Modules (`Members/member 1/` through `Members/member 8/`)

---

## 1. Executive Summary & Research Motivation

Machine learning performance on real-world tabular healthcare data is rarely determined by the choice of classification algorithm alone. Four upstream factors fundamentally shape whether a model generalizes reliably to unseen patients or fails silently in deployment:

1. **Data Quality & Deduplication:** Duplicate rows spanning training and test splits inflate apparent validation metrics through memorization rather than generalization.
2. **Feature Representation & Scaling:** Extreme scale disparities across numerical and indicator features distort distance-based projections, regularizers, and maximum-margin classifiers.
3. **Class Imbalance:** Under skewed class distributions (`91.18%` negative vs. `8.82%` positive), high overall accuracy (`91–96%`) can mask severe minority-class failure.
4. **Feature Space Transformations:** Feature selection (Filter, Wrapper, Embedded), linear feature extraction (`PCA`, `LDA`), and nonlinear local manifold learning (`t-SNE`, `Modified LLE`) alter the geometry, interpretability, and separability of the input space.

This research project establishes a **single, strictly leakage-free experimental protocol** across eight coordinated investigations (`Members 1–8`), isolating the effect of each preprocessing, dimensionality reduction, scaling, imbalance-handling, and kernel choice on the same stratified train/test split.

---

## 2. Dataset Profile & Exploratory Analysis

### 2.1 Schema & Raw Dimensions
- **Raw Dataset:** `diabetes_prediction_dataset.csv` (`100,000` rows $\times$ `9` columns: `8` predictors + `1` target `diabetes`, `0` missing `NaN` values).
- **Exact Duplicate Removal:** `3,854` exact duplicate rows (`3.854%`) were identified and removed **before** splitting (`drop_duplicates()`), yielding **`96,146` unique records**.
- **Predictor Variables (`8` raw columns):**
  - **Continuous / Discrete Clinical (`4`):** `age` (`0.08–80.0`, mean `41.89`, std `22.52`), `bmi` (`10.01–95.69`, mean `27.32`, modal spike at `27.32`), `HbA1c_level` (`3.5–9.0`, mean `5.53`), `blood_glucose_level` (`80–300`, mean `138.06`).
  - **Binary Comorbidities (`2`):** `hypertension` (`7.49%` positive in raw), `heart_disease` (`3.94%` positive in raw).
  - **Nominal Categorical (`2`):** `gender` (`Female`, `Male`, `Other`), `smoking_history` (`No Info` at `35.82%`, `never`, `former`, `current`, `ever`, `not current`).

### 2.2 Class Distribution & Extreme Scale Mismatch
- **Deduplicated Class Balance (`n = 96,146`):**
  - `diabetes = 0` (No Diabetes): **`87,664` (`91.18%`)**
  - `diabetes = 1` (Diabetes): **`8,482` (`8.82%`)**
  - Majority-to-minority imbalance ratio: **`10.34 : 1`**
- **Feature Variance Gap (Post-Deduplication `n = 96,146`):**
  - `blood_glucose_level`: **`1,673.61`**
  - `age`: **`504.58`**
  - `bmi`: **`45.80`**
  - `HbA1c_level`: **`1.15`**
  - `hypertension`: **`0.0716`**
  - `heart_disease`: **`0.0391`**
  - This represents a **$>42,700\times$ variance gap** between `blood_glucose_level` and `heart_disease`, and a **$>1,450\times$ gap** over `HbA1c_level`, proving why feature scaling is critical for distance-, variance-, and margin-based algorithms (`PCA`, `t-SNE`, `LLE`, `SVM`).
- **Correlation Structure:** Inter-predictor Pearson correlations are weak to moderate (`|r| <= 0.34`), while target correlations are strongest for `blood_glucose_level` (`r = 0.42`), `HbA1c_level` (`r = 0.41`), and `age` (`r = 0.26`).

---

## 3. Canonical Zero-Leakage Methodology

All modules follow the standardized architecture defined in `docs/methodology.md`, `docs/CV_PREPROCESSING_LEAKAGE_FIX.md`, and `data/processed/member6/`:

1. **Deduplication Before Splitting:** Exact duplicate rows are removed first (`100,000 -> 96,146`) so identical clinical profiles never straddle training and test splits.
2. **Stratified 80/20 Train/Test Split (`random_state=42`):**
   - **Training Split (`X_train`, `y_train`):** **`76,916` rows** (`70,130` negative / `6,786` positive = `8.82%`).
   - **Held-Out Test Split (`X_test`, `y_test`):** **`19,230` rows** (`17,534` negative / `1,696` positive = `8.82%`), sealed until final evaluation.
3. **Canonical Encoding & Scaling (`ColumnTransformer` fitted strictly on `X_train`):**
   - `StandardScaler()` applied to the `6` numeric/binary columns (`age`, `hypertension`, `heart_disease`, `bmi`, `HbA1c_level`, `blood_glucose_level`).
   - `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` applied to `gender` (`3` indicators) and `smoking_history` (`6` indicators), yielding **`15` aligned features**.
4. **Leak-Free Cross-Validation (`Pipeline` / `ImbPipeline`):**
   - Every 5-fold `StratifiedKFold(shuffle=True, random_state=42)` cross-validation passes **raw, unscaled `X_train`** into `sklearn.pipeline.Pipeline` or `imblearn.pipeline.Pipeline`, fitting `ColumnTransformer`, `SMOTE`, feature selectors, `PCA`, and `LDA` independently inside each training fold.
5. **Documented Scaling Divergence (Member 4 vs. Members 2/3/5/6/7/8):**
   - **Member 4 (`member4_pca.ipynb`)** applied `pd.get_dummies` followed by `StandardScaler()` on **all `15` columns** (including the 9 one-hot indicators), inflating rare categorical variance (`PC1` + `PC2` = `27.63%`, `12` PCs for `95%` variance).
   - **Canonical Protocol (Members 2, 3, 5, 6, 7, 8 & `data/processed/member6/`)** scales only the `6` numeric/binary features and preserves `9` one-hot indicators as `{0, 1}` (`PC1` + `PC2` = `39.05%`, `9` PCs for `95%` variance).

---

## 4. End-to-End Walkthrough of All 8 Member Modules

### Member 1 — Filter Feature Selection (`Members/member 1/notebook/Filter_Methods.ipynb`)
Evaluates univariate statistical and information-theoretic feature relevance on `X_train` (`76,916` rows) without fitting a downstream classifier:
- **Chi-Square ($\chi^2$, Categorical/Binary):** `hypertension` (`2810.28`, Rank 1) > `heart_disease` (`2245.61`, Rank 2) > `smoking_history` (`1392.04`, Rank 3) > `gender` (`128.17`, Rank 4).
- **ANOVA $F$-Test (Continuous Numeric):** `blood_glucose_level` (`16762.24`, Rank 1) > `HbA1c_level` (`15119.77`, Rank 2) > `age` (`5887.31`, Rank 3) > `bmi` (`3671.75`, Rank 4).
- **Mutual Information ($I(X; Y)$, All 8 Raw Features):** `HbA1c_level` (`0.1336`, Rank 1) > `blood_glucose_level` (`0.1152`, Rank 2) > `age` (`0.0433`, Rank 3) > `bmi` (`0.0245`, Rank 4) > `hypertension` (`0.0139`, Rank 5) > `heart_disease` (`0.0099`, Rank 6) > `smoking_history` (`0.0091`, Rank 7) > `gender` (`0.0008`, Rank 8).
- **Outputs:** `results/feature_selection/feature_rankings.csv`, `selected_features.csv`, and 7 diagnostic plots.

### Member 2 — Wrapper Feature Selection (`Members/member 2/notebook/Wrapper_Methods.ipynb`)
Implements recursive wrapper selection (`RFECV`) and unbiased **5×5 Nested Cross-Validation** (`docs/RFECV_NESTED_CV_RESULTS.md`) using `LogisticRegression(max_iter=2000, solver='liblinear', random_state=42)`:
- **5×5 Nested CV Stability:** Selected **`k* = 15` (all encoded features) in `5 / 5` outer folds (100% stability)**.
- **Leak-Free CV Performance:** Mean CV F1 = **`0.7299 ± 0.0111`** (`0.729873 ± 0.011135`).
- **Held-Out Test Performance:** Test F1 = **`0.7362`** (`Precision = 0.87`, `Recall = 0.64`, `Accuracy = 0.96`).

### Member 3 — Merged Filter & Wrapper Comparison (`Members/member 3/notebook/member3_mypart3.ipynb`)
Preserves and executes the combined Filter + `RFECV` benchmark and adds a leak-free `Pipeline` top-4 comparison (with Embedded L1 selection subsequently benchmarked in Member 7):
- **All `15` Encoded Features / `RFECV`:** Mean CV F1 = **`0.7299`** (`0.729873`)
- **ANOVA Top-4 (`4` cols) & MI Top-4 (`4` cols):** Mean CV F1 = **`0.7220`** (`0.722013`)
- **Chi-Square Top-4 (`11` categorical/binary cols):** Mean CV F1 = **`0.0716`** (`0.071586`) — proving categorical comorbidities alone cannot separate diabetic cases without glycemic biomarkers.

### Member 4 — Unsupervised Linear Extraction: PCA (`Members/member 4/notebook/member4_pca.ipynb`)
Applies covariance eigendecomposition (`scipy.linalg.eigh`, verified `np.allclose == True` against `sklearn.decomposition.PCA`) on all-15 standardized training features:
- `PC1` = `14.06%`, `PC2` = `13.56%` (cumulative `27.63%`); **`12 / 15` components** required to exceed `95%` variance (**`96.19%`**).
- `PC14` and `PC15` have exact `0.0000` eigenvalues, proving linear rank = `13` due to one-hot dummy sum-to-1 collinearity.
- Loadings and 2D scatter (`5,000` points) show `PC1`/`PC2` dominated by `gender` and `smoking_history` stripes rather than glycemic severity.

### Member 5 — Supervised Linear Extraction: LDA (`Members/member 5/notebook/member5_.ipynb`)
Computes within-class ($S_W$) and between-class ($S_B$) scatter matrices (`15 × 15`) and `LinearDiscriminantAnalysis(n_components=1)` on the canonical 15-feature pipeline:
- **Rank Constraint:** Binary `diabetes` limits LDA to $C - 1 = 1$ axis (`LD1`, `100%` discriminant variance).
- **Top `LD1` Loadings:** `blood_glucose_level` (`+0.6956`), `HbA1c_level` (`+0.6567`), `gender_Other` (`-0.3552`), `age` (`+0.2381`), `bmi` (`+0.1972`).
- **Downstream Generalization (`LD1 + LogisticRegression`):** Mean CV F1 = **`0.7001 ± 0.0128`**, Held-Out Test F1 = **`0.7000`** (`Precision = 0.85`, `Recall = 0.59`).

### Member 6 — Nonlinear Local Manifold Analysis (`Members/member 6/notebook/member6_tsne_local_global.ipynb`)
Evaluates `TSNE` (`perplexity = [5, 15, 30, 50, 100]`, `init='pca'`, `max_iter=1000`) and `Modified LLE` (`n_neighbors = [10, 15, 30, 50]`) on a stratified **`N = 5,000`** training subsample (`4,559` negative / `441` positive) loaded from `data/processed/member6/` (`X_test` untouched):
- **`t-SNE` Local Preservation:** `trustworthiness(k=15)` reaches **`0.9955`** at `perplexity=15` and `0.9954` at `perplexity=30` (lowest `KL divergence = 0.8864`), far outperforming `PCA-2D` (`0.7929`) and `Modified LLE` (`0.7070` at `k=15` to `0.8181` at `k=50`).
- **Clinical Overlays:** `HbA1c_level` and `blood_glucose_level` peaks coincide with concentrated diabetic pockets, while `age` forms smooth intra-cluster gradients. Because `TSNE` is non-parametric (no `.transform()`), it serves as an exploratory visualization tool rather than a supervised test transformer.

### Member 7 — Cross-Paradigm Dimensionality Reduction Synthesis (`Members/member 7/notebook/member7_dimensionality_reduction.ipynb`)
Unifies **Feature Selection vs. Feature Extraction**, demonstrates the **Curse of Dimensionality** (distance concentration from $d=2$ to $d=1000$), reconciles the Member 4 vs. Member 5 scaling divergence, and benchmarks all transformations under leak-free 5-fold CV and held-out test evaluation (`LogisticRegression`):

| Method | $k$ | Mean CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline: All Encoded | `15` | `0.7299` | `0.9596` | `0.8692` | `0.6386` | `0.7362` | `0.9599` | `0.8174` |
| Filter: `SelectKBest` ANOVA | `4` | `0.7220` | `0.9594` | `0.8842` | `0.6215` | `0.7299` | `0.9578` | `0.8124` |
| Filter: `SelectKBest` MI | `4` | `0.7220` | `0.9594` | `0.8842` | `0.6215` | `0.7299` | `0.9578` | `0.8124` |
| Filter: `Chi2` Categorical-Only | `11` | `0.0716` | `0.9094` | `0.3357` | `0.0283` | `0.0522` | `0.7022` | `0.1996` |
| Wrapper: `RFE` `LogReg` | `4` | `0.6627` | `0.9524` | `0.8539` | `0.5548` | `0.6726` | `0.9249` | `0.7476` |
| Wrapper: `RFECV` `LogReg` | `15` | `0.7299` | `0.9596` | `0.8692` | `0.6386` | `0.7362` | `0.9599` | `0.8174` |
| Embedded: L1 `SelectFromModel` | `8` | `0.7296` | **`0.9597`** | `0.8699` | **`0.6386`** | **`0.7365`** | `0.9598` | `0.8172` |
| Extraction: `PCA` (`k=2`) | `2` | `0.7075` | `0.9559` | `0.8538` | `0.6026` | `0.7065` | `0.9510` | `0.7823` |
| Extraction: `PCA` (`k=4`) | `4` | `0.7103` | `0.9564` | `0.8499` | `0.6144` | `0.7132` | `0.9550` | `0.7968` |
| Extraction: `PCA` (`95%` var) | `9` | `0.7297` | `0.9597` | `0.8711` | `0.6374` | `0.7361` | `0.9598` | `0.8174` |
| Extraction: `LDA` (`LD1`) | `1` | `0.7001` | `0.9550` | `0.8500` | `0.5949` | `0.7000` | `0.9518` | `0.7802` |

### Member 8 — Scaling, Imbalanced Data, and SVM (`Members/member 8/notebook/member8_scaling_imbalance_svm.ipynb`)
Executes the full controlled SVM suite (`E1`–`E7` via `imblearn.pipeline.Pipeline` + non-linear `SVC` RBF & Polynomial kernels) with zero CV or test leakage:

**Track A: Full Training Split (`76,916` rows, `LinearSVC`, 5-Fold Leak-Free CV & Held-Out Test `19,230`):**

| Exp | Scaling | Imbalance | Features | CV F1 | Test Acc | Precision | Recall | Test F1 | ROC-AUC | PR-AUC | `(TN, FP, FN, TP)` |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **E1** | None | None | All 15 | `0.7232` | `0.9592` | `0.8918` | `0.6120` | `0.7259` | `0.9595` | `0.8153` | `(17408, 126, 658, 1038)` |
| **E2** | `StandardScaler` | None | All 15 | **`0.7245`** | **`0.9597`** | `0.8939` | `0.6162` | **`0.7295`** | `0.9595` | **`0.8166`** | `(17410, 124, 651, 1045)` |
| **E3** | `MinMaxScaler` | None | All 15 | `0.7241` | `0.9596` | `0.8944` | `0.6144` | `0.7284` | `0.9595` | `0.8165` | `(17411, 123, 654, 1042)` |
| **E4** | `StandardScaler` | `SMOTE` | All 15 | `0.5811` | `0.8846` | `0.4255` | **`0.8827`** | `0.5742` | **`0.9600`** | `0.8161` | `(15513, 2021, 199, 1497)` |
| **E5** | `StandardScaler` | `class_weight='balanced'` | All 15 | `0.5797` | `0.8848` | `0.4258` | `0.8797` | `0.5738` | **`0.9600`** | `0.8159` | `(15522, 2012, 204, 1492)` |
| **E6** | `StandardScaler` | `SMOTE` | `SelectKBest(6)` | `0.5751` | `0.8808` | `0.4165` | `0.8774` | `0.5648` | `0.9593` | `0.8148` | `(15449, 2085, 208, 1488)` |
| **E7** | `StandardScaler` | `SMOTE` | `PCA(95%)` | `0.5793` | `0.8843` | `0.4246` | `0.8779` | `0.5724` | `0.9598` | `0.8153` | `(15516, 2018, 207, 1489)` |

**Track B: Non-Linear SVM Kernels (`SVC`) & Scaling Sensitivity (Held-Out Test `19,230`):**
- **Full `76,916` Train:**
  - `Full_SVC_Poly3` (`StandardScaler`, `degree=3`): **`Accuracy = 0.9640`**, **`Precision = 0.9808`**, `Recall = 0.6038`, **`F1 = 0.7474`**, **`PR-AUC = 0.8263`** (highest F1 & PR-AUC across the entire project).
  - `Full_SVC_RBF` (`StandardScaler`): `Accuracy = 0.9626`, `Precision = 0.9701`, `Recall = 0.5938`, `F1 = 0.7366`, `PR-AUC = 0.8135`.
  - `Full_SVC_RBF_Bal` (`StandardScaler`, `class_weight='balanced'`): **`Recall = 0.9151`** (`1,552 / 1,696` diabetic patients detected, only `144` False Negatives), **`ROC-AUC = 0.9643`**, `Precision = 0.4253`, `F1 = 0.5807`.
- **Controlled `N = 15,000` Stratified Train Ablation:**
  - `Sub15k_NoScale_RBF` (unscaled): **`Recall = 0.3455`**, **`F1 = 0.5136`** (`1,110` missed diabetic cases) vs. `Sub15k_Std_RBF`: **`Recall = 0.5949`**, **`F1 = 0.7312`** vs. `Sub15k_MinMax_RBF`: `Recall = 0.5619`, `F1 = 0.7067`.

---

## 5. Overall Scientific Conclusions

1. **Scaling Is Mandatory for Kernel/Distance Methods:** Unscaled RBF-SVM loses nearly half its minority recall (`0.5949 -> 0.3455`) due to `blood_glucose_level` variance dominance.
2. **Accuracy Paradox & Clinical Operating Modes:** Without imbalance correction, SVMs achieve `96%+` accuracy while missing `38–41%` of diabetic cases. Both `SMOTE` and `class_weight='balanced'` boost Recall to `88.0–91.5%`, with `class_weight='balanced'` achieving parity with `SMOTE` at a fraction of the training cost.
3. **Feature Selection Preserves Interpretability Without Harming Accuracy:** Embedded L1 selection (`8` features) matches the full 15-feature model (`Test F1 = 0.7365` vs `0.7362`), whereas aggressive unsupervised `PCA(k=2)` or `LDA(1D)` sacrifices predictive power (`0.7065` / `0.7000`) because $n \gg d$ here.
4. **Non-Linear Decision Boundaries Improve Precision–Recall Balance:** `SVC(kernel='poly', degree=3)` achieves the strongest overall F1 (`0.7474`) and PR-AUC (`0.8263`), while `SVC(kernel='rbf', class_weight='balanced')` maximizes screening sensitivity (`Recall = 0.9151`, `ROC-AUC = 0.9643`).

---

## 6. Repository Directory Map & Execution Guide

- `data/processed/member6/`: Canonical deduplicated CSV (`cleaned_dataset.csv`) and aligned numpy arrays (`X_train_processed.npy`, `X_test_processed.npy`, `y_train.npy`, `y_test.npy`, `feature_names.json`, `metadata.json`).
- `Members/member 1..8/`: Self-contained notebooks, `README.md`, `outputs/` / `visualizations/`, and `reports/`.
- `results/feature_selection/`, `results/dimensionality_reduction/`, `results/model_evaluation/`: Shared CSV metrics and publication figures.
- `docs/`: Methodology, anti-leakage audits, nested CV validation, and this complete guide.
- `paper/`: LaTeX research paper (`research_paper.tex`) and defense presentation (`ML_Research_Project_Final_Presentation.pptx`).
