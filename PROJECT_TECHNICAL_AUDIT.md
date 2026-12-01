# Full Research Project Analysis & Technical Audit Report

**Project Title:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization*  
**Repository Root:** `/run/media/abdelrahman/01DC8FF7ED1088501/linux files/college projects/Research project/Research-Project`  
**Git Remote / Branch:** `origin` (`https://github.com/MazenAlhadah/Research-Project`) · Branch `main` @ `539cc34eedae313a4b4eebc8d948e972bc0c357d`  
**Audit Date:** 2026-12-01  
**Audit Role Focus:** **Member 6 — t-SNE and Local/Global Methods**  
**Audit Scope & Integrity Policy:** Read-only inspection of every workspace file, notebook output, embedded figure, PowerPoint slide deck, git commit history, and local Python environment. Zero project source files were modified, deleted, or executed during this audit.

---

## Verification Legend Used Throughout This Report

Every component, algorithm, and output in this audit is classified strictly under one of four statuses:

| Status Tag | Meaning |
| :--- | :--- |
| **Implemented and verified** | Code exists in the repository **and** contains directly observed execution outputs from the project dataset (with any partial-execution caveats explicitly noted). |
| **Implemented but not verified** | Code exists in the repository, **but** has `execution_count: null` and empty `outputs: []` (or is saved in an unrunnable/misnamed file), so runtime behavior and numerical results are unverified. |
| **Planned but not implemented** | Described in `paper/ML_Research_Project_Presentation.pptx` or notebook Markdown theory sections, with **no** executable implementation anywhere in the codebase. |
| **Missing** | Required by the 8-member project plan or repository scaffold, with **no** code, notebook, or documentation present (only empty `.gitkeep` placeholders or absent altogether). |

---

## PART 1 — PROJECT OVERVIEW

### 1.1 Research Topic, Problem Statement, and Main Objective

- **Topic:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization* (stated identically in `Filter_Methods.ipynb`, `member4_pca (1).ipynb`, `member5_.ipynb`, and `paper/ML_Research_Project_Presentation.pptx` Slide 1).
- **Problem Being Solved:** Why can a machine learning classifier achieve strong apparent metrics (e.g., high training accuracy or high overall accuracy) yet fail to generalize to unseen data or detect minority-class cases? As framed on Slide 2 of `paper/ML_Research_Project_Presentation.pptx`, model choice is only one factor; **data quality**, **feature representation**, **feature scaling**, **class distribution (imbalance)**, and **dimensionality/feature-space transformations** strongly determine generalization.
- **Main Objective:** Systematically evaluate how preprocessing (deduplication, encoding, scaling), imbalance handling, feature selection (Filter, Wrapper, Embedded), and feature extraction / dimensionality reduction (PCA, LDA, t-SNE, LLE) affect feature-space geometry, class separability, cross-validation performance, and held-out test generalization without data leakage.

### 1.2 Machine Learning Task

- **Primary Task:** **Supervised Binary Classification** on an imbalanced tabular healthcare dataset (`diabetes_prediction_dataset.csv`, target `diabetes ∈ {0, 1}`, ~8.82% positive class after deduplication).
- **Supporting Unsupervised / Visualization Tasks:** Feature ranking, unsupervised linear variance projection (`PCA`), supervised linear discriminant compression (`LDA`), and nonlinear manifold / neighborhood visualization (`t-SNE`, `LLE`).
- **Evaluation Metric Shift (Observed Between Briefing Deck and Notebooks):**
  - The briefing deck (`ML_Research_Project_Presentation.pptx`, Slides 7, 9, 15) emphasizes **Precision, Recall, F1, ROC-AUC, PR-AUC, and Confusion Matrix** (arguing accuracy is misleading under imbalance) using **SVM (`SVC`)**.
  - The implemented/merged notebooks (`Wrapper_Methods.ipynb`, `member3 mypart3.py`, `member5_.ipynb`) standardize on **`LogisticRegression(max_iter=2000, solver='liblinear', random_state=42)`**, **5-fold `StratifiedKFold`**, and **F1-score** (plus `classification_report`).

### 1.3 Overall Intended Workflow

Based on Slide 2 & Slide 14 of `paper/ML_Research_Project_Presentation.pptx` combined with the common protocol in the merged notebooks:

1. **Data Loading & Cleaning:** Load `diabetes_prediction_dataset.csv` (`DATA.csv`), inspect schema/missingness/duplicates, remove exact duplicates (`drop_duplicates()`).
2. **Leakage-Free Split:** Stratified 80/20 `train_test_split(..., test_size=0.20, stratify=y, random_state=42)` before fitting any encoder, scaler, selector, resampler, or dimensionality reducer.
3. **Preprocessing & Representation:** Encode categorical variables (`gender`, `smoking_history`) and scale numeric variables (`StandardScaler`, and in the PPTX plan `MinMaxScaler`).
4. **Imbalance Handling (Planned in PPTX, Not Yet Implemented):** Compare `None`, `SMOTE` (training folds only via `ImbPipeline`), and `Class Weights`.
5. **Feature-Space Transformation Branches:**
   - **Feature Selection:** Filter (Chi-Square, ANOVA, Mutual Information) · Wrapper (Forward, Backward, RFE/RFECV) · Embedded (Lasso, Ridge, Tree/RF Importance).
   - **Feature Extraction / Dimensionality Reduction:** Linear unsupervised (`PCA`) · Linear supervised (`LDA`) · Nonlinear local/global manifold visualization (`t-SNE`, `LLE`).
6. **Model Training & Generalization Evaluation:** Compare downstream classifier generalization via 5-fold stratified CV and single held-out test evaluation.

### 1.4 Algorithms and Techniques Involved (Verified Status)

| Category | Algorithm / Technique | Current Status |
| :--- | :--- | :--- |
| **Filter Feature Selection** | Chi-Square (`chi2`, `chi2_contingency`), ANOVA (`f_classif`), Mutual Information (`mutual_info_classif`) | **Implemented and verified** (`Filter_Methods.ipynb`); duplicated unexecuted in `member3 mypart3.py` |
| **Wrapper Feature Selection** | `RFECV` with `LogisticRegression` | **Implemented but not verified** (`Wrapper_Methods.ipynb`, `member3 mypart3.py`) |
| **Wrapper Feature Selection** | Forward Selection, Backward Elimination, standalone `RFE` | **Planned but not implemented** (Markdown theory only in `Wrapper_Methods.ipynb` & `member3 mypart3.py`) |
| **Embedded Feature Selection** | Lasso (`L1`), Ridge (`L2`), Tree/RF Feature Importance | **Missing** (no code anywhere; `member3 mypart3.py` implemented Filter+RFECV instead) |
| **Linear Unsupervised Extraction** | `PCA` (+ manual `scipy.linalg.eigh`) | **Implemented and verified** (`member4_pca (1).ipynb`; downstream classifier omitted) |
| **Linear Supervised Extraction** | `LinearDiscriminantAnalysis` (`n_components=1`, manual $S_W, S_B$) | **Implemented but not verified** on `main` (`member5_.ipynb`); earlier 13-feature variant executed in deleted `member5.ipynb` (`4bb2272`) |
| **Nonlinear Manifold / Local-Global** | `TSNE`, `LocallyLinearEmbedding` (`LLE`) | **Missing** (`Members/member 6/` is empty) |
| **Scaling Comparison** | `StandardScaler` vs `MinMaxScaler` | `StandardScaler`: **Implemented** (varies by notebook); `MinMaxScaler`: **Planned but not implemented** (PPTX Slide 12 & 15) |
| **Imbalance Handling** | `SMOTE`, Random Undersampling, `class_weight` | **Planned but not implemented** (PPTX Slide 8 & 15) |
| **Classifier / Experiments** | `LogisticRegression` (notebooks) vs `SVC` / Linear & Kernel SVM (`E1`–`E7`, PPTX) | `LogisticRegression`: **Implemented but not verified** (`Wrapper_Methods.ipynb`, `member3 mypart3.py`, `member5_.ipynb`); `SVC`/`SVM` & `E1`–`E7`: **Planned but not implemented** |
| **Deliverable Application** | 5-page Streamlit Research Dashboard (`Dataset Explorer`, `Preprocessing Lab`, `Imbalance Lab`, `Feature Space Lab`, `Model Evaluation`) | **Planned but not implemented** (PPTX Slide 16) |

### 1.5 High-Level Project Architecture (Planned vs. Current State)

```
                                 [ diabetes_prediction_dataset.csv / DATA.csv ]
                                    (NOT IN REPO — .gitignore excludes data/)
                                                       |
                                                       v
                         [ drop_duplicates() -> train_test_split(80/20, stratify=y, rs=42) ]
                                                       |
                 +-------------------------------------+-------------------------------------+
                 |                                     |                                     |
                 v                                     v                                     v
       FEATURE SELECTION                    FEATURE EXTRACTION / DR               DOWNSTREAM / APP (PLANNED)
  +-----------------------------+      +--------------------------------+      +------------------------------+
  | Member 1: Filter            |      | Member 4: PCA                  |      | Member 8: Scaling/SMOTE/SVM  |
  |  Chi2, ANOVA, MI            |      |  eigh + PCA(95%->12 PCs) + 2D  |      |  MinMax, SMOTE, SVC, E1..E7  |
  |  [Filter_Methods.ipynb]     |      |  [member4_pca (1).ipynb]       |      |  [MISSING - PPTX only]       |
  |  (VERIFIED)                 |      |  (VERIFIED, no classifier)     |      +------------------------------+
  +-----------------------------+      +--------------------------------+      | Member 7: Cross-Method       |
  | Member 2: Wrapper           |      | Member 5: LDA                  |      |  FS vs FE vs DR Comparison   |
  |  RFECV (no Forward/Backward)|      |  S_W, S_B, LD1 + LogReg        |      |  [MISSING]                   |
  |  [Wrapper_Methods.ipynb]    |      |  [member5_.ipynb]              |      +------------------------------+
  |  (UNVERIFIED)               |      |  (UNVERIFIED on main)          |      | Streamlit Dashboard (PPTX)   |
  +-----------------------------+      +--------------------------------+      |  [MISSING]                   |
  | Member 3: Embedded          |      | Member 6: t-SNE & LLE          |      +------------------------------+
  |  [MISSING! member3 mypart3.py|     |  [MISSING]                     |
  |   is misnamed IPYNB JSON    |      +--------------------------------+
  |   merging Filter + RFECV]   |
  +-----------------------------+
```

### 1.6 Expected Final Deliverables

1. Reproducible, modular Python / notebook implementations for all 8 members (aligned on one split, one preprocessing protocol, and consistent evaluation).
2. Controlled experimental matrix (`E1`–`E7` in PPTX Slide 15, plus comparative Feature Selection vs. Feature Extraction vs. Dimensionality Reduction results).
3. Visualizations and interpretation figures (feature rankings, correlation/variance, PCA scree/loadings/2D scatter, LDA 1D density, t-SNE & LLE 2D embeddings, confusion matrices, ROC/PR curves).
4. Research presentation (`paper/ML_Research_Project_Presentation.pptx` updated from conceptual placeholders to real verified experimental results) and final report/paper.
5. **Planned in PPTX Slide 16 (Unbuilt):** 5-page Streamlit Research Dashboard (`Dataset Explorer`, `Preprocessing Lab`, `Imbalance Lab`, `Feature Space Lab`, `Model Evaluation`).

---

## PART 2 — PROJECT STRUCTURE

### 2.1 Complete Repository Tree (Observed on `main`)

```
Research-Project/
├── .git/
├── .gitignore                                (535 bytes, 57 lines)
├── Filter_Methods.ipynb                      (422,606 bytes, 3,125 lines — Member 1)
├── Wrapper_Methods.ipynb                     (11,311 bytes, 273 lines — Member 2 / Wrapper)
├── member3 mypart3.py                        (20,967 bytes, 510 lines — MISNAMED IPYNB JSON!)
├── member4_pca (1).ipynb                     (343,321 bytes, 771 lines — Member 4)
├── member5_.ipynb                            (12,282 bytes, 256 lines — Member 5)
├── Members/
│   ├── member 1/.gitkeep                     (0 bytes)
│   ├── member 2/.gitkeep                     (0 bytes)
│   ├── member 3/.gitkeep                     (0 bytes)
│   ├── member 4/.gitkeep                     (0 bytes)
│   ├── member 5/
│   │   ├── .gitkeep                          (0 bytes)
│   │   └── member5_.ipynb                    (12,282 bytes, 256 lines — identical copy)
│   ├── member 6/.gitkeep                     (0 bytes)
│   ├── member 7/.gitkeep                     (0 bytes)
│   └── member 8/.gitkeep                     (0 bytes)
├── configs/.gitkeep                          (0 bytes)
├── experiments/.gitkeep                      (0 bytes)
├── notebooks/.gitkeep                        (0 bytes)
├── paper/
│   ├── .gitkeep                              (0 bytes)
│   └── ML_Research_Project_Presentation.pptx (2,026,186 bytes — 18 slides, 18 notes, 12 PNGs)
├── results/.gitkeep                          (0 bytes)
└── src/
    ├── .gitkeep                              (0 bytes)
    ├── evaluation/.gitkeep                   (0 bytes)
    ├── feature_extraction/.gitkeep           (0 bytes)
    ├── feature_selection/.gitkeep            (0 bytes)
    ├── models/.gitkeep                       (0 bytes)
    └── preprocessing/.gitkeep                (0 bytes)
```

### 2.2 Folders and Their Purposes

| Folder | Intended Purpose | Actual Current Contents |
| :--- | :--- | :--- |
| `Members/member 1/` … `Members/member 8/` | Per-member working folders (created in commit `8cd0981`) | Empty `.gitkeep` only for Members 1–4 & 6–8; `Members/member 5/` contains `member5_.ipynb` (duplicate of root `member5_.ipynb`). Most contributors uploaded files to the repo root instead. |
| `src/preprocessing/`, `src/feature_selection/`, `src/feature_extraction/`, `src/models/`, `src/evaluation/` | Modular production Python package structure (created in initial commit `908e81d`) | **Completely empty** (`.gitkeep` only). Zero `.py` modules exist. |
| `configs/`, `experiments/`, `notebooks/`, `results/` | Configuration files, experiment runners, notebooks, saved outputs/plots | **Completely empty** (`.gitkeep` only). Note: notebooks hardcode `os.makedirs("visualizations", exist_ok=True)` and `.to_csv(...)` in current working directory rather than `results/`. |
| `paper/` | Presentation & manuscript assets | Contains `ML_Research_Project_Presentation.pptx`. No LaTeX/Markdown paper exists yet. |

### 2.3 Detailed Inventory of All Existing Files

| File Path | Format / Size | Author & Commit | Role & Connections | Status |
| :--- | :--- | :--- | :--- | :--- |
| `.gitignore` | Text (57 lines) | `MazenAlhadah` (`908e81d`) | Excludes Python caches, venvs (`venv/`, `.venv/`, `env/`, `ENV/`), `.env`, model artifacts (`*.pkl`, `*.joblib`, `*.h5`, `*.keras`), and datasets (`data/`, `dataset/`, `datasets/`). | Active config |
| `Filter_Methods.ipynb` | IPYNB v4 (23 cells, 3,125 lines) | `Mayar Ibrahim` (`31e116e`, PR #1 `0d4d981`) | **Member 1.** Performs EDA on `diabetes_prediction_dataset.csv` (`/content/DATA.csv`), deduplicates, 80/20 splits, runs Chi-Square, ANOVA F-test, and Mutual Information on `X_train`, computes supplementary variance & correlation heatmap on `df`, and embeds 7 PNG plots + 2 CSV export calls (`feature_rankings.csv`, `selected_features.csv`). Note: remote branch `origin/member1filter-methods` (`f35ae52`) holds an unexecuted copy stripped of outputs. | **Implemented and verified** |
| `Wrapper_Methods.ipynb` | IPYNB v4 (17 cells, 273 lines) | `redxnooy-sys` (`22a5f61`) | **Wrapper Methods.** Explains Forward Selection, Backward Elimination, RFE, and RFECV in Markdown; implements `RFECV` with `LogisticRegression(max_iter=2000, solver='liblinear', random_state=42)` and 5-fold CV F1-score, plus RFE ranking bar plot. Missing Forward/Backward code. | **Implemented but not verified** (`outputs: []`) |
| `member3 mypart3.py` | **IPYNB v4 JSON saved as `.py`** (20 cells, 510 lines) | `OVERLORD942` (`746a8e7`) | **Misnamed file & misattributed scope.** Cannot be executed with `python3` (`true`/`false`/`null` JSON syntax + `"cells"` dictionary). Combines Member 1's Filter Methods (with a reconstructed MI cell because it used a truncated Member 1 copy) + `Wrapper_Methods.ipynb` (labeled "Member 3's wrapper notebook") + Section 9 cross-method top-`K=4` F1 comparison. Contains **no** Embedded Methods. | **Implemented (as JSON notebook) but not verified**; **Wrong file extension & wrong algorithm scope** |
| `member4_pca (1).ipynb` | IPYNB v4 (22 cells, 771 lines) | `rawan-amrr` (`83fc88f`, merged `ea741e6`) | **Member 4 (PCA).** Loads `DATA.csv`/`diabetes_prediction_dataset.csv`, deduplicates, splits 80/20, one-hot encodes via `pd.get_dummies` (15 features), standardizes all 15 features, verifies manual eigendecomposition (`scipy.linalg.eigh`) against `sklearn.decomposition.PCA`, finds 12 components for 95% variance (96.19%), plots scree/cumulative variance, PC1–PC3 loadings heatmap, and 5,000-point 2D PCA projection. No downstream classifier evaluation. | **Implemented and verified** (Note: Cells 2, 9, 13 show `execution_count: null` despite outputs in adjacent/downstream cells; Cell 21 references `pca.components_` and `X_train_s` outputs directly). |
| `member5_.ipynb` and `Members/member 5/member5_.ipynb` | IPYNB v4 (12 cells, 256 lines; identical copies) | `Maryam Salem` (`feff6a3`, `539cc34`) | **Member 5 (LDA).** Replaces earlier executed `member5.ipynb` (`4bb2272`, deleted in `e7a862c`/`1631fb4`). Aligns preprocessing to 15 encoded features (no `drop='first'`), manually computes $S_W$ and $S_B$, fits `LinearDiscriminantAnalysis(n_components=1)`, extracts `LD1` loadings, plots 1D KDE histogram, and evaluates `Pipeline([('lda', ...), ('clf', LogisticRegression)])` with 5-fold CV F1 and held-out Test F1. | **Implemented but not verified** on `main` (`outputs: []`; predecessor `4bb2272:member5.ipynb` was executed) |
| `paper/ML_Research_Project_Presentation.pptx` | PPTX (PptxGenJS, created Nov 25, 2026) | `MazenAlhadah` (`908e81d`) | 18-slide project briefing deck with speaker notes and 12 conceptual/synthetic PNG figures. Defines SVM, kernels, imbalance/SMOTE, scaling, data leakage, experiments `E1`–`E7`, 5-page Streamlit dashboard, and an older 8-role taxonomy (Slide 17). Explicitly notes zero real results exist in the slides. | Conceptual documentation only |

### 2.4 Non-`main` Git History & Branches (Audit Context)

- `origin/member1filter-methods` (`f35ae52`): Same cell code as `main:Filter_Methods.ipynb`, but saved from Colab without cell outputs.
- Deleted commit `4bb2272` (`member5.ipynb`): An earlier, **executed** Member 5 notebook that used `OneHotEncoder(drop='first')` (13 features instead of 15) and evaluated `lda.predict(X_test_prep)` directly (`Test Accuracy: 0.9552`, positive-class `F1: 0.70` on `1,696` test positives).
- Deleted commit `bd37326` (`flowers_simple_part1_data_and_features.ipynb`): An unrelated notebook (`alxmamaev/flowers-recognition` HSV histograms) committed and deleted 10 minutes later (`944a2f4`) by `ZEINA TARIQ`.
- **Requirements / Dependencies Files:** **None exist** (`requirements.txt`, `pyproject.toml`, `environment.yml`, `setup.py` are all absent).
- **Dataset Files:** **None exist** in the repository (`.gitignore` ignores `data/`, `dataset/`, `datasets/`, and notebooks look for `DATA.csv`, `diabetes_prediction_dataset.csv`, or `/content/DATA.csv`).

---

## PART 3 — DATASET DEEP ANALYSIS

> **Audit Verification Notice:** Because no `.csv` dataset file is present in the repository (or parent directory), direct file inspection of raw CSV rows is impossible. **All statistics reported below are directly observed from the stored execution outputs of `Filter_Methods.ipynb` and `member4_pca (1).ipynb` (plus test-support output in git history `4bb2272:member5.ipynb`).** Any metric not printed in those outputs is explicitly marked as unverified locally.

### 3.1 Dataset Identity and Source

- **Documented Filename(s):** `diabetes_prediction_dataset.csv` (also referenced/loaded as `DATA.csv` and `/content/DATA.csv`).
- **Original Source:** Not explicitly cited by URL or author inside the repository or PPTX references. *(Inferred from exact schema, 100,000-row count, and filename: this corresponds to the public Kaggle Diabetes Prediction Dataset, though exact provenance/version is unverified in project docs.)*

### 3.2 Dimensions, Schema, Data Types, and Missingness

Directly observed from `Filter_Methods.ipynb` Cells 3 & 5 outputs (`df_raw.shape`, `df_raw.dtypes`, `df_raw.isna().sum()`):

- **Raw Shape:** **100,000 rows × 9 columns** (`8` predictor features + `1` target).
- **Target Column:** `diabetes` (`int64`, binary: `0` = No Diabetes, `1` = Diabetes).
- **Predictor Columns (`8` raw inputs) & Feature Types:**

| # | Column Name | Pandas Dtype | Raw Missing (`isna()`) | Semantic Role in Project | Unique Values / Notes |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | `gender` | `object` | `0` | Categorical (Nominal) | `3` unique: `Female` (58,552 in raw), `Male`, `Other` *(all 3 category labels verified in `member4_pca (1).ipynb` Cell 18 loadings heatmap)* |
| 2 | `age` | `float64` | `0` | Numerical (Continuous) | Range `0.08`–`80.0` (fractional infant ages present) |
| 3 | `hypertension` | `int64` | `0` | Binary (`0`/`1`) — treated as Categorical in Filter Chi2/MI, Numeric in Wrapper/PCA/LDA | Mean `0.07485` (~7.49% positive in raw) |
| 4 | `heart_disease` | `int64` | `0` | Binary (`0`/`1`) — same dual treatment as `hypertension` | Mean `0.03942` (~3.94% positive in raw) |
| 5 | `smoking_history` | `object` | `0` | Categorical (Nominal) | `6` unique: `No Info` (35,816 in raw = **35.82%** pseudo-missing!), `current`, `ever`, `former`, `never`, `not current` *(all 6 labels verified in `member4_pca (1).ipynb` Cell 18 heatmap)* |
| 6 | `bmi` | `float64` | `0` | Numerical (Continuous) | Range `10.01`–`95.69`; pronounced histogram spike (>32,000 rows) at `27.32` (median = `27.32`, mean = `27.320767`) suggesting upstream mode/mean imputation in the source dataset |
| 7 | `HbA1c_level` | `float64` | `0` | Numerical (Continuous / discrete test values) | Range `3.5`–`9.0`; multi-modal discrete test readings visible in histogram (`Filter_Methods.ipynb` Cell 21) |
| 8 | `blood_glucose_level` | `int64` | `0` | Numerical (Continuous / discrete test values) | Range `80`–`300`; discrete clinical levels visible in histogram (`Filter_Methods.ipynb` Cell 21) |
| 9 | `diabetes` | `int64` | `0` | **Target** (`0` / `1`) | `91,500` (`0`) / `8,500` (`1`) in raw data |

### 3.3 Summary Statistics (Raw 100,000 Rows & Deduplicated 96,146 Rows)

Directly observed from `df_raw.describe(include="all").T` in `Filter_Methods.ipynb` Cell 5 (raw `n = 100,000`):

| Feature | Count | Unique / Top (Freq) | Mean | Std | Min | 25% | 50% | 75% | Max |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gender` | 100,000 | `3` / `Female` (`58,552`) | — | — | — | — | — | — | — |
| `age` | 100,000 | — | 41.885856 | 22.516840 | 0.08 | 24.00 | 43.00 | 60.00 | 80.00 |
| `hypertension` | 100,000 | — | 0.074850 | 0.263150 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| `heart_disease` | 100,000 | — | 0.039420 | 0.194593 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| `smoking_history` | 100,000 | `6` / `No Info` (`35,816`) | — | — | — | — | — | — | — |
| `bmi` | 100,000 | — | 27.320767 | 6.636783 | 10.01 | 23.63 | 27.32 | 29.58 | 95.69 |
| `HbA1c_level` | 100,000 | — | 5.527507 | 1.070672 | 3.50 | 4.80 | 5.80 | 6.20 | 9.00 |
| `blood_glucose_level` | 100,000 | — | 138.058060 | 40.708136 | 80.00 | 100.00 | 140.00 | 159.00 | 300.00 |
| `diabetes` | 100,000 | — | 0.085000 | 0.278883 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

**Post-Deduplication Feature Variances** (observed on `df`, `n = 96,146` in `Filter_Methods.ipynb` Cell 19):
- `blood_glucose_level`: **1,673.609393**
- `age`: **504.584014**
- `bmi`: **45.801974**
- `HbA1c_level`: **1.151827**
- `hypertension`: **0.071580**
- `heart_disease`: **0.039138**

*(Notice the **>42,700× variance gap** between `blood_glucose_level` and `heart_disease` / `hypertension`, and **>1,450× variance gap** vs `HbA1c_level`! Distance-based methods like PCA, t-SNE, LLE, and SVM cannot be run without scaling.)*

### 3.4 Duplicate Records and Class Distribution / Imbalance

- **Exact Duplicate Rows:** **3,854** rows (`3.854%` of raw 100,000 rows), observed identically in `Filter_Methods.ipynb` Cell 5 and `member4_pca (1).ipynb` Cell 4.
- **Deduplicated Row Count:** **96,146** rows (`df = df_raw.drop_duplicates().copy()`).
- **Class Distribution & Imbalance:**
  - **Raw (`n = 100,000`):** `diabetes = 0`: **91,500** (`91.50%`), `diabetes = 1`: **8,500** (`8.50%`) -> Majority-to-minority ratio **10.76 : 1**.
  - **After Deduplication (`n = 96,146`):** `diabetes = 0`: **91.18%**, `diabetes = 1`: **8.82%** (imbalance ratio **~10.34 : 1**). *(Exact full-deduplicated integer counts per class were not printed in `Filter_Methods.ipynb` or `member4_pca (1).ipynb`, though `y_test` support in deleted `4bb2272:member5.ipynb` was directly observed as **17,534** negative / **1,696** positive out of **19,230** test rows, i.e., 91.180% / 8.820%.)*
  - **Stratified Split Sizes (`test_size=0.20, random_state=42, stratify=y`):** **76,916** training rows, **19,230** test rows.

*(Unverified locally due to absent CSV: exact counts for each `gender` category beyond `Female=58,552`, exact counts for each `smoking_history` category beyond `No Info=35,816`, post-deduplication `describe()` quantiles, and whether duplicate feature vectors with conflicting target labels exist after `drop_duplicates()`.)*

### 3.5 Feature Correlations (Observed on `n = 96,146`)

Directly read from the annotated Pearson correlation heatmap in `Filter_Methods.ipynb` Cell 19 (`corr_columns = NUMERIC_FEATURES + BINARY_FEATURES + [TARGET]`):

| Feature | `age` | `bmi` | `HbA1c_level` | `blood_glucose_level` | `hypertension` | `heart_disease` | **`diabetes` (Target)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`age`** | 1.00 | 0.34 | 0.11 | 0.11 | 0.26 | 0.24 | **0.26** |
| **`bmi`** | 0.34 | 1.00 | 0.084 | 0.093 | 0.15 | 0.061 | **0.21** |
| **`HbA1c_level`** | 0.11 | 0.084 | 1.00 | 0.17 | 0.081 | 0.068 | **0.41** |
| **`blood_glucose_level`** | 0.11 | 0.093 | 0.17 | 1.00 | 0.085 | 0.071 | **0.42** |
| **`hypertension`** | 0.26 | 0.15 | 0.081 | 0.085 | 1.00 | 0.12 | **0.20** |
| **`heart_disease`** | 0.24 | 0.061 | 0.068 | 0.071 | 0.12 | 1.00 | **0.17** |
| **`diabetes`** | **0.26** | **0.21** | **0.41** | **0.42** | **0.20** | **0.17** | **1.00** |

**Key Structural Takeaways from Correlations & PCA:**
- Inter-feature linear correlations among predictors are **low to weak-moderate** (`|r| ≤ 0.34`), explaining why `member4_pca (1).ipynb` required **12 of 15 PCs** to reach 95% variance and why PC1+PC2 capture only **27.63%** variance.
- The two strongest clinical predictors (`blood_glucose_level`, `r = 0.42`; `HbA1c_level`, `r = 0.41`) correlate weakly with demographic/binary features (`0.068`–`0.17`), meaning variance-maximizing unsupervised projections (`PCA`) prioritize demographic/one-hot variance (`gender`, `smoking_history`, `age`) rather than glycemic risk.

### 3.6 Inputs, Excluded Columns, Target Encoding, Leakage Risks, and Loading Consistency

- **Columns Used as Model Inputs:** All **8** non-target columns (`gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`). No columns are dropped before encoding.
- **Columns Excluded:** Only `diabetes` (target column, dropped from `X`).
- **Target Encoding:** Cast via `df[TARGET].astype(int)` (`0`/`1`). No string label encoding required.
- **Upstream Preprocessing Already Baked Into Raw Dataset:** `bmi` exhibits a sharp modal spike (~32,000+ entries) at `27.32` (matching the exact sample mean `27.320767` and median `27.32`), and `smoking_history` explicitly encodes unknown status as `'No Info'` (`35,816` rows).
- **Data Leakage Risks Observed:**
  1. `drop_duplicates()` runs on the full `100,000`-row dataset **before** `train_test_split` — this is **desirable** anti-leakage deduplication (preventing identical rows from appearing in both train and test, as documented in `Filter_Methods.ipynb` Cell 4).
  2. **Minor Exploratory Leakage:** `Filter_Methods.ipynb` Cell 19 computes variance and Pearson correlation on full deduplicated `df` (`96,146` rows) instead of `X_train` (`76,916` rows), though Cell 1 states these are for explanation only.
  3. **No Test-Split Leakage in Main Pipeline Steps:** All active notebooks perform `train_test_split(test_size=0.20, random_state=42, stratify=y)` before fitting `OneHotEncoder`, `OrdinalEncoder`, `StandardScaler`, `chi2`/`f_classif`/`mutual_info_classif`, `RFECV`, `PCA`, or `LinearDiscriminantAnalysis`.
  4. **CV Fold Preprocessing Leakage in `Wrapper_Methods.ipynb` and `member3 mypart3.py`:** `preprocessor` (`StandardScaler` + `OneHotEncoder`) is fitted once on the full `X_train` (`76,916` rows) *before* running 5-fold CV inside `RFECV` and `cross_val_score`! While the held-out `X_test` remains sealed, training-fold validation splits inside CV see scaling/encoding parameters influenced by the other training folds. (By contrast, `member5_.ipynb` puts `LinearDiscriminantAnalysis` inside `Pipeline` for CV, though `StandardScaler` was still fitted on full `X_train` beforehand.)
- **Dataset Loading Consistency:**
  - `Filter_Methods.ipynb`: Hardcodes `pd.read_csv('/content/DATA.csv')` only (fails locally unless `/content/DATA.csv` exists).
  - `member4_pca (1).ipynb`: Searches `["/content/DATA.csv", "DATA.csv", "diabetes_prediction_dataset.csv"]`.
  - `Wrapper_Methods.ipynb` & `member3 mypart3.py`: Search `['DATA.csv', 'diabetes_prediction_dataset.csv', '/content/DATA.csv', '/content/diabetes_prediction_dataset.csv']`.
  - `member5_.ipynb`: Searches `["/content/DATA.csv", "DATA.csv", "diabetes_prediction_dataset.csv", "/content/diabetes_prediction_dataset.csv"]`.
  - **Missing:** None search `data/` or `datasets/` (the folders explicitly ignored in `.gitignore`).

---

## PART 4 — DATA PREPROCESSING PIPELINE

### 4.1 Step-by-Step Comparison Across Existing Notebooks

| Pipeline Step | `Filter_Methods.ipynb` (M1) | `Wrapper_Methods.ipynb` (M2/M3) & `member3 mypart3.py` | `member4_pca (1).ipynb` (M4) | `member5_.ipynb` (M5) | Deleted `4bb2272:member5.ipynb` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Missing values** | Checked (`0` found); no `dropna` | `dropna(subset=[TARGET])` | Checked (`0` found); no `dropna` | `dropna(subset=[TARGET])` | None |
| **Deduplication** | `drop_duplicates()` -> `96,146` | `drop_duplicates()` -> `96,146` | `drop_duplicates()` -> `96,146` | `drop_duplicates()` -> `96,146` | `drop_duplicates()` -> `96,146` |
| **Train/Test Split** | `80/20`, `stratify=y`, `rs=42` (`76,916` / `19,230`) | `80/20`, `stratify=y`, `rs=42` | `80/20`, `stratify=y`, `rs=42` | `80/20`, `stratify=y`, `rs=42` | `80/20`, `stratify=y`, `rs=42` |
| **Feature Typing** | Explicit lists: 4 numeric, 2 nominal, 2 binary (`hypertension`, `heart_disease`) | `select_dtypes(include=np.number)` (6 cols incl. binary) vs `exclude=np.number` (2 cols) | `NOMINAL_FEATURES = ['gender', 'smoking_history']`, remaining 6 numeric/binary | `select_dtypes` (6 numeric/binary, 2 nominal) | Explicit `num_cols` (6) & `cat_cols` (2) |
| **Categorical Encoding** | Chi2: `OneHotEncoder(sparse_output=False)` on nominal only; MI: `OrdinalEncoder` on nominal+binary | `OneHotEncoder(handle_unknown='ignore')` (`Wrapper_Methods.ipynb` lacks `sparse_output=False`, uses `.toarray()`; `member3 mypart3.py` sets `sparse_output=False`) -> **9 dummies** | `pd.get_dummies(..., dtype=float)` + `X_test.reindex(columns=X_train.columns, fill_value=0)` -> **9 dummies** | `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` -> **9 dummies** | `OneHotEncoder(drop='first', sparse_output=False)` -> **7 dummies** |
| **Total Encoded Dim** | N/A (evaluated per method) | **15 features** | **15 features** (effective rank **13**) | **15 features** | **13 features** |
| **Scaling / Standardization** | None (Chi2 requires non-negative raw dummies/0-1) | `StandardScaler()` on **6 numeric/binary cols only** (dummies left as `0`/`1`) | `StandardScaler()` on **ALL 15 columns** (including all 9 one-hot dummies!) | `StandardScaler()` on **6 numeric/binary cols only** (dummies left as `0`/`1`) | `StandardScaler()` on **6 numeric/binary cols only** |
| **Normalization (MinMax)** | Not used | Not used | Not used | Not used | Not used |
| **Imbalance Handling** | None | None | None | None | None |
| **Dim Reduction / Selection** | Chi2, ANOVA, MI rankings on `X_train` | `RFECV` on `X_train_encoded` | `PCA` fitted on `X_train_s` (`12` PCs for 95% var = 96.19%) | `LDA` (`n_components=1`) fitted on `X_train_encoded` | `LDA` (`n_components=1`) fitted on `X_train_prep` |

### 4.2 Critical Preprocessing Findings & Inconsistencies

1. **Inconsistent Scaling of One-Hot Dummies (Member 4 vs. Members 2/3/5):**
   - `member4_pca (1).ipynb` applies `StandardScaler` **after** `pd.get_dummies`, scaling all 9 binary dummy columns to unit variance (`mean=0, std=1`). Rare or balanced categories get inflated variance weight equal to continuous clinical markers (`HbA1c_level`, `blood_glucose_level`), causing `PC1` and `PC2` to be dominated by `gender_Female` (`±0.45`/`∓0.50`), `gender_Male`, and `smoking_history_No Info` (`-0.43`).
   - `Wrapper_Methods.ipynb`, `member3 mypart3.py`, and `member5_.ipynb` scale **only** the 6 numeric/binary features (`age`, `hypertension`, `heart_disease`, `bmi`, `HbA1c_level`, `blood_glucose_level`) via `ColumnTransformer`, leaving the 9 one-hot columns unscaled (`0`/`1`). Notice this also standardizes binary `hypertension` and `heart_disease` along with continuous columns!
2. **Collinearity in 15-Feature One-Hot Encoding:**
   - Dropping `drop='first'` leaves 2 exact linear dependencies (`gender_Female + gender_Male + gender_Other = 1` and sum of 6 `smoking_history_*` = 1). `member4_pca (1).ipynb` directly proves this in Cell 13: `PC14` and `PC15` have eigenvalue `0.0000` (real rank = 13). While `LogisticRegression` (`liblinear` with default L2 penalty) and `LinearDiscriminantAnalysis` default `svd` solver tolerate singular/collinear matrices, non-regularized linear models or covariance inversion can suffer conditioning issues.
3. **Train-Only Fitting vs. Pre-CV Fitting:**
   - **Test-set leakage:** Properly prevented in every code pipeline (split happens before `fit`).
   - **Cross-validation leakage:** In `Wrapper_Methods.ipynb`, `member3 mypart3.py`, and `member5_.ipynb`, `StandardScaler` + `OneHotEncoder` are fitted on full `X_train` *outside* the `StratifiedKFold` loop instead of placing `ColumnTransformer` inside an `sklearn.pipeline.Pipeline`.
4. **Absence of `MinMaxScaler`, `SMOTE`, and Class Weighting:**
   - Although `paper/ML_Research_Project_Presentation.pptx` (Slides 8, 12, 14, 15) builds the entire experimental narrative around `StandardScaler` vs `MinMaxScaler` and `SMOTE` (`ImbPipeline`) vs `Class Weights`, **none** of these are implemented anywhere in the codebase.

---

## PART 5 — EIGHT-MEMBER TASK DISTRIBUTION

> **Important Structural Discrepancy:** `paper/ML_Research_Project_Presentation.pptx` Slide 17 defines an **earlier/different** 8-role breakdown (`1. Team Leader & Experimental Design`, `2. Dataset Acquisition & EDA`, `3. Feature Scaling & Preprocessing`, `4. Imbalanced Data Handling`, `5. Feature Selection & PCA`, `6. SVM & Mathematical Foundations`, `7. Evaluation & Generalization`, `8. Streamlit GUI & Integration`). In contrast, the active repository deliverables (`Filter_Methods.ipynb`, `member3 mypart3.py`, `member4_pca (1).ipynb`, `member5_.ipynb`, `Members/member 1..8/`) follow the **actual 8-member division** summarized below.

### Summary Matrix Across All 8 Members

| Member | Assigned Scope | Existing Artifact(s) | Status | Key Gap / Conflict |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Filter Methods | `Filter_Methods.ipynb` (+ `origin/member1filter-methods`) | **Implemented and verified** | Hardcoded `/content/DATA.csv`; EDA corr/var run on full `df` |
| **2** | Wrapper Methods | `Wrapper_Methods.ipynb` (authored by `redxnooy-sys`) | **Implemented but not verified** | Only `RFECV` implemented; Forward & Backward are theory-only; never executed |
| **3** | Embedded Methods & Feature Importance | `member3 mypart3.py` (authored by `OVERLORD942`) | **Misnamed + Wrong Method + Unverified** | File is IPYNB JSON saved as `.py`; implements Filter+RFECV instead of Lasso/Ridge/Tree Importance |
| **4** | PCA | `member4_pca (1).ipynb` (authored by `rawan-amrr`) | **Implemented and verified** (partially unlinked `exec_count`) | Scales one-hot dummies too; no downstream classifier evaluation |
| **5** | LDA | `member5_.ipynb` & `Members/member 5/member5_.ipynb` (Maryam Salem) | **Implemented but not verified** on `main` | Replaced executed `member5.ipynb` (`4bb2272`); new 15-feature + LogReg version unexecuted |
| **6** | **t-SNE and Local/Global Methods** | `Members/member 6/.gitkeep` only | **Missing** | Zero t-SNE or LLE code, imports, or plots exist |
| **7** | Feature Selection, Extraction & DR | `Members/member 7/.gitkeep` only | **Missing** | No cross-paradigm synthesis/comparison notebook or module |
| **8** | Scaling, Imbalanced Data & SVM | `Members/member 8/.gitkeep` only | **Missing** | No `MinMaxScaler`, `SMOTE`, `class_weight`, `SVC`, or `E1`–`E7` experiments |

---

### Member 1 — Filter Methods
- **Required Theoretical Concepts:** Model-agnostic univariate/information-theoretic scoring before modeling; Chi-Square independence test ($\chi^2$ on non-negative categorical counts), ANOVA F-test (between-group vs within-group numeric variance), Mutual Information ($I(X;Y)$ capturing nonlinear/discrete dependencies), variance/correlation intuition, and limitations of univariate filters (ignore feature interactions).
- **Required Implementation:** Deduplication & stratified split; training-only computation of Chi-Square (categorical), ANOVA F-test (numeric), and Mutual Information (mixed continuous/discrete); comparative ranking table and shortlist visualizations.
- **Existing Implementation:** **Implemented and verified** in [`Filter_Methods.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Filter_Methods.ipynb) (executed in Google Colab; `Members/member 1/` is empty except `.gitkeep`). Also reconstructed into Section 4 of `member3 mypart3.py` because `OVERLORD942` worked from a truncated copy (matching `origin/member1filter-methods` lacking outputs).
- **Files and Results:**
  - `Filter_Methods.ipynb` exports `feature_rankings.csv`, `selected_features.csv`, and 7 PNGs in `visualizations/` (all embedded in cell outputs):
    - **Chi-Square (on `X_train` categoricals):** `hypertension` (`2810.28`, Rank 1) > `heart_disease` (`2245.61`, Rank 2) > `smoking_history` (`1392.04`, Rank 3) > `gender` (`128.17`, Rank 4).
    - **ANOVA F-test (on `X_train` numerics):** `blood_glucose_level` (`16762.24`, Rank 1) > `HbA1c_level` (`15119.77`, Rank 2) > `age` (`5887.31`, Rank 3) > `bmi` (`3671.75`, Rank 4).
    - **Mutual Information (on `X_train` all 8 features):** `HbA1c_level` (`0.1336`, Rank 1) > `blood_glucose_level` (`0.1152`, Rank 2) > `age` (`0.0433`, Rank 3) > `bmi` (`0.0245`, Rank 4) > `hypertension` (`0.0139`, Rank 5) > `heart_disease` (`0.0099`, Rank 6) > `smoking_history` (`0.0091`, Rank 7) > `gender` (`0.0008`, Rank 8).
    - **Note:** Does *not* evaluate downstream classifier F1; that comparison was added later in Section 9 of `member3 mypart3.py` (unexecuted).

### Member 2 — Wrapper Methods
- **Required Theoretical Concepts:** Model-dependent subset search evaluating subsets using cross-validated predictive performance; greedy search strategies (Forward Selection, Backward Elimination), Recursive Feature Elimination (`RFE`), and cross-validated `RFECV`, plus computational cost vs filter methods.
- **Required Implementation:** Training-only `RFECV` and/or sequential forward/backward selection (`SequentialFeatureSelector` or step loop) with shared CV and classifier (`LogisticRegression`), CV comparison (all features vs selected subset), held-out test evaluation, and ranking plot.
- **Existing Implementation:** **Implemented (RFECV only) but not verified** in [`Wrapper_Methods.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Wrapper_Methods.ipynb) (273 lines, `execution_count: null`, `outputs: []`; `Members/member 2/` has only `.gitkeep`). Note: Forward Selection, Backward Elimination, and standalone RFE are explained in Markdown Cell 1 only—no code exists for Forward/Backward selection.
- **Files and Results:** `Wrapper_Methods.ipynb` defines the `ColumnTransformer` + `RFECV(..., scoring='f1', cv=StratifiedKFold(5))` + `LogisticRegression` pipeline and `plt.barh` RFE ranking chart, **but no outputs exist** because it has never been executed.

### Member 3 — Embedded Methods and Feature Importance
- **Required Theoretical Concepts:** Feature selection integrated directly into model training via regularization or split-impurity metrics: L1 regularization (`Lasso` / L1-penalized `LogisticRegression` driving weights to exact zero), L2 regularization (`Ridge` weight magnitude shrinkage), and tree-based feature importance (Gini/entropy impurity decrease and permutation importance in Random Forest / Gradient Boosting).
- **Required Implementation:** L1/L2 penalized models and tree-based feature importance on `X_train_encoded` (comparing L1 vs L2 coefficients and RF/tree importances, selecting important features, evaluating downstream CV & test F1).
- **Existing Implementation:** **Missing (Embedded Methods absent)**! Instead, [`member3 mypart3.py`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/member3%20mypart3.py) (510 lines, `Members/member 3/` has `.gitkeep` only) is a **misnamed Jupyter notebook JSON file** (`.py` extension containing JSON) that calls `RFECV` *"Member 3's wrapper notebook"* and merges Member 1's Filter methods + `Wrapper_Methods.ipynb` + a Section 9 top-`K=4` comparison. Zero L1/Lasso, L2/Ridge, or tree/RF importance code exists anywhere in the repo.
- **Files and Results:** `member3 mypart3.py` is **not executable as Python**, has **0 cell outputs**, and **does not implement Embedded Methods**.

### Member 4 — PCA
- **Required Theoretical Concepts:** Unsupervised linear feature extraction projecting correlated standardized features onto orthogonal eigenvectors of the covariance matrix ordered by decreasing eigenvalues; explained variance ratio, cumulative variance threshold (e.g., 95%), component loadings interpretation, scale sensitivity, and why maximum variance $\neq$ maximum class separability.
- **Required Implementation:** Training-only standardization, covariance/eigendecomposition + `sklearn.decomposition.PCA`, scree/cumulative variance plots, component loadings heatmap, 2D projection plot colored by target, and ideally downstream model evaluation on PCA components.
- **Existing Implementation:** **Implemented and verified** (for PCA extraction & visualization) in [`member4_pca (1).ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/member4_pca%20(1).ipynb) (`Members/member 4/` has `.gitkeep` only). Downstream classifier evaluation on `X_train_pca` / `X_test_pca` is **not implemented**.
- **Files and Results:**
  - `member4_pca (1).ipynb` saves `pca_explained_variance.csv` and 3 PNGs in `visualizations/`:
    - Verified `np.allclose(manual_ratio, evr) == True`.
    - `PC1` (`14.06%`), `PC2` (`13.56%`, cumulative `27.63%`), `PC1`–`PC12` reach **`96.19%`** ($\ge 95\%$, keeping `12` of `15` features); `PC13` reaches `100.00%`; `PC14` and `PC15` are **`0.0000`** (exact one-hot sum-to-1 collinearity).
    - Loadings heatmap shows `PC1`/`PC2` dominated by `gender_Female`/`gender_Male` (`±0.45`/`∓0.50`), `smoking_history_No Info` (`-0.43`), `age` (`0.37`/`0.35`), and `bmi` (`0.31`/`0.26`), with weak contributions from `HbA1c_level` (`0.11`/`0.16`) and `blood_glucose_level` (`0.12`/`0.16`).
    - 2D PCA scatter plot (5,000 sampled training rows) shows strong class overlap and distinct diagonal/parallel discrete stripes induced by categorical/binary variables.

### Member 5 — LDA
- **Required Theoretical Concepts:** Supervised linear dimensionality reduction maximizing Fisher's criterion $J(w) = \frac{w^T S_B w}{w^T S_W w}$ using target labels `y_train`; within-class ($S_W$) and between-class ($S_B$) scatter matrices; rank constraint $\le \min(d, C - 1)$ yielding `LD1` (`1` component) for binary `diabetes`; leakage-free fitting (`y_train` only).
- **Required Implementation:** Training-only encoding/scaling, manual $S_W$ and $S_B$, `LinearDiscriminantAnalysis(n_components=1)`, `LD1` weight inspection, 1D class distribution plot, and downstream classification evaluation (CV F1 + test F1).
- **Existing Implementation:** **Implemented but not verified on `main`** in [`member5_.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/member5_.ipynb) and its identical duplicate [`Members/member 5/member5_.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Members/member%205/member5_.ipynb) (`outputs: []`, `execution_count: null`). Note: deleted git commit `4bb2272:member5.ipynb` *was* executed earlier using 13 features (`drop='first'`).
- **Files and Results:**
  - `member5_.ipynb`: Unexecuted; includes `Pipeline([('lda', ...), ('clf', LogisticRegression)])` CV F1 comparison against 15-feature baseline.
  - Historical git commit `4bb2272:member5.ipynb` (13 features, direct `lda.predict`): Observed `X_train_prep` shape `(76916, 13)`, `X_train_lda` `(76916, 1)`, `S_W`/`S_B` `(13, 13)`, 1D KDE histogram showing shifted class distributions with overlap around `LD1 ∈ [-0.5, +1.5]`, `Test Accuracy: 0.9552`, and `diabetes=1` precision `0.86`, recall `0.59`, F1 `0.70` (`support=1696`).

### Member 6 — t-SNE and Local/Global Methods
- **Required Theoretical Concepts:** Dimensionality reduction vs manifold learning; local neighborhood preservation; high-dimensional Gaussian pairwise affinities $p_{j|i}, p_{ij}$; low-dimensional Student-$t$ ($df=1$) affinities $q_{ij}$ and the crowding problem; asymmetric KL divergence $KL(P \parallel Q)$; perplexity, learning rate, iterations, initialization, 2D embedding; global vs local structure; PCA vs LDA vs t-SNE vs LLE; why t-SNE is non-parametric visualization-only and global inter-cluster distances/sizes cannot be directly interpreted.
- **Required Implementation:** Training-only leakage-free preprocessing + stratified subsampling, 2D `TSNE` embedding across valid perplexity values colored by `diabetes` (and optionally clinical features), `LocallyLinearEmbedding` (`LLE`) comparison, and direct conceptual/visual comparison with Member 4 (`PCA`) and Member 5 (`LDA`).
- **Existing Implementation:** **None.**
- **Files and Results:** [`Members/member 6/.gitkeep`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Members/member%206/.gitkeep) only (0 bytes). Zero t-SNE or LLE imports, objects, or visualizations exist anywhere in the repo.
- **Missing Work and Dependencies:**
  - Depends on dataset file (`DATA.csv` / `diabetes_prediction_dataset.csv`), which is not checked into the repo.
  - Must align with team's deduplication + 80/20 stratified split (`random_state=42`) and address the Member 4 vs Member 3/5 scaling divergence (scaling all 15 columns vs scaling 6 numeric columns only).
  - Needs complete Member 6 notebook/module, perplexity sweep, LLE implementation, visualization assets, and comparative discussion against PCA (`member4_pca (1).ipynb`) and LDA (`member5_.ipynb`).

### Member 7 — Feature Selection, Feature Extraction, and Dimensionality Reduction
- **Required Theoretical Concepts:** Conceptual and empirical taxonomy contrasting **Feature Selection** (Filter, Wrapper, Embedded — preserves original interpretable axes) vs. **Feature Extraction** (`PCA` unsupervised variance, `LDA` supervised separation — creates linear combinations) vs. **Nonlinear Dimensionality Reduction / Manifold Visualization** (`t-SNE`, `LLE` — preserves local neighborhoods without parametric linear axes); trade-offs in interpretability, computational cost, variance vs discriminability, and downstream classifier generalization.
- **Existing Implementation:** **Missing** (`Members/member 7/.gitkeep` only). Small partial precursor exists in `member3 mypart3.py` Section 9 (comparing Filter top-4 vs RFECV, unexecuted) and `member5_.ipynb` Section 5 (LDA vs baseline, unexecuted), but no project-wide integration or FS vs FE vs DR synthesis exists.
- **Files and Results:** None.

### Member 8 — Scaling, Imbalanced Data, and SVM
- **Required Theoretical Concepts:** Distance/margin sensitivity of SVM ($w^T x + b = \pm 1$, margin $2/\|w\|$) to feature scales (`StandardScaler` vs `MinMaxScaler` vs unscaled); kernel trick (Linear, Polynomial, RBF $K(x,z)=\exp(-\gamma\|x-z\|^2)$); class imbalance pitfalls ("accuracy paradox" on 91.2%/8.8% split); `SMOTE` interpolation strictly inside CV training folds via `imblearn.pipeline.Pipeline` vs `class_weight='balanced'` vs undersampling; imbalanced evaluation metrics (Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix).
- **Required Implementation:** Experimental suite `E1`–`E7` from `paper/ML_Research_Project_Presentation.pptx` Slide 15 (evaluating Scaling × Imbalance × Feature Selection/PCA with SVM `SVC`, confusion matrices, ROC/PR curves) and dashboard integration if built.
- **Existing Implementation:** **Missing** (`Members/member 8/.gitkeep` only). `SVC`/`SVM`, `MinMaxScaler`, `SMOTE`, `class_weight`, `roc_auc_score`, `average_precision_score`, `confusion_matrix`, and `E1`–`E7` exist **only conceptually** in `ML_Research_Project_Presentation.pptx`. Also note **`imbalanced-learn` (`imblearn`) is not installed** in either local Python environment!
- **Files and Results:** None.

### Cross-Member Duplications, Dependencies, and Inconsistencies

1. **Duplicate / Overlapping Files:**
   - `member5_.ipynb` == `Members/member 5/member5_.ipynb` (exact duplicate).
   - `member3 mypart3.py` duplicates almost all of `Filter_Methods.ipynb` and `Wrapper_Methods.ipynb`.
2. **Classifier Mismatch:** PPTX (`Member 8` plan) specifies **SVM (`SVC`)** across `E1`–`E7`; implemented notebooks (`Wrapper_Methods.ipynb`, `member3 mypart3.py`, `member5_.ipynb`) use **`LogisticRegression(solver='liblinear')`** without SVM or SMOTE.
3. **Scaling Mismatch:** `member4_pca (1).ipynb` scales all **15** columns (including one-hot dummies); `Wrapper_Methods.ipynb`, `member3 mypart3.py`, and `member5_.ipynb` scale only the **6** numeric/binary columns.
4. **Member 6 Dependency Bottleneck:** Member 6 requires the dataset CSV and an explicit decision on scaling one-hot dummies vs numeric-only (both can be compared in Member 6's sensitivity check, while keeping the primary pipeline strictly aligned with the team's 80/20 split `random_state=42`).

---

## PART 6 — MEMBER 6: DETAILED TECHNICAL ANALYSIS

### A. Existing Work Audit for Member 6

| Check Item | Audit Finding (Directly Observed) |
| :--- | :--- |
| **Has t-SNE already been implemented?** | **No.** Zero occurrences across all tracked files (`grep` across all notebooks/scripts/PPTX returned 0 matches). |
| **Is there an existing `TSNE` import?** | **No.** `sklearn.manifold` is never imported anywhere in the project. |
| **Is there an existing `TSNE` object?** | **No.** |
| **Is there an existing t-SNE or LLE visualization?** | **No.** `Members/member 6/` contains only 0-byte `.gitkeep`. |
| **Which dataset and features are used elsewhere?** | `diabetes_prediction_dataset.csv` (`DATA.csv`), 8 predictors (`gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`) -> 15 one-hot encoded features (`13` in deleted `4bb2272:member5.ipynb`). |
| **What preprocessing is applied elsewhere?** | `drop_duplicates()` -> `train_test_split(test_size=0.20, stratify=y, random_state=42)` -> `StandardScaler` on 6 numeric/binary features + `OneHotEncoder` on 2 nominal features (M2/M3/M5) OR `pd.get_dummies` + `StandardScaler` on all 15 features (M4). |
| **Are labels used for coloring elsewhere?** | Yes: `member4_pca (1).ipynb` Cell 20 projects 5,000 sampled `X_train_s` rows onto `(PC1, PC2)` and colors by `y_train` (`0`: `tab:blue`, `1`: `tab:red`), explicitly noting labels are for coloring only. `member5_.ipynb` / deleted `member5.ipynb` color 1D `LD1` KDE histograms by `diabetes`. |
| **What hyperparameters are configured for t-SNE?** | **None** (not implemented). |

### B. Related Work Assessment (PCA, LDA, and LLE)

- **Member 4 (`PCA`) — Implemented and Verified (`member4_pca (1).ipynb`):**
  - Can reuse: Exact deduplication (`96,146` rows), 80/20 stratified split (`76,916` train / `19,230` test, `random_state=42`), and the **5,000-point training visualization pattern** (`Cell 20`) for direct side-by-side comparison between 2D PCA and 2D t-SNE/LLE!
  - Crucial caveat to account for: Member 4 scaled the 9 one-hot dummy columns (`gender_*`, `smoking_history_*`) with `StandardScaler`, which caused `PC1` and `PC2` (`27.63%` total variance) to organize along discrete demographic stripes (`pca_2d_projection.png`) rather than clinical `HbA1c_level` / `blood_glucose_level`.
- **Member 5 (`LDA`) — Implemented (`member5_.ipynb`, unverified on `main`; earlier 13-feature variant verified in git commit `4bb2272`):**
  - Can reuse: The exact `ColumnTransformer` preprocessing (`StandardScaler` on `NUMERIC_FEATURES`, `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on `CATEGORICAL_FEATURES`, producing 15 aligned features).
  - Crucial contrast: Because `diabetes` has $C = 2$ classes, `LDA` can produce at most $C - 1 = 1$ axis (`LD1`). Thus LDA **cannot** produce a native 2D scatter plot, whereas `PCA`, `t-SNE`, and `LLE` can all map to 2D. Comparing 2D PCA (unsupervised global linear), 1D LDA (supervised linear), 2D LLE (unsupervised local linear reconstruction), and 2D t-SNE (unsupervised probabilistic neighborhood) creates a textbook comparative narrative.
- **Existing `LLE` Implementation:** **None.** `LocallyLinearEmbedding` is absent from the repository and must be implemented by Member 6 alongside `TSNE`.
- **Inconsistencies Between M4 and M5 to Document & Handle:** M4 uses `pd.get_dummies` + `StandardScaler` on all 15 features; M5 (`member5_.ipynb`) uses `ColumnTransformer` scaling only the 6 numeric/binary features and keeping 9 one-hot indicators as `0`/`1`. For Euclidean-distance manifold methods (`t-SNE`, `LLE`), scaling one-hot dummies gives rare categories like `gender_Other` huge $z$-scores when present (`(1 - p)/\sqrt{p(1-p)} \gg 1$`), severely distorting Euclidean distances! Keeping one-hot indicators unscaled (or downweighting/comparing against M4's all-15 scaling as a documented ablation) is mathematically vital.

### C. Technical Requirements (Theoretical Foundations in Project Context)

1. **Dimensionality Reduction:** Mapping high-dimensional observations $X \in \mathbb{R}^{N \times d}$ (here $d = 15$ encoded features after one-hot encoding, or $d = 13$ non-redundant rank) into a lower-dimensional representation $Y \in \mathbb{R}^{N \times k}$ ($k = 2$ for 2D visualization) while preserving meaningful geometric or statistical structure.
2. **Local Neighborhood Preservation:** Instead of preserving large global pairwise Euclidean distances or global covariance directions (as PCA does), local manifold methods focus on preserving who each point's nearest neighbors are in $\mathbb{R}^d$ when embedded into $\mathbb{R}^2$. On our diabetes dataset, patients with similar age, BMI, HbA1c, glucose, and comorbidities should remain close neighbors in 2D.
3. **High-Dimensional Similarity ($p_{j|i}$ and $p_{ij}$):** In t-SNE, centered at point $x_i$, conditional similarity to neighbor $x_j$ is modeled via an isotropic Gaussian whose variance $\sigma_i^2$ adapts to local data density:
   $$p_{j|i} = \frac{\exp(-\|x_i - x_j\|^2 / 2\sigma_i^2)}{\sum_{k \neq i} \exp(-\|x_i - x_k\|^2 / 2\sigma_i^2)}, \quad p_{ii} = 0$$
   Symmetrized joint probabilities are $p_{ij} = \frac{p_{j|i} + p_{i|j}}{2N}$. Because Euclidean distance $\|x_i - x_j\|$ enters directly, unscaled `blood_glucose_level` (variance `1673.61`) would drown out `HbA1c_level` (variance `1.15`) unless features are scaled.
4. **Probability Distributions in t-SNE ($P$ vs. $Q$) & Crowding Problem:** In the 2D embedding $y_1, \dots, y_N \in \mathbb{R}^2$, t-SNE replaces the Gaussian with a **heavy-tailed Student-$t$ distribution with 1 degree of freedom (Cauchy)**:
   $$q_{ij} = \frac{(1 + \|y_i - y_j\|^2)^{-1}}{\sum_{k \neq l} (1 + \|y_k - y_l\|^2)^{-1}}, \quad q_{ii} = 0$$
   Because a 2D plane has far less volume than a 15D space ("crowding problem"), a Student-$t$ tail lets moderately distant high-D neighbors sit much farther apart in 2D without distorting local clusters.
5. **KL Divergence Objective:** t-SNE minimizes the Kullback–Leibler divergence from $Q$ to $P$:
   $$\mathcal{L} = \mathrm{KL}(P \parallel Q) = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$$
   Notice the **asymmetry**:
   - When $p_{ij}$ is large (true nearby points in 15D) and $q_{ij}$ is small (placed far apart in 2D), penalty is **huge** -> strongly preserves **local neighborhoods**.
   - When $p_{ij}$ is tiny (distant points in 15D) and $q_{ij}$ is moderate, penalty is **negligible** -> t-SNE does **not** enforce accurate global distances between far-apart clusters.
6. **Perplexity:** Defined as $\mathrm{Perp}(P_i) = 2^{H(P_i)}$, where $H(P_i) = -\sum_j p_{j|i}\log_2 p_{j|i}$ is Shannon entropy. Intuitively acts as a smooth measure of the effective number of nearest neighbors $\sigma_i$ adapts to. Too small perplexity ($\le 5$) fractures continuous manifolds into artificial micro-islands; very large perplexity puts more weight on broader/semi-global structure (up to sample limits: sklearn requires $\mathrm{perplexity} < N$).
7. **Learning Rate (`learning_rate`):** Gradient-descent step size updating 2D positions $y_i$. Too small traps points in compressed/poor local minima; too large causes points to explode into a uniform cloud. Modern `scikit-learn` (`1.7.2` / `1.8.0`) defaults to `'auto'` (`max(N / early_exaggeration / 4, 50)`).
8. **Number of Iterations (`max_iter`):** Optimization steps for gradient descent (including an initial *early exaggeration* phase multiplying $p_{ij}$ by `12.0` to form well-separated clusters). **Critical API note:** In `scikit-learn 1.7.2` and `1.8.0`, the parameter is **`max_iter`** (default `1000`), **not** `n_iter` (which has been removed). Optimization must run long enough for KL divergence to stabilize (check `tsne.kl_divergence_` and `tsne.n_iter_`).
9. **Random Initialization (`init` and `random_state`):** t-SNE's KL objective is non-convex. `init='random'` can produce different global rotations/arrangements across seeds, whereas `init='pca'` (the modern `sklearn` default) seeds 2D coordinates with the top 2 PCs, improving determinism and global structure preservation while `random_state=42` ensures exact reproducibility.
10. **2D Embedding:** Produces $Y \in \mathbb{R}^{N \times 2}$ strictly as a coordinate layout for visualization, **not** an orthogonal feature basis with loadings or explained variance.
11. **Local vs. Global Structure:**
    - **Global methods (PCA, LDA):** Use global summary matrices (full covariance $\Sigma$, global scatter $S_W, S_B$) to learn a single global linear projection $W \in \mathbb{R}^{d \times k}$. Distant points and inter-cluster distances reflect global linear variance or Fisher separation, and new unseen test points can be projected via `.transform()`.
    - **Local nonlinear methods (t-SNE, LLE):** Build neighborhoods ($k$-NN or Gaussian perplexity) around each point independently. They reveal curved manifolds, non-linear pockets, and multi-modal subclusters hidden by linear projections, at the expense of global distance fidelity and native out-of-sample `.transform()` (in `sklearn`, `TSNE` has only `fit_transform`, no `transform`; `LLE` has `transform` via weight reconstruction, though it should still be fit strictly on training data).

#### Comparative Summary: PCA vs. LDA vs. t-SNE vs. LLE

| Dimension | PCA (Member 4) | LDA (Member 5) | t-SNE (Member 6) | LLE (Member 6) |
| :--- | :--- | :--- | :--- | :--- |
| **Supervision** | Unsupervised | **Supervised** (uses `y_train`) | Unsupervised | Unsupervised |
| **Linearity** | Linear | Linear | **Nonlinear** | **Nonlinear** (piecewise local linear) |
| **Primary Focus** | **Global** variance maximization | **Global** between- vs within-class scatter ($S_B/S_W$) | **Local** probabilistic neighborhood preservation | **Local** geometric reconstruction weights ($x_i \approx \sum_j W_{ij} x_j$) |
| **Max Output Dim** | $\min(N, d)$ (15 here; 2 used for 2D plot) | $\le C - 1$ (**1D only** for binary `diabetes`) | Typically 2 or 3 (2D embedding) | $1 \le k < d$ (2D embedding) |
| **Objective / Math** | Eigendecomposition of $\Sigma$; maximize $\mathrm{Var}(Xw)$ | Generalized eigenproblem $S_B w = \lambda S_W w$ | Minimize $\mathrm{KL}(P \parallel Q)$ via gradient descent | Minimize $\sum_i \|x_i - \sum_j W_{ij}x_j\|^2$ then $\sum_i \|y_i - \sum_j W_{ij}y_j\|^2$ |
| **Out-of-Sample `.transform()`** | Yes (exact linear projection) | Yes (exact linear projection) | **No** (`fit_transform` only in `sklearn`) | Yes (approximated via neighbor weights, sensitive to noise) |
| **Role in Project** | Linear compression (`15 -> 12` PCs) & 2D global variance view | Supervised 1D class separation (`LD1`) & classifier feature | Exploratory 2D local cluster & non-linear structure visualization | Alternative deterministic spectral local manifold baseline vs t-SNE |

#### Why t-SNE Is Primarily a Visualization Technique (and Why Inter-Cluster Distances Mislead)

1. **No Parametric Mapping / No `.transform()`:** Standard `sklearn.manifold.TSNE` optimizes 2D coordinates directly rather than learning a mapping function $f(x)$, so it cannot seamlessly transform held-out `X_test` inside a supervised ML `Pipeline` for classification.
2. **Global Inter-Cluster Distances Are Not Metric Distances:** Due to asymmetric $\mathrm{KL}(P \parallel Q)$ and local perplexity normalization, t-SNE strongly enforces keeping close neighbors together while exerting almost zero penalty when unrelated distant clusters are placed close or far apart. Two clusters separated by twice the screen distance in a 2D t-SNE plot are **not** guaranteed to be twice as far apart in the 15D feature space.
3. **Cluster Sizes & Densities Are Equalized:** Perplexity adjusts $\sigma_i$ per point so dense regions expand and sparse regions contract; therefore, apparent cluster area/diameter in 2D reflects **point count and perplexity**, not true high-dimensional variance or density! (Changing `perplexity` or `early_exaggeration` can dramatically reshape apparent gaps between clusters.)

### D. Precise Implementation Plan for Member 6 (Plan Only — No Code Implemented)

| Plan Element | Exact Specification Aligned with Project |
| :--- | :--- |
| **1. Exact Dataset File** | `diabetes_prediction_dataset.csv` / `DATA.csv` (search `['DATA.csv', 'diabetes_prediction_dataset.csv', '/content/DATA.csv', '/content/diabetes_prediction_dataset.csv', 'data/DATA.csv', 'data/diabetes_prediction_dataset.csv']`). |
| **2. Exact Raw Predictors (8)** | `age`, `bmi`, `HbA1c_level`, `blood_glucose_level`, `hypertension`, `heart_disease`, `gender`, `smoking_history`. |
| **3. Target Column** | `diabetes` (`int`: `0` = No Diabetes, `1` = Diabetes). **Strict rule:** used *only* for stratification and post-hoc scatter coloring/metrics; never passed into `TSNE` or `LocallyLinearEmbedding`. |
| **4. Cleaning & Split (Anti-Leakage)** | Identical to team: `df = df_raw.drop_duplicates().dropna(subset=['diabetes']).copy()` (`96,146` rows) -> `train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)` yielding `X_train` (`76,916`) and sealed `X_test` (`19,230`). **Never touch `X_test` or `y_test` during t-SNE or LLE.** |
| **5. Subsampling Strategy (Compute & Parity)** | Running Barnes-Hut t-SNE (`O(N log N)`) and especially LLE sparse eigendecomposition on all `76,916` training rows is slow/memory-intensive and causes severe overplotting. Take a **stratified training subsample** via `train_test_split(X_train, y_train, train_size=5000, stratify=y_train, random_state=42)` (matching Member 4's `N = 5,000` 2D PCA plot size while preserving exact ~8.82% minority representation $\approx 441$ diabetic points), plus optionally `N = 10,000` as a scalability check. |
| **6. Scaling Necessity & Choice of Scaler** | **Mandatory.** Without scaling, `blood_glucose_level` (variance `1673.61`) and `age` (`504.58`) completely dominate Euclidean distances over `HbA1c_level` (`1.15`). **Primary pipeline:** Fit `ColumnTransformer([('numeric', StandardScaler(), NUMERIC_FEATURES), ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_FEATURES)])` strictly on `X_train` (aligned with M2/M3/M5, yielding 15 features where continuous/binary features have unit variance and one-hot indicators remain `0`/`1`). **Sensitivity ablation:** Also run a comparison using M4's all-15-scaled matrix (`StandardScaler` after `pd.get_dummies`) and/or continuous-only (`4` numeric features: `age`, `bmi`, `HbA1c_level`, `blood_glucose_level`) so Member 6 can show whether discrete categorical variables (`gender`, `smoking_history`) cause artificial manifold fragmentation! |
| **7. Valid Perplexity Values** | With `N = 5,000` (must satisfy `perplexity < N`), evaluate a systematic grid: **`[5, 15, 30, 50, 100]`** (5 tests local micro-neighborhoods; 30 is standard baseline; 50–100 tests broader/semi-global continuity). |
| **8. Additional `TSNE` Parameters** | `n_components=2`, `init='pca'`, `learning_rate='auto'`, `max_iter=1000` (NOT deprecated/removed `n_iter`), `metric='euclidean'`, `method='barnes_hut'`, `angle=0.5`, `random_state=42`. Log `kl_divergence_` and `n_iter_` for every run. |
| **9. `LocallyLinearEmbedding` Plan** | On the **exact same** scaled 5,000-point stratified training subsample, run `LocallyLinearEmbedding(n_components=2, n_neighbors=k, method='modified', random_state=42)` (testing `k ∈ {10, 15, 30, 50}`; note `method='modified'` or slight `reg` adjustment avoids rank-deficiency issues caused by discrete one-hot/binary features compared to `method='standard'`). |
| **10. Quantitative Local-vs-Global Check** | Compute `sklearn.manifold.trustworthiness(X_sub, Y_emb, n_neighbors=15)` across PCA-2D, LLE-2D, and t-SNE-2D (perplexity grid) to objectively quantify local neighborhood preservation without relying on eyeball inspection alone! |
| **11. Visualization Design** | (a) Multi-panel t-SNE perplexity sweep (`perplexity ∈ [5, 15, 30, 50, 100]`) colored by `diabetes` (`0` = muted blue `#1f77b4` with lower alpha `0.35`, **plot `1` = red `#d62728` on top** with higher alpha `0.75` and slightly larger marker so the 8.82% minority class is not occluded by 91.18% majority points!).<br>(b) Side-by-side 4-method comparison on identical 5,000-point `X_train` subset: `PCA (2D)` · `LDA (1D KDE)` · `LLE (2D)` · `t-SNE (2D)`.<br>(c) Feature-overlay t-SNE panels coloring the same 2D t-SNE coordinates by `HbA1c_level`, `blood_glucose_level`, `age`, `gender`, and `smoking_history` to reveal *what* drives the manifold clusters.<br>(d) Sensitivity comparison: all-15 encoded features (with/without dummy scaling) vs 4 continuous clinical features only. |

### E. Expected Results — Analytical Criteria (No Fabricated Outcomes)

Because t-SNE and LLE have **not** been executed on the project dataset yet, no empirical figures or accuracy/separation claims are fabricated here. Once executed, Member 6 should systematically examine and report:

1. **Class Separation vs. Overlap:** Whether the `diabetes = 1` (~8.82%) points concentrate into a coherent high-risk region/sub-manifold (as partially suggested by `LD1` in `4bb2272:member5.ipynb`) or disperse across demographic sub-islands, and where non-diabetic (`0`) and diabetic (`1`) neighborhoods overlap.
2. **Impact of One-Hot Categorical Stripes Seen in PCA:** `member4_pca (1).ipynb` Cell 20 revealed sharp parallel linear bands driven by `gender` and `smoking_history`. Once t-SNE/LLE runs, check whether those categorical variables split the 2D plane into separate demographic islands (each containing a diabetic edge/tip) versus forming a continuous clinical gradient when continuous features dominate.
3. **Local Neighborhood Structure & Potential Sub-Clusters:** Inspect via feature-overlay coloring whether diabetic points subdivide into distinct clinical sub-profiles (e.g., high `HbA1c_level` + high `blood_glucose_level` vs older age + hypertension/heart disease).
4. **Perplexity & `n_neighbors` Sensitivity:** Document how `perplexity = 5` vs `30` vs `100` alters fragment count, `kl_divergence_`, and `trustworthiness`, and contrast t-SNE's cluster clarity against LLE's potential boundary compression/collapsing or sensitivity to discrete binary features.
5. **Explicit Interpretation Caveats:** Clearly state in the notebook and slides that empty gaps or inter-cluster distances in 2D t-SNE/LLE do not represent true metric separation in 15D space, and that neither embedding was used as a test-set classifier feature without parametric extension.

---

## PART 7 — LIBRARIES AND ENVIRONMENT

### 7.1 Environment Inspection Summary

No `requirements.txt`, `pyproject.toml`, or `environment.yml` exists in the repository. Inspecting notebook metadata and the local system reveals **four different Python versions/environments** across contributors and the local workstation:

| Package / Runtime | Notebook Metadata Observed | Local System (`/usr/bin/python3`) | Local Conda (`ml_env`) | Required by Member 6? |
| :--- | :--- | :--- | :--- | :---: |
| **Python** | `3.11.0` (`Wrapper_Methods.ipynb`, `member3 mypart3.py`, `member5_.ipynb`); `3.13.14` (`member4_pca (1).ipynb`); Colab default (`Filter_Methods.ipynb`) | **`3.14.10`** | **`3.10.20`** | Yes (`3.10`–`3.12` recommended; `3.14` is very bleeding-edge for some wheel builds) |
| **`scikit-learn`** | Not printed | **`1.8.0`** | **`1.7.2`** | **Yes** (`TSNE`, `LocallyLinearEmbedding`, `trustworthiness`, `StandardScaler`, `OneHotEncoder`, `ColumnTransformer`, `train_test_split`) |
| **`numpy`** | Not printed | **`2.4.2`** | **`2.2.6`** | **Yes** |
| **`pandas`** | Not printed | **`2.3.3`** | **`2.3.3`** | **Yes** |
| **`matplotlib`** | `3.10.0` (embedded PNG metadata in `Filter_Methods.ipynb`) | **`3.10.8`** | **`3.10.9`** | **Yes** |
| **`seaborn`** | Used in `Filter_Methods.ipynb`, `member4_pca (1).ipynb`, `member5_.ipynb`, `member3 mypart3.py` | **NOT INSTALLED** | **`0.13.2`** | **Yes** (if using `sns.scatterplot`/`sns.histplot`; or use pure `matplotlib`) |
| **`scipy`** | Used in `Filter_Methods.ipynb`, `member4_pca (1).ipynb` | **`1.16.2`** | **`1.15.3`** | Indirectly (`sklearn` dependency) |
| **`imbalanced-learn` (`imblearn`)** | Required by PPTX Slides 8, 14, 15 (`SMOTE`, `ImbPipeline`) | **NOT INSTALLED** | **NOT INSTALLED** | Needed by **Member 8**, not Member 6 |
| **`xgboost`** | Mentioned conceptually as potential embedded/tree family | **`3.2.0`** | **`3.2.0`** | Optional (Member 3) |
| **`streamlit`** | Planned for Dashboard (PPTX Slide 16) | **`1.63.0`** | **NOT INSTALLED** | Planned integration only |
| **`jupyter` / `notebook`** | All deliverables are `.ipynb` | `jupyter` installed (`notebook` pkg absent) | `jupyter` installed (`notebook` pkg absent) | Needed to execute notebooks locally |

### 7.2 Compatibility Concerns & Critical API Findings

1. **System Python (`3.14.10`) Missing `seaborn`:** Running `Filter_Methods.ipynb`, `member4_pca (1).ipynb`, or `member5_.ipynb` on `/usr/bin/python3` will immediately crash with `ModuleNotFoundError: No module named 'seaborn'`. **Use conda environment `ml_env` (`/home/abdelrahman/.conda/envs/ml_env/bin/python`)**, which already has `numpy`, `pandas`, `scikit-learn 1.7.2`, `matplotlib 3.10.9`, `seaborn 0.13.2`, and `scipy 1.15.3`.
2. **Missing `imblearn` Everywhere:** Neither `base` nor `ml_env` has `imbalanced-learn` installed; Member 8 will fail on `SMOTE`/`ImbPipeline` until `imbalanced-learn` is installed and documented in a `requirements.txt`.
3. **`TSNE(..., n_iter=...)` Breaking Change Verified in Local `sklearn` (`1.7.2` and `1.8.0`):**
   - Verified directly via `inspect.signature(TSNE.__init__)` in both environments:
     ```
     TSNE: (self, n_components=2, *, perplexity=30.0, early_exaggeration=12.0,
            learning_rate='auto', max_iter=1000, n_iter_without_progress=300,
            min_grad_norm=1e-07, metric='euclidean', metric_params=None,
            init='pca', verbose=0, random_state=None, method='barnes_hut',
            angle=0.5, n_jobs=None)
     ```
   - `n_iter` does **not** exist in `sklearn 1.7.2` or `1.8.0` (removed after deprecation in 1.5). **Always use `max_iter=1000`** (or higher if needed), NOT `n_iter`.
4. **`LocallyLinearEmbedding` Signature Verified (`sklearn 1.7.2` and `1.8.0`):**
   ```
   LLE: (self, *, n_neighbors=5, n_components=2, reg=0.001, eigen_solver='auto',
         tol=1e-06, max_iter=100, method='standard', hessian_tol=0.0001,
         modified_tol=1e-12, neighbors_algorithm='auto', random_state=None, n_jobs=None)
   ```
5. **`OneHotEncoder(sparse_output=False)`:** Both `1.7.2` and `1.8.0` use `sparse_output` (old `sparse` parameter was removed in `sklearn 1.4`); `Filter_Methods.ipynb`, `member3 mypart3.py`, and `member5_.ipynb` already use `sparse_output=False` correctly, while `Wrapper_Methods.ipynb` omits it and converts via `.toarray()`.

---

## PART 8 — EXISTING RESULTS AND VISUALIZATIONS

Every existing table, metric, CSV artifact reference, and plot across the repository is cataloged below:

| Result / Visualization | Source File & Cell | Generating Code | What It Actually Shows (Observed) | Execution Verified? | Relevance to Member 6 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Raw Inspection & Summary Stats** | `Filter_Methods.ipynb` Cells 3, 5; `member4_pca (1).ipynb` Cells 2, 4 | `df_raw.shape`, `describe()`, `value_counts()` | `(100000, 9)`, `0` NaNs, `3854` duplicates, `96146` clean rows (`91.18%` / `8.82%`), `76916` train / `19230` test. | **Yes** | Establishes exact dataset properties & imbalance baseline. |
| **Chi-Square Table & Bar Chart** | `Filter_Methods.ipynb` Cells 9, 21 (`visualizations/chi_square.png`) | `chi2`, `chi2_contingency`, `sns.barplot` | `hypertension` (2810.28) > `heart_disease` (2245.61) > `smoking_history` (1392.04) > `gender` (128.17). | **Yes** | Identifies categorical association strength; explains why nominal vars matter less than glycemic markers. |
| **ANOVA F-Test Table & Bar Chart** | `Filter_Methods.ipynb` Cells 11, 21 (`visualizations/anova.png`) | `f_classif`, `sns.barplot` | `blood_glucose_level` (16762.24) > `HbA1c_level` (15119.77) > `age` (5887.31) > `bmi` (3671.75). | **Yes** | Key features to overlay on 2D t-SNE/LLE scatter plots. |
| **Mutual Information Table & Bar Chart** | `Filter_Methods.ipynb` Cells 13, 21 (`visualizations/mutual_information.png`) | `mutual_info_classif`, `sns.barplot` | Top: `HbA1c_level` (0.1336), `blood_glucose_level` (0.1152), `age` (0.0433), `bmi` (0.0245). | **Yes** | Confirms nonlinear + linear dominance of `HbA1c_level` & `blood_glucose_level`. |
| **Combined Filter Ranking & Shortlist CSVs** | `Filter_Methods.ipynb` Cells 15, 17 | `ranking.to_csv("feature_rankings.csv")`, `selected.to_csv("selected_features.csv")` | Side-by-side table + top-3 union: 6 features (`HbA1c_level`, `age`, `blood_glucose_level`, `heart_disease`, `hypertension`, `smoking_history`). Note: CSV files themselves are not committed in repo. | **Yes** (tables printed; CSV files not saved in git) | Reference feature priority. |
| **Supplementary Feature Variance Bar Chart** | `Filter_Methods.ipynb` Cell 19 (`visualizations/variance.png`) | `df[NUMERIC+BINARY].var().plot(kind='barh')` | Extreme scale mismatch: `blood_glucose_level` (`1673.61`), `age` (`504.58`), `bmi` (`45.80`), `HbA1c_level` (`1.15`), `hypertension` (`0.072`), `heart_disease` (`0.039`). | **Yes** (on full `df`) | **Direct proof** of why `StandardScaler` is mandatory before distance-based t-SNE/LLE. |
| **Supplementary Correlation Heatmap** | `Filter_Methods.ipynb` Cell 19 (`visualizations/correlation_heatmap.png`) | `sns.heatmap(df[corr_cols].corr())` | Weak pairwise predictor correlations (`r ≤ 0.34`), moderate target links (`glucose` 0.42, `HbA1c` 0.41, `age` 0.26). | **Yes** (on full `df`) | Explains why PCA fails to compress aggressively and why linear 2D projection underperforms. |
| **Target Distribution & Numeric Histograms** | `Filter_Methods.ipynb` Cell 21 (`target_distribution.png`, `numerical_distributions.png`) | `sns.countplot`, `df[NUMERIC].hist(bins=30)` | Confirms ~91.2%/8.8% skew, sharp `bmi=27.32` spike, discrete `HbA1c` & `glucose` test values, `age=80` cap spike. | **Yes** | Explains discrete banding / multi-modality to watch for in t-SNE/LLE. |
| **PCA Explained Variance Table, Scree & Cumulative Plot** | `member4_pca (1).ipynb` Cells 11, 13, 14 (`pca_explained_variance.png`) | `linalg.eigh`, `PCA()`, `ax.bar` + `ax.plot` | 12/15 PCs for `96.19%` variance; PC1+PC2 = `27.63%`; PC14=PC15=`0.0000`; `np.allclose` = `True`. | **Yes** | Essential baseline for Member 6's "PCA vs t-SNE" comparison. |
| **PCA Loadings Heatmap (PC1–PC3)** | `member4_pca (1).ipynb` Cell 18 (`pca_loadings.png`) | `sns.heatmap(loadings)` | `PC1`–`PC3` driven by `gender_Female`/`Male` (`±0.45`/`∓0.50`) and `smoking_history_never` (`0.73` on PC3) due to dummy scaling. | **Yes** | Directly informs Member 6's choice on scaling one-hot dummies vs continuous features! |
| **PCA 2D Projection Scatter (5,000 samples)** | `member4_pca (1).ipynb` Cell 20 (`pca_2d_projection.png`) | `PCA(n_components=2)` + `sns.scatterplot` | Shows ~5–6 parallel diagonal stripes with severe overlap between `diabetes=0` and `1` across the plane. | **Yes** | **Primary visual comparison benchmark** for Member 6's 2D t-SNE & LLE plots! |
| **RFECV Selected Features, CV F1, Test F1 & Ranking Plot** | `Wrapper_Methods.ipynb` Cells 4–7; `member3 mypart3.py` Cells 11–18 | `RFECV`, `cross_val_score`, `classification_report`, `plt.barh` | **No outputs present.** | **No** | No verified baseline F1 yet from repo notebooks. |
| **LDA 1D Projection Plot & Classification Report (13 features)** | Deleted git commit `4bb2272:member5.ipynb` Cells 5, 7 | `LinearDiscriminantAnalysis(n_components=1)`, `sns.histplot`, `classification_report` | Test Accuracy `0.9552`, `diabetes=1` (`support=1696`) Precision `0.86`, Recall `0.59`, F1 `0.70`; clear shift in 1D KDE with central overlap. | **Historical only** (deleted from `main`) | Shows linear supervised separability limit (`1` component) to contrast against 2D nonlinear t-SNE/LLE. |
| **Aligned 15-feature LDA + LogReg CV F1** | `member5_.ipynb` Cells 3–6 | `Pipeline([('lda', ...), ('clf', LogisticRegression)])`, `sns.histplot` | **No outputs present on `main`.** | **No** | Needs execution by Member 5 before final team table. |
| **t-SNE Plots / LLE Plots / SVM / SMOTE / Confusion Matrices / ROC-PR** | N/A | N/A | **None exist** (`ML_Research_Project_Presentation.pptx` has 12 synthetic/conceptual diagrams only). | **No** | **Entirely missing.** |

---

## PART 9 — ISSUES AND RECOMMENDATIONS

### Verified Issues (Directly Observed in Files)

#### Critical Severity
1. **`member3 mypart3.py` Is Not Valid Python and Does Not Implement Embedded Methods**
   - **Location:** [`member3 mypart3.py`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/member3%20mypart3.py) (lines 1–511).
   - **Evidence:** Raw IPYNB JSON saved with `.py` extension; implements Filter + RFECV (duplicating M1 and M2) with zero L1/L2/tree embedded selection and zero execution outputs.
   - **Recommendation:** Rename/move to an `.ipynb` file (or extract pure Python) if preserved as a Filter+Wrapper comparison, and have Member 3 implement genuine **Embedded Methods** (L1 `LogisticRegression` / `Lasso`, L2 `Ridge`, and `RandomForestClassifier` / `XGBoost` feature importance).
2. **Dataset CSV Completely Absent from Project Workspace & Inconsistent Load Paths**
   - **Evidence:** Neither `DATA.csv` nor `diabetes_prediction_dataset.csv` exists anywhere in the repo (`.gitignore` excludes `data/`, `dataset/`, `datasets/`), and `Filter_Methods.ipynb` hardcodes `/content/DATA.csv`.
   - **Recommendation:** Document exact dataset download source/checksum in a `README.md`, standardize a `data/` path across all scripts/notebooks, and keep `data/` gitignored.
3. **Entire Downstream Modeling, Imbalance, Scaling, Integration, and Member 6/7/8 Pipelines Are Missing**
   - **Evidence:** `Members/member 6/`, `Members/member 7/`, `Members/member 8/`, and all `src/` modules contain only 0-byte `.gitkeep` files. Zero `TSNE`, `LLE`, `SMOTE`, `MinMaxScaler`, `SVC`, confusion matrix, or ROC/PR code exists despite being core project deliverables in the PPTX and 8-member roster.
   - **Recommendation:** Prioritize Member 6 (`t-SNE`/`LLE`), Member 3 (Embedded), and Member 8 (`Scaling`/`SMOTE`/`SVM` `E1`–`E7`) first, then Member 7's synthesis.

#### High Severity
4. **Preprocessing Scaling Inconsistency Between Member 4 (`PCA`) and Members 2/3/5 (`RFECV` / `LDA`)**
   - **Location:** [`member4_pca (1).ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/member4_pca%20(1).ipynb#L297-L345) vs. [`Wrapper_Methods.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Wrapper_Methods.ipynb#L108-L120) & [`member5_.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/member5_.ipynb#L90-L100).
   - **Evidence:** Member 4 scales all **15** features (inflating rare categorical dummy variance so gender/smoking dominate PC1/PC2); Members 2/3/5 scale only the **6** numeric/binary features and keep 9 one-hot indicators in `{0, 1}`.
   - **Recommendation:** Standardize a single shared preprocessing module (`src/preprocessing/`) and explicitly test dummy-scaling sensitivity in PCA and Member 6 (t-SNE/LLE).
5. **Multiple Notebooks Unexecuted on `main` (`Wrapper_Methods.ipynb`, `member3 mypart3.py`, `member5_.ipynb`)**
   - **Evidence:** All three have `outputs: []` and `execution_count: null`. Even `member4_pca (1).ipynb` has `execution_count: null` on Cells 2, 9, and 13 despite printed outputs.
   - **Recommendation:** Re-run every final notebook cleanly top-to-bottom (`Restart & Run All`) on the canonical dataset and commit verified outputs.
6. **CV Preprocessing Leakage in `Wrapper_Methods.ipynb`, `member3 mypart3.py`, and `member5_.ipynb`**
   - **Evidence:** `preprocessor.fit_transform(X_train)` is executed *before* 5-fold `StratifiedKFold` CV (`RFECV` and `cross_val_score`), meaning validation folds inside CV rely on scaling statistics computed across all training folds.
   - **Recommendation:** Wrap `ColumnTransformer` inside `sklearn.pipeline.Pipeline` (and `imblearn.pipeline.Pipeline` when using SMOTE) so scaling/encoding/resampling refit cleanly inside every CV fold.
7. **Classifier & Experiment Plan Disconnect (`LogisticRegression` vs. PPTX `SVM` `E1`–`E7`)**
   - **Evidence:** PPTX (`Slides 4–6, 15`) commits to `SVM` (`SVC`) and experiments `E1`–`E7`, whereas M2/M3/M5 notebooks use `LogisticRegression`.
   - **Recommendation:** Align the team on whether `LogisticRegression` is a fast baseline alongside Member 8's `SVC` experiments, and ensure the final report/presentation matches the implemented model(s).

#### Medium Severity
8. **Missing `requirements.txt` and Environment Mismatch**
   - **Evidence:** No dependency file exists; system Python (`3.14.10`) lacks `seaborn` and `imbalanced-learn`; `ml_env` (`3.10.20`) lacks `imbalanced-learn` and `streamlit`.
   - **Recommendation:** Add `requirements.txt` pinning compatible versions (`scikit-learn>=1.7`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `imbalanced-learn`, `streamlit`) and note `TSNE(..., max_iter=...)`.
9. **Exploratory Variance & Correlation Computed on Full `df` Instead of `X_train`**
   - **Location:** [`Filter_Methods.ipynb`](file:///run/media/abdelrahman/01DC8FF7ED1088501/linux%20files/college%20projects/Research%20project/Research-Project/Filter_Methods.ipynb) Cell 19.
   - **Recommendation:** Compute supplementary correlation/variance on `X_train` (or explicitly label full-`df` EDA as non-modeling descriptive inspection).
10. **Collinear One-Hot Dummies Without `drop='first'`**
    - **Evidence:** `PC14` and `PC15` have zero variance (`0.0000`) in `member4_pca (1).ipynb` Cell 13.
    - **Recommendation:** Keep `handle_unknown='ignore'` consistent across all members, or switch uniformly to `drop='first'` (13 features) with explicit team agreement.
11. **Duplicated Files and Unused Repository Scaffolding**
    - **Evidence:** Root vs `Members/member 5/member5_.ipynb` duplicate; `src/*`, `configs/`, `experiments/`, `results/`, `notebooks/` completely unused; awkward filename `member4_pca (1).ipynb`.
    - **Recommendation:** Consolidate canonical notebooks inside `Members/member <N>/` or `notebooks/`, remove duplicates, and put shared split/preprocessing helpers in `src/preprocessing/`.

#### Low Severity
12. **Member 2 vs Member 3 Attribution Ambiguity & Forward/Backward Code Omission**
    - `Wrapper_Methods.ipynb` lacks code for Forward Selection and Backward Elimination (only `RFECV` is coded), and `member3 mypart3.py` misattributes RFECV to Member 3.
13. **PPTX Briefing Slide 17 Role Names Differ from Actual 8-Member Tasks**
    - Update Slide 17 before final defense so role numbers match the actual 8-member deliverables.
14. **Redundant `PCA` Refit in `member4_pca (1).ipynb` Cell 20**
    - Refits `PCA(n_components=2)` when `pca` fitted in Cell 13 already contains the top 2 components.

### Potential Concerns / Unverified Risks (Requires Dataset Execution to Confirm)

- **Conflicting Duplicate Features (`X` identical, `y` opposite):** `drop_duplicates()` drops rows identical across *all 9 columns*. If identical 8-feature profiles have both `diabetes=0` and `diabetes=1`, `LocallyLinearEmbedding` (`n_neighbors` distance = 0) can produce singular local Gram matrices unless `method='modified'` or `reg` is properly configured.
- **Discrete `HbA1c_level` / `blood_glucose_level` Grids and `bmi=27.32` Spike:** Because these continuous fields take discrete/imputed values, `t-SNE` at low perplexity (`perplexity=5`) may collapse identical clinical profiles into tight micro-clusters.
- **SVM / Kernel Runtime on `76,916` Training Rows:** Note for Member 8: `sklearn.svm.SVC(kernel='rbf')` scales quadratically/cubically ($O(N^2)$ to $O(N^3)$) on 76,916 training samples (especially after SMOTE oversampling `~140,000` rows!), so Member 8 will need `LinearSVC`, `Nystroem`/`RBFSampler`, `cache_size` tuning, or careful runtime planning.

---

## PART 10 — FINAL EXECUTION ROADMAP FOR MEMBER 6

### 1. What You Must Understand Theoretically
- Distinction between **Feature Selection** (keeps original axes), **Feature Extraction** (linear global combinations: PCA, LDA), and **Nonlinear Manifold Embedding** (local neighborhood preservation: t-SNE, LLE).
- Exact math of **t-SNE**: Gaussian conditional $p_{j|i}$, symmetrized $p_{ij}$, perplexity ($2^{H(P_i)}$), Student-$t$ ($df=1$) $q_{ij}$ solving the crowding problem, asymmetric $\mathrm{KL}(P \parallel Q)$, early exaggeration, `learning_rate`, `max_iter`, and `init='pca'`.
- Exact math of **LLE**: $k$-NN local linear reconstruction weights $W_{ij}$ ($\sum_j W_{ij}=1$) invariant to translation/rotation/scaling, followed by bottom eigenvectors of $(I - W)^T(I - W)$.
- Why **PCA vs. LDA vs. t-SNE vs. LLE** behave differently on our 15D imbalanced diabetes dataset, and why t-SNE inter-cluster distances and cluster sizes must **not** be over-interpreted.

### 2. What Already Exists and Can Be Reused
- **Cleaning & Split Protocol:** `df_raw.drop_duplicates().dropna(subset=['diabetes'])` (`96,146` rows) -> `train_test_split(..., test_size=0.20, stratify=y, random_state=42)` (`76,916` train / `19,230` test).
- **Preprocessing Pattern:** Team's `ColumnTransformer` (`StandardScaler` on 6 numeric/binary + `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` on `gender`, `smoking_history`) from `member5_.ipynb` / `member3 mypart3.py`.
- **PCA 2D Benchmark Logic:** Member 4's `N = 5,000` training-sample 2D scatter plot (`member4_pca (1).ipynb` Cell 20) — replicate its exact size (`5,000`, upgraded to **stratified** sampling) for a fair apples-to-apples visual comparison!

### 3. What You Still Need to Implement
1. **Acquire & verify dataset locally** (`DATA.csv` / `diabetes_prediction_dataset.csv`) inside gitignored `data/`.
2. **Leakage-free preprocessing + stratified 5,000-row training subsample** (ensuring ~441 diabetic cases are preserved).
3. **2D t-SNE implementation** (`sklearn.manifold.TSNE` with `max_iter=1000`, `init='pca'`, `learning_rate='auto'`, `random_state=42`) across a **perplexity sweep** (`[5, 15, 30, 50, 100]`), logging `kl_divergence_` and runtime.
4. **2D LLE implementation** (`sklearn.manifold.LocallyLinearEmbedding` with `method='modified'`, testing `n_neighbors ∈ [10, 15, 30, 50]`).
5. **Sensitivity ablation** comparing: (a) team's 15-feature encoding (dummies unscaled `0`/`1`), (b) Member 4's 15-feature all-scaled matrix, and (c) 4 continuous clinical features only (`age`, `bmi`, `HbA1c_level`, `blood_glucose_level`).
6. **Quantitative neighborhood check** (`trustworthiness(..., n_neighbors=15)`) comparing PCA-2D, LLE-2D, and t-SNE-2D.
7. **Publication-ready figures** with minority class plotted on top + clinical feature overlays (`HbA1c_level`, `blood_glucose_level`, `age`, `gender`, `smoking_history`).

### 4. Files You Should Create or Modify Eventually (After Audit Approval)
- **Create:** `Members/member 6/member6_tsne_local_global.ipynb` (canonical fully executed notebook with outputs and narrative).
- **Optional modular extraction (coordinate with team):** `src/feature_extraction/manifold_viz.py` (clean functions if team populates `src/`).
- **Save generated figures (gitignored or in `results/` if team approves):** e.g., `results/member6_tsne_perplexity_grid.png`, `results/member6_pca_lda_lle_tsne_comparison.png`, `results/member6_tsne_feature_overlays.png`, `results/member6_scaling_ablation.png`.

### 5. Which Team Members to Coordinate With
- **Member 4 (`rawan-amrr`) & Member 5 (`Maryam Salem`):** Agree on whether all-15 dummy scaling (M4) vs numeric-only scaling (M5) is canonical, and request re-execution of `member5_.ipynb` so you have verified `LD1` metrics/plots for the PCA vs LDA vs LLE vs t-SNE comparison.
- **Member 7 (Synthesis):** Supply your 2D t-SNE/LLE plots, `trustworthiness` table, and "Why t-SNE is visualization-only (non-parametric)" explanation for the FS vs FE vs DR synthesis.
- **Team Lead (`Mazen Alhadah`):** Confirm dataset placement (`data/DATA.csv`), shared conda/pip `requirements.txt`, and alignment between PPTX slides (`LogisticRegression` vs `SVM`).

### 6. How to Validate Your Implementation
- Assert zero overlap between `X_train` and `X_test` indices and verify `X_test` is **never** passed to scaler, `TSNE`, or `LLE`.
- Verify `y_train` is **never** passed to `TSNE.fit_transform` or `LLE.fit_transform` (unsupervised check; used strictly for coloring).
- Verify `n_iter_ < max_iter` or stabilized `kl_divergence_` (confirm convergence).
- Check `sklearn.manifold.trustworthiness` score against PCA-2D baseline to quantitatively prove local neighborhood preservation.
- Verify reproducibility across runs with `random_state=42` and stability across perplexities `15`–`50`.

### 7. Figures and Results to Prepare
1. **Figure 1:** Perplexity Grid (`perplexity = 5, 15, 30, 50, 100`) on stratified 5,000 training samples colored by `diabetes`.
2. **Figure 2:** Side-by-Side Dimensionality Reduction Comparison: `2D PCA` (Global Linear Unsupervised) vs `1D LDA` (Global Linear Supervised) vs `2D LLE` (Local Linear Reconstruction) vs `2D t-SNE` (Local Nonlinear Probabilistic).
3. **Figure 3:** t-SNE Feature Overlays (`HbA1c_level`, `blood_glucose_level`, `age`, `gender`, `smoking_history`) explaining cluster structure.
4. **Figure 4:** Scaling / Feature-Set Ablation (Numeric-only scaling + 0/1 dummies vs All-15 scaled vs 4 Continuous-only).
5. **Table 1:** Quantitative Comparison Table (`Method`, `Type`, `Supervised?`, `Preserves`, `Dimensions`, `KL Divergence / Reconstruction Error`, `Trustworthiness @ k=15`, `Supports .transform()?`).

### 8. What to Explain During the Presentation
1. **The Limitation Revealed by Member 4's PCA:** 2D PCA captures only 27.63% variance and shows heavy class overlap + demographic stripes—motivating nonlinear local manifold methods.
2. **How t-SNE & LLE Work Intuitively:** Local neighborhood probabilities (Gaussian -> Student-$t$ / KL divergence) vs local linear patch reconstruction (LLE) vs global variance (PCA) vs global class scatter (LDA).
3. **Empirical Insights from Your 2D Plots:** Show where diabetic cases localize, how categorical features (`gender`, `smoking_history`) vs clinical markers (`HbA1c_level`, `blood_glucose_level`) shape the manifold, and why perplexity matters.
4. **Critical Methodological Warning (Demonstrates Senior Rigor):** Explain clearly why t-SNE cannot replace PCA/LDA inside an SVM/LogisticRegression `Pipeline` (no `.transform()`) and why inter-cluster whitespace cannot be read as true global distance.

### Deliverable Checklist for Member 6
- [ ] Local copy of `diabetes_prediction_dataset.csv` verified (`100,000 × 9` raw -> `96,146` deduplicated).
- [ ] `ml_env` conda environment tested (or `seaborn` installed if using base).
- [ ] `Members/member 6/member6_tsne_local_global.ipynb` created and **executed top-to-bottom** with zero errors.
- [ ] Zero test-set leakage (`X_test` untouched) and `max_iter` (not `n_iter`) used cleanly.
- [ ] Perplexity sweep (`5, 15, 30, 50, 100`) + `init='pca'` + `random_state=42` completed and KL convergence checked.
- [ ] `LocallyLinearEmbedding` (`LLE`) implemented and compared visually + via `trustworthiness`.
- [ ] Scaling ablation (numeric-only scaled vs all-15 scaled vs continuous-only) documented.
- [ ] Side-by-side PCA vs LDA vs LLE vs t-SNE comparison figure and summary table prepared for slides & Member 7.

---

## PART 11 — HANDOFF SUMMARY FOR ANOTHER AI ASSISTANT

Copy-ready self-contained project state for seamless continuation:

- **Project Name & Objective:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization* (`https://github.com/MazenAlhadah/Research-Project`, branch `main` @ `539cc34`). Investigates how data quality, encoding, scaling, class imbalance, feature selection, and feature extraction/DR affect downstream binary classification generalization without data leakage.
- **Dataset Details:** `diabetes_prediction_dataset.csv` (`DATA.csv`) — **NOT stored in the repo** (`.gitignore` excludes `data/`, `dataset/`, `datasets/`). Verified via executed notebook outputs: raw shape `(100000, 9)`, `0` NaNs, `3,854` exact duplicates, **`96,146` deduplicated rows**. Predictors (8): `gender` (`object`, 3 cats: `Female`/`Male`/`Other`), `age` (`float64`), `hypertension` (`int64`, 0/1), `heart_disease` (`int64`, 0/1), `smoking_history` (`object`, 6 cats incl. `'No Info'`=35,816 raw), `bmi` (`float64`, modal spike at `27.32`), `HbA1c_level` (`float64`), `blood_glucose_level` (`int64`). Target: `diabetes` (`int64`, raw 91.50%/8.50%; deduplicated **91.18% `0` / 8.82% `1`**). Stratified 80/20 split (`random_state=42`): **76,916 train / 19,230 test**.
- **Project Structure:** Root holds contributor files (`Filter_Methods.ipynb`, `Wrapper_Methods.ipynb`, `member3 mypart3.py` [misnamed IPYNB JSON!], `member4_pca (1).ipynb`, `member5_.ipynb`). `Members/member 5/member5_.ipynb` duplicates root `member5_.ipynb`. `Members/member 1..4,6..8/`, `src/*`, `configs/`, `experiments/`, `notebooks/`, `results/` have **only `.gitkeep`**. `paper/ML_Research_Project_Presentation.pptx` is a 18-slide conceptual briefing deck with zero real results.
- **Preprocessing Pipeline (Current Team Convention vs. Divergence):** `drop_duplicates()` -> `dropna(subset=['diabetes'])` -> `train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)`. M2/M3/M5 use `ColumnTransformer` with `StandardScaler` on the **6 numeric/binary** cols + `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` (no `drop='first'`) on `gender` & `smoking_history` = **15 features**. **Divergence:** M4 (`member4_pca (1).ipynb`) uses `pd.get_dummies` then `StandardScaler` on **all 15** features (inflating dummy variance, causing demographic dominance in PC1/PC2 and 2 zero-variance PCs `PC14`/`PC15`).
- **Eight-Member Status:**
  - **M1 (Filter):** `Filter_Methods.ipynb` — **Implemented & verified** (Chi2, ANOVA, MI).
  - **M2 (Wrapper):** `Wrapper_Methods.ipynb` — **Implemented (RFECV only), unverified** (0 outputs; Forward/Backward missing).
  - **M3 (Embedded):** **Missing!** `member3 mypart3.py` is IPYNB JSON merging M1 Filter + M2 RFECV; zero Lasso/Ridge/Tree importance exists.
  - **M4 (PCA):** `member4_pca (1).ipynb` — **Implemented & verified** (12/15 PCs = 96.19% var, 2D PCA plot on 5,000 train rows; no classifier eval).
  - **M5 (LDA):** `member5_.ipynb` — **Implemented, unverified on `main`** (S_W, S_B, `LD1`, LogReg 5-fold CV F1; predecessor `4bb2272:member5.ipynb` was executed on 13 features: 95.52% acc, 0.70 pos F1).
  - **M6 (t-SNE & Local/Global):** **Missing** (`Members/member 6/.gitkeep` only). Zero `TSNE` or `LLE` code exists.
  - **M7 (FS/FE/DR Synthesis):** **Missing** (`Members/member 7/.gitkeep` only).
  - **M8 (Scaling/Imbalance/SVM):** **Missing** (`Members/member 8/.gitkeep` only). No `MinMaxScaler`, `SMOTE`, `class_weight`, `SVC`, or PPTX `E1`–`E7`.
- **Exact Status of Member 6:** Not started. Must implement leakage-free `TSNE` (`max_iter=1000`, `init='pca'`, `learning_rate='auto'`, `random_state=42`, perplexity sweep e.g. `[5, 15, 30, 50, 100]`) and `LocallyLinearEmbedding` (`method='modified'`) on a **stratified training subsample** (e.g., `N=5,000` matching M4's 2D plot), strictly on training data (`X_test` untouched), using `ml_env` (or installing `seaborn`).
- **Key File Paths & Symbols:**
  - `Filter_Methods.ipynb`: `NUMERIC_FEATURES`, `NOMINAL_FEATURES`, `BINARY_FEATURES`, `chi_df`, `anova_df`, `mi_df`, `ranking`.
  - `Wrapper_Methods.ipynb` & `member3 mypart3.py`: `preprocessor`, `RFECV`, `make_model()` (`LogisticRegression(max_iter=2000, solver='liblinear', random_state=42)`), `cv` (`StratifiedKFold(5, shuffle=True, random_state=42)`).
  - `member4_pca (1).ipynb`: `pca_scaler`, `cov_matrix`, `linalg.eigh`, `pca`, `n_95` (=12), `pca_final`, `pca_2d`, `loadings`.
  - `member5_.ipynb`: `preprocessor`, `lda` (`LinearDiscriminantAnalysis(n_components=1)`), `S_W`, `S_B`, `lda_weights`, `lda_pipeline`.
- **Dependencies & Environment:** No `requirements.txt`. System Python `3.14.10` has `sklearn 1.8.0`, `numpy 2.4.2`, `pandas 2.3.3`, `matplotlib 3.10.8`, `scipy 1.16.2`, **NO `seaborn`**, **NO `imblearn`**. Conda env **`ml_env`** (`/home/abdelrahman/.conda/envs/ml_env/bin/python`, Python `3.10.20`) has `sklearn 1.7.2`, `numpy 2.2.6`, `pandas 2.3.3`, `matplotlib 3.10.9`, **`seaborn 0.13.2`**, `scipy 1.15.3`, **NO `imblearn`**. **API alert:** Both `sklearn 1.7.2` and `1.8.0` removed `n_iter` from `TSNE` — **must use `max_iter`**.
- **Known Issues:** Missing dataset CSV; `member3 mypart3.py` wrong extension & missing Embedded Methods; M4 vs M5 scaling mismatch on one-hot dummies; unexecuted M2/M3/M5 notebooks; pre-CV preprocessing fit in M2/M3/M5; `LogisticRegression` vs PPTX `SVC` mismatch; absent `src/` usage & missing `imblearn`.
- **Recommended Next Actions:** (1) Place `DATA.csv` / `diabetes_prediction_dataset.csv` in gitignored `data/`; (2) Activate `ml_env`; (3) Build and execute `Members/member 6/member6_tsne_local_global.ipynb` per Section 6D plan; (4) Coordinate with M4/M5 on dummy scaling and re-running `member5_.ipynb`, and flag M3/M8 gaps to the team lead.
