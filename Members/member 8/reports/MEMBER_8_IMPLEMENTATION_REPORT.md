# Member 8 — Implementation Report: Feature Scaling, Imbalanced Data Handling, and SVM

**Project:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization*  
**Notebook:** [`Members/member 8/notebook/member8_scaling_imbalance_svm.ipynb`](../notebook/member8_scaling_imbalance_svm.ipynb)  
**Zero-Leakage Verification:** Stratified 80/20 split (`76,916` train / `19,230` test, `random_state=42`) verified bit-for-bit against `data/processed/member6/`. All scalers, `SMOTE`, `SelectKBest`, and `PCA` run inside `imblearn.pipeline.Pipeline` (`ImbPipeline`), ensuring zero validation-fold or test-set leakage.

---

## 1. Track A — PPTX Experiments `E1`–`E7` (Full `76,916` Train, 5-Fold Leak-Free CV & Held-Out Test)

| Experiment | Scaling | Imbalance | Features | Mean CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC | Confusion Matrix `(TN, FP, FN, TP)` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **E1** | None | None | All 15 | `0.7232` | `0.9592` | `0.8918` | `0.6120` | `0.7259` | `0.9595` | `0.8153` | `(17408, 126, 658, 1038)` |
| **E2** | `StandardScaler` | None | All 15 | **`0.7245`** | **`0.9597`** | `0.8939` | `0.6162` | **`0.7295`** | `0.9595` | **`0.8166`** | `(17410, 124, 651, 1045)` |
| **E3** | `MinMaxScaler` | None | All 15 | `0.7241` | `0.9596` | `0.8944` | `0.6144` | `0.7284` | `0.9595` | `0.8165` | `(17411, 123, 654, 1042)` |
| **E4** | `StandardScaler` | `SMOTE` | All 15 | `0.5811` | `0.8846` | `0.4255` | **`0.8827`** | `0.5742` | **`0.9600`** | `0.8161` | `(15513, 2021, 199, 1497)` |
| **E5** | `StandardScaler` | `class_weight='balanced'` | All 15 | `0.5797` | `0.8848` | `0.4258` | `0.8797` | `0.5738` | **`0.9600`** | `0.8159` | `(15522, 2012, 204, 1492)` |
| **E6** | `StandardScaler` | `SMOTE` | `SelectKBest(k=6)` | `0.5751` | `0.8808` | `0.4165` | `0.8774` | `0.5648` | `0.9593` | `0.8148` | `(15449, 2085, 208, 1488)` |
| **E7** | `StandardScaler` | `SMOTE` | `PCA(95%)` | `0.5793` | `0.8843` | `0.4246` | `0.8779` | `0.5724` | `0.9598` | `0.8153` | `(15516, 2018, 207, 1489)` |

---

## 2. Track B — Non-Linear SVM Kernels (`RBF` & `Poly`) and Scaling Sensitivity (Held-Out Test `n=19,230`)

| Experiment | Train Size | Scaling | Imbalance | Kernel | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Fit Time (s) |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full_SVC_RBF` | `76,916` | `StandardScaler` | None | `RBF` | `0.9626` | `0.9701` | `0.5938` | `0.7366` | `0.9296` | `0.8135` | `21.88s` |
| `Full_SVC_Poly3` | `76,916` | `StandardScaler` | None | `Poly (d=3)` | **`0.9640`** | **`0.9808`** | `0.6038` | **`0.7474`** | `0.9474` | **`0.8263`** | `28.75s` |
| `Full_SVC_RBF_Bal` | `76,916` | `StandardScaler` | `class_weight='balanced'` | `RBF` | `0.8835` | `0.4253` | **`0.9151`** | `0.5807` | **`0.9643`** | `0.8147` | `99.29s` |
| `Sub15k_NoScale_RBF` | `15,000` | `None` | None | `RBF` | `0.9423` | `1.0000` | `0.3455` | `0.5136` | `0.9458` | `0.7614` | `0.83s` |
| `Sub15k_Std_Linear` | `15,000` | `StandardScaler` | None | `Linear` | `0.9596` | `0.9021` | `0.6085` | `0.7268` | `0.9579` | `0.8135` | `0.87s` |
| `Sub15k_Std_RBF` | `15,000` | `StandardScaler` | None | `RBF` | `0.9614` | `0.9483` | `0.5949` | `0.7312` | `0.8912` | `0.7924` | `0.78s` |
| `Sub15k_MinMax_RBF` | `15,000` | `MinMaxScaler` | None | `RBF` | `0.9589` | `0.9520` | `0.5619` | `0.7067` | `0.9459` | `0.8087` | `0.68s` |
| `Sub15k_Std_Poly3` | `15,000` | `StandardScaler` | None | `Poly (d=3)` | `0.9626` | `0.9381` | `0.6167` | `0.7442` | `0.9353` | `0.8128` | `0.79s` |
| `Sub15k_Std_SMOTE_RBF` | `15,000` | `StandardScaler` | `SMOTE` | `RBF` | `0.8869` | `0.4318` | `0.8945` | `0.5825` | `0.9585` | `0.7671` | `6.67s` |
| `Sub15k_Std_Bal_RBF` | `15,000` | `StandardScaler` | `class_weight='balanced'` | `RBF` | `0.8906` | `0.4410` | `0.8968` | `0.5913` | `0.9579` | `0.7637` | `1.87s` |

---

## 3. Key Analytical Takeaways

1. **RBF-SVM Scaling Sensitivity:** Omitting scaling on `SVC(kernel='rbf')` (`Sub15k_NoScale_RBF`) collapses diabetic Recall to **`0.3455`** (`F1 = 0.5136`) because `blood_glucose_level` (variance `1,673.61`) dominates Euclidean distances. Applying `StandardScaler` boosts Recall to `0.5949` and F1 to `0.7312`.
2. **SMOTE vs. Class Weights & Accuracy Paradox:** Without imbalance correction, `E2` achieves `95.97%` accuracy yet misses `651` of `1,696` diabetic patients (`Recall = 0.6162`). Applying `SMOTE` (`E4`: `Recall = 0.8827`, `FN = 199`) or `class_weight='balanced'` (`E5`: `Recall = 0.8797`, `FN = 204`; `Full_SVC_RBF_Bal`: **`Recall = 0.9151`**, `FN = 144`, `ROC-AUC = 0.9643`) dramatically improves clinical sensitivity at the expense of Precision (`~0.43`) and overall Accuracy (`~0.88`).
3. **Kernel Advantage:** Non-linear `Polynomial (d=3)` SVM achieves the highest overall Test F1 (`0.7474`), Precision (`0.9808`), and PR-AUC (`0.8263`) across the entire project.

---

## 4. Saved Outputs (`Members/member 8/outputs/` & `results/model_evaluation/`)

- `class_distribution_smote_train.png`
- `svm_experiments_metrics_comparison.png` *(also in `results/model_evaluation/`)*
- `confusion_matrices_grid.png` *(also in `results/model_evaluation/`)*
- `roc_pr_curves_comparison.png` *(also in `results/model_evaluation/`)*
- `svm_2d_decision_boundary.png`
- `svm_cv_results.csv`, `svm_test_results.csv` *(also in `results/model_evaluation/`)*
