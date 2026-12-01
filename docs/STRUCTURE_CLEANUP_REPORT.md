# Final Unused Directory Cleanup Report

**Project:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization*  
**Date:** 2026-12-01  
**Scope:** Safe removal of confirmed empty/unused software-engineering placeholder directories without touching datasets, notebooks, outputs, or Git history.

---

## 1. Directories Inspected

| Directory | Contents Before Cleanup | Git Tracked? | Code/Doc Dependencies |
| :--- | :--- | :---: | :--- |
| `notebooks/` | `notebooks/.gitkeep` (`0` bytes) | Yes | None; all notebooks live in `Members/member 1..6/notebook/` |
| `src/` | `src/.gitkeep` + 5 empty subdirs (`evaluation/`, `feature_extraction/`, `feature_selection/`, `models/`, `preprocessing/`), `.gitkeep` only | Yes | None; zero `.py` modules exist |
| `experiments/` | `experiments/.gitkeep` (`0` bytes) | Yes | None |
| `configs/` | `configs/.gitkeep` (`0` bytes) | Yes | None |
| `reports/` | `reports/.gitkeep` (`0` bytes) | No | None; shared reports live in `docs/` |
| `results/model_evaluation/` | `results/model_evaluation/.gitkeep` (`0` bytes) | No | None |
| `Members/member 7/` | `Members/member 7/.gitkeep` (`0` bytes) | Yes | Assigned team member directory (Member 7) |
| `Members/member 8/` | `Members/member 8/.gitkeep` (`0` bytes) | Yes | Assigned team member directory (Member 8) |

---

## 2. Directories Actually Deleted & Reasons

All 6 deletions were performed safely using `rm` on `.gitkeep` files and `rmdir` on empty directories (no `rm -rf`), and verified absent via `test -d`:

1. **`notebooks/`** — Deleted. Redundant placeholder; all 6 notebooks are organized under `Members/member 1..6/notebook/`.
2. **`src/`** (`src/evaluation/`, `src/feature_extraction/`, `src/feature_selection/`, `src/models/`, `src/preprocessing/`) — Deleted. Empty Python package scaffold unused by this Jupyter Notebook-based research project.
3. **`experiments/`** — Deleted. Empty placeholder with no experiment scripts or artifacts.
4. **`configs/`** — Deleted. Empty placeholder with no configuration files required.
5. **`reports/`** — Deleted. Empty placeholder; shared audit/review reports are stored in `docs/` and Member 6's report is in `Members/member 6/reports/`.
6. **`results/model_evaluation/`** — Deleted. Empty placeholder with no evaluation artifacts.

---

## 3. Directories Intentionally Retained & Why

- **`Members/member 7/`** and **`Members/member 8/`** — **Retained.** These are actual assigned team-member directories in the 8-member project roster (Member 7: Feature Selection/Extraction/DR Synthesis; Member 8: Scaling, Imbalanced Data & SVM) and remain tracked in Git (`Members/member 7/.gitkeep`, `Members/member 8/.gitkeep`).
- **All active project directories:** `DATA/`, `data/processed/member6/`, `Members/member 1..6/`, `results/feature_selection/`, `results/dimensionality_reduction/`, `docs/`, and `paper/`.

---

## 4. Final Directory Tree

```text
.
├── DATA/diabetes_prediction_dataset.csv
├── data/
│   ├── README.md
│   └── processed/member6/
│       ├── X_test_processed.npy
│       ├── X_train_processed.npy
│       ├── cleaned_dataset.csv
│       ├── feature_names.json
│       ├── metadata.json
│       ├── preprocessor.joblib
│       ├── y_test.npy
│       └── y_train.npy
├── docs/
│   ├── CV_PREPROCESSING_LEAKAGE_FIX.md
│   ├── FINAL_QUALITY_AUDIT.md
│   ├── RESTRUCTURING_REPORT.md
│   ├── RFECV_NESTED_CV_RESULTS.md
│   ├── RFECV_NESTED_CV_REVIEW.md
│   ├── STRUCTURE_CLEANUP_REPORT.md
│   ├── execution_order.md
│   ├── methodology.md
│   └── project_overview.md
├── Members/
│   ├── member 1/ (README.md, notebook/Filter_Methods.ipynb, outputs/)
│   ├── member 2/ (README.md, notebook/Wrapper_Methods.ipynb, outputs/)
│   ├── member 3/ (README.md, notebook/member3_mypart3.ipynb, outputs/, scripts/)
│   ├── member 4/ (README.md, notebook/member4_pca.ipynb, outputs/)
│   ├── member 5/ (README.md, notebook/member5_.ipynb, outputs/)
│   ├── member 6/ (README.md, notebook/member6_tsne_local_global.ipynb, reports/MEMBER_6_IMPLEMENTATION_REPORT.md, visualizations/ [14 PNGs])
│   ├── member 7/
│   └── member 8/
├── paper/ML_Research_Project_Presentation.pptx
├── results/
│   ├── dimensionality_reduction/ (5 files)
│   └── feature_selection/ (9 files)
├── .gitignore
├── PROJECT_TECHNICAL_AUDIT.md
├── README.md
└── requirements.txt
```

---

## 5. Preservation Checks

- `DATA/diabetes_prediction_dataset.csv` and all `8` files in `data/processed/member6/`: **Verified present**.
- All `6` member notebooks (`Members/member 1..6/notebook/*.ipynb`): **Verified present**.
- `Members/member 6/visualizations/` (`14` PNGs), `results/feature_selection/` (`9` files), `results/dimensionality_reduction/` (`5` files): **Verified present**.
- `README.md` (updated directory tree), `requirements.txt`, `PROJECT_TECHNICAL_AUDIT.md`, `paper/ML_Research_Project_Presentation.pptx`, `.gitignore`, and all `docs/*.md`: **Verified present**.

---

## 6. Git Status Before and After

- **Before:** `6` moved/deleted root files (`D`), plus untracked `reports/` and `results/model_evaluation/` alongside active directories (`Members/`, `results/`, `docs/`, `DATA/`, `README.md`, `requirements.txt`, `PROJECT_TECHNICAL_AUDIT.md`).
- **After:** Adds `D` entries for the removed tracked placeholders (`configs/.gitkeep`, `experiments/.gitkeep`, `notebooks/.gitkeep`, `src/**/*.gitkeep`), removes untracked `reports/` and `results/model_evaluation/`, and passes `git diff --check` with zero errors. Nothing was staged, committed, or pushed.
