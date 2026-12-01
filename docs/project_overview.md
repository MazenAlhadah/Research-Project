# Project Overview

**Title:** *The Impact of Data Preprocessing and Feature Space Transformations on Machine Learning Performance and Generalization*

## Problem & Motivation
On imbalanced tabular clinical data (`diabetes_prediction_dataset.csv`, `91.18%` negative vs. `8.82%` positive after deduplication), raw accuracy can appear high (~91–96%) while minority-class recall suffers. This project isolates how deduplication, categorical encoding, feature scaling, feature selection, and linear/nonlinear dimensionality reduction shape the feature space and downstream generalization.

## Pipeline Architecture
1. **Cleaning & Anti-Leakage Split:** `drop_duplicates()` (`100,000 -> 96,146` rows) -> stratified 80/20 split (`random_state=42`).
2. **Feature Selection:** Filter (Chi-Square, ANOVA F-test, Mutual Information) and Wrapper (`RFECV` with `LogisticRegression`).
3. **Global Linear Extraction:** `PCA` (unsupervised variance) and `LDA` (supervised 1D class separation).
4. **Local Nonlinear Manifold Analysis:** `t-SNE` and `Modified LLE` with `trustworthiness` and clinical feature overlays.
