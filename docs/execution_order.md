# Recommended Execution Order

All notebooks resolve the project root dynamically via `pathlib.Path` and must be executed using the Conda `ml_env` kernel (`Python 3.10.20`).

| Step | Notebook | Purpose | Outputs Written |
| :-: | :--- | :--- | :--- |
| 1 | `Members/member 1/notebook/Filter_Methods.ipynb` | EDA, Chi-Square, ANOVA, Mutual Information | `results/feature_selection/*.csv`, `*.png` |
| 2 | `Members/member 2/notebook/Wrapper_Methods.ipynb` | `RFECV` + `LogisticRegression` CV/Test F1 | Inline outputs & RFE ranking chart |
| 3 | `Members/member 4/notebook/member4_pca.ipynb` | `PCA` eigendecomposition, scree, loadings, 2D plot | `results/dimensionality_reduction/pca_*` |
| 4 | `Members/member 5/notebook/member5_.ipynb` | `LDA` (`LD1`), scatter matrices, `LogisticRegression` F1 | `results/dimensionality_reduction/lda_1d_projection.png` |
| 5 | `Members/member 6/notebook/member6_tsne_local_global.ipynb` | `t-SNE`, `Modified LLE`, `trustworthiness`, overlays, PCA/LDA comparison (loads `data/processed/member6/`) | `Members/member 6/visualizations/*.png` |

**Optional / Reference:** `Members/member 3/notebook/member3_mypart3.ipynb` combines Member 1's Filter methods with Member 2's RFECV and adds a top-4 CV F1 comparison.
