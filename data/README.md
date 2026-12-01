# Data Directory

## Raw Dataset
- `raw/diabetes_prediction_dataset.csv`: Original `100,000 × 9` dataset (`0` NaNs, `3,854` exact duplicates, binary target `diabetes`).

## Processed Dataset (`data/processed/member6/`)
Generated from `data/raw/diabetes_prediction_dataset.csv` using Member 5's verified preprocessing protocol (`drop_duplicates()` -> 80/20 stratified split `random_state=42` -> `ColumnTransformer` fitted on `X_train` only):

| File | Description |
| :--- | :--- |
| `X_train_processed.npy` | `(76916, 15)` `float64` training features |
| `X_test_processed.npy` | `(19230, 15)` `float64` held-out test features (sealed) |
| `y_train.npy` | `(76916,)` `int64` training labels (`8.82%` positive) |
| `y_test.npy` | `(19230,)` `int64` test labels (`8.82%` positive) |
| `feature_names.json` | Ordered list of `15` encoded feature names |
| `preprocessor.joblib` | Fitted `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) |
| `metadata.json` | Split sizes, class distributions, seed, and methodology notes |
| `cleaned_dataset.csv` | `(96146, 9)` deduplicated dataset before splitting |
