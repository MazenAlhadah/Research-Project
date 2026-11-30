{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Wrapper & Filter Feature Selection Methods\n",
    "\n",
    "This notebook merges the **wrapper feature selection** work (Member 3 — RFECV) with the **filter methods** work (Member 1 — Chi-Square, ANOVA F-Test, Mutual Information) into one pipeline.\n",
    "\n",
    "- **Base / main:** Member 3's wrapper notebook (sections 5, 6, 7 preserved verbatim).\n",
    "- **Inserted before:** Member 1's filter methods (section 4).\n",
    "- **Added after:** a compact cross-method comparison (section 8).\n",
    "\n",
    "Everything runs on the **same** split, **same** preprocessing (fitted on training only), **same** estimator (`LogisticRegression`, `liblinear`, `max_iter=2000`), **same** CV (`StratifiedKFold(5, shuffle=True, random_state=42)`), and **same** metric (**F1**). The held-out test set is evaluated exactly once."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Method overview\n",
    "\n",
    "**Forward Selection** starts with no features. At each step, it evaluates adding each remaining feature and keeps the addition that improves the chosen validation metric most. It stops when no improvement is found or a stopping rule is reached.\n",
    "\n",
    "**Backward Elimination** starts with all features. At each step, it evaluates removing each feature and removes the feature whose removal gives the best validation result. It stops according to a metric-based rule or a chosen feature count.\n",
    "\n",
    "**Recursive Feature Elimination (RFE)** repeatedly fits a model, ranks features by the model's importance (such as coefficient magnitude), and removes the least important feature or features until the requested number remains.\n",
    "\n",
    "**RFECV** extends RFE by using cross-validation to choose the number of retained features. It is the wrapper method implemented below.\n",
    "\n",
    "---\n",
    "\n",
    "**Filter methods** rank original features with a single, model-agnostic score:\n",
    "\n",
    "- **Chi-Square** for categorical features (association with target; needs non-negative values).\n",
    "- **ANOVA F-Test** for numeric features (group-mean separation across target classes).\n",
    "- **Mutual Information** for mixed feature types (shared information with the target)."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "from IPython.display import display\n",
    "\n",
    "from sklearn.compose import ColumnTransformer\n",
    "from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder\n",
    "from sklearn.feature_selection import RFECV, chi2, f_classif, mutual_info_classif\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score\n",
    "from sklearn.metrics import f1_score, classification_report\n",
    "from scipy.stats import chi2_contingency\n",
    "\n",
    "RANDOM_STATE = 42\n",
    "TARGET = 'diabetes'\n",
    "\n",
    "# Filter-side groupings (Member 1 semantics; independent of preprocessing)\n",
    "FILTER_NUMERIC = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']\n",
    "FILTER_NOMINAL = ['gender', 'smoking_history']\n",
    "FILTER_BINARY  = ['hypertension', 'heart_disease']\n",
    "\n",
    "# Shared CV splitter used by every evaluation in this notebook\n",
    "cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)\n",
    "\n",
    "def make_model():\n",
    "    return LogisticRegression(\n",
    "        max_iter=2000, solver='liblinear', random_state=RANDOM_STATE\n",
    "    )"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Load the dataset\n",
    "\n",
    "The code searches common dataset filenames and locations. If the file is not found, it asks for `DATA.csv` to be placed beside this notebook or in the current working directory."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "candidate_paths = [\n",
    "    'DATA.csv',\n",
    "    'diabetes_prediction_dataset.csv',\n",
    "    '/content/DATA.csv',\n",
    "    '/content/diabetes_prediction_dataset.csv'\n",
    "]\n",
    "\n",
    "DATA_PATH = next((path for path in candidate_paths if os.path.exists(path)), None)\n",
    "if DATA_PATH is None:\n",
    "    raise FileNotFoundError('Place DATA.csv or diabetes_prediction_dataset.csv in the notebook directory or working directory.')\n",
    "\n",
    "df_raw = pd.read_csv(DATA_PATH)\n",
    "if TARGET not in df_raw.columns:\n",
    "    raise ValueError(f'The dataset must contain a target column named {TARGET!r}. Found: {list(df_raw.columns)}')\n",
    "print('Raw shape:', df_raw.shape)\n",
    "display(df_raw.head())"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### Data inspection\n",
    "\n",
    "Check data types, missing values, duplicates, summary statistics, and target balance before touching anything."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "display(df_raw.dtypes.to_frame('Data type'))\n",
    "display(df_raw.isna().sum().to_frame('Missing values'))\n",
    "print('Exact duplicate rows:', df_raw.duplicated().sum())\n",
    "display(df_raw.describe(include='all').T)\n",
    "display(df_raw[TARGET].value_counts().to_frame('Count'))\n",
    "display((df_raw[TARGET].value_counts(normalize=True) * 100).round(2).to_frame('Target %'))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Clean and split\n",
    "\n",
    "Exact duplicates are removed (Member 1 and Member 3 both did this). A stratified 80/20 split keeps class proportions consistent. The test set is not used for feature selection or cross-validation."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "df = df_raw.drop_duplicates().copy()\n",
    "df = df.dropna(subset=[TARGET])\n",
    "\n",
    "X = df.drop(columns=[TARGET])\n",
    "y = df[TARGET].astype(int)\n",
    "\n",
    "print('Rows after cleaning:', len(df))\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE\n",
    ")\n",
    "print('Training rows:', len(X_train))\n",
    "print('Test rows:', len(X_test))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Filter methods (Member 1)\n",
    "\n",
    "Filter scores are computed on the **original** features, independently of any encoding — this is what makes them model-agnostic. Groupings follow Member 1's semantics: numeric for ANOVA, categorical for Chi-Square, all three for Mutual Information. All scores are computed on **training data only**.\n",
    "\n",
    "> Note: the provided Member 1 notebook was truncated before its Mutual-Information cell, so section 4.3 is a faithful reconstruction following Member 1's pattern (numeric → continuous, binary + ordinal-encoded nominal → discrete). If your main repo has Member 1's original MI code, drop it in place of that cell — the rest of the notebook is unaffected."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 4.1 Chi-Square (categorical features only)\n",
    "\n",
    "Nominal features are one-hot encoded; binary features are already 0/1. Per-dummy scores are summed per original feature, and a per-feature p-value is reported from `chi2_contingency`."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)\n",
    "X_train_nominal = encoder.fit_transform(X_train[FILTER_NOMINAL])\n",
    "nominal_names = encoder.get_feature_names_out(FILTER_NOMINAL)\n",
    "\n",
    "nominal_scores, _ = chi2(X_train_nominal, y_train)\n",
    "binary_scores, _  = chi2(X_train[FILTER_BINARY], y_train)\n",
    "\n",
    "chi_rows = []\n",
    "for feature in FILTER_NOMINAL:\n",
    "    cols = [i for i, name in enumerate(nominal_names) if name.startswith(feature + '_')]\n",
    "    score = nominal_scores[cols].sum()\n",
    "    p = chi2_contingency(pd.crosstab(X_train[feature], y_train), correction=False)[1]\n",
    "    chi_rows.append([feature, score, p])\n",
    "\n",
    "for i, feature in enumerate(FILTER_BINARY):\n",
    "    p = chi2_contingency(pd.crosstab(X_train[feature], y_train), correction=False)[1]\n",
    "    chi_rows.append([feature, binary_scores[i], p])\n",
    "\n",
    "chi_df = pd.DataFrame(chi_rows, columns=['Feature', 'Chi-Square Score', 'P-value'])\n",
    "chi_df = chi_df.sort_values('Chi-Square Score', ascending=False).reset_index(drop=True)\n",
    "chi_df['Rank'] = range(1, len(chi_df) + 1)\n",
    "display(chi_df)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 4.2 ANOVA F-Test (numeric features only)\n",
    "\n",
    "Compares group means of each numeric feature across the two target classes. A larger F-score means the classes are more separated relative to within-class variance."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "f_scores, f_pvalues = f_classif(X_train[FILTER_NUMERIC], y_train)\n",
    "anova_df = pd.DataFrame({\n",
    "    'Feature': FILTER_NUMERIC,\n",
    "    'F-score': f_scores,\n",
    "    'P-value': f_pvalues,\n",
    "}).sort_values('F-score', ascending=False).reset_index(drop=True)\n",
    "anova_df['Rank'] = range(1, len(anova_df) + 1)\n",
    "display(anova_df)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "### 4.3 Mutual Information (mixed feature types)\n",
    "\n",
    "Numeric features are treated as continuous; binary and ordinal-encoded nominal features are treated as discrete."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "ordinal = OrdinalEncoder()\n",
    "X_train_nominal_ord = ordinal.fit_transform(X_train[FILTER_NOMINAL])\n",
    "\n",
    "mi_X = np.hstack([\n",
    "    X_train[FILTER_NUMERIC].to_numpy(),\n",
    "    X_train[FILTER_BINARY].to_numpy(),\n",
    "    X_train_nominal_ord,\n",
    "])\n",
    "mi_discrete = np.array(\n",
    "    [False] * len(FILTER_NUMERIC)\n",
    "    + [True] * (len(FILTER_BINARY) + len(FILTER_NOMINAL))\n",
    ")\n",
    "mi_scores = mutual_info_classif(\n",
    "    mi_X, y_train, discrete_features=mi_discrete, random_state=RANDOM_STATE\n",
    ")\n",
    "mi_names = FILTER_NUMERIC + FILTER_BINARY + FILTER_NOMINAL\n",
    "mi_df = pd.DataFrame({'Feature': mi_names, 'MI Score': mi_scores})\n",
    "mi_df = mi_df.sort_values('MI Score', ascending=False).reset_index(drop=True)\n",
    "mi_df['Rank'] = range(1, len(mi_df) + 1)\n",
    "display(mi_df)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. RFECV wrapper method (Member 3)\n",
    "\n",
    "RFECV repeatedly eliminates low-importance features and uses stratified cross-validation on the training data to select the feature count. Logistic Regression is the estimator, and F1-score is the metric throughout. The preprocessing is fitted only on the training split.\n",
    "\n",
    "**Preprocessing:** numeric columns (including the int-coded `hypertension` and `heart_disease`) are standardized; object columns (`gender`, `smoking_history`) are one-hot encoded. This matches Member 3's original `select_dtypes`-based detection."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "NUMERIC_FEATURES = X_train.select_dtypes(include=np.number).columns.tolist()\n",
    "CATEGORICAL_FEATURES = X_train.select_dtypes(exclude=np.number).columns.tolist()\n",
    "\n",
    "print('Numeric features:', NUMERIC_FEATURES)\n",
    "print('Categorical features:', CATEGORICAL_FEATURES)\n",
    "\n",
    "preprocessor = ColumnTransformer(\n",
    "    transformers=[\n",
    "        ('numeric', StandardScaler(), NUMERIC_FEATURES),\n",
    "        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_FEATURES),\n",
    "    ],\n",
    "    remainder='drop'\n",
    ")\n",
    "\n",
    "X_train_encoded = preprocessor.fit_transform(X_train)\n",
    "X_test_encoded  = preprocessor.transform(X_test)\n",
    "feature_names = np.array(preprocessor.get_feature_names_out())\n",
    "\n",
    "if hasattr(X_train_encoded, 'toarray'):\n",
    "    X_train_encoded = X_train_encoded.toarray()\n",
    "if hasattr(X_test_encoded, 'toarray'):\n",
    "    X_test_encoded = X_test_encoded.toarray()\n",
    "\n",
    "print('Training rows:', len(X_train))\n",
    "print('Test rows:', len(X_test))\n",
    "print('Encoded features:', len(feature_names))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "selector = RFECV(\n",
    "    estimator=make_model(),\n",
    "    step=1,\n",
    "    min_features_to_select=1,\n",
    "    cv=cv,\n",
    "    scoring='f1',\n",
    "    n_jobs=-1\n",
    ")\n",
    "selector.fit(X_train_encoded, y_train)\n",
    "\n",
    "selected_features = feature_names[selector.support_]\n",
    "print('Selected feature count:', selector.n_features_)\n",
    "print('Selected features:')\n",
    "for feature in selected_features:\n",
    "    print(feature)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Compare all features and selected features\n",
    "\n",
    "Both feature sets use the same Logistic Regression estimator, 5-fold stratified cross-validation, and F1-score on the training split. This makes the comparison consistent."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "full_cv_scores = cross_val_score(\n",
    "    make_model(), X_train_encoded, y_train, cv=cv, scoring='f1', n_jobs=-1\n",
    ")\n",
    "selected_cv_scores = cross_val_score(\n",
    "    make_model(), X_train_encoded[:, selector.support_], y_train, cv=cv, scoring='f1', n_jobs=-1\n",
    ")\n",
    "\n",
    "comparison = pd.DataFrame({\n",
    "    'Feature subset': ['All encoded features', 'RFECV selected features'],\n",
    "    'Feature count': [X_train_encoded.shape[1], int(selector.n_features_)],\n",
    "    'Mean CV F1': [full_cv_scores.mean(), selected_cv_scores.mean()],\n",
    "    'Std CV F1': [full_cv_scores.std(), selected_cv_scores.std()]\n",
    "})\n",
    "display(comparison)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 7. Final evaluation on the test set\n",
    "\n",
    "The selector is already fitted using training data only. The final model is fitted on the training split using the selected features, then evaluated once on the test split."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "final_model = make_model()\n",
    "final_model.fit(X_train_encoded[:, selector.support_], y_train)\n",
    "test_predictions = final_model.predict(X_test_encoded[:, selector.support_])\n",
    "test_f1 = f1_score(y_test, test_predictions)\n",
    "print('Test F1-score:', round(test_f1, 4))\n",
    "print(classification_report(y_test, test_predictions, zero_division=0))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 8. Feature-selection visualization\n",
    "\n",
    "The chart summarizes the features retained by RFECV. Selected features are shown with rank 1; higher ranks are less preferred by the fitted RFE ranking."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "ranking = pd.DataFrame({\n",
    "    'Feature': feature_names,\n",
    "    'RFE rank': selector.ranking_,\n",
    "    'Selected': selector.support_\n",
    "}).sort_values(['Selected', 'RFE rank', 'Feature'], ascending=[False, True, True])\n",
    "display(ranking)\n",
    "\n",
    "plt.figure(figsize=(10, max(4, len(ranking) * 0.35)))\n",
    "plot_data = ranking.sort_values('RFE rank', ascending=True)\n",
    "plt.barh(plot_data['Feature'], plot_data['RFE rank'], color='steelblue')\n",
    "plt.xlabel('RFE ranking (1 = selected)')\n",
    "plt.ylabel('Encoded feature')\n",
    "plt.title('RFECV Feature Ranking')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 9. Cross-method comparison (extension)\n",
    "\n",
    "Filter methods rank **original** features; RFECV ranks **encoded** columns. To compare them fairly, each filter's top-`K` original features are mapped onto the encoded matrix and evaluated with the same model / CV / metric used for RFECV.\n",
    "\n",
    "Change `K` below if you want to explore other cut-offs. When a filter has fewer than `K` candidates (e.g. Chi-Square only ranks 4 categorical features), all available are used."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "def original_to_encoded_mask(selected_originals):\n",
    "    \"\"\"Map a list of original feature names onto a boolean mask over encoded columns.\"\"\"\n",
    "    mask = np.zeros(len(feature_names), dtype=bool)\n",
    "    for i, fname in enumerate(feature_names):\n",
    "        if '__' not in fname:\n",
    "            continue\n",
    "        prefix, rest = fname.split('__', 1)\n",
    "        if prefix == 'numeric':\n",
    "            if rest in selected_originals:\n",
    "                mask[i] = True\n",
    "        elif prefix == 'categorical':\n",
    "            for orig in selected_originals:\n",
    "                if rest == orig or rest.startswith(orig + '_'):\n",
    "                    mask[i] = True\n",
    "                    break\n",
    "    return mask\n",
    "\n",
    "def cv_f1_mask(mask):\n",
    "    if mask.sum() == 0:\n",
    "        return float('nan')\n",
    "    return cross_val_score(\n",
    "        make_model(), X_train_encoded[:, mask], y_train, cv=cv, scoring='f1', n_jobs=-1\n",
    "    ).mean()\n",
    "\n",
    "K = 4\n",
    "chi_top   = chi_df.head(K)['Feature'].tolist()\n",
    "anova_top = anova_df.head(K)['Feature'].tolist()\n",
    "mi_top    = mi_df.head(K)['Feature'].tolist()\n",
    "\n",
    "summary_rows = [\n",
    "    ['All encoded features', int(X_train_encoded.shape[1]),\n",
    "     cv_f1_mask(np.ones(X_train_encoded.shape[1], dtype=bool))],\n",
    "    [f'Chi-Square top-{K}: {\", \".join(chi_top)}',\n",
    "     int(original_to_encoded_mask(chi_top).sum()), cv_f1_mask(original_to_encoded_mask(chi_top))],\n",
    "    [f'ANOVA top-{K}: {\", \".join(anova_top)}',\n",
    "     int(original_to_encoded_mask(anova_top).sum()), cv_f1_mask(original_to_encoded_mask(anova_top))],\n",
    "    [f'MI top-{K}: {\", \".join(mi_top)}',\n",
    "     int(original_to_encoded_mask(mi_top).sum()), cv_f1_mask(original_to_encoded_mask(mi_top))],\n",
    "    ['RFECV-selected', int(selector.n_features_), cv_f1_mask(selector.support_)],\n",
    "]\n",
    "display(pd.DataFrame(summary_rows, columns=['Selection', 'Feature count', 'Mean CV F1']))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 10. Conclusion\n",
    "\n",
    "- **Wrapper method (RFECV)** — Member 3's core contribution — is fully implemented: method overview, RFECV fit, all-vs-selected CV comparison, single held-out test evaluation, RFE ranking table and bar chart, and conclusion.\n",
    "- **Filter methods** — Member 1's contribution — are inserted as a self-contained section operating on the original feature space: Chi-Square (categorical), ANOVA (numeric), Mutual Information (mixed). All scores are training-only.\n",
    "- **Consistency** — one split, one preprocessing fitted on training only, one estimator, one CV splitter, one metric. The single source of cross-method comparison is Section 9.\n",
    "- **The held-out test F1 in Section 7 is the single number to report**; it was produced without any leakage from the test split into feature selection or fitting."
   ]
  }
 ],
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python", "version": "3.11.0"}
 },
 "nbformat": 4,
 "nbformat_minor": 5
}