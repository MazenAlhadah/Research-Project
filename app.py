from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

# ---------------------------------------------------------------------------
# Page Configuration & Paths
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Diabetes ML Research Project",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "member6" / "cleaned_dataset.csv"

NUMERIC_FEATURES = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]
CATEGORICAL_FEATURES = ["gender", "smoking_history"]

# Curated catalog of project visualizations & result tables grouped by stage
PLOT_CATEGORIES = {
    "1. Feature Selection & EDA (Members 1 & 2)": {
        "description": "Univariate filter methods (Variance, Chi-Square, ANOVA, Mutual Information) and exploratory distributions.",
        "plots": [
            ("Target Class Distribution", PROJECT_ROOT / "results/feature_selection/target_distribution.png"),
            ("Numerical Feature Distributions", PROJECT_ROOT / "results/feature_selection/numerical_distributions.png"),
            ("Feature Correlation Heatmap", PROJECT_ROOT / "results/feature_selection/correlation_heatmap.png"),
            ("Variance Threshold Analysis", PROJECT_ROOT / "results/feature_selection/variance.png"),
            ("Chi-Square Feature Scores", PROJECT_ROOT / "results/feature_selection/chi_square.png"),
            ("ANOVA F-Test Feature Scores", PROJECT_ROOT / "results/feature_selection/anova.png"),
            ("Mutual Information Scores", PROJECT_ROOT / "results/feature_selection/mutual_information.png"),
        ],
        "tables": [
            ("Feature Rankings", PROJECT_ROOT / "results/feature_selection/feature_rankings.csv"),
            ("Selected Features", PROJECT_ROOT / "results/feature_selection/selected_features.csv"),
        ],
    },
    "2. Linear Dimensionality Reduction — PCA & LDA (Members 4 & 5)": {
        "description": "Global linear projections: unsupervised variance maximization (PCA) and supervised class separation (LDA).",
        "plots": [
            ("PCA Explained Variance", PROJECT_ROOT / "results/dimensionality_reduction/pca_explained_variance.png"),
            ("PCA 2D Projection", PROJECT_ROOT / "results/dimensionality_reduction/pca_2d_projection.png"),
            ("PCA Component Loadings", PROJECT_ROOT / "results/dimensionality_reduction/pca_loadings.png"),
            ("LDA 1D Discriminant Projection", PROJECT_ROOT / "results/dimensionality_reduction/lda_1d_projection.png"),
        ],
        "tables": [
            ("PCA Explained Variance Table", PROJECT_ROOT / "results/dimensionality_reduction/pca_explained_variance.csv"),
        ],
    },
    "3. Nonlinear Manifold — t-SNE & LLE (Member 6)": {
        "description": "Local neighborhood preservation, perplexity/neighbor sensitivity, trustworthiness, and clinical overlays.",
        "plots": [
            ("PCA vs LDA vs LLE vs t-SNE Comparison", PROJECT_ROOT / "Members/member 6/visualizations/pca_lda_lle_tsne_comparison.png"),
            ("Trustworthiness Comparison", PROJECT_ROOT / "Members/member 6/visualizations/trustworthiness_comparison.png"),
            ("Clinical Feature Overlays", PROJECT_ROOT / "Members/member 6/visualizations/clinical_feature_overlays.png"),
            ("t-SNE Perplexity Grid", PROJECT_ROOT / "Members/member 6/visualizations/tsne_perplexity_grid.png"),
            ("LLE Neighbors Grid", PROJECT_ROOT / "Members/member 6/visualizations/lle_neighbors_grid.png"),
            ("t-SNE (Perplexity = 5)", PROJECT_ROOT / "Members/member 6/visualizations/tsne_perplexity_5.png"),
            ("t-SNE (Perplexity = 15)", PROJECT_ROOT / "Members/member 6/visualizations/tsne_perplexity_15.png"),
            ("t-SNE (Perplexity = 30)", PROJECT_ROOT / "Members/member 6/visualizations/tsne_perplexity_30.png"),
            ("t-SNE (Perplexity = 50)", PROJECT_ROOT / "Members/member 6/visualizations/tsne_perplexity_50.png"),
            ("t-SNE (Perplexity = 100)", PROJECT_ROOT / "Members/member 6/visualizations/tsne_perplexity_100.png"),
            ("LLE (Neighbors = 10)", PROJECT_ROOT / "Members/member 6/visualizations/lle_neighbors_10.png"),
            ("LLE (Neighbors = 15)", PROJECT_ROOT / "Members/member 6/visualizations/lle_neighbors_15.png"),
            ("LLE (Neighbors = 30)", PROJECT_ROOT / "Members/member 6/visualizations/lle_neighbors_30.png"),
            ("LLE (Neighbors = 50)", PROJECT_ROOT / "Members/member 6/visualizations/lle_neighbors_50.png"),
        ],
        "tables": [],
    },
    "4. Cross-Paradigm Synthesis (Member 7)": {
        "description": "Unified comparison of feature selection, linear extraction, and nonlinear manifold methods across Members 1-6.",
        "plots": [
            ("Members 1-6 Synthesis Comparison", PROJECT_ROOT / "Members/member 7/outputs/members_1_to_6_synthesis_comparison.png"),
            ("2D Feature Space Comparison", PROJECT_ROOT / "Members/member 7/outputs/feature_space_2d_comparison.png"),
            ("Shape Transformations Comparison", PROJECT_ROOT / "Members/member 7/outputs/shape_transformations_comparison.png"),
            ("Curse of Dimensionality & Distance Concentration", PROJECT_ROOT / "Members/member 7/outputs/curse_of_dimensionality_distance_concentration.png"),
        ],
        "tables": [
            ("Members 1-6 Synthesis Table", PROJECT_ROOT / "Members/member 7/outputs/members_1_to_6_synthesis_table.csv"),
            ("Cross-Method Performance Comparison", PROJECT_ROOT / "Members/member 7/outputs/cross_method_performance_comparison.csv"),
            ("Shape Transformations Summary", PROJECT_ROOT / "Members/member 7/outputs/shape_transformations_summary.csv"),
        ],
    },
    "5. Scaling, SMOTE & SVM Evaluation (Member 8)": {
        "description": "Impact of scaling (None/Standard/MinMax), class imbalance handling (SMOTE/Balanced), and SVM kernels.",
        "plots": [
            ("SVM Experiments Metrics Comparison", PROJECT_ROOT / "results/model_evaluation/svm_experiments_metrics_comparison.png"),
            ("Confusion Matrices Grid", PROJECT_ROOT / "results/model_evaluation/confusion_matrices_grid.png"),
            ("ROC & PR Curves Comparison", PROJECT_ROOT / "results/model_evaluation/roc_pr_curves_comparison.png"),
            ("Class Distribution Before/After SMOTE", PROJECT_ROOT / "Members/member 8/outputs/class_distribution_smote_train.png"),
            ("SVM 2D Decision Boundary", PROJECT_ROOT / "Members/member 8/outputs/svm_2d_decision_boundary.png"),
        ],
        "tables": [
            ("SVM Test Results", PROJECT_ROOT / "results/model_evaluation/svm_test_results.csv"),
            ("SVM Cross-Validation Results", PROJECT_ROOT / "results/model_evaluation/svm_cv_results.csv"),
        ],
    },
}


# ---------------------------------------------------------------------------
# Cached Data & Model Helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_cleaned_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_prediction_model(model_name: str):
    """Train a leakage-free preprocessing + classification pipeline on the 80/20 split."""
    df = load_cleaned_dataset()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["diabetes"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    if model_name == "Logistic Regression (Standard)":
        clf = LogisticRegression(max_iter=1000, random_state=42)
    elif model_name == "Logistic Regression (Balanced Class Weights)":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    else:
        clf = CalibratedClassifierCV(LinearSVC(random_state=42), cv=3)

    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }
    return pipeline, metrics


def render_plot_grid(plots: list[tuple[str, Path]]) -> None:
    existing = [(label, path) for label, path in plots if path.exists()]
    if not existing:
        st.warning("No plot files found for this section.")
        return

    cols = st.columns(2)
    for idx, (label, path) in enumerate(existing):
        with cols[idx % 2]:
            st.image(str(path), caption=label, width="stretch")


# ---------------------------------------------------------------------------
# Header & Sidebar
# ---------------------------------------------------------------------------
st.title("Diabetes Prediction & Feature Space Research Project")
st.caption(
    "Interactive dashboard for exploring project visualizations and predicting diabetes risk on new patient observations."
)
st.markdown("---")

st.sidebar.header("Navigation")
app_mode = st.sidebar.radio(
    "Select Mode:",
    ["Project Plots & Results Explorer", "New Observation Diabetes Prediction"],
)

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset Summary")
st.sidebar.markdown(
    "- **Cleaned Rows:** 96,146\n"
    "- **Train / Test Split:** 76,916 / 19,230 (80/20 stratified)\n"
    "- **Target (`diabetes`):** 91.18% Negative (0), 8.82% Positive (1)\n"
    "- **Encoded Features:** 15 (6 scaled numeric + 9 one-hot)"
)


# ---------------------------------------------------------------------------
# MODE 1: PROJECT PLOTS & RESULTS EXPLORER
# ---------------------------------------------------------------------------
if app_mode == "Project Plots & Results Explorer":
    st.subheader("Project Visualizations & Evaluation Results")
    st.write(
        "Browse the plots and result tables generated across all stages of the research pipeline."
    )

    category_options = ["All Stages"] + list(PLOT_CATEGORIES.keys())
    selected_category = st.selectbox("Filter by Research Stage:", category_options)

    categories_to_show = (
        list(PLOT_CATEGORIES.keys())
        if selected_category == "All Stages"
        else [selected_category]
    )

    for cat_name in categories_to_show:
        cat_data = PLOT_CATEGORIES[cat_name]
        st.markdown(f"### {cat_name}")
        st.write(cat_data["description"])

        render_plot_grid(cat_data["plots"])

        for table_label, table_path in cat_data["tables"]:
            if table_path.exists():
                with st.expander(f"View Data Table: {table_label}"):
                    st.dataframe(pd.read_csv(table_path), width="stretch")

        st.markdown("---")


# ---------------------------------------------------------------------------
# MODE 2: NEW OBSERVATION DIABETES PREDICTION
# ---------------------------------------------------------------------------
elif app_mode == "New Observation Diabetes Prediction":
    st.subheader("New Observation Diabetes Prediction")
    st.write(
        "Enter clinical and demographic attributes for a new patient observation to predict whether they have diabetes."
    )

    if not DATA_PATH.exists():
        st.error(f"Cleaned dataset not found at `{DATA_PATH}`.")
        st.stop()

    model_choice = st.selectbox(
        "Select Classification Model (Trained on 76,916 Training Records):",
        [
            "Logistic Regression (Standard)",
            "Logistic Regression (Balanced Class Weights)",
            "Linear SVM (Calibrated)",
        ],
    )

    with st.spinner(f"Loading and training {model_choice}..."):
        pipeline, test_metrics = train_prediction_model(model_choice)

    st.write("### Held-Out Test Set Performance (19,230 Records)")
    m_cols = st.columns(5)
    m_cols[0].metric("Accuracy", f"{test_metrics['accuracy']:.2%}")
    m_cols[1].metric("Precision", f"{test_metrics['precision']:.2%}")
    m_cols[2].metric("Recall", f"{test_metrics['recall']:.2%}")
    m_cols[3].metric("F1 Score", f"{test_metrics['f1']:.2%}")
    m_cols[4].metric("ROC-AUC", f"{test_metrics['roc_auc']:.4f}")

    st.markdown("---")
    st.write("### Enter New Observation Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])
        age = st.number_input("Age (years)", min_value=0.08, max_value=80.0, value=42.0, step=1.0)
        smoking_history = st.selectbox(
            "Smoking History",
            ["never", "No Info", "current", "former", "ever", "not current"],
        )

    with col2:
        hypertension_label = st.selectbox("Hypertension", ["0 - No", "1 - Yes"])
        hypertension = int(hypertension_label.split(" - ")[0])
        heart_disease_label = st.selectbox("Heart Disease", ["0 - No", "1 - Yes"])
        heart_disease = int(heart_disease_label.split(" - ")[0])
        bmi = st.number_input("BMI", min_value=10.01, max_value=95.69, value=27.32, step=0.1)

    with col3:
        hba1c_level = st.number_input(
            "HbA1c Level (%)", min_value=3.5, max_value=9.0, value=5.5, step=0.1
        )
        blood_glucose_level = st.number_input(
            "Blood Glucose Level (mg/dL)", min_value=80, max_value=300, value=138, step=1
        )

    input_df = pd.DataFrame(
        [
            {
                "gender": gender,
                "age": float(age),
                "hypertension": hypertension,
                "heart_disease": heart_disease,
                "smoking_history": smoking_history,
                "bmi": float(bmi),
                "HbA1c_level": float(hba1c_level),
                "blood_glucose_level": int(blood_glucose_level),
            }
        ]
    )

    st.markdown("---")
    if st.button("Predict Diabetes Risk", type="primary", width="stretch"):
        prediction = int(pipeline.predict(input_df)[0])
        prob_diabetes = float(pipeline.predict_proba(input_df)[0][1])

        st.subheader("Observation Input Vector")
        st.dataframe(input_df, width="stretch")

        st.subheader("Diagnostic Prediction Result")
        if prediction == 1:
            st.error(
                f"Prediction: 1 (Diabetes Positive / High Risk) — Estimated Probability: {prob_diabetes:.1%}"
            )
        else:
            st.success(
                f"Prediction: 0 (No Diabetes / Low Risk) — Estimated Probability of Diabetes: {prob_diabetes:.1%}"
            )

        st.progress(min(max(prob_diabetes, 0.0), 1.0), text=f"Predicted Diabetes Probability: {prob_diabetes:.1%}")
