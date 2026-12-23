
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


# =====================================================
# 1. PROJECT PATHS
# =====================================================

APP_DIR = Path(__file__).resolve().parent

DATA_PATH = APP_DIR / "breast_cancer_cleaned.csv"
MODEL_PATH = APP_DIR / "breast_cancer_model.joblib"
FEATURES_PATH = APP_DIR / "breast_cancer_features.joblib"


# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🔬",
    layout="wide"
)


# =====================================================
# 3. LOAD PROJECT FILES
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_features():
    return joblib.load(FEATURES_PATH)


# =====================================================
# 4. APPLICATION HEADER AND NAVIGATION
# =====================================================

st.title("Breast Cancer Classification and Data Analysis")

st.warning(
    "Educational use only. This application is not intended "
    "for medical diagnosis or clinical decision-making."
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Insights",
        "Prediction",
        "Model Evaluation"
    ]
)


# =====================================================
# 5. LOAD AND VALIDATE FILES
# =====================================================

try:

    # Check required files
    required_files = [
        DATA_PATH,
        MODEL_PATH,
        FEATURES_PATH
    ]

    for file_path in required_files:
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Required project file not found: {file_path.name}"
            )

    # Load files
    df = load_data()
    model = load_model()
    features = load_features()

    # Validate target column
    if "diagnosis" not in df.columns:
        raise ValueError(
            "The diagnosis column is missing."
        )

    # Validate required features
    missing_features = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Validate number of features
    if len(features) != 30:
        raise ValueError(
            f"Expected 30 features, but found {len(features)}."
        )

    # Validate diagnosis labels
    if not set(df["diagnosis"].unique()).issubset({0, 1}):
        raise ValueError(
            "Unexpected diagnosis labels found."
        )

    # Validate numeric feature columns
    if not all(
        pd.api.types.is_numeric_dtype(df[feature])
        for feature in features
    ):
        raise ValueError(
            "Some model features are not numeric."
        )

    # Validate missing values
    if df[features].isnull().any().any():
        raise ValueError(
            "Missing values found in model features."
        )

    # Validate model feature count
    if model.n_features_in_ != len(features):
        raise ValueError(
            "The saved model and feature list are incompatible."
        )

    # Validate model classes
    if set(model.classes_) != {0, 1}:
        raise ValueError(
            "The model must support classes 0 and 1."
        )


    # =================================================
    # 6. PROJECT OVERVIEW
    # =================================================

    if page == "Project Overview":

        st.header("Project Overview")

        st.write(
            "This project analyzes the Breast Cancer Wisconsin "
            "(Diagnostic) dataset and develops machine-learning "
            "models to classify samples as Benign or Malignant."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Samples",
            len(df)
        )

        col2.metric(
            "Total Features",
            len(features)
        )

        col3.metric(
            "Target Classes",
            df["diagnosis"].nunique()
        )

        st.write(
            "**Dataset:** Breast Cancer Wisconsin (Diagnostic)"
        )

        st.write(
            "**Selected Model:** Logistic Regression"
        )

        st.write(
            "**Classification Classes:** Benign and Malignant"
        )

        st.subheader("Dataset Preview")

        st.dataframe(df.head())


    # =================================================
    # 7. DATASET INSIGHTS
    # =================================================

    elif page == "Insights":

        st.header("Dataset Insights")

        diagnosis_labels = {
            0: "Benign",
            1: "Malignant"
        }

        # Diagnosis distribution
        diagnosis_counts = (
            df["diagnosis"]
            .value_counts()
            .sort_index()
        )

        st.subheader("Diagnosis Distribution")

        fig, ax = plt.subplots()

        ax.bar(
            [
                diagnosis_labels[i]
                for i in diagnosis_counts.index
            ],
            diagnosis_counts.values
        )

        ax.set_title("Diagnosis Distribution")
        ax.set_xlabel("Diagnosis")
        ax.set_ylabel("Number of Samples")

        st.pyplot(fig)
        plt.close(fig)

        st.write("**Diagnosis Counts:**")

        st.dataframe(
            diagnosis_counts
            .rename(index=diagnosis_labels)
            .rename("Number of Samples")
        )

        # Mean measurements
        st.subheader("Mean Measurements by Diagnosis")

        measurement_features = [
            "radius_mean",
            "area_mean",
            "perimeter_mean"
        ]

        mean_measurements = (
            df.groupby("diagnosis")[measurement_features]
            .mean()
            .rename(index=diagnosis_labels)
        )

        st.dataframe(mean_measurements)

        fig, ax = plt.subplots(figsize=(9, 5))

        mean_measurements.T.plot(
            kind="bar",
            ax=ax
        )

        ax.set_title(
            "Mean Measurements: Benign vs Malignant"
        )

        ax.set_xlabel("Measurement")
        ax.set_ylabel("Mean Value")
        ax.legend(title="Diagnosis")
        ax.tick_params(axis="x", rotation=0)

        st.pyplot(fig)
        plt.close(fig)


    # =================================================
    # 8. PREDICTION
    # =================================================

    elif page == "Prediction":

        st.header("Sample Classification")

        st.write(
            "Enter the 30 numerical measurements to classify "
            "the sample using the saved Logistic Regression model."
        )

        st.warning(
            "This is an educational demonstration, "
            "not a medical diagnostic tool."
        )

        with st.form("prediction_form"):

            input_values = {}

            st.write(
                "Enter the measurements below. "
                "Default values are the dataset medians."
            )

            for feature in features:

                default_value = float(
                    df[feature].median()
                )

                minimum_value = float(
                    df[feature].min()
                )

                maximum_value = float(
                    df[feature].max()
                )

                input_values[feature] = st.number_input(
                    feature,
                    min_value=minimum_value,
                    max_value=maximum_value,
                    value=default_value,
                    format="%.6f"
                )

            submitted = st.form_submit_button(
                "Classify Sample"
            )

        if submitted:

            input_df = pd.DataFrame(
                [input_values],
                columns=features
            )

            # Predict class
            prediction = model.predict(input_df)[0]

            # Predict probabilities
            probabilities = model.predict_proba(input_df)[0]

            class_probabilities = dict(
                zip(model.classes_, probabilities)
            )

            predicted_class = (
                "Malignant" if prediction == 1
                else "Benign"
            )

            st.subheader("Prediction Result")

            st.write(
                f"**Predicted Class: {predicted_class}**"
            )

            st.write(
                f"Benign probability: "
                f"{class_probabilities[0]:.2%}"
            )

            st.write(
                f"Malignant probability: "
                f"{class_probabilities[1]:.2%}"
            )


    # =================================================
    # 9. MODEL EVALUATION
    # =================================================

    elif page == "Model Evaluation":

        st.header("Model Evaluation")

        st.write(
            "The following results were obtained from the "
            "held-out test set during model evaluation."
        )

        metrics = {
            "Accuracy": 0.9649,
            "Precision": 0.9750,
            "Malignant Recall": 0.9286,
            "F1-score": 0.9512,
            "ROC-AUC": 0.9960
        }

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accuracy",
            f"{metrics['Accuracy']:.2%}"
        )

        col2.metric(
            "Precision",
            f"{metrics['Precision']:.2%}"
        )

        col3.metric(
            "Malignant Recall",
            f"{metrics['Malignant Recall']:.2%}"
        )

        col4, col5 = st.columns(2)

        col4.metric(
            "F1-score",
            f"{metrics['F1-score']:.2%}"
        )

        col5.metric(
            "ROC-AUC",
            f"{metrics['ROC-AUC']:.2%}"
        )

        # Confusion matrix
        st.subheader("Confusion Matrix")

        confusion_matrix = [
            [71, 1],
            [3, 39]
        ]

        fig, ax = plt.subplots()

        ax.imshow(confusion_matrix)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels([
            "Benign",
            "Malignant"
        ])

        ax.set_yticklabels([
            "Benign",
            "Malignant"
        ])

        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        ax.set_title(
            "Logistic Regression Confusion Matrix"
        )

        for i in range(2):
            for j in range(2):

                ax.text(
                    j,
                    i,
                    confusion_matrix[i][j],
                    ha="center",
                    va="center"
                )

        st.pyplot(fig)
        plt.close(fig)

        # Metric interpretation
        st.subheader("Metric Interpretation")

        st.write(
            "- Accuracy: Overall proportion of correct predictions."
        )

        st.write(
            "- Precision: Proportion of predicted malignant "
            "samples that were actually malignant."
        )

        st.write(
            "- Malignant Recall: Proportion of actual malignant "
            "samples correctly identified."
        )

        st.write(
            "- F1-score: Harmonic mean of precision and recall."
        )

        st.write(
            "- ROC-AUC: Ability of the model to distinguish "
            "between the two classes across classification thresholds."
        )

        st.warning(
            "These results are based on one test split. "
            "They do not establish clinical validity or suitability "
            "for patient diagnosis."
        )


# =====================================================
# 10. ERROR HANDLING
# =====================================================

except Exception as e:

    st.error(
        f"Unable to load or process project files: {e}"
    )
