
from pathlib import Path
import joblib
import pandas as pd

import sklearn
print("Scikit-learn version:", sklearn.__version__)

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Project paths
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DATA_PATH = (
    PROJECT_DIR
    / "02_Data"
    / "Cleaned"
    / "breast_cancer_cleaned.csv"
)


RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned data
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cleaned dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

if "diagnosis" not in df.columns:
    raise ValueError("The diagnosis column is missing.")

X = df.drop(columns="diagnosis")
y = df["diagnosis"].astype(int)

if set(y.unique()) != {0, 1}:
    raise ValueError("Diagnosis must contain labels 0 and 1.")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Define models
models = {
    "Dummy Baseline": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )
}

results = []

# Train and evaluate
for name, model in models.items():

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    probabilities = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )

    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC_AUC": (
            roc_auc_score(y_test, probabilities)
            if probabilities is not None
            else None
        )
    }

    results.append(row)

    print(f"\n===== {name} =====")
    print(pd.Series(row).to_string())

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Benign", "Malignant"],
        zero_division=0
    ))

    if name != "Dummy Baseline":
        filename = name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(model, RESULTS_DIR / filename)

# Save comparison results
results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

print("\n===== MODEL COMPARISON =====")
print(results_df.round(4).to_string(index=False))

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
print("\nResults saved in:", RESULTS_DIR)
