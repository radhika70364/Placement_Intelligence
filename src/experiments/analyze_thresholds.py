
"""
Analyze Logistic Regression classification thresholds using
out-of-fold predictions from stratified 5-fold cross-validation.

This script does not modify the saved model or Streamlit app.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prepare_dataset import prepare_dataset


def main():
    print("=" * 65)
    print("LOGISTIC REGRESSION: THRESHOLD ANALYSIS")
    print("=" * 65)

    dataset = prepare_dataset()

    if "placement_status" not in dataset.columns:
        raise ValueError(
            "The dataset must contain 'placement_status'."
        )

    target = (
        dataset["placement_status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    y = target.map({"not placed": 0, "placed": 1})

    if y.isna().any():
        raise ValueError(
            "Unexpected values in placement_status."
        )

    y = y.astype(int)

    excluded_columns = {
        "placement_status",
        "placed",
        "student_id",
        "salary",
        "role",
        "placement_probability",
    }

    X = dataset.drop(
        columns=[
            column for column in excluded_columns
            if column in dataset.columns
        ],
        errors="ignore",
    )

    X = X.select_dtypes(include=[np.number]).copy()

    if X.empty:
        raise ValueError("No numeric input features found.")

    if X.isna().any().any():
        raise ValueError(
            "Missing feature values detected. Handle them first."
        )

    print(f"\nRows: {len(X)}")
    print(f"Features: {X.shape[1]}")
    print("Excluded target/leakage columns: placement_status, placed")

    model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    # Each student's probability is predicted by a model that
    # did not train on that student's fold.
    probabilities = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    thresholds = np.round(
        np.arange(0.20, 0.801, 0.02), 2
    )

    results = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        results.append({
            "Threshold": threshold,
            "Accuracy": accuracy_score(y, predictions),
            "Balanced Accuracy": balanced_accuracy_score(
                y, predictions
            ),
            "Macro F1": f1_score(
                y, predictions, average="macro", zero_division=0
            ),
            "Not Placed Recall": recall_score(
                y, predictions, pos_label=0, zero_division=0
            ),
            "Not Placed Precision": precision_score(
                y, predictions, pos_label=0, zero_division=0
            ),
            "Placed Recall": recall_score(
                y, predictions, pos_label=1, zero_division=0
            ),
        })

    results_df = pd.DataFrame(results)

    print("\n--- Threshold comparison ---")
    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    # Show the threshold with the highest macro F1.
    best_row = results_df.loc[
        results_df["Macro F1"].idxmax()
    ]

    print("\n--- Best threshold by Macro F1 ---")
    print(f"Threshold: {best_row['Threshold']:.2f}")
    print(f"Macro F1: {best_row['Macro F1']:.3f}")
    print(
        "Not Placed Recall: "
        f"{best_row['Not Placed Recall']:.3f}"
    )
    print(
        "Not Placed Precision: "
        f"{best_row['Not Placed Precision']:.3f}"
    )
    print(
        "Balanced Accuracy: "
        f"{best_row['Balanced Accuracy']:.3f}"
    )

    output_path = ROOT_DIR / "reports" / "experiments" / "threshold_analysis.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    print(f"\nFull results saved to: {output_path}")
    print(
        "\nThis is an exploratory analysis, not a new final "
        "test score. The saved model has not been changed."
    )


if __name__ == "__main__":
    main()