
"""
Validate Logistic Regression thresholds on a dedicated
validation split.

Does not modify the saved model or Streamlit dashboard.
The final test split is reserved and is not used for selection.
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prepare_dataset import prepare_dataset


def main():
    print("=" * 65)
    print("PLACEMENT SYSTEM: THRESHOLD VALIDATION")
    print("=" * 65)

    dataset = prepare_dataset().copy()

    if "placement_status" not in dataset.columns:
        raise ValueError(
            "Missing required target column: placement_status"
        )

    # Encode target: Not Placed = 0, Placed = 1
    target = (
        dataset["placement_status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    y = target.map({"not placed": 0, "placed": 1})

    if y.isna().any():
        raise ValueError(
            "Unexpected values found in placement_status."
        )

    y = y.astype(int)

    # Prevent target leakage and exclude identifiers/outcomes.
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
            col for col in excluded_columns
            if col in dataset.columns
        ],
        errors="ignore",
    )

    # Use the same numeric feature approach as the comparison script.
    X = X.select_dtypes(include=[np.number]).copy()

    if X.empty:
        raise ValueError("No numeric features found.")

    if X.isna().any().any():
        raise ValueError(
            "Missing feature values found. Resolve them first."
        )

    # Split: 60% training, 20% validation, 20% reserved test.
    # The reserved test split is NOT used in this script.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=42,
        stratify=y_train_val,
    )

    print(f"\nTraining rows: {len(X_train)}")
    print(f"Validation rows: {len(X_val)}")
    print(f"Reserved test rows: {len(X_test)}")
    print(f"Features: {X.shape[1]}")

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

    # Fit only on training data.
    model.fit(X_train, y_train)

    # Select thresholds using validation probabilities only.
    val_probabilities = model.predict_proba(X_val)[:, 1]

    thresholds = np.round(np.arange(0.30, 0.601, 0.02), 2)
    results = []

    for threshold in thresholds:
        predictions = (
            val_probabilities >= threshold
        ).astype(int)

        results.append({
            "Threshold": threshold,
            "Accuracy": accuracy_score(y_val, predictions),
            "Balanced Accuracy": balanced_accuracy_score(
                y_val, predictions
            ),
            "Macro F1": f1_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0,
            ),
            "Not Placed Recall": recall_score(
                y_val,
                predictions,
                pos_label=0,
                zero_division=0,
            ),
            "Not Placed Precision": precision_score(
                y_val,
                predictions,
                pos_label=0,
                zero_division=0,
            ),
        })

    results_df = pd.DataFrame(results)

    # Primary criterion: macro F1.
    # Tie-breaker: balanced accuracy.
    ranked = results_df.sort_values(
        by=["Macro F1", "Balanced Accuracy"],
        ascending=[False, False],
    ).reset_index(drop=True)

    print("\n--- Top validation thresholds ---")
    print(
        ranked.head(10).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print("\n--- Direct threshold comparison ---")
    for threshold in [0.38, 0.42, 0.50]:
        row = results_df.loc[
            np.isclose(results_df["Threshold"], threshold)
        ]

        if not row.empty:
            row = row.iloc[0]
            print(
                f"Threshold {threshold:.2f} | "
                f"Macro F1: {row['Macro F1']:.3f} | "
                f"Balanced Accuracy: "
                f"{row['Balanced Accuracy']:.3f} | "
                f"Not Placed Recall: "
                f"{row['Not Placed Recall']:.3f} | "
                f"Not Placed Precision: "
                f"{row['Not Placed Precision']:.3f}"
            )

    best = ranked.iloc[0]

    print("\n--- Selected validation threshold ---")
    print(f"Threshold: {best['Threshold']:.2f}")
    print(f"Macro F1: {best['Macro F1']:.3f}")
    print(f"Balanced Accuracy: {best['Balanced Accuracy']:.3f}")
    print(
        f"Not Placed Recall: {best['Not Placed Recall']:.3f}"
    )
    print(
        f"Not Placed Precision: "
        f"{best['Not Placed Precision']:.3f}"
    )

    output_path = ROOT_DIR / "reports" / "experiments" / "threshold_validation.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    print(f"\nValidation results saved to:\n{output_path}")
    print(
        "\nThe reserved test split was not evaluated. "
        "No saved model or dashboard files were changed."
    )


if __name__ == "__main__":
    main()