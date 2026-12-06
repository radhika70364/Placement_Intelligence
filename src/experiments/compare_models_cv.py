"""
Cross-validation comparison for the Placement Intelligence System.

This script compares Logistic Regression and Random Forest using
stratified 5-fold cross-validation. It does not save or replace models.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    make_scorer,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]

# Import the existing dataset-preparation function.
# It must return a DataFrame containing the engineered
# features and the placement_status target column.
import sys

if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from prepare_dataset import prepare_dataset

# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------
def main():
    print("=" * 60)
    print("PLACEMENT MODEL: CROSS-VALIDATION COMPARISON")
    print("=" * 60)

    dataset = prepare_dataset()

    if not isinstance(dataset, pd.DataFrame):
        raise TypeError(
            "prepare_dataset() must return a pandas DataFrame."
        )

    if "placement_status" not in dataset.columns:
        raise ValueError(
            "The prepared dataset must contain a "
            "'placement_status' column."
        )

    dataset = dataset.copy()

    # Convert the target to binary labels.
    
    target = dataset["placement_status"].astype(str).str.strip().str.lower()

    target_mapping = {
        "not placed": 0,
        "placed": 1,
    }

    y = target.map(target_mapping)

    if y.isna().any():
        unexpected = dataset.loc[y.isna(), "placement_status"].unique()
        raise ValueError(
            f"Unexpected placement_status values: {unexpected}"
        )

    y = y.astype(int)
    # Keep only the numeric model features.
    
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

    X = X.select_dtypes(include=[np.number]).copy()

    if X.empty:
        raise ValueError("No numeric feature columns were found.")

    if X.isna().any().any():
        raise ValueError(
            "Missing values were found in the feature data. "
            "Handle them before running cross-validation."
        )

    print(f"\nDataset rows: {len(dataset)}")
    print(f"Numeric features: {X.shape[1]}")
    print(f"Not Placed: {(y == 0).sum()}")
    print(f"Placed: {(y == 1).sum()}")
    print("\nFeatures used:")
    for feature in X.columns:
        print(f"  - {feature}")

    # --------------------------------------------------
    # CROSS-VALIDATION SETUP
    # --------------------------------------------------
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    # The positive class is Placed (1).
    # Macro F1 gives both classes equal weight.
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "macro_f1": "f1_macro",
        "not_placed_recall": make_scorer(
            recall_score,
            pos_label=0,
            zero_division=0,
        ),
        "not_placed_precision": make_scorer(
            precision_score,
            pos_label=0,
            zero_division=0,
        ),
        "roc_auc": "roc_auc",
    }

    results = []

    # --------------------------------------------------
    # EVALUATE EACH MODEL
    # --------------------------------------------------
    for model_name, model in models.items():
        print(f"\n{'-' * 60}")
        print(f"Evaluating: {model_name}")
        print("-" * 60)

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )

        row = {"Model": model_name}

        for metric_name in scoring:
            values = scores[f"test_{metric_name}"]

            row[f"{metric_name}_mean"] = values.mean()
            row[f"{metric_name}_std"] = values.std(ddof=1)

            print(
                f"{metric_name.replace('_', ' ').title():25s}"
                f"{values.mean():.3f} "
                f"+/- {values.std(ddof=1):.3f}"
            )

        results.append(row)

    # --------------------------------------------------
    # DISPLAY AND SAVE THE COMPARISON REPORT
    # --------------------------------------------------
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="macro_f1_mean",
        ascending=False,
    )

    print(f"\n{'=' * 60}")
    print("FINAL CROSS-VALIDATION COMPARISON")
    print("=" * 60)

    display_columns = [
        "Model",
        "accuracy_mean",
        "balanced_accuracy_mean",
        "macro_f1_mean",
        "not_placed_recall_mean",
        "not_placed_precision_mean",
        "roc_auc_mean",
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    output_path = ROOT_DIR / "reports" / "experiments" / "cross_validation_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    print(f"\nResults saved to:\n{output_path}")
    print(
        "\nThis experiment does not modify your saved model "
        "or the Streamlit dashboard."
    )


if __name__ == "__main__":
    main()