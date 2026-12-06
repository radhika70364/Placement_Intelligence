
"""
Experimental cross-validation comparison using enhanced features.

This script:
- Reads the enhanced feature CSV.
- Excludes identifiers and target leakage columns.
- Compares Logistic Regression and Random Forest.
- Uses stratified 5-fold cross-validation.
- Prioritizes macro F1.
- Does NOT save or replace trained models.
- Does NOT modify the database or dashboard.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "enhanced_features_preview.csv"


def main():
    print("=" * 70)
    print("ENHANCED PLACEMENT MODEL: CROSS-VALIDATION COMPARISON")
    print("=" * 70)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Enhanced dataset not found: {DATA_PATH}\n"
            "Run prepare_enhanced_features.py first."
        )

    df = pd.read_csv(DATA_PATH)

    if "placement_status" not in df.columns:
        raise ValueError("placement_status target column is missing.")

    target_mapping = {
        "not placed": 0,
        "placed": 1,
    }

    y = (
        df["placement_status"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(target_mapping)
    )

    if y.isna().any():
        raise ValueError("Unexpected or missing placement labels.")

    y = y.astype(int)

    # Never use identifiers, target columns, or post-outcome fields
    # as predictors. Work experience is excluded because all current
    # values are zero.
    excluded_columns = {
        "student_id",
        "placement_status",
        "placed",
        "work_experience_months",
        "salary",
        "company",
        "role",
        "placement_probability",
    }

    X = df.drop(
        columns=[
            col for col in excluded_columns
            if col in df.columns
        ],
        errors="ignore",
    )

    X = X.select_dtypes(include=[np.number]).copy()

    if X.empty:
        raise ValueError("No numeric predictor columns found.")

    if X.isna().any().any():
        bad_columns = X.columns[X.isna().any()].tolist()
        raise ValueError(
            f"Missing values in predictors: {bad_columns}"
        )

    # Prevent accidental inclusion of a duplicate binary target.
    if "placed" in X.columns:
        raise ValueError("Target leakage: 'placed' is in predictors.")

    print(f"\nRows: {len(df)}")
    print(f"Predictor columns: {X.shape[1]}")
    print(f"Not Placed: {(y == 0).sum()}")
    print(f"Placed: {(y == 1).sum()}")

    print("\nPredictors:")
    for column in X.columns:
        print(f" - {column}")

    # Five folds retain the class proportions in each fold.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=42,
            )),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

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

    results_df = pd.DataFrame(results).sort_values(
        "macro_f1_mean",
        ascending=False,
    )

    print(f"\n{'=' * 70}")
    print("FINAL COMPARISON — SORTED BY MACRO F1")
    print("=" * 70)

    print(
        results_df[
            [
                "Model",
                "accuracy_mean",
                "balanced_accuracy_mean",
                "macro_f1_mean",
                "not_placed_recall_mean",
                "not_placed_precision_mean",
                "roc_auc_mean",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    # Save to a new, separate experimental report.
    output_path = (
        ROOT_DIR
        / "reports"
        / "experiments"
        / "enhanced_cross_validation_results.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    print(f"\nExperimental results saved to:\n{output_path}")
    print("\nNo saved model, database record, or dashboard was changed.")


if __name__ == "__main__":
    main()