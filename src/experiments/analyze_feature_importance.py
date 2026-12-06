
"""
Feature importance analysis for the Placement Intelligence System.

Uses standardized Logistic Regression coefficients to inspect the
direction and relative strength of feature associations.

This script does not modify the saved model or dashboard.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prepare_dataset import prepare_dataset


def main():
    print("=" * 70)
    print("PLACEMENT INTELLIGENCE SYSTEM: FEATURE IMPORTANCE")
    print("=" * 70)

    # --------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------
    dataset = prepare_dataset().copy()

    if "placement_status" not in dataset.columns:
        raise ValueError(
            "Required target column 'placement_status' is missing."
        )

    target = (
        dataset["placement_status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    y = target.map({
        "not placed": 0,
        "placed": 1,
    })

    if y.isna().any():
        raise ValueError(
            "Unexpected values found in placement_status."
        )

    y = y.astype(int)

    # Exclude target, duplicate target, identifiers and outcomes.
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

    # Match the numeric-feature approach used in earlier experiments.
    X = X.select_dtypes(include=[np.number]).copy()

    if X.empty:
        raise ValueError("No numeric features were found.")

    if X.isna().any().any():
        raise ValueError(
            "Missing values detected in features. "
            "Resolve them before analysis."
        )

    print(f"\nDataset rows: {len(X)}")
    print(f"Features analyzed: {X.shape[1]}")

    print("\nFeatures:")
    for name in X.columns:
        print(f"  - {name}")

    # --------------------------------------------------
    # TRAIN / VALIDATION / RESERVED TEST SPLIT
    # --------------------------------------------------
    # Use training data only to estimate coefficients.
    # Keep validation and test rows out of model fitting.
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

    print(f"\nTraining rows used: {len(X_train)}")
    print(f"Validation rows not used for fitting: {len(X_val)}")
    print(f"Reserved test rows not used for fitting: {len(X_test)}")

    # --------------------------------------------------
    # FIT LOGISTIC REGRESSION
    # --------------------------------------------------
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

    model.fit(X_train, y_train)

    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["classifier"]

    # With standardized inputs, coefficient magnitudes can be
    # compared as associations on a one-standard-deviation scale.
    coefficients = classifier.coef_[0]

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": coefficients,
        "Absolute Importance": np.abs(coefficients),
    })

    importance["Direction"] = np.where(
        importance["Coefficient"] > 0,
        "Higher predicted probability of Placed",
        np.where(
            importance["Coefficient"] < 0,
            "Lower predicted probability of Placed",
            "No linear association in this fitted model",
        ),
    )

    importance = importance.sort_values(
        "Absolute Importance",
        ascending=False,
    ).reset_index(drop=True)

    # Relative share of absolute coefficient magnitudes.
    total_importance = importance["Absolute Importance"].sum()

    if total_importance > 0:
        importance["Relative Importance (%)"] = (
            importance["Absolute Importance"]
            / total_importance
            * 100
        )
    else:
        importance["Relative Importance (%)"] = 0.0

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------
    print("\n" + "=" * 70)
    print("FEATURES RANKED BY ABSOLUTE STANDARDIZED COEFFICIENT")
    print("=" * 70)

    display_columns = [
        "Feature",
        "Coefficient",
        "Absolute Importance",
        "Relative Importance (%)",
        "Direction",
    ]

    print(
        importance[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 70)
    print("TOP 5 FEATURES BY ABSOLUTE COEFFICIENT")
    print("=" * 70)

    for _, row in importance.head(5).iterrows():
        print(
            f"{row['Feature']}: "
            f"coefficient={row['Coefficient']:.4f} | "
            f"{row['Direction']}"
        )

    # --------------------------------------------------
    # SAVE A SEPARATE REPORT
    # --------------------------------------------------
    output_path = ROOT_DIR / "reports" / "experiments" / "feature_importance.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(output_path, index=False)

    print(f"\nFeature report saved to:\n{output_path}")
    print(
        "\nNo existing model, evaluation artifact, database, "
        "or dashboard file was modified."
    )

    print(
        "\nINTERPRETATION NOTE: Coefficients describe associations "
        "in this synthetic dataset, not causal effects or "
        "guaranteed real-world placement outcomes."
    )


if __name__ == "__main__":
    main()