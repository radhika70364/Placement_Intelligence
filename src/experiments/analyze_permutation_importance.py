
"""
Permutation importance analysis for the Placement Intelligence System.

Primary metric: Macro F1

This script:
- Loads the prepared dataset.
- Fits a new, analysis-only Logistic Regression model.
- Reserves validation and test rows from model fitting.
- Measures test macro F1 after shuffling each feature.
- Saves results to a new, separate CSV file.

It does NOT modify the saved model, existing evaluation artifacts,
database, or Streamlit dashboard.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prepare_dataset import prepare_dataset


# ==========================================================
# 2. CONFIGURATION
# ==========================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.25
PERMUTATION_REPEATS = 30

# Macro F1 gives equal weight to the F1 scores of both classes.
SCORING_METRIC = "f1_macro"


# ==========================================================
# 3. MAIN ANALYSIS
# ==========================================================

def main():

    print("=" * 75)
    print("PLACEMENT INTELLIGENCE SYSTEM")
    print("PERMUTATION IMPORTANCE ANALYSIS")
    print("=" * 75)

    # ------------------------------------------------------
    # Load prepared data
    # ------------------------------------------------------

    print("\nLoading prepared dataset...")

    dataset = prepare_dataset().copy()

    if "placement_status" not in dataset.columns:
        raise ValueError(
            "The dataset must contain 'placement_status'."
        )

    # Convert the target into numeric labels:
    # Not Placed = 0
    # Placed = 1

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

    # ------------------------------------------------------
    # Exclude target leakage and non-feature columns
    # ------------------------------------------------------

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
            column
            for column in excluded_columns
            if column in dataset.columns
        ],
        errors="ignore",
    )

    # Use numeric features, consistent with the earlier analysis.
    X = X.select_dtypes(include=[np.number]).copy()

    if X.empty:
        raise ValueError("No numeric features were found.")

    if X.isna().any().any():
        raise ValueError(
            "Missing values were found in the feature data. "
            "Handle them before running this analysis."
        )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Infinite or non-finite feature values were found."
        )

    print(f"\nTotal records: {len(X)}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Scoring metric: {SCORING_METRIC}")

    print("\nFeatures included:")
    for feature in X.columns:
        print(f"  - {feature}")

    # ------------------------------------------------------
    # Split the data BEFORE fitting the analysis model
    # ------------------------------------------------------

    # First reserve 20% for the test set.
    # The test set must not be used to fit the model.

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Split the remaining 80% into:
    # 75% training = 60% of the full dataset
    # 25% validation = 20% of the full dataset

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    print("\nData split:")
    print(f"  Training records:   {len(X_train)}")
    print(f"  Validation records: {len(X_val)}")
    print(f"  Test records:       {len(X_test)}")

    print(
        "\nOnly the training records will be used to fit "
        "the analysis model."
    )

    # ------------------------------------------------------
    # Fit a NEW analysis-only model
    # ------------------------------------------------------

    # This model is separate from models/placement_model.joblib.
    # StandardScaler is fitted only on training data because it
    # is part of the Pipeline.

    analysis_model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    print("\nFitting the separate analysis model...")

    analysis_model.fit(X_train, y_train)

    print("Analysis model fitted successfully.")

    # ------------------------------------------------------
    # Baseline test performance
    # ------------------------------------------------------

    # Use the model's default prediction threshold.
    # We do not tune the threshold using test results.

    baseline_predictions = analysis_model.predict(X_test)

    baseline_macro_f1 = f1_score(
        y_test,
        baseline_predictions,
        average="macro",
        zero_division=0,
    )

    print("\n" + "=" * 75)
    print("BASELINE TEST PERFORMANCE")
    print("=" * 75)

    print(f"Test macro F1: {baseline_macro_f1:.4f}")
    print(f"Test macro F1 (%): {baseline_macro_f1 * 100:.2f}%")

    # ------------------------------------------------------
    # Calculate permutation importance
    # ------------------------------------------------------

    print("\nCalculating permutation importance...")
    print(
        f"Shuffling each feature {PERMUTATION_REPEATS} times "
        "on the held-out test set."
    )

    results = permutation_importance(
        estimator=analysis_model,
        X=X_test,
        y=y_test,
        scoring=SCORING_METRIC,
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # Importance = baseline score - score after shuffling.
    # A larger positive value indicates a larger performance drop.

    importance_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance Mean": results.importances_mean,
        "Importance Std": results.importances_std,
    })

    importance_df["Absolute Importance"] = (
        importance_df["Importance Mean"].abs()
    )

    importance_df = importance_df.sort_values(
        "Importance Mean",
        ascending=False,
    ).reset_index(drop=True)

    importance_df.insert(
        0,
        "Rank",
        range(1, len(importance_df) + 1),
    )

    # ------------------------------------------------------
    # Display results
    # ------------------------------------------------------

    print("\n" + "=" * 75)
    print("PERMUTATION IMPORTANCE RANKING")
    print("=" * 75)

    print(
        importance_df[
            [
                "Rank",
                "Feature",
                "Importance Mean",
                "Importance Std",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    print("\n" + "=" * 75)
    print("TOP 5 FEATURES")
    print("=" * 75)

    for _, row in importance_df.head(5).iterrows():

        mean_importance = row["Importance Mean"]
        std_importance = row["Importance Std"]

        if mean_importance > 0:
            interpretation = (
                "Shuffling reduced macro F1 on average."
            )
        elif mean_importance < 0:
            interpretation = (
                "Shuffling improved macro F1 on average."
            )
        else:
            interpretation = (
                "Shuffling had approximately no average effect."
            )

        print(
            f"{int(row['Rank'])}. {row['Feature']}\n"
            f"   Mean importance: {mean_importance:.5f}\n"
            f"   Standard deviation: {std_importance:.5f}\n"
            f"   {interpretation}"
        )

    # ------------------------------------------------------
    # Save a NEW report only
    # ------------------------------------------------------

    output_directory = ROOT_DIR / "reports" / "experiments"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_directory / "permutation_importance_macro_f1.csv"
    )

    importance_df.to_csv(output_path, index=False)

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"\nResults saved to:\n{output_path}")

    print("\nFiles and systems left unchanged:")
    print("  - models/placement_model.joblib")
    print("  - Existing model evaluation artifacts")
    print("  - MySQL database")
    print("  - app/streamlit_app.py")

    print(
        "\nIMPORTANT: These are diagnostic results on synthetic "
        "data. Permutation importance measures predictive "
        "dependence, not causation."
    )

    print(
        "\nThe test split may overlap with rows evaluated in "
        "previous experiments. Do not treat this result as a "
        "completely untouched final project evaluation."
    )


# ==========================================================
# 4. RUN SCRIPT
# ==========================================================

if __name__ == "__main__":
    main()