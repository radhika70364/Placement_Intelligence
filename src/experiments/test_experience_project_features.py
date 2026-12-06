
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score


# ============================================================
# EXPERIENCE / PROJECT FEATURE EXPERIMENT
# Macro F1 is the primary metric.
# Existing model, database, and dashboard remain untouched.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "enhanced_features_preview.csv"
OUTPUT_PATH = ROOT / "reports" / "experiments" / "experience_project_feature_comparison.csv"

TARGET = "placed"
BASELINE = [
    "cgpa",
    "backlogs",
    "aptitude_score",
    "communication_score",
    "certification_count",
]

EXPERIENCE_PROJECT_FEATURES = [
    "internship_count",
    "total_internship_months",
    "project_count",
    "advanced_project_count",
]

RANDOM_STATE = 42
N_SPLITS = 5


def build_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])


def main():
    print("=" * 72)
    print("INDIVIDUAL EXPERIENCE / PROJECT FEATURE TEST")
    print("=" * 72)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Run src/prepare_enhanced_features.py first."
        )

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(f"Missing target column: {TARGET}")

    y = pd.to_numeric(df[TARGET], errors="raise").astype(int)

    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain only 0 and 1 without missing values.")

    all_features = BASELINE + EXPERIENCE_PROJECT_FEATURES
    missing_columns = [c for c in all_features if c not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required features: {missing_columns}")

    X = df[all_features].apply(pd.to_numeric, errors="raise")

    if X.isna().any().any():
        raise ValueError("Predictor features contain missing values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Predictor features contain infinite values.")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "macro_f1": "f1_macro",
        "balanced_accuracy": "balanced_accuracy",
        "roc_auc": "roc_auc",
        "not_placed_recall": make_scorer(
            recall_score, pos_label=0, zero_division=0
        ),
        "not_placed_precision": make_scorer(
            precision_score, pos_label=0, zero_division=0
        ),
    }

    # Compare baseline against each feature added individually.
    experiments = {
        "Baseline only": BASELINE,
        "Baseline + internship_count": BASELINE + ["internship_count"],
        "Baseline + total_internship_months": (
            BASELINE + ["total_internship_months"]
        ),
        "Baseline + project_count": BASELINE + ["project_count"],
        "Baseline + advanced_project_count": (
            BASELINE + ["advanced_project_count"]
        ),
        "Baseline + all experience/project features": (
            BASELINE + EXPERIENCE_PROJECT_FEATURES
        ),
    }

    results = []

    print(f"\nRows: {len(df)}")
    print(f"Not Placed: {(y == 0).sum()}")
    print(f"Placed: {(y == 1).sum()}")
    print(f"Cross-validation: {N_SPLITS}-fold stratified")

    for name, columns in experiments.items():
        print("\n" + "-" * 72)
        print(f"Evaluating: {name}")
        print("-" * 72)

        scores = cross_validate(
            build_model(),
            X[columns],
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )

        row = {
            "experiment": name,
            "feature_count": len(columns),
        }

        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std()

        results.append(row)

        print(
            f"Macro F1: {row['macro_f1_mean']:.3f} "
            f"+/- {row['macro_f1_std']:.3f}"
        )
        print(
            f"Balanced accuracy: {row['balanced_accuracy_mean']:.3f}"
        )
        print(
            f"Not Placed recall: {row['not_placed_recall_mean']:.3f}"
        )
        print(f"ROC-AUC: {row['roc_auc_mean']:.3f}")

    results_df = pd.DataFrame(results).sort_values(
        "macro_f1_mean",
        ascending=False,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 72)
    print("FINAL RESULTS — SORTED BY MACRO F1")
    print("=" * 72)

    display_columns = [
        "experiment",
        "feature_count",
        "macro_f1_mean",
        "macro_f1_std",
        "balanced_accuracy_mean",
        "not_placed_recall_mean",
        "roc_auc_mean",
    ]

    print(results_df[display_columns].round(3).to_string(index=False))

    print(f"\nResults saved to:\n{OUTPUT_PATH}")
    print("\nNo saved model, database record, or dashboard was changed.")


if __name__ == "__main__":
    main()