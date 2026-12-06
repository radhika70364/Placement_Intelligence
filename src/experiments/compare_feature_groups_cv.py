
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# ============================================================
# PLACEMENT INTELLIGENCE SYSTEM
# CONTROLLED FEATURE-GROUP ABLATION EXPERIMENT
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "enhanced_features_preview.csv"
OUTPUT_PATH = ROOT / "reports" / "experiments" / "feature_group_comparison.csv"

TARGET = "placed"
ID_COLUMNS = {
    "student_id",
    "placement_status",
    "placed",
    "work_experience_months",
    "salary",
    "company",
    "role",
    "placement_probability",
}

RANDOM_STATE = 42
N_SPLITS = 5


def main():
    print("=" * 72)
    print("FEATURE-GROUP ABLATION: MACRO F1 PRIORITY")
    print("=" * 72)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Enhanced dataset not found: {DATA_PATH}\n"
            "Run src/prepare_enhanced_features.py first."
        )

    df = pd.read_csv(DATA_PATH)

    if TARGET not in df.columns:
        raise ValueError(f"Required target column '{TARGET}' is missing.")

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    y = pd.to_numeric(df[TARGET], errors="raise").astype(int)

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Expected binary target: 0 = Not Placed, 1 = Placed."
        )

    numeric = df.select_dtypes(include=[np.number]).copy()

    # Never allow identifiers or target-derived outcomes as predictors.
    numeric = numeric.drop(
        columns=[c for c in ID_COLUMNS if c in numeric.columns],
        errors="ignore",
    )

    if numeric.isna().any().any():
        missing = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError(f"Missing predictor values in: {missing}")

    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Predictors contain infinite or invalid values.")

    # Feature groups. Only columns actually present in the dataset are used.
    baseline = [
        "cgpa",
        "backlogs",
        "aptitude_score",
        "communication_score",
        "certification_count",
    ]

    experience_projects = [
        "internship_count",
        "total_internship_months",
        "project_count",
        "advanced_project_count",
    ]

    skill_proficiency = [
        "skill_count",
        "average_proficiency",
        "basic_skill_count",
        "intermediate_skill_count",
        "advanced_skill_count",
    ]

    role_match = [
        c for c in numeric.columns
        if any(
            role in c
            for role in (
                "data_analyst_",
                "data_scientist_",
                "software_engineer_",
                "web_developer_",
            )
        )
    ]

    groups = {
        "Baseline only": baseline,
        "Baseline + experience/projects": baseline + experience_projects,
        "Baseline + skill proficiency": baseline + skill_proficiency,
        "Baseline + role matching": baseline + role_match,
        "All enhanced features": (
            baseline
            + experience_projects
            + skill_proficiency
            + role_match
        ),
    }

    # Remove unavailable columns and duplicates, without changing group order.
    groups = {
        name: list(dict.fromkeys(c for c in cols if c in numeric.columns))
        for name, cols in groups.items()
    }

    for name, cols in groups.items():
        if not cols:
            raise ValueError(f"No usable predictors found for group: {name}")

    print(f"\nRows: {len(df)}")
    print(f"Not Placed: {(y == 0).sum()}")
    print(f"Placed: {(y == 1).sum()}")
    print(f"Cross-validation: {N_SPLITS}-fold stratified")
    print("\nFeature counts:")
    for name, cols in groups.items():
        print(f"  {name}: {len(cols)}")

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "macro_f1": "f1_macro",
        "balanced_accuracy": "balanced_accuracy",
        "accuracy": "accuracy",
        "roc_auc": "roc_auc",
        "not_placed_recall": "recall",
        "not_placed_precision": "precision",
    }

    # We encode Not Placed as the positive class for its precision/recall
    # metrics. The custom scorer below makes that explicit.
    from sklearn.metrics import make_scorer, precision_score, recall_score

    scoring["not_placed_recall"] = make_scorer(
        recall_score, pos_label=0, zero_division=0
    )
    scoring["not_placed_precision"] = make_scorer(
        precision_score, pos_label=0, zero_division=0
    )

    results = []

    for name, columns in groups.items():
        print("\n" + "-" * 72)
        print(f"Evaluating: {name}")
        print("-" * 72)

        X = numeric[columns]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )),
        ])

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )

        row = {
            "feature_group": name,
            "feature_count": len(columns),
        }

        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std()

        results.append(row)

        print(f"Features: {len(columns)}")
        print(
            f"Macro F1: {row['macro_f1_mean']:.3f} "
            f"+/- {row['macro_f1_std']:.3f}"
        )
        print(
            f"Balanced accuracy: {row['balanced_accuracy_mean']:.3f} "
            f"+/- {row['balanced_accuracy_std']:.3f}"
        )
        print(
            f"Not Placed recall: {row['not_placed_recall_mean']:.3f} "
            f"+/- {row['not_placed_recall_std']:.3f}"
        )
        print(
            f"ROC-AUC: {row['roc_auc_mean']:.3f} "
            f"+/- {row['roc_auc_std']:.3f}"
        )

    result_df = pd.DataFrame(results).sort_values(
        "macro_f1_mean",
        ascending=False,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 72)
    print("FINAL RESULTS — SORTED BY MACRO F1")
    print("=" * 72)

    display_columns = [
        "feature_group",
        "feature_count",
        "macro_f1_mean",
        "balanced_accuracy_mean",
        "not_placed_recall_mean",
        "not_placed_precision_mean",
        "roc_auc_mean",
    ]

    print(
        result_df[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print(f"\nResults saved to:\n{OUTPUT_PATH}")
    print("\nNo saved model, database record, or dashboard was changed.")


if __name__ == "__main__":
    main()