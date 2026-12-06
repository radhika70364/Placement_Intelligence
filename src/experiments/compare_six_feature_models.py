
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import make_scorer, precision_score, recall_score


# ============================================================
# SIX-FEATURE MODEL COMPARISON
# Primary metric: Macro F1
# This script does not save or modify any trained model.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "enhanced_features_preview.csv"
OUTPUT_PATH = ROOT / "reports" / "experiments" / "six_feature_model_comparison.csv"

TARGET = "placed"
FEATURES = [
    "cgpa",
    "backlogs",
    "aptitude_score",
    "communication_score",
    "certification_count",
    "internship_count",
]

RANDOM_STATE = 42
N_SPLITS = 5


def make_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )),
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),

        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),

        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=1.0,
                class_weight="balanced",
                probability=True,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def main():
    print("=" * 72)
    print("SIX-FEATURE MODEL COMPARISON")
    print("Primary metric: Macro F1")
    print("=" * 72)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Run src/prepare_enhanced_features.py first."
        )

    df = pd.read_csv(DATA_PATH)

    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    y = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain only 0 and 1.")

    X = df[FEATURES].apply(pd.to_numeric, errors="raise")

    if X.isna().any().any():
        raise ValueError("Predictors contain missing values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Predictors contain infinite or invalid values.")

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
        "not_placed_recall": make_scorer(
            recall_score, pos_label=0, zero_division=0
        ),
        "not_placed_precision": make_scorer(
            precision_score, pos_label=0, zero_division=0
        ),
    }

    models = make_models()
    results = []

    print(f"\nRows: {len(df)}")
    print(f"Features: {len(FEATURES)}")
    print(f"Not Placed: {(y == 0).sum()}")
    print(f"Placed: {(y == 1).sum()}")
    print(f"Cross-validation: {N_SPLITS}-fold stratified")

    print("\nUsing these predictors:")
    for feature in FEATURES:
        print(f" - {feature}")

    for name, model in models.items():
        print("\n" + "-" * 72)
        print(f"Evaluating: {name}")
        print("-" * 72)

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )

        row = {"model": name, "feature_count": len(FEATURES)}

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
            f"Balanced accuracy: "
            f"{row['balanced_accuracy_mean']:.3f}"
        )
        print(
            f"Not Placed recall: "
            f"{row['not_placed_recall_mean']:.3f}"
        )
        print(f"ROC-AUC: {row['roc_auc_mean']:.3f}")

    result_df = pd.DataFrame(results).sort_values(
        "macro_f1_mean",
        ascending=False,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 72)
    print("FINAL COMPARISON — SORTED BY MACRO F1")
    print("=" * 72)

    columns = [
        "model",
        "macro_f1_mean",
        "macro_f1_std",
        "balanced_accuracy_mean",
        "not_placed_recall_mean",
        "not_placed_precision_mean",
        "roc_auc_mean",
    ]

    print(result_df[columns].round(3).to_string(index=False))
    print(f"\nResults saved to:\n{OUTPUT_PATH}")
    print("\nNo saved model, database record, or dashboard was changed.")


if __name__ == "__main__":
    main()
