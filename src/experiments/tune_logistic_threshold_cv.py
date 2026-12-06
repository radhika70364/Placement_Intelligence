
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# LEAKAGE-AWARE LOGISTIC REGRESSION THRESHOLD EXPERIMENT
#
# Target:
#   0 = Not Placed
#   1 = Placed
#
# Threshold selection uses inner out-of-fold predictions.
# Outer folds estimate performance on unseen evaluation folds.
# No saved model, database, or dashboard is modified.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "enhanced_features_preview.csv"
OUTPUT_PATH = ROOT / "reports" / "experiments" / "logistic_threshold_cv_results.csv"

FEATURES = [
    "cgpa",
    "backlogs",
    "aptitude_score",
    "communication_score",
    "certification_count",
    "internship_count",
]
TARGET = "placed"

RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 4

# Threshold applies to predicted probability of Placed (class 1).
# Lower thresholds predict Placed more often; higher thresholds
# predict Not Placed more often.
THRESHOLDS = np.round(np.arange(0.30, 0.701, 0.025), 3)


def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])


def get_oof_probabilities(X, y, splitter):
    """Generate out-of-fold probabilities for threshold selection."""
    probabilities = np.full(len(y), np.nan, dtype=float)

    for train_idx, valid_idx in splitter.split(X, y):
        model = make_model()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probabilities[valid_idx] = model.predict_proba(
            X.iloc[valid_idx]
        )[:, 1]

    if np.isnan(probabilities).any():
        raise RuntimeError("Some out-of-fold probabilities were not produced.")

    return probabilities


def calculate_metrics(y_true, probability_placed, threshold):
    """Calculate metrics with Not Placed recall and precision explicit."""
    predicted = (probability_placed >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "macro_f1": f1_score(
            y_true, predicted, average="macro", zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(y_true, predicted),
        "accuracy": accuracy_score(y_true, predicted),
        "not_placed_recall": recall_score(
            y_true, predicted, pos_label=0, zero_division=0
        ),
        "not_placed_precision": precision_score(
            y_true, predicted, pos_label=0, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probability_placed),
    }


def main():
    print("=" * 76)
    print("LEAKAGE-AWARE LOGISTIC REGRESSION THRESHOLD EXPERIMENT")
    print("=" * 76)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Run src/prepare_enhanced_features.py first."
        )

    df = pd.read_csv(DATA_PATH)

    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X = df[FEATURES].apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(df[TARGET], errors="raise").astype(int)

    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain only 0 and 1.")

    if X.isna().any().any():
        raise ValueError("Features contain missing values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Features contain infinite or invalid values.")

    outer_cv = StratifiedKFold(
        n_splits=OUTER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_results = []
    selected_thresholds = []

    print(f"\nRows: {len(df)}")
    print(f"Features: {len(FEATURES)}")
    print(f"Not Placed: {(y == 0).sum()}")
    print(f"Placed: {(y == 1).sum()}")
    print(f"Outer folds: {OUTER_SPLITS}")
    print(f"Inner folds: {INNER_SPLITS}")
    print(f"Threshold candidates: {len(THRESHOLDS)}")

    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(X, y), start=1
    ):
        print(f"\n{'-' * 76}")
        print(f"OUTER FOLD {fold}/{OUTER_SPLITS}")
        print("-" * 76)

        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = y.iloc[train_idx].reset_index(drop=True)
        X_test = X.iloc[test_idx].reset_index(drop=True)
        y_test = y.iloc[test_idx].reset_index(drop=True)

        # Threshold selection happens ONLY within outer-training data.
        inner_cv = StratifiedKFold(
            n_splits=INNER_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE + fold,
        )

        inner_oof_probability = get_oof_probabilities(
            X_train, y_train, inner_cv
        )

        threshold_scores = [
            calculate_metrics(
                y_train, inner_oof_probability, threshold
            )
            for threshold in THRESHOLDS
        ]

        threshold_table = pd.DataFrame(threshold_scores)

        # Deterministic tie-breaking:
        # 1. Higher Macro F1
        # 2. Higher Not Placed recall
        # 3. Threshold closer to 0.5
        threshold_table["distance_from_05"] = (
            threshold_table["threshold"] - 0.5
        ).abs()

        threshold_table = threshold_table.sort_values(
            ["macro_f1", "not_placed_recall", "distance_from_05"],
            ascending=[False, False, True],
        )

        chosen_threshold = float(
            threshold_table.iloc[0]["threshold"]
        )
        selected_thresholds.append(chosen_threshold)

        print(f"Selected threshold (inner CV): {chosen_threshold:.3f}")

        # Refit using all outer-training data; evaluate only on outer test fold.
        outer_model = make_model()
        outer_model.fit(X_train, y_train)

        test_probability = outer_model.predict_proba(X_test)[:, 1]

        # Compare the default threshold and the inner-selected threshold.
        for label, threshold in [
            ("Default threshold 0.500", 0.5),
            ("Inner-selected threshold", chosen_threshold),
        ]:
            metrics = calculate_metrics(
                y_test, test_probability, threshold
            )

            row = {
                "outer_fold": fold,
                "evaluation": label,
                **metrics,
            }
            fold_results.append(row)

            print(
                f"{label}: Macro F1={metrics['macro_f1']:.3f}, "
                f"Not Placed recall={metrics['not_placed_recall']:.3f}, "
                f"Balanced accuracy={metrics['balanced_accuracy']:.3f}"
            )

    results_df = pd.DataFrame(fold_results)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 76)
    print("OUTER-CV SUMMARY")
    print("=" * 76)

    metrics = [
        "macro_f1",
        "balanced_accuracy",
        "accuracy",
        "not_placed_recall",
        "not_placed_precision",
        "roc_auc",
    ]

    for evaluation in [
        "Default threshold 0.500",
        "Inner-selected threshold",
    ]:
        subset = results_df[results_df["evaluation"] == evaluation]

        print(f"\n{evaluation}")
        for metric in metrics:
            mean = subset[metric].mean()
            std = subset[metric].std(ddof=1)
            print(f"{metric:24s} {mean:.3f} +/- {std:.3f}")

    print("\nThresholds selected independently inside outer folds:")
    print(selected_thresholds)
    print(f"Mean selected threshold: {np.mean(selected_thresholds):.3f}")

    print(f"\nDetailed results saved to:\n{OUTPUT_PATH}")
    print("\nNo saved model, database record, or dashboard was changed.")


if __name__ == "__main__":
    main()