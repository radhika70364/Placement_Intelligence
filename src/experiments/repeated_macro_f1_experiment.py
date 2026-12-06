
"""
Placement Intelligence System
Repeated Nested Cross-Validation Experiment

Objective:
- Prioritize Macro F1 to balance Placed and Not Placed performance.
- Compare fixed thresholds against an inner-CV-selected threshold.
- Measure performance stability across repeated outer folds.
- Avoid selecting thresholds using the outer test fold.

Does NOT modify:
- Saved model
- Database
- Streamlit dashboard
- Existing experiment result files

New outputs:
- models/repeated_macro_f1_fold_results.csv
- models/repeated_macro_f1_summary.csv
- models/repeated_macro_f1_thresholds.csv
"""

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
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "enhanced_features_preview.csv"
OUTPUT_DIR = ROOT / "reports" / "experiments"

FOLD_RESULTS_PATH = OUTPUT_DIR / "repeated_macro_f1_fold_results.csv"
SUMMARY_PATH = OUTPUT_DIR / "repeated_macro_f1_summary.csv"
THRESHOLDS_PATH = OUTPUT_DIR / "repeated_macro_f1_thresholds.csv"

FEATURES = [
    "cgpa",
    "backlogs",
    "aptitude_score",
    "communication_score",
    "certification_count",
    "internship_count",
]

TARGET = "placement_status"
NOT_PLACED = "Not Placed"
PLACED = "Placed"

RANDOM_STATE = 42

OUTER_SPLITS = 5
OUTER_REPEATS = 3
INNER_SPLITS = 4

# Thresholds are selected only within each outer training fold.
THRESHOLD_GRID = np.round(
    np.arange(0.300, 0.701, 0.025), 3
)

# Fixed thresholds are evaluated as comparisons.
FIXED_THRESHOLDS = [0.425, 0.450, 0.475, 0.500]


# =========================================================
# 2. DATA VALIDATION
# =========================================================

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Run src/prepare_enhanced_features.py first."
        )

    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[required].copy()

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[FEATURES].isna().any().any():
        raise ValueError(
            "Missing or non-numeric feature values detected. "
            "Resolve these before running the experiment."
        )

    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Infinite feature values detected.")

    if df[TARGET].isna().any():
        raise ValueError("Missing target values detected.")

    expected = {NOT_PLACED, PLACED}
    actual = set(df[TARGET].unique())

    if actual != expected:
        raise ValueError(
            f"Unexpected target classes: {actual}. "
            f"Expected {expected}."
        )

    return df


# =========================================================
# 3. MODEL
# =========================================================

def make_model():
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def placed_probabilities(model, X):
    """Return probabilities for the Placed class explicitly."""
    classes = list(model.named_steps["model"].classes_)
    placed_index = classes.index(PLACED)

    return model.predict_proba(X)[:, placed_index]


# =========================================================
# 4. THRESHOLD SELECTION INSIDE TRAINING DATA ONLY
# =========================================================

def choose_threshold(X_train, y_train, seed):
    """
    Generate inner out-of-fold probabilities on outer-training data.
    Select the threshold maximizing Macro F1.

    Outer-test labels and probabilities are never used here.
    """

    inner_cv = StratifiedKFold(
        n_splits=INNER_SPLITS,
        shuffle=True,
        random_state=seed,
    )

    inner_probabilities = np.full(len(y_train), np.nan)

    for inner_train_idx, inner_valid_idx in inner_cv.split(
        X_train, y_train
    ):
        model = make_model()

        model.fit(
            X_train.iloc[inner_train_idx],
            y_train.iloc[inner_train_idx],
        )

        inner_probabilities[inner_valid_idx] = placed_probabilities(
            model,
            X_train.iloc[inner_valid_idx],
        )

    if np.isnan(inner_probabilities).any():
        raise RuntimeError(
            "Some inner-training observations lack OOF probabilities."
        )

    best_threshold = None
    best_macro_f1 = -1.0
    best_balanced_accuracy = -1.0

    y_array = y_train.to_numpy()

    for threshold in THRESHOLD_GRID:
        predictions = np.where(
            inner_probabilities >= threshold,
            PLACED,
            NOT_PLACED,
        )

        macro_f1 = f1_score(
            y_array,
            predictions,
            labels=[NOT_PLACED, PLACED],
            average="macro",
            zero_division=0,
        )

        balanced_acc = balanced_accuracy_score(
            y_array, predictions
        )

        # Primary objective: Macro F1.
        # Tie-break 1: balanced accuracy.
        # Tie-break 2: threshold closest to 0.5.
        is_better = (
            macro_f1 > best_macro_f1 + 1e-12
            or (
                abs(macro_f1 - best_macro_f1) <= 1e-12
                and balanced_acc > best_balanced_accuracy + 1e-12
            )
            or (
                abs(macro_f1 - best_macro_f1) <= 1e-12
                and abs(balanced_acc - best_balanced_accuracy) <= 1e-12
                and (
                    best_threshold is None
                    or abs(threshold - 0.5)
                    < abs(best_threshold - 0.5)
                )
            )
        )

        if is_better:
            best_threshold = float(threshold)
            best_macro_f1 = float(macro_f1)
            best_balanced_accuracy = float(balanced_acc)

    return best_threshold, best_macro_f1


# =========================================================
# 5. EVALUATION METRICS
# =========================================================

def evaluate_predictions(y_true, probabilities, threshold):
    predictions = np.where(
        probabilities >= threshold,
        PLACED,
        NOT_PLACED,
    )

    # Fixed label order: Not Placed, Placed.
    matrix = __import__(
        "sklearn.metrics", fromlist=["confusion_matrix"]
    ).confusion_matrix(
        y_true,
        predictions,
        labels=[NOT_PLACED, PLACED],
    )

    tn, fp, fn, tp = matrix.ravel()

    return {
        "threshold": float(threshold),
        "macro_f1": f1_score(
            y_true,
            predictions,
            labels=[NOT_PLACED, PLACED],
            average="macro",
            zero_division=0,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "accuracy": accuracy_score(y_true, predictions),
        "not_placed_precision": precision_score(
            y_true,
            predictions,
            pos_label=NOT_PLACED,
            zero_division=0,
        ),
        "not_placed_recall": recall_score(
            y_true,
            predictions,
            pos_label=NOT_PLACED,
            zero_division=0,
        ),
        "placed_precision": precision_score(
            y_true,
            predictions,
            pos_label=PLACED,
            zero_division=0,
        ),
        "placed_recall": recall_score(
            y_true,
            predictions,
            pos_label=PLACED,
            zero_division=0,
        ),
        "not_placed_missed": int(fp),
        "not_placed_correct": int(tn),
        "placed_predicted_not_placed": int(fn),
        "placed_correct": int(tp),
        "roc_auc": roc_auc_score(
            (np.asarray(y_true) == PLACED).astype(int),
            probabilities,
        ),
    }


# =========================================================
# 6. REPEATED OUTER CROSS-VALIDATION
# =========================================================

def run_experiment(df):
    X = df[FEATURES]
    y = df[TARGET]

    outer_cv = RepeatedStratifiedKFold(
        n_splits=OUTER_SPLITS,
        n_repeats=OUTER_REPEATS,
        random_state=RANDOM_STATE,
    )

    fold_rows = []
    threshold_rows = []

    total_folds = OUTER_SPLITS * OUTER_REPEATS

    for fold_number, (train_idx, test_idx) in enumerate(
        outer_cv.split(X, y), start=1
    ):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Select threshold without touching this outer test fold.
        selected_threshold, inner_best_f1 = choose_threshold(
            X_train,
            y_train,
            seed=RANDOM_STATE + fold_number,
        )

        # Refit on the entire outer-training fold.
        model = make_model()
        model.fit(X_train, y_train)

        # These probabilities are for the held-out outer fold.
        test_probabilities = placed_probabilities(model, X_test)
        y_test_array = y_test.to_numpy()

        common = {
            "fold": fold_number,
            "repeat": (fold_number - 1) // OUTER_SPLITS + 1,
            "inner_selected_threshold": selected_threshold,
            "inner_selected_macro_f1": inner_best_f1,
            "train_size": len(train_idx),
            "test_size": len(test_idx),
        }

        # Evaluate the fixed thresholds and inner-selected threshold
        # on exactly the same held-out test fold.
        threshold_methods = [
            (f"Fixed {t:.3f}", float(t))
            for t in FIXED_THRESHOLDS
        ]
        threshold_methods.append(
            ("Inner-CV selected", selected_threshold)
        )

        for method_name, threshold in threshold_methods:
            metrics = evaluate_predictions(
                y_test_array,
                test_probabilities,
                threshold,
            )

            fold_rows.append(
                {
                    **common,
                    "method": method_name,
                    **metrics,
                }
            )

        threshold_rows.append(
            {
                **common,
                "outer_test_not_placed": int(
                    (y_test_array == NOT_PLACED).sum()
                ),
                "outer_test_placed": int(
                    (y_test_array == PLACED).sum()
                ),
            }
        )

        print(
            f"Completed outer fold {fold_number}/{total_folds} | "
            f"repeat={(fold_number - 1) // OUTER_SPLITS + 1} | "
            f"selected threshold={selected_threshold:.3f}"
        )

    return pd.DataFrame(fold_rows), pd.DataFrame(threshold_rows)


# =========================================================
# 7. SUMMARIZE PERFORMANCE ACROSS FOLDS
# =========================================================

def summarize_results(fold_results):
    metric_columns = [
        "macro_f1",
        "balanced_accuracy",
        "accuracy",
        "not_placed_precision",
        "not_placed_recall",
        "placed_precision",
        "placed_recall",
        "not_placed_missed",
        "roc_auc",
    ]

    summary_rows = []

    for method, group in fold_results.groupby("method", sort=False):
        row = {
            "method": method,
            "folds": len(group),
        }

        for metric in metric_columns:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=1)

        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)

    return summary.sort_values(
        by="macro_f1_mean",
        ascending=False,
    ).reset_index(drop=True)


# =========================================================
# 8. MAIN
# =========================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PLACEMENT INTELLIGENCE SYSTEM")
    print("REPEATED NESTED MACRO F1 EXPERIMENT")
    print("=" * 72)

    df = load_data()

    print(f"\nDataset rows: {len(df)}")
    print(f"Features ({len(FEATURES)}): {FEATURES}")
    print(f"Not Placed: {(df[TARGET] == NOT_PLACED).sum()}")
    print(f"Placed: {(df[TARGET] == PLACED).sum()}")
    print(f"Outer CV: {OUTER_SPLITS}-fold x {OUTER_REPEATS} repeats")
    print(f"Inner CV: {INNER_SPLITS}-fold")
    print("Primary metric: Macro F1")
    print("Model: scaled Logistic Regression, class_weight='balanced'")

    fold_results, threshold_results = run_experiment(df)
    summary = summarize_results(fold_results)

    fold_results.to_csv(FOLD_RESULTS_PATH, index=False)
    threshold_results.to_csv(THRESHOLDS_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)

    display_columns = [
        "method",
        "macro_f1_mean",
        "macro_f1_std",
        "balanced_accuracy_mean",
        "not_placed_recall_mean",
        "placed_recall_mean",
        "not_placed_missed_mean",
        "roc_auc_mean",
    ]

    print("\n" + "=" * 72)
    print("RESULTS: MEAN PERFORMANCE ACROSS OUTER FOLDS")
    print("=" * 72)

    print(
        summary[display_columns].round(3).to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("INNER-SELECTED THRESHOLD STABILITY")
    print("=" * 72)

    selected = threshold_results["inner_selected_threshold"]

    print(f"Mean threshold:   {selected.mean():.3f}")
    print(f"Median threshold: {selected.median():.3f}")
    print(f"Std threshold:    {selected.std(ddof=1):.3f}")
    print(f"Minimum:          {selected.min():.3f}")
    print(f"Maximum:          {selected.max():.3f}")

    print("\nThreshold selection frequency:")
    print(
        selected.value_counts()
        .sort_index()
        .rename_axis("threshold")
        .to_string(name="fold_count")
    )

    print("\nNew files created:")
    print(FOLD_RESULTS_PATH)
    print(SUMMARY_PATH)
    print(THRESHOLDS_PATH)

    print("\nSafety notes:")
    print("- No saved model or deployment threshold was changed.")
    print("- No database or Streamlit file was changed.")
    print("- Thresholds are selected using inner training folds only.")
    print(
        "- Outer folds provide a more honest estimate, but repeated "
        "folds overlap and are not independent observations."
    )
    print(
        "- Use an untouched final test set before making deployment "
        "claims or replacing any saved artifact."
    )


if __name__ == "__main__":
    main()