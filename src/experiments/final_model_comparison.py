
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import joblib

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from prepare_dataset import prepare_dataset


RANDOM_STATE = 42

# Existing model's feature set.
FEATURES_11 = [
    "cgpa",
    "backlogs",
    "aptitude_score",
    "communication_score",
    "certification_count",
    "internship_count",
    "total_internship_months",
    "project_count",
    "advanced_project_count",
    "skill_count",
    "advanced_skill_count",
]

# Simpler experimental feature set.
FEATURES_6 = [
    "cgpa",
    "backlogs",
    "aptitude_score",
    "communication_score",
    "certification_count",
    "internship_count",
]


def build_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    )


def choose_threshold(y_true, probabilities):
    """Choose threshold using validation data only."""
    thresholds = np.arange(0.30, 0.701, 0.005)

    results = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        score = f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0,
        )

        results.append((score, threshold))

    # Prefer the threshold closest to 0.45 when scores tie.
    results.sort(key=lambda item: (-item[0], abs(item[1] - 0.45)))

    return float(results[0][1]), float(results[0][0])


def main():
    print("=" * 72)
    print("FINAL MODEL COMPARISON")
    print("Primary metric: Macro F1")
    print("=" * 72)

    df = prepare_dataset()

    y = df["placed"].astype(int)

    all_features = list(dict.fromkeys(FEATURES_11))
    missing_columns = [
        col for col in all_features if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[all_features].isnull().any().any():
        raise ValueError(
            "Missing feature values found. Resolve them before comparison."
        )

    # One shared, stratified 60% / 20% / 20% split.
    all_indices = np.arange(len(df))

    train_val_idx, test_idx = train_test_split(
        all_indices,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y.iloc[train_val_idx],
    )

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]
    y_train_val = y.iloc[train_val_idx]
    y_test = y.iloc[test_idx]

    print(f"\nTotal records: {len(df)}")
    print(f"Training records: {len(train_idx)}")
    print(f"Validation records: {len(val_idx)}")
    print(f"Final test records: {len(test_idx)}")
    print("\nThe test set is not used to choose thresholds.")

    feature_sets = {
        "Logistic Regression - 11 features": FEATURES_11,
        "Logistic Regression - 6 features": FEATURES_6,
    }

    results = []

    for model_name, features in feature_sets.items():
        print("\n" + "-" * 72)
        print(model_name)
        print("-" * 72)

        # Fit only on training data to select a threshold.
        validation_model = build_model()
        validation_model.fit(
            df.iloc[train_idx][features],
            y_train,
        )

        val_probabilities = validation_model.predict_proba(
            df.iloc[val_idx][features]
        )[:, 1]

        threshold, validation_macro_f1 = choose_threshold(
            y_val,
            val_probabilities,
        )

        print(f"Features: {len(features)}")
        print(f"Validation threshold: {threshold:.3f}")
        print(f"Validation Macro F1: {validation_macro_f1:.4f}")

        # Refit on training + validation data.
        final_model = build_model()
        final_model.fit(
            df.iloc[train_val_idx][features],
            y_train_val,
        )

        # Test data is used only for final evaluation.
        test_probabilities = final_model.predict_proba(
            df.iloc[test_idx][features]
        )[:, 1]

        test_predictions = (
            test_probabilities >= threshold
        ).astype(int)

        macro_f1 = f1_score(
            y_test,
            test_predictions,
            average="macro",
            zero_division=0,
        )

        accuracy = accuracy_score(y_test, test_predictions)

        balanced_accuracy = balanced_accuracy_score(
            y_test,
            test_predictions,
        )

        roc_auc = roc_auc_score(
            y_test,
            test_probabilities,
        )

        matrix = confusion_matrix(
            y_test,
            test_predictions,
            labels=[0, 1],
        )

        report = classification_report(
            y_test,
            test_predictions,
            labels=[0, 1],
            target_names=["Not Placed", "Placed"],
            zero_division=0,
        )

        print(f"\nTest Macro F1: {macro_f1:.4f}")
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"Test Balanced Accuracy: {balanced_accuracy:.4f}")
        print(f"Test ROC-AUC: {roc_auc:.4f}")
        print("\nClassification report:")
        print(report)
        print("Confusion matrix (actual rows, predicted columns):")
        print(matrix)

        results.append({
            "model_name": model_name,
            "feature_count": len(features),
            "threshold": threshold,
            "validation_macro_f1": validation_macro_f1,
            "test_macro_f1": macro_f1,
            "test_accuracy": accuracy,
            "test_balanced_accuracy": balanced_accuracy,
            "test_roc_auc": roc_auc,
            "not_placed_precision": report_precision(
                y_test, test_predictions, 0
            ),
            "not_placed_recall": report_recall(
                y_test, test_predictions, 0
            ),
            "placed_recall": report_recall(
                y_test, test_predictions, 1
            ),
            "true_not_placed": int(matrix[0, 0]),
            "missed_not_placed": int(matrix[0, 1]),
            "missed_placed": int(matrix[1, 0]),
            "true_placed": int(matrix[1, 1]),
        })

    results_df = pd.DataFrame(results).sort_values(
        "test_macro_f1",
        ascending=False,
    )

    output_path = (
        ROOT_DIR
        / "reports"
        / "experiments"
        / "final_model_comparison.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 72)
    print("FINAL COMPARISON SUMMARY")
    print("=" * 72)

    print(
        results_df[
            [
                "model_name",
                "feature_count",
                "threshold",
                "test_macro_f1",
                "test_balanced_accuracy",
                "test_roc_auc",
                "not_placed_recall",
                "placed_recall",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print(f"\nComparison saved to: {output_path}")
    print("\nExisting model and evaluation artifacts were not modified.")


def report_precision(y_true, predictions, label):
    report = classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        output_dict=True,
        zero_division=0,
    )
    return float(report[str(label)]["precision"])


def report_recall(y_true, predictions, label):
    report = classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        output_dict=True,
        zero_division=0,
    )
    return float(report[str(label)]["recall"])


if __name__ == "__main__":
    main()
    