"""Model training, validation-based threshold selection, and artifact saving."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil
import sys

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parents[0]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from prepare_dataset import prepare_dataset
from utils.config import (
    EVALUATION_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    setup_logging,
)

logger = setup_logging()


def build_models(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """Return candidate classification models with deterministic random states."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                random_state=random_state,
                class_weight="balanced",
            ),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def choose_threshold(
    y_true: np.ndarray, probabilities: np.ndarray
) -> tuple[float, float]:
    """Select the decision threshold maximizing Macro F1 on validation data only."""
    thresholds = np.arange(0.30, 0.701, 0.01)
    results = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0,
        )
        results.append((score, float(threshold)))

    # Tie-breaker: prefer threshold nearer 0.50
    results.sort(key=lambda item: (-item[0], abs(item[1] - 0.50)))
    return float(results[0][1]), float(results[0][0])


def backup_existing_artifacts() -> Path | None:
    """Create a timestamped backup of active model artifacts before overwriting."""
    existing = [p for p in (MODEL_PATH, EVALUATION_PATH) if p.exists()]
    if not existing:
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = MODELS_DIR / "backups" / f"backup_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    for path in existing:
        shutil.copy2(path, backup_dir / path.name)

    logger.info("Backed up existing artifacts to %s", backup_dir)
    return backup_dir


def train_and_evaluate(save_artifacts: bool = True) -> tuple[dict, dict]:
    """Run 60/20/20 split, validation selection, and untouched test evaluation."""
    df = prepare_dataset(verbose=False)

    X = df[FEATURE_COLUMNS].copy()
    y = df["placed"].astype(int)

    if X.isnull().any().any():
        raise ValueError("Feature data contains missing values.")

    # 80% train+val, 20% untouched final test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 60% train, 20% validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    print("\n--- Data Split ---")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Final test records:", len(X_test))

    validation_results = []
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_val)[:, 1]
        threshold, macro_f1 = choose_threshold(y_val.to_numpy(), probabilities)
        predictions = (probabilities >= threshold).astype(int)
        auc = roc_auc_score(y_val, probabilities)

        validation_results.append({
            "model_name": name,
            "threshold": threshold,
            "validation_macro_f1": macro_f1,
            "validation_roc_auc": float(auc),
        })

        print(f"\n--- Validation: {name} ---")
        print("Selected threshold:", round(threshold, 2))
        print("Macro F1:", round(macro_f1, 4))
        print("ROC-AUC:", round(auc, 4))
        print(
            classification_report(
                y_val,
                predictions,
                labels=[0, 1],
                target_names=["Not Placed", "Placed"],
                zero_division=0,
            )
        )

    validation_results.sort(
        key=lambda row: (-row["validation_macro_f1"], -row["validation_roc_auc"])
    )
    best_result = validation_results[0]
    best_name = best_result["model_name"]
    best_threshold = best_result["threshold"]

    print("\n--- Selected Using Validation Data ---")
    print("Model:", best_name)
    print("Threshold:", round(best_threshold, 2))

    # Refit selected model on training + validation records
    final_model = build_models()[best_name]
    final_model.fit(X_train_val, y_train_val)

    # Evaluate once on untouched test set
    test_probabilities = final_model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= best_threshold).astype(int)

    accuracy = accuracy_score(y_test, test_predictions)
    balanced_accuracy = balanced_accuracy_score(y_test, test_predictions)
    roc_auc = roc_auc_score(y_test, test_probabilities)
    matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    report = classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["Not Placed", "Placed"],
        output_dict=True,
        zero_division=0,
    )

    print("\n--- Final Untouched Test Results ---")
    print("Selected model:", best_name)
    print("Threshold:", round(best_threshold, 2))
    print("Accuracy:", round(accuracy, 4))
    print("Balanced accuracy:", round(balanced_accuracy, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    model_artifact = {
        "model": final_model,
        "feature_columns": FEATURE_COLUMNS,
        "threshold": best_threshold,
        "model_name": best_name,
    }

    evaluation_artifact = {
        "threshold": best_threshold,
        "y_true": np.asarray(y_test, dtype=int).tolist(),
        "probabilities": test_probabilities.tolist(),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "roc_auc": float(roc_auc),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "test_size": int(len(y_test)),
        "train_size": int(len(X_train) + len(X_val)),
        "model_name": best_name,
        "validation_results": validation_results,
    }

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        backup_existing_artifacts()
        joblib.dump(model_artifact, MODEL_PATH)
        joblib.dump(evaluation_artifact, EVALUATION_PATH)
        print(f"\nSaved:\n{MODEL_PATH}\n{EVALUATION_PATH}")

    return model_artifact, evaluation_artifact


if __name__ == "__main__":
    train_and_evaluate(save_artifacts=True)
