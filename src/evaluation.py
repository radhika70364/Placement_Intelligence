"""Model evaluation, artifact validation, and experiment report loading."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

SRC_DIR = Path(__file__).resolve().parents[0]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import FEATURE_LABELS, _find_pipeline_steps, load_model_artifact
from utils.config import (
    EVALUATION_PATH,
    EXPERIMENTS_REPORT_DIR,
    MODEL_PATH,
)


def load_and_validate_evaluation(
    model_path: Path = MODEL_PATH,
    evaluation_path: Path = EVALUATION_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load both model and evaluation artifacts and verify internal consistency."""
    artifact = load_model_artifact(model_path)

    if not Path(evaluation_path).exists():
        raise FileNotFoundError(f"Evaluation artifact not found at: {evaluation_path}")

    evaluation = joblib.load(evaluation_path)
    if not isinstance(evaluation, dict):
        raise ValueError("Invalid evaluation artifact format: expected dictionary.")

    for key in ("threshold", "y_true", "probabilities"):
        if key not in evaluation:
            raise ValueError(f"Evaluation artifact missing required key: '{key}'")

    eval_threshold = float(evaluation["threshold"])
    model_threshold = float(artifact["threshold"])
    if not np.isclose(eval_threshold, model_threshold):
        raise ValueError(
            f"Threshold mismatch: model={model_threshold:.4f}, evaluation={eval_threshold:.4f}"
        )

    y_true = np.asarray(evaluation["y_true"]).ravel()
    probabilities = np.asarray(evaluation["probabilities"], dtype=float).ravel()

    if len(y_true) == 0 or len(y_true) != len(probabilities):
        raise ValueError("Evaluation labels and probabilities are inconsistent.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Expected binary test labels encoded as 0 and 1.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Test probabilities contain non-finite values.")

    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("Test probabilities must lie within [0, 1].")

    return artifact, evaluation


def compute_evaluation_summary(
    artifact: dict[str, Any],
    evaluation: dict[str, Any],
) -> dict[str, Any]:
    """Compute complete classification metrics, ROC curve, and confusion matrix."""
    threshold = float(evaluation["threshold"])
    y_true = np.asarray(evaluation["y_true"], dtype=int).ravel()
    probabilities = np.asarray(evaluation["probabilities"], dtype=float).ravel()
    predictions = (probabilities >= threshold).astype(int)

    accuracy = float(accuracy_score(y_true, predictions))
    balanced_acc = float(balanced_accuracy_score(y_true, predictions))
    macro_f1 = float(f1_score(y_true, predictions, average="macro", zero_division=0))
    roc_auc = float(roc_auc_score(y_true, probabilities))
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])

    report = classification_report(
        y_true,
        predictions,
        labels=[0, 1],
        target_names=["Not Placed", "Placed"],
        output_dict=True,
        zero_division=0,
    )

    fpr, tpr, roc_thresholds = roc_curve(y_true, probabilities)

    metrics_table = pd.DataFrame(
        [
            {
                "Class": "Not Placed",
                "Precision": report["Not Placed"]["precision"],
                "Recall": report["Not Placed"]["recall"],
                "F1-Score": report["Not Placed"]["f1-score"],
                "Support": int(report["Not Placed"]["support"]),
            },
            {
                "Class": "Placed",
                "Precision": report["Placed"]["precision"],
                "Recall": report["Placed"]["recall"],
                "F1-Score": report["Placed"]["f1-score"],
                "Support": int(report["Placed"]["support"]),
            },
        ]
    )

    model_name = str(
        evaluation.get("model_name")
        or artifact.get("model_name")
        or type(artifact["model"]).__name__
    )

    return {
        "model_name": model_name,
        "feature_columns": list(artifact["feature_columns"]),
        "feature_count": len(artifact["feature_columns"]),
        "threshold": threshold,
        "train_size": evaluation.get("train_size"),
        "test_size": int(len(y_true)),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "placed_precision": float(report["Placed"]["precision"]),
        "placed_recall": float(report["Placed"]["recall"]),
        "placed_f1": float(report["Placed"]["f1-score"]),
        "not_placed_precision": float(report["Not Placed"]["precision"]),
        "not_placed_recall": float(report["Not Placed"]["recall"]),
        "not_placed_f1": float(report["Not Placed"]["f1-score"]),
        "confusion_matrix": matrix,
        "fpr": fpr,
        "tpr": tpr,
        "roc_thresholds": roc_thresholds,
        "metrics_table": metrics_table,
        "validation_results": evaluation.get("validation_results", []),
    }


def extract_feature_importance(artifact: dict[str, Any]) -> pd.DataFrame:
    """Extract feature coefficients or tree importances safely for any model type."""
    feature_columns = list(artifact["feature_columns"])
    _, estimator = _find_pipeline_steps(artifact["model"])

    if estimator is not None and hasattr(estimator, "coef_"):
        coefs = np.asarray(estimator.coef_[0], dtype=float)
        df = pd.DataFrame(
            {
                "feature": feature_columns,
                "label": [FEATURE_LABELS.get(c, c) for c in feature_columns],
                "importance": coefs,
                "abs_importance": np.abs(coefs),
                "kind": "Standardized Coefficient",
            }
        )
        return df.sort_values("importance", ascending=True).reset_index(drop=True)

    if estimator is not None and hasattr(estimator, "feature_importances_"):
        imps = np.asarray(estimator.feature_importances_, dtype=float)
        df = pd.DataFrame(
            {
                "feature": feature_columns,
                "label": [FEATURE_LABELS.get(c, c) for c in feature_columns],
                "importance": imps,
                "abs_importance": np.abs(imps),
                "kind": "Feature Importance",
            }
        )
        return df.sort_values("importance", ascending=True).reset_index(drop=True)

    return pd.DataFrame(columns=["feature", "label", "importance", "abs_importance", "kind"])


def load_experiment_reports(
    reports_dir: Path = EXPERIMENTS_REPORT_DIR,
) -> dict[str, pd.DataFrame]:
    """Load optional historical experiment CSV summaries for dashboard comparison."""
    files = {
        "cv_comparison": reports_dir / "cross_validation_results.csv",
        "final_comparison": reports_dir / "final_model_comparison.csv",
        "permutation_importance": reports_dir / "permutation_importance_macro_f1.csv",
        "threshold_analysis": reports_dir / "threshold_analysis.csv",
    }
    loaded: dict[str, pd.DataFrame] = {}
    for key, path in files.items():
        if path.exists():
            try:
                loaded[key] = pd.read_csv(path)
            except Exception:
                continue
    return loaded
