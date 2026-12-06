"""Inference, input validation, and per-student explainability for placement prediction."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[0]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.config import FEATURE_COLUMNS, MODEL_PATH, setup_logging

logger = setup_logging()

FEATURE_LABELS: dict[str, str] = {
    "cgpa": "CGPA",
    "backlogs": "Backlogs",
    "aptitude_score": "Aptitude Score",
    "communication_score": "Communication Score",
    "certification_count": "Certifications",
    "internship_count": "Internships",
    "total_internship_months": "Internship Duration (mo)",
    "project_count": "Total Projects",
    "advanced_project_count": "Advanced Projects",
    "skill_count": "Distinct Skills",
    "advanced_skill_count": "Advanced Skills",
}

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "cgpa": (0.0, 10.0),
    "backlogs": (0.0, 30.0),
    "aptitude_score": (0.0, 100.0),
    "communication_score": (0.0, 100.0),
    "certification_count": (0.0, 100.0),
    "internship_count": (0.0, 30.0),
    "total_internship_months": (0.0, 120.0),
    "project_count": (0.0, 100.0),
    "advanced_project_count": (0.0, 100.0),
    "skill_count": (0.0, 100.0),
    "advanced_skill_count": (0.0, 100.0),
}


def load_model_artifact(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Load and validate the serialized model artifact."""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model artifact not found at: {model_path}")

    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict):
        raise ValueError("Invalid model artifact format: expected dictionary.")

    required_keys = {"model", "feature_columns", "threshold"}
    missing = required_keys - set(artifact.keys())
    if missing:
        raise ValueError(f"Model artifact missing required keys: {sorted(missing)}")

    threshold = float(artifact["threshold"])
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Invalid decision threshold in artifact: {threshold}")

    return artifact


def validate_student_profile(
    profile: dict[str, Any],
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Validate and order a single student profile dict into a 1-row DataFrame."""
    expected_columns = list(feature_columns or FEATURE_COLUMNS)
    missing = [col for col in expected_columns if col not in profile]
    if missing:
        raise ValueError(f"Missing required profile fields: {missing}")

    cleaned: dict[str, float] = {}
    for col in expected_columns:
        raw_val = profile[col]
        if raw_val is None or isinstance(raw_val, bool):
            raise ValueError(f"Invalid value for '{col}': {raw_val!r}")
        try:
            numeric_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{col}' must be numeric, got {raw_val!r}") from exc

        if not np.isfinite(numeric_val):
            raise ValueError(f"'{col}' must be a finite number.")

        if col in NUMERIC_BOUNDS:
            low, high = NUMERIC_BOUNDS[col]
            if numeric_val < low or numeric_val > high:
                label = FEATURE_LABELS.get(col, col)
                raise ValueError(
                    f"{label} must be between {low:g} and {high:g}."
                )

        cleaned[col] = numeric_val

    # Cross-field domain consistency checks
    if cleaned.get("advanced_project_count", 0) > cleaned.get("project_count", 0):
        raise ValueError("Advanced projects cannot exceed total projects.")

    if cleaned.get("advanced_skill_count", 0) > cleaned.get("skill_count", 0):
        raise ValueError("Advanced skills cannot exceed distinct skills.")

    if (
        cleaned.get("internship_count", 0) == 0
        and cleaned.get("total_internship_months", 0) > 0
    ):
        raise ValueError(
            "Total internship duration must be 0 when internship count is 0."
        )

    if (
        cleaned.get("internship_count", 0) > 0
        and cleaned.get("total_internship_months", 0) == 0
    ):
        raise ValueError(
            "Total internship duration should be at least 1 month when internships > 0."
        )

    return pd.DataFrame([cleaned], columns=expected_columns)


def _find_pipeline_steps(model: Any) -> tuple[Any | None, Any | None]:
    """Extract (scaler, estimator) from a scikit-learn Pipeline if present."""
    if not hasattr(model, "named_steps"):
        return None, model

    scaler = None
    estimator = None
    for step in model.named_steps.values():
        if hasattr(step, "mean_") and hasattr(step, "scale_"):
            scaler = step
        if hasattr(step, "coef_") or hasattr(step, "feature_importances_"):
            estimator = step
    return scaler, estimator


def explain_prediction(
    model: Any,
    feature_columns: list[str],
    input_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-feature contribution or importance for an input profile.

    For scaled Logistic Regression pipelines, returns exact standardized
    log-odds contributions: ``((x_i - mean_i) / scale_i) * coef_i``.
    For tree ensembles, returns global feature importances alongside values.
    """
    scaler, estimator = _find_pipeline_steps(model)
    values = input_df[feature_columns].iloc[0].to_numpy(dtype=float)

    if estimator is not None and hasattr(estimator, "coef_"):
        coefs = np.asarray(estimator.coef_[0], dtype=float)
        if scaler is not None:
            means = np.asarray(scaler.mean_, dtype=float)
            scales = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
            standardized = (values - means) / scales
        else:
            standardized = values

        contributions = standardized * coefs
        method = "Log-odds contribution (vs. training average)"
        return pd.DataFrame(
            {
                "feature": feature_columns,
                "label": [FEATURE_LABELS.get(c, c) for c in feature_columns],
                "value": values,
                "contribution": contributions,
                "abs_contribution": np.abs(contributions),
                "direction": np.where(
                    contributions >= 0, "Positive", "Negative"
                ),
                "method": method,
            }
        ).sort_values("abs_contribution", ascending=False).reset_index(drop=True)

    if estimator is not None and hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
        return pd.DataFrame(
            {
                "feature": feature_columns,
                "label": [FEATURE_LABELS.get(c, c) for c in feature_columns],
                "value": values,
                "contribution": importances,
                "abs_contribution": np.abs(importances),
                "direction": "Global importance",
                "method": "Tree-based feature importance",
            }
        ).sort_values("abs_contribution", ascending=False).reset_index(drop=True)

    return pd.DataFrame(
        columns=[
            "feature",
            "label",
            "value",
            "contribution",
            "abs_contribution",
            "direction",
            "method",
        ]
    )


def predict_placement(
    profile: dict[str, Any],
    artifact: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate profile and return placement probability, label, and explanation."""
    loaded = artifact if artifact is not None else load_model_artifact()
    model = loaded["model"]
    feature_columns = list(loaded["feature_columns"])
    threshold = float(loaded["threshold"])
    model_name = str(loaded.get("model_name", type(model).__name__))

    input_df = validate_student_profile(profile, feature_columns=feature_columns)
    probability = float(model.predict_proba(input_df)[0, 1])
    predicted_class = int(probability >= threshold)
    predicted_label = (
        "Placed" if predicted_class == 1 else "Needs Placement Support"
    )

    contributions_df = explain_prediction(model, feature_columns, input_df)

    logger.debug(
        "Predicted placement probability=%.4f class=%d threshold=%.2f",
        probability,
        predicted_class,
        threshold,
    )

    return {
        "probability": probability,
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "threshold": threshold,
        "model_name": model_name,
        "input_df": input_df,
        "contributions": contributions_df,
    }
