"""Tests for saved model artifacts, prediction output, and evaluation metrics."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import joblib  # noqa: F401
    import sklearn  # noqa: F401

    from evaluation import (
        compute_evaluation_summary,
        extract_feature_importance,
        load_and_validate_evaluation,
    )
    from predict import load_model_artifact, predict_placement
    from utils.config import FEATURE_COLUMNS

    HAS_ML_DEPS = True
except ImportError:
    HAS_ML_DEPS = False


@unittest.skipUnless(HAS_ML_DEPS, "scikit-learn and joblib are required")
class TestModelArtifacts(unittest.TestCase):
    def test_load_model_and_predict(self) -> None:
        artifact = load_model_artifact()
        self.assertEqual(list(artifact["feature_columns"]), FEATURE_COLUMNS)

        sample = {
            "cgpa": 8.2,
            "backlogs": 0,
            "aptitude_score": 75.0,
            "communication_score": 80.0,
            "certification_count": 3,
            "internship_count": 1,
            "total_internship_months": 3,
            "project_count": 3,
            "advanced_project_count": 1,
            "skill_count": 5,
            "advanced_skill_count": 2,
        }
        result = predict_placement(sample, artifact=artifact)
        self.assertGreaterEqual(result["probability"], 0.0)
        self.assertLessEqual(result["probability"], 1.0)
        self.assertIn(result["predicted_class"], (0, 1))
        self.assertFalse(result["contributions"].empty)

    def test_evaluation_artifact_and_importance(self) -> None:
        artifact, evaluation = load_and_validate_evaluation()
        summary = compute_evaluation_summary(artifact, evaluation)

        self.assertGreater(summary["test_size"], 0)
        self.assertGreaterEqual(summary["roc_auc"], 0.0)
        self.assertLessEqual(summary["roc_auc"], 1.0)
        self.assertEqual(summary["confusion_matrix"].shape, (2, 2))

        imp_df = extract_feature_importance(artifact)
        self.assertEqual(len(imp_df), len(FEATURE_COLUMNS))


if __name__ == "__main__":
    unittest.main()
