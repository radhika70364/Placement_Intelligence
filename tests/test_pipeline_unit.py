"""Database-independent unit tests for feature engineering, validation, and skill gap."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import pandas as pd

    from predict import validate_student_profile
    from prepare_dataset import build_features_from_tables
    from skill_gap import analyze_skill_gap

    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


@unittest.skipUnless(HAS_PANDAS, "pandas is required for data pipeline unit tests")
class TestPipelineUnit(unittest.TestCase):
    def setUp(self) -> None:
        self.valid_profile = {
            "cgpa": 8.2,
            "backlogs": 0,
            "aptitude_score": 78.0,
            "communication_score": 82.0,
            "certification_count": 3,
            "internship_count": 1,
            "total_internship_months": 3,
            "project_count": 3,
            "advanced_project_count": 1,
            "skill_count": 5,
            "advanced_skill_count": 2,
        }

    def test_validate_student_profile_valid(self) -> None:
        df = validate_student_profile(self.valid_profile)
        self.assertEqual(df.shape, (1, 11))
        self.assertAlmostEqual(float(df["cgpa"].iloc[0]), 8.2)

    def test_validate_student_profile_rejects_out_of_range_cgpa(self) -> None:
        bad = {**self.valid_profile, "cgpa": 11.5}
        with self.assertRaises(ValueError):
            validate_student_profile(bad)

    def test_validate_student_profile_rejects_inconsistent_projects(self) -> None:
        bad = {**self.valid_profile, "project_count": 1, "advanced_project_count": 2}
        with self.assertRaises(ValueError):
            validate_student_profile(bad)

    def test_validate_student_profile_rejects_inconsistent_skills(self) -> None:
        bad = {**self.valid_profile, "skill_count": 2, "advanced_skill_count": 4}
        with self.assertRaises(ValueError):
            validate_student_profile(bad)

    def test_validate_student_profile_rejects_inconsistent_internships(self) -> None:
        bad = {**self.valid_profile, "internship_count": 0, "total_internship_months": 3}
        with self.assertRaises(ValueError):
            validate_student_profile(bad)

    def test_build_features_from_tables_zero_fills_missing_experience(self) -> None:
        students = pd.DataFrame(
            [
                {
                    "student_id": 1,
                    "gender": "Female",
                    "cgpa": 8.5,
                    "backlogs": 0,
                    "aptitude_score": 80.0,
                    "communication_score": 85.0,
                    "certification_count": 2,
                },
                {
                    "student_id": 2,
                    "gender": "Male",
                    "cgpa": 6.4,
                    "backlogs": 2,
                    "aptitude_score": 55.0,
                    "communication_score": 60.0,
                    "certification_count": 0,
                },
            ]
        )
        placements = pd.DataFrame(
            [
                {"student_id": 1, "placement_status": "Placed"},
                {"student_id": 2, "placement_status": "Not Placed"},
            ]
        )
        internships = pd.DataFrame(
            [{"internship_id": 10, "student_id": 1, "duration_months": 4}]
        )
        projects = pd.DataFrame(
            [
                {"project_id": 100, "student_id": 1, "complexity": "Advanced"},
                {"project_id": 101, "student_id": 1, "complexity": "Basic"},
            ]
        )
        skills = pd.DataFrame(
            [
                {"student_id": 1, "skill": "Python", "proficiency": "Advanced"},
                {"student_id": 1, "skill": "SQL", "proficiency": "Intermediate"},
            ]
        )

        result = build_features_from_tables(
            students, placements, internships, projects, skills
        )
        self.assertEqual(len(result), 2)
        row_s2 = result[result["student_id"] == 2].iloc[0]
        self.assertEqual(int(row_s2["internship_count"]), 0)
        self.assertEqual(int(row_s2["project_count"]), 0)
        self.assertEqual(int(row_s2["skill_count"]), 0)
        self.assertEqual(int(row_s2["placed"]), 0)

    def test_skill_gap_analysis_weighted_coverage(self) -> None:
        reqs = pd.DataFrame(
            [
                {"role": "Data Analyst", "skill": "SQL", "importance": 0.95},
                {"role": "Data Analyst", "skill": "Excel", "importance": 0.85},
                {"role": "Data Analyst", "skill": "Python", "importance": 0.75},
            ]
        )
        res = analyze_skill_gap(reqs, "Data Analyst", {"sql": "Advanced"})
        expected_cov = (0.95 / (0.95 + 0.85 + 0.75)) * 100.0
        self.assertAlmostEqual(res["weighted_coverage"], expected_cov, places=2)
        self.assertEqual(res["matched_count"], 1)
        self.assertEqual(res["missing_skills"], ["Excel", "Python"])


if __name__ == "__main__":
    unittest.main()
