"""Fast smoke tests for Streamlit dashboard modules and helper logic."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_DIR = ROOT_DIR / "app"
SRC_DIR = ROOT_DIR / "src"

for path_item in (str(APP_DIR), str(SRC_DIR)):
    if path_item not in sys.path:
        sys.path.insert(0, path_item)


def _mock_tables() -> dict[str, pd.DataFrame]:
    return {
        "students": pd.DataFrame(
            [
                {
                    "student_id": 1001,
                    "gender": "Female",
                    "cgpa": 8.4,
                    "backlogs": 0,
                    "aptitude_score": 82.0,
                    "communication_score": 84.0,
                    "certification_count": 3,
                },
                {
                    "student_id": 1002,
                    "gender": "Male",
                    "cgpa": 6.5,
                    "backlogs": 2,
                    "aptitude_score": 55.0,
                    "communication_score": 58.0,
                    "certification_count": 1,
                },
            ]
        ),
        "placements": pd.DataFrame(
            [
                {
                    "student_id": 1001,
                    "placement_status": "Placed",
                    "company": "TCS",
                    "role": "Data Analyst",
                    "salary": 650000.0,
                },
                {
                    "student_id": 1002,
                    "placement_status": "Not Placed",
                    "company": None,
                    "role": None,
                    "salary": None,
                },
            ]
        ),
        "internships": pd.DataFrame(
            [
                {
                    "internship_id": 1,
                    "student_id": 1001,
                    "company": "TCS",
                    "duration_months": 3,
                    "domain": "FinTech",
                }
            ]
        ),
        "projects": pd.DataFrame(
            [
                {
                    "project_id": 1,
                    "student_id": 1001,
                    "project_name": "BI Dashboard",
                    "domain": "FinTech",
                    "technology": "SQL",
                    "complexity": "Advanced",
                }
            ]
        ),
        "student_skills": pd.DataFrame(
            [
                {"student_id": 1001, "skill": "SQL", "proficiency": "Advanced"},
                {"student_id": 1001, "skill": "Python", "proficiency": "Intermediate"},
            ]
        ),
        "role_requirements": pd.DataFrame(
            [
                {"role": "Data Analyst", "skill": "SQL", "importance": 0.95},
                {"role": "Data Analyst", "skill": "Excel", "importance": 0.85},
            ]
        ),
    }


class TestStreamlitModules(unittest.TestCase):
    def test_all_dashboard_modules_import_cleanly(self) -> None:
        modules = [
            "ui_theme",
            "pages.overview",
            "pages.analytics",
            "pages.predictor",
            "pages.skill_gap",
            "pages.evaluation",
        ]
        for mod_name in modules:
            mod = importlib.import_module(mod_name)
            self.assertTrue(
                hasattr(mod, "render") or mod_name == "ui_theme",
                f"Expected render() in {mod_name}",
            )

    def test_predictor_profile_builder_from_tables(self) -> None:
        from pages.predictor import _build_existing_profile

        tables = _mock_tables()
        profile = _build_existing_profile(1001, lambda name: tables[name])
        self.assertIsNotNone(profile)
        self.assertEqual(profile["internship_count"], 1)
        self.assertEqual(profile["total_internship_months"], 3)
        self.assertEqual(profile["advanced_project_count"], 1)
        self.assertEqual(profile["advanced_skill_count"], 1)


if __name__ == "__main__":
    unittest.main()
