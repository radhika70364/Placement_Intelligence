"""Dataset preparation and feature engineering for Placement Intelligence System."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[0]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import load_table
from utils.config import FEATURE_COLUMNS, setup_logging

logger = setup_logging()

TARGET_MAPPING: dict[str, int] = {
    "placed": 1,
    "not placed": 0,
}

ENGINEERED_COUNT_FEATURES: list[str] = [
    "internship_count",
    "total_internship_months",
    "project_count",
    "advanced_project_count",
    "skill_count",
    "advanced_skill_count",
]


def build_features_from_tables(
    students: pd.DataFrame,
    placements: pd.DataFrame,
    internships: pd.DataFrame,
    projects: pd.DataFrame,
    skills: pd.DataFrame,
) -> pd.DataFrame:
    """Validate raw tables and build the student-level ML feature dataset.

    Separating this pure transformation from database I/O allows unit testing
    without a live MySQL instance and ensures identical feature engineering
    across training and evaluation workflows.
    """
    if students.empty:
        raise ValueError("Students table is empty.")
    if placements.empty:
        raise ValueError("Placements table is empty.")

    if not students["student_id"].is_unique:
        raise ValueError("Duplicate student_id values found in students.")
    if not placements["student_id"].is_unique:
        raise ValueError("Duplicate student_id values found in placements.")

    placement_target = placements[["student_id", "placement_status"]].copy()
    df = students.merge(
        placement_target,
        on="student_id",
        how="inner",
        validate="one_to_one",
    )

    normalized_status = (
        df["placement_status"].astype(str).str.strip().str.lower()
    )
    df["placed"] = normalized_status.map(TARGET_MAPPING)
    if df["placed"].isna().any():
        bad_values = df.loc[df["placed"].isna(), "placement_status"].unique().tolist()
        raise ValueError(f"Unrecognized placement_status values: {bad_values}")
    df["placed"] = df["placed"].astype(int)

    # 1. Internship features
    if internships.empty:
        internship_features = pd.DataFrame(
            columns=["student_id", "internship_count", "total_internship_months"]
        )
    else:
        internships = internships.copy()
        internships["duration_months"] = pd.to_numeric(
            internships["duration_months"], errors="coerce"
        ).fillna(0)
        internship_features = (
            internships.groupby("student_id")
            .agg(
                internship_count=("internship_id", "count"),
                total_internship_months=("duration_months", "sum"),
            )
            .reset_index()
        )

    # 2. Project features
    if projects.empty:
        project_features = pd.DataFrame(
            columns=["student_id", "project_count", "advanced_project_count"]
        )
    else:
        projects = projects.copy()
        projects["is_advanced"] = (
            projects["complexity"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("advanced")
            .astype(int)
        )
        project_features = (
            projects.groupby("student_id")
            .agg(
                project_count=("project_id", "count"),
                advanced_project_count=("is_advanced", "sum"),
            )
            .reset_index()
        )

    # 3. Skill features
    if skills.empty:
        skill_features = pd.DataFrame(
            columns=["student_id", "skill_count", "advanced_skill_count"]
        )
    else:
        skills = skills.copy()
        skills["is_advanced"] = (
            skills["proficiency"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("advanced")
            .astype(int)
        )
        skill_features = (
            skills.groupby("student_id")
            .agg(
                skill_count=("skill", "nunique"),
                advanced_skill_count=("is_advanced", "sum"),
            )
            .reset_index()
        )

    for feature_df in (internship_features, project_features, skill_features):
        if not feature_df.empty:
            df = df.merge(
                feature_df,
                on="student_id",
                how="left",
                validate="one_to_one",
            )

    for column in ENGINEERED_COUNT_FEATURES:
        if column not in df.columns:
            df[column] = 0

    df[ENGINEERED_COUNT_FEATURES] = (
        df[ENGINEERED_COUNT_FEATURES].fillna(0).astype(int)
    )

    # Ensure model feature columns are numeric and finite
    for column in FEATURE_COLUMNS:
        if column not in df.columns:
            raise ValueError(f"Missing expected feature column: {column}")
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[FEATURE_COLUMNS].isna().any().any():
        missing_cols = df[FEATURE_COLUMNS].columns[
            df[FEATURE_COLUMNS].isna().any()
        ].tolist()
        raise ValueError(f"Missing values in feature columns: {missing_cols}")

    if not np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values detected in engineered features.")

    return df


def prepare_dataset(verbose: bool = False) -> pd.DataFrame:
    """Load tables from MySQL and construct the validated ML dataset."""
    students = load_table("students")
    placements = load_table("placements")
    internships = load_table("internships")
    projects = load_table("projects")
    skills = load_table("student_skills")

    df = build_features_from_tables(
        students=students,
        placements=placements,
        internships=internships,
        projects=projects,
        skills=skills,
    )

    logger.info(
        "Prepared dataset: %d rows, %d features.",
        len(df),
        len(FEATURE_COLUMNS),
    )

    if verbose:
        print(f"Prepared Dataset: {len(df)} rows, {len(df.columns)} columns")
        print("\nTarget distribution:")
        print(df["placement_status"].value_counts())
        print("\nEngineered feature summary:")
        print(df[ENGINEERED_COUNT_FEATURES].describe().round(2))

    return df


if __name__ == "__main__":
    prepare_dataset(verbose=True)
