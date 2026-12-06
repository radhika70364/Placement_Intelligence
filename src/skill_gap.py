"""Skill gap analysis logic comparing student skills against role requirements."""

from __future__ import annotations

from typing import Any

import pandas as pd

PROFICIENCY_RANK: dict[str, int] = {
    "basic": 1,
    "intermediate": 2,
    "advanced": 3,
}


def analyze_skill_gap(
    role_requirements_df: pd.DataFrame,
    role: str,
    student_skills_map: dict[str, str] | set[str] | list[str],
) -> dict[str, Any]:
    """Compare a student's skills (and optional proficiencies) to a target role.

    Args:
        role_requirements_df: DataFrame with at least ``role``, ``skill``, ``importance``.
        role: Target role name.
        student_skills_map: Either a ``{skill: proficiency}`` dict or a collection of skill names.

    Returns:
        Dictionary containing ``table``, ``weighted_coverage``, ``matched_count``,
        ``total_count``, ``missing_skills``, and ``priority_skills``.
    """
    if role_requirements_df.empty:
        return {
            "table": pd.DataFrame(),
            "weighted_coverage": 0.0,
            "matched_count": 0,
            "total_count": 0,
            "missing_skills": [],
            "priority_skills": [],
        }

    role_df = role_requirements_df[role_requirements_df["role"] == role].copy()
    if role_df.empty:
        return {
            "table": pd.DataFrame(),
            "weighted_coverage": 0.0,
            "matched_count": 0,
            "total_count": 0,
            "missing_skills": [],
            "priority_skills": [],
        }

    role_df["skill"] = role_df["skill"].astype(str).str.strip()
    role_df["importance"] = pd.to_numeric(role_df["importance"], errors="coerce")
    role_df = role_df.dropna(subset=["importance"]).copy()

    if isinstance(student_skills_map, dict):
        normalized_skills = {
            str(k).strip().casefold(): str(v).strip()
            for k, v in student_skills_map.items()
            if str(k).strip()
        }
    else:
        normalized_skills = {
            str(s).strip().casefold(): "Available"
            for s in student_skills_map
            if str(s).strip()
        }

    statuses: list[str] = []
    student_profs: list[str] = []
    for skill in role_df["skill"]:
        key = skill.casefold()
        if key in normalized_skills:
            statuses.append("Matched")
            student_profs.append(normalized_skills[key])
        else:
            statuses.append("Missing")
            student_profs.append("None")

    role_df["status"] = statuses
    role_df["student_proficiency"] = student_profs
    role_df = role_df.sort_values(
        by=["importance", "skill"], ascending=[False, True]
    ).reset_index(drop=True)

    matched_mask = role_df["status"] == "Matched"
    total_importance = float(role_df["importance"].sum())
    matched_importance = float(role_df.loc[matched_mask, "importance"].sum())
    weighted_coverage = (
        (matched_importance / total_importance) * 100.0 if total_importance > 0 else 0.0
    )

    missing_df = role_df.loc[~matched_mask].sort_values("importance", ascending=False)
    missing_skills = missing_df["skill"].tolist()

    # Priority skills: missing skills ordered by importance, or low-proficiency matches
    priority_skills = [
        f"{row['skill']} (importance {row['importance']:.2f})"
        for _, row in missing_df.iterrows()
    ]

    display_cols = ["skill", "importance", "student_proficiency", "status"]
    rename_map = {
        "skill": "Required Skill",
        "importance": "Importance Weight",
        "student_proficiency": "Student Proficiency",
        "status": "Status",
    }
    if "minimum_proficiency" in role_df.columns:
        display_cols.insert(2, "minimum_proficiency")
        rename_map["minimum_proficiency"] = "Target Level"

    table = role_df[display_cols].rename(columns=rename_map)

    return {
        "table": table,
        "weighted_coverage": weighted_coverage,
        "matched_count": int(matched_mask.sum()),
        "total_count": int(len(role_df)),
        "missing_skills": missing_skills,
        "priority_skills": priority_skills,
    }
