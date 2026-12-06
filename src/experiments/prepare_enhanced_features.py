
from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import load_table


# Proficiency levels used in the database
PROFICIENCY_LEVELS = {
    "basic": 1,
    "intermediate": 2,
    "advanced": 3,
}


def prepare_enhanced_dataset():
    """
    Build enhanced student-level features without modifying:
    - the database
    - the existing prepare_dataset.py
    - saved models or evaluation artifacts
    """

    print("=" * 65)
    print("PLACEMENT INTELLIGENCE SYSTEM")
    print("ENHANCED FEATURE ENGINEERING")
    print("=" * 65)

    # ---------------------------------------------------------
    # 1. Load database tables
    # ---------------------------------------------------------
    students = load_table("students")
    placements = load_table("placements")
    internships = load_table("internships")
    projects = load_table("projects")
    skills = load_table("student_skills")
    requirements = load_table("role_requirements")

    print("\nLoaded records:")
    print("Students:", len(students))
    print("Placements:", len(placements))
    print("Internships:", len(internships))
    print("Projects:", len(projects))
    print("Student skills:", len(skills))
    print("Role requirements:", len(requirements))

    # ---------------------------------------------------------
    # 2. Validate the main records
    # ---------------------------------------------------------
    if not students["student_id"].is_unique:
        raise ValueError("Duplicate student_id values in students.")

    if not placements["student_id"].is_unique:
        raise ValueError("Duplicate student_id values in placements.")

    if students["student_id"].isna().any():
        raise ValueError("Missing student_id values in students.")

    # Start with one row per student.
    df = students.copy()

    # Normalize the existing target labels.
    placement_target = placements[
        ["student_id", "placement_status"]
    ].copy()

    df = df.merge(
        placement_target,
        on="student_id",
        how="left",
        validate="one_to_one",
    )

    target_map = {
        "placed": 1,
        "not placed": 0,
    }

    normalized_status = (
        df["placement_status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    df["placed"] = normalized_status.map(target_map)

    if df["placed"].isna().any():
        raise ValueError(
            "Some students have missing or unrecognized placement labels."
        )

    df["placed"] = df["placed"].astype(int)

    # ---------------------------------------------------------
    # 3. Student and experience features
    # ---------------------------------------------------------
    df["work_experience_months"] = pd.to_numeric(
        df["work_experience_months"],
        errors="coerce",
    ).fillna(0)

    if (df["work_experience_months"] < 0).any():
        raise ValueError("Work experience cannot be negative.")

    # ---------------------------------------------------------
    # 4. Internship features
    # ---------------------------------------------------------
    if internships.empty:
        internship_features = pd.DataFrame(
            columns=[
                "student_id",
                "internship_count",
                "total_internship_months",
            ]
        )
    else:
        internships = internships.copy()

        internships["duration_months"] = pd.to_numeric(
            internships["duration_months"],
            errors="coerce",
        ).fillna(0)

        internship_features = (
            internships.groupby("student_id")
            .agg(
                internship_count=("internship_id", "count"),
                total_internship_months=(
                    "duration_months",
                    "sum",
                ),
            )
            .reset_index()
        )

    # ---------------------------------------------------------
    # 5. Project features
    # ---------------------------------------------------------
    if projects.empty:
        project_features = pd.DataFrame(
            columns=[
                "student_id",
                "project_count",
                "advanced_project_count",
            ]
        )
    else:
        projects = projects.copy()

        projects["is_advanced"] = (
            projects["complexity"]
            .astype("string")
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

    # ---------------------------------------------------------
    # 6. Skill proficiency features
    # ---------------------------------------------------------
    skills = skills.copy()

    skills["proficiency_score"] = pd.to_numeric(
        skills["proficiency_score"],
        errors="coerce",
    )

    # Validate numeric proficiency scores.
    invalid_scores = ~skills["proficiency_score"].isin([1, 2, 3])

    if invalid_scores.any():
        raise ValueError(
            "Invalid or missing proficiency_score values found. "
            "Expected only 1, 2, or 3."
        )

    # Check consistency between the text and numeric columns.
    expected_scores = (
        skills["proficiency"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(PROFICIENCY_LEVELS)
    )

    if not expected_scores.equals(
        skills["proficiency_score"].astype(int)
    ):
        raise ValueError(
            "proficiency and proficiency_score do not match. "
            "Check the database mapping before continuing."
        )

    skills["proficiency_score"] = (
        skills["proficiency_score"].astype(int)
    )

    skill_features = (
        skills.groupby("student_id")
        .agg(
            skill_count=("skill", "nunique"),
            average_proficiency=(
                "proficiency_score",
                "mean",
            ),
            basic_skill_count=(
                "proficiency_score",
                lambda values: (values == 1).sum(),
            ),
            intermediate_skill_count=(
                "proficiency_score",
                lambda values: (values == 2).sum(),
            ),
            advanced_skill_count=(
                "proficiency_score",
                lambda values: (values == 3).sum(),
            ),
        )
        .reset_index()
    )

    # ---------------------------------------------------------
    # 7. Merge student-level features
    # ---------------------------------------------------------
    feature_tables = [
        internship_features,
        project_features,
        skill_features,
    ]

    for feature_table in feature_tables:
        if not feature_table.empty:
            df = df.merge(
                feature_table,
                on="student_id",
                how="left",
                validate="one_to_one",
            )

    count_columns = [
        "internship_count",
        "total_internship_months",
        "project_count",
        "advanced_project_count",
        "skill_count",
        "basic_skill_count",
        "intermediate_skill_count",
        "advanced_skill_count",
    ]

    for column in count_columns:
        if column not in df.columns:
            df[column] = 0

    df[count_columns] = df[count_columns].fillna(0)

    df[count_columns] = df[count_columns].astype(int)

    if "average_proficiency" not in df.columns:
        df["average_proficiency"] = 0.0

    df["average_proficiency"] = (
        df["average_proficiency"].fillna(0).round(3)
    )

    # ---------------------------------------------------------
    # 8. Calculate weighted career-role match features
    # ---------------------------------------------------------
    required_columns = {
        "role",
        "skill",
        "importance",
        "minimum_proficiency",
    }

    missing_columns = required_columns - set(requirements.columns)

    if missing_columns:
        raise ValueError(
            f"Missing role requirement columns: {missing_columns}"
        )

    requirements = requirements.copy()

    requirements["importance"] = pd.to_numeric(
        requirements["importance"],
        errors="coerce",
    )

    if (
        requirements["importance"].isna().any()
        or (requirements["importance"] <= 0).any()
    ):
        raise ValueError(
            "Every role requirement must have positive importance."
        )

    requirements["minimum_score"] = (
        requirements["minimum_proficiency"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(PROFICIENCY_LEVELS)
    )

    if requirements["minimum_score"].isna().any():
        raise ValueError(
            "Unrecognized minimum_proficiency value in role_requirements."
        )

    # Each role gets three features:
    # 1. Weighted percentage of requirements met.
    # 2. Weighted proficiency percentage.
    # 3. Number of required skills below minimum proficiency.
    student_ids = students[["student_id"]].copy()

    role_feature_frames = []

    for role_name in sorted(requirements["role"].dropna().unique()):
        role_requirements = requirements[
            requirements["role"] == role_name
        ].copy()

        # Compare every student against this role's required skills.
        comparisons = student_ids.merge(
            role_requirements,
            how="cross",
        )

        comparisons = comparisons.merge(
            skills[["student_id", "skill", "proficiency_score"]],
            on=["student_id", "skill"],
            how="left",
            validate="one_to_one",
        )

        # Missing skills count as proficiency zero.
        comparisons["proficiency_score"] = (
            comparisons["proficiency_score"].fillna(0)
        )

        comparisons["meets_minimum"] = (
            comparisons["proficiency_score"]
            >= comparisons["minimum_score"]
        ).astype(int)

        comparisons["weighted_met"] = (
            comparisons["importance"]
            * comparisons["meets_minimum"]
        )

        comparisons["weighted_proficiency"] = (
            comparisons["importance"]
            * comparisons["proficiency_score"].clip(upper=3)
            / 3.0
        )

        comparisons["below_minimum"] = (
            comparisons["proficiency_score"]
            < comparisons["minimum_score"]
        ).astype(int)

        comparisons["weighted_below_minimum"] = (
            comparisons["importance"]
            * comparisons["below_minimum"]
        )

        comparisons["weighted_total"] = comparisons["importance"]

        role_scores = (
            comparisons.groupby("student_id")
            .agg(
                weighted_met=("weighted_met", "sum"),
                weighted_proficiency=(
                    "weighted_proficiency",
                    "sum",
                ),
                weighted_below_minimum=(
                    "weighted_below_minimum",
                    "sum",
                ),
                weighted_total=("weighted_total", "sum"),
                below_minimum_skill_count=(
                    "below_minimum",
                    "sum",
                ),
            )
            .reset_index()
        )

        if (role_scores["weighted_total"] <= 0).any():
            raise ValueError(
                f"Role {role_name} has no positive requirement weight."
            )

        role_slug = (
            role_name.strip()
            .lower()
            .replace(" ", "_")
        )

        role_scores[f"{role_slug}_requirements_met_pct"] = (
            100
            * role_scores["weighted_met"]
            / role_scores["weighted_total"]
        ).round(2)

        role_scores[f"{role_slug}_proficiency_pct"] = (
            100
            * role_scores["weighted_proficiency"]
            / role_scores["weighted_total"]
        ).round(2)

        role_scores[f"{role_slug}_weighted_gap_pct"] = (
            100
            * role_scores["weighted_below_minimum"]
            / role_scores["weighted_total"]
        ).round(2)

        role_scores = role_scores[
            [
                "student_id",
                f"{role_slug}_requirements_met_pct",
                f"{role_slug}_proficiency_pct",
                f"{role_slug}_weighted_gap_pct",
                "below_minimum_skill_count",
            ]
        ].rename(
            columns={
                "below_minimum_skill_count":
                    f"{role_slug}_skills_below_minimum"
            }
        )

        role_feature_frames.append(role_scores)

    for role_frame in role_feature_frames:
        df = df.merge(
            role_frame,
            on="student_id",
            how="left",
            validate="one_to_one",
        )

    # ---------------------------------------------------------
    # 9. Final validation and summary
    # ---------------------------------------------------------
    if len(df) != len(students):
        raise ValueError(
            "Student row count changed unexpectedly during feature merging."
        )

    if not df["student_id"].is_unique:
        raise ValueError(
            "Enhanced dataset contains duplicate students."
        )

    if df.isna().any().any():
        missing_summary = df.isna().sum()
        missing_summary = missing_summary[missing_summary > 0]

        raise ValueError(
            "Missing values remain in the enhanced dataset:\n"
            f"{missing_summary}"
        )

    print("\n--- Enhanced Dataset Summary ---")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Unique students:", df["student_id"].nunique())

    print("\nTarget distribution:")
    print(df["placement_status"].value_counts())

    print("\nSkill proficiency summary:")
    print(
        df[
            [
                "skill_count",
                "basic_skill_count",
                "intermediate_skill_count",
                "advanced_skill_count",
                "average_proficiency",
            ]
        ].describe().round(2)
    )

    print("\nWork experience summary:")
    print(df["work_experience_months"].describe().round(2))

    role_score_columns = [
        column
        for column in df.columns
        if column.endswith(
            (
                "_requirements_met_pct",
                "_proficiency_pct",
                "_weighted_gap_pct",
            )
        )
    ]

    print("\nRole-match feature summary:")
    print(df[role_score_columns].describe().round(2).to_string())

    print("\nFirst five rows:")
    print(df.head().to_string(index=False))

    return df


if __name__ == "__main__":
    dataset = prepare_enhanced_dataset()

    # This is a new CSV file, separate from the saved model artifacts.
    output_path = ROOT_DIR / "data" / "enhanced_features_preview.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset.to_csv(output_path, index=False)

    print(f"\nEnhanced dataset saved to: {output_path}")
    print("Existing models, database records, and dashboard were not changed.")