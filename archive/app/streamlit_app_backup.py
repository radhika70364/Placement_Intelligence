
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Make the src folder importable
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import load_table


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Placement Intelligence System",
    page_icon="🎓",
    layout="wide",
)

MODEL_PATH = ROOT_DIR / "models" / "placement_model.joblib"


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model_artifact():
    return joblib.load(MODEL_PATH)


# ---------------- LOAD DATA ----------------
@st.cache_data(ttl=60)
def get_table(table_name):
    return load_table(table_name)


# ---------------- SIDEBAR ----------------
st.sidebar.title("🎓 Placement Intelligence")
page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Placement Predictor",
        "Skill Gap Analyzer",
        "Model Evaluation",
    ],
)

st.sidebar.caption("Student outcomes and career readiness")


# ---------------- OVERVIEW ----------------
if page == "Overview":
    st.title("Placement Intelligence Dashboard")
    st.write(
        "Explore student placement outcomes, salary trends, "
        "and career-readiness insights."
    )

    try:
        students = get_table("students")
        placements = get_table("placements")
    except Exception as exc:
        st.error(f"Could not load data from MySQL: {exc}")
        st.stop()

    total_students = len(students)
    placed_count = (
        placements["placement_status"] == "Placed"
    ).sum()
    placement_rate = (
        placed_count / total_students * 100
        if total_students else 0
    )

    salaries = pd.to_numeric(
        placements.loc[
            placements["placement_status"] == "Placed", "salary"
        ],
        errors="coerce",
    ).dropna()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Students", f"{total_students:,}")
    c2.metric("Students Placed", f"{placed_count:,}")
    c3.metric("Placement Rate", f"{placement_rate:.1f}%")

    st.subheader("Placement Status")
    status_counts = placements["placement_status"].value_counts()
    st.bar_chart(status_counts)

    if not salaries.empty:
        st.subheader("Salary Insights")
        s1, s2, s3 = st.columns(3)
        s1.metric("Average Salary", f"₹{salaries.mean():,.0f}")
        s2.metric("Median Salary", f"₹{salaries.median():,.0f}")
        s3.metric("Highest Salary", f"₹{salaries.max():,.0f}")

        st.caption(
            "Salary figures are based on the synthetic dataset "
            "currently stored in MySQL."
        )


# ---------------- PLACEMENT PREDICTOR ----------------
elif page == "Placement Predictor":
    st.title("Student Placement Predictor")
    st.write(
        "Enter a student's profile to estimate placement probability."
    )

    try:
        artifact = load_model_artifact()
        model = artifact["model"]
        feature_columns = artifact["feature_columns"]
        threshold = artifact["threshold"]
    except Exception as exc:
        st.error(f"Could not load the saved model: {exc}")
        st.stop()

    with st.form("student_prediction_form"):
        st.subheader("Academic Profile")
        col1, col2 = st.columns(2)

        with col1:
            cgpa = st.number_input(
                "CGPA", min_value=0.0, max_value=10.0,
                value=7.5, step=0.1
            )
            backlogs = st.number_input(
                "Current / Recorded Backlogs",
                min_value=0, max_value=30, value=0, step=1
            )
            aptitude_score = st.number_input(
                "Aptitude Score (0–100)",
                min_value=0.0, max_value=100.0,
                value=70.0, step=1.0
            )

        with col2:
            communication_score = st.number_input(
                "Communication Score (0–100)",
                min_value=0.0, max_value=100.0,
                value=70.0, step=1.0
            )
            certification_count = st.number_input(
                "Number of Certifications",
                min_value=0, max_value=100, value=2, step=1
            )

        st.subheader("Experience and Skills")
        col3, col4 = st.columns(2)

        with col3:
            internship_count = st.number_input(
                "Number of Internships",
                min_value=0, max_value=30, value=1, step=1
            )
            total_internship_months = st.number_input(
                "Total Internship Duration (months)",
                min_value=0, max_value=120, value=3, step=1
            )
            project_count = st.number_input(
                "Number of Projects",
                min_value=0, max_value=100, value=3, step=1
            )

        with col4:
            advanced_project_count = st.number_input(
                "Advanced Projects",
                min_value=0, max_value=100, value=1, step=1
            )
            skill_count = st.number_input(
                "Distinct Skills",
                min_value=0, max_value=100, value=5, step=1
            )
            advanced_skill_count = st.number_input(
                "Advanced Skills",
                min_value=0, max_value=100, value=2, step=1
            )

        submitted = st.form_submit_button(
            "Estimate Placement Probability",
            type="primary",
        )

    if submitted:
        if advanced_project_count > project_count:
            st.error(
                "Advanced projects cannot exceed total projects."
            )
        elif advanced_skill_count > skill_count:
            st.error(
                "Advanced skills cannot exceed distinct skills."
            )
        elif internship_count == 0 and total_internship_months > 0:
            st.error(
                "Internship duration must be zero if there are no internships."
            )
        else:
            student = pd.DataFrame([{
                "cgpa": cgpa,
                "backlogs": backlogs,
                "aptitude_score": aptitude_score,
                "communication_score": communication_score,
                "certification_count": certification_count,
                "internship_count": internship_count,
                "total_internship_months": total_internship_months,
                "project_count": project_count,
                "advanced_project_count": advanced_project_count,
                "skill_count": skill_count,
                "advanced_skill_count": advanced_skill_count,
            }])[feature_columns]

            probability = model.predict_proba(student)[0, 1]

            st.subheader("Prediction Result")
            st.metric(
                "Estimated Placement Probability",
                f"{probability:.1%}",
            )
            st.progress(float(probability))

            if probability >= threshold:
                st.success(
                    "Model classification: Placed "
                    "(probability meets the selected threshold)."
                )
            else:
                st.warning(
                    "Model classification: Needs Placement Support "
                    "(probability is below the selected threshold)."
                )

            st.caption(
                f"Decision threshold: {threshold:.2f}. "
                "This is a model estimate based on synthetic data, "
                "not a guarantee of an individual outcome."
            )


# ---------------- SKILL GAP ANALYZER ----------------
elif page == "Skill Gap Analyzer":
    st.title("Skill Gap Analyzer")
    st.write(
        "Compare a student's skills with the requirements of a target role."
    )

    try:
        requirements = get_table("role_requirements")
        skills_data = get_table("student_skills")
    except Exception as exc:
        st.error(f"Could not load skill data from MySQL: {exc}")
        st.stop()

    roles = sorted(requirements["role"].dropna().unique().tolist())

    if not roles:
        st.warning("No role requirements were found in the database.")
        st.stop()

    role = st.selectbox("Select Target Role", roles)

    available_students = sorted(
        skills_data["student_id"].dropna().unique().tolist()
    )
    use_existing = st.checkbox(
        "Analyze skills for an existing student",
        value=False,
    )

    if use_existing and available_students:
        student_id = st.selectbox(
            "Select Student ID",
            available_students,
        )
        student_skills = set(
            skills_data.loc[
                skills_data["student_id"] == student_id, "skill"
            ].dropna().astype(str).str.strip()
        )
    else:
        entered_skills = st.text_input(
            "Enter current skills, separated by commas",
            placeholder="Python, SQL, Excel",
        )
        student_skills = {
            skill.strip()
            for skill in entered_skills.split(",")
            if skill.strip()
        }

    role_requirements = requirements[
        requirements["role"] == role
    ].copy()

    role_requirements["skill"] = (
        role_requirements["skill"].astype(str).str.strip()
    )

    role_requirements["importance"] = pd.to_numeric(
        role_requirements["importance"],
        errors="coerce",
    )

    role_requirements = role_requirements.dropna(
        subset=["importance"]
    )

    role_requirements["status"] = role_requirements["skill"].apply(
        lambda skill: (
            "Available" if skill.casefold() in {
                item.casefold() for item in student_skills
            } else "Gap"
        )
    )

    if role_requirements.empty:
        st.info("No skill requirements are available for this role.")
    else:
        matched = role_requirements["status"] == "Available"
        total_importance = role_requirements["importance"].sum()
        matched_importance = role_requirements.loc[
            matched, "importance"
        ].sum()

        coverage = (
            matched_importance / total_importance * 100
            if total_importance > 0 else 0
        )

        st.metric("Weighted Skill Coverage", f"{coverage:.1f}%")
        st.dataframe(
            role_requirements[
                ["skill", "importance", "status"]
            ].rename(columns={
                "skill": "Required Skill",
                "importance": "Importance",
                "status": "Match Status",
            }),
            use_container_width=True,
            hide_index=True,
        )

        gaps = role_requirements.loc[~matched, "skill"].tolist()
        if gaps:
            st.warning("Skills to work on: " + ", ".join(gaps))
        else:
            st.success("All listed role requirements are matched.")

        st.caption(
            "Coverage measures matches against the requirements in "
            "your database; it does not guarantee job readiness."
        )


# ---------------- MODEL EVALUATION ----------------
elif page == "Model Evaluation":
    st.title("Model Evaluation")
    st.write(
        "Review the saved model's previously measured test performance."
    )

    try:
        artifact = load_model_artifact()
    except Exception as exc:
        st.error(f"Could not load the saved model: {exc}")
        st.stop()

    st.metric(
        "Decision Threshold",
        f"{artifact['threshold']:.2f}",
    )
    st.metric(
        "Number of Model Features",
        len(artifact["feature_columns"]),
    )

    st.subheader("Features Used")
    st.write(artifact["feature_columns"])

    st.info(
        "The training script reported a default-threshold ROC-AUC of "
        "0.7135 and accuracy of 67.0% on a 400-record test split. "
        "These figures describe the recorded evaluation, not a new "
        "evaluation performed by this page."
    )

    st.warning(
        "The dataset is synthetic. Performance on this dataset does not "
        "establish real-world predictive accuracy. Threshold selection "
        "should be validated using separate validation data."
    )