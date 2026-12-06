"""Placement Prediction page with validation and per-student explainability."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from predict import load_model_artifact, predict_placement
from ui_theme import get_palette, render_page_header, style_axes


def _build_existing_profile(student_id: int, get_table_fn) -> dict | None:
    """Assemble a student's 11-feature profile from MySQL tables."""
    students = get_table_fn("students")
    internships = get_table_fn("internships")
    projects = get_table_fn("projects")
    skills = get_table_fn("student_skills")

    row = students[students["student_id"] == student_id]
    if row.empty:
        return None
    s = row.iloc[0]

    stu_intern = internships[internships["student_id"] == student_id]
    stu_proj = projects[projects["student_id"] == student_id]
    stu_skills = skills[skills["student_id"] == student_id]

    adv_proj = int(
        stu_proj["complexity"].astype(str).str.strip().str.lower().eq("advanced").sum()
    ) if not stu_proj.empty else 0
    adv_skills = int(
        stu_skills["proficiency"].astype(str).str.strip().str.lower().eq("advanced").sum()
    ) if not stu_skills.empty else 0

    return {
        "cgpa": float(s["cgpa"]),
        "backlogs": int(s["backlogs"]),
        "aptitude_score": float(s["aptitude_score"]),
        "communication_score": float(s["communication_score"]),
        "certification_count": int(s.get("certification_count", 0)),
        "internship_count": int(len(stu_intern)),
        "total_internship_months": int(pd.to_numeric(stu_intern["duration_months"], errors="coerce").fillna(0).sum()) if not stu_intern.empty else 0,
        "project_count": int(len(stu_proj)),
        "advanced_project_count": adv_proj,
        "skill_count": int(stu_skills["skill"].nunique()) if not stu_skills.empty else 0,
        "advanced_skill_count": adv_skills,
    }


def render(get_table_fn, db_available: bool) -> None:
    palette = get_palette()
    render_page_header(
        "Placement Predictor",
        "Estimate placement probability and inspect feature-level drivers for a student profile.",
    )

    try:
        artifact = load_model_artifact()
    except Exception:
        st.error(
            "Could not load the saved placement model artifact. "
            "Confirm that `models/placement_model.joblib` exists and is valid."
        )
        return

    defaults = {
        "cgpa": 7.5,
        "backlogs": 0,
        "aptitude_score": 72.0,
        "communication_score": 74.0,
        "certification_count": 2,
        "internship_count": 1,
        "total_internship_months": 3,
        "project_count": 3,
        "advanced_project_count": 1,
        "skill_count": 5,
        "advanced_skill_count": 2,
    }

    # Optional DB pre-fill
    if db_available:
        with st.expander("Optional: Load an existing student profile from MySQL"):
            try:
                students = get_table_fn("students")
                student_ids = sorted(students["student_id"].dropna().astype(int).tolist())
                selected_id = st.selectbox("Select Student ID", student_ids)
                if st.button("Load Student Profile into Form"):
                    loaded_profile = _build_existing_profile(selected_id, get_table_fn)
                    if loaded_profile:
                        for k, v in loaded_profile.items():
                            st.session_state[f"pred_{k}"] = v
                        st.success(f"Loaded profile for Student #{selected_id}.")
            except Exception:
                st.info("Existing student lookup is currently unavailable.")

    with st.form("student_prediction_form"):
        st.subheader("Academic & Assessment Profile")
        col1, col2 = st.columns(2)
        with col1:
            cgpa = st.number_input(
                "CGPA (0.0 – 10.0)",
                min_value=0.0,
                max_value=10.0,
                value=float(st.session_state.get("pred_cgpa", defaults["cgpa"])),
                step=0.1,
            )
            backlogs = st.number_input(
                "Current / Recorded Backlogs",
                min_value=0,
                max_value=30,
                value=int(st.session_state.get("pred_backlogs", defaults["backlogs"])),
                step=1,
            )
            aptitude_score = st.number_input(
                "Aptitude Score (0 – 100)",
                min_value=0.0,
                max_value=100.0,
                value=float(st.session_state.get("pred_aptitude_score", defaults["aptitude_score"])),
                step=1.0,
            )
        with col2:
            communication_score = st.number_input(
                "Communication Score (0 – 100)",
                min_value=0.0,
                max_value=100.0,
                value=float(st.session_state.get("pred_communication_score", defaults["communication_score"])),
                step=1.0,
            )
            certification_count = st.number_input(
                "Certifications Completed",
                min_value=0,
                max_value=100,
                value=int(st.session_state.get("pred_certification_count", defaults["certification_count"])),
                step=1,
            )

        st.subheader("Experience, Projects & Skills")
        col3, col4 = st.columns(2)
        with col3:
            internship_count = st.number_input(
                "Number of Internships",
                min_value=0,
                max_value=30,
                value=int(st.session_state.get("pred_internship_count", defaults["internship_count"])),
                step=1,
            )
            total_internship_months = st.number_input(
                "Total Internship Duration (months)",
                min_value=0,
                max_value=120,
                value=int(st.session_state.get("pred_total_internship_months", defaults["total_internship_months"])),
                step=1,
            )
            project_count = st.number_input(
                "Number of Projects",
                min_value=0,
                max_value=100,
                value=int(st.session_state.get("pred_project_count", defaults["project_count"])),
                step=1,
            )
        with col4:
            advanced_project_count = st.number_input(
                "Advanced Projects",
                min_value=0,
                max_value=100,
                value=int(st.session_state.get("pred_advanced_project_count", defaults["advanced_project_count"])),
                step=1,
            )
            skill_count = st.number_input(
                "Distinct Skills",
                min_value=0,
                max_value=100,
                value=int(st.session_state.get("pred_skill_count", defaults["skill_count"])),
                step=1,
            )
            advanced_skill_count = st.number_input(
                "Advanced Skills",
                min_value=0,
                max_value=100,
                value=int(st.session_state.get("pred_advanced_skill_count", defaults["advanced_skill_count"])),
                step=1,
            )

        submitted = st.form_submit_button("Estimate Placement Probability", type="primary")

    if submitted:
        profile = {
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
        }

        try:
            result = predict_placement(profile, artifact=artifact)
        except ValueError as validation_err:
            st.error(str(validation_err))
            return
        except Exception:
            st.error("An unexpected error occurred while running the prediction.")
            return

        prob = result["probability"]
        threshold = result["threshold"]

        st.divider()
        st.subheader("Prediction Summary")

        r1, r2, r3 = st.columns(3)
        r1.metric("Estimated Probability", f"{prob:.1%}")
        r2.metric("Predicted Class", result["predicted_label"])
        r3.metric("Decision Threshold", f"{threshold:.2f}")

        st.progress(min(max(prob, 0.0), 1.0))

        if result["predicted_class"] == 1:
            st.success(
                f"Model classification: **Placed** (estimated probability {prob:.1%} "
                f"meets or exceeds threshold {threshold:.2f})."
            )
        else:
            st.warning(
                f"Model classification: **Needs Placement Support** (estimated probability {prob:.1%} "
                f"is below threshold {threshold:.2f})."
            )

        # Feature contribution explainability
        contrib_df = result["contributions"]
        if not contrib_df.empty:
            st.subheader("Profile Factor Breakdown")
            c_left, c_right = st.columns([1.2, 1])

            with c_left:
                plot_df = contrib_df.sort_values("contribution", ascending=True)
                colors = [
                    palette["teal"] if val >= 0 else palette["red"]
                    for val in plot_df["contribution"]
                ]
                fig, ax = plt.subplots(figsize=(6.0, 4.0))
                ax.barh(plot_df["label"], plot_df["contribution"], color=colors)
                ax.axvline(0, color=palette["navy"], linewidth=1, linestyle="--")
                ax.set_xlabel(plot_df["method"].iloc[0])
                ax.set_title("Per-Feature Influence on This Prediction", fontsize=10.5)
                style_axes(ax, grid_axis="x")
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

            with c_right:
                st.markdown("**Key Observations**")
                pos = contrib_df[contrib_df["contribution"] > 0].head(3)
                neg = contrib_df[contrib_df["contribution"] < 0].head(3)
                if not pos.empty:
                    st.markdown("Top supporting factors:")
                    for _, row in pos.iterrows():
                        st.markdown(f"- **{row['label']}** ({row['value']:g}): +{row['contribution']:.3f}")
                if not neg.empty:
                    st.markdown("Top limiting factors:")
                    for _, row in neg.iterrows():
                        st.markdown(f"- **{row['label']}** ({row['value']:g}): {row['contribution']:.3f}")

        st.info(
            f"**Model & Limitations Note:** Predictions use **{result['model_name']}** trained on "
            "synthetic student records (`n=2,000`). Probabilities indicate statistical associations "
            "learned from synthetic data and are not real-world hiring guarantees."
        )
