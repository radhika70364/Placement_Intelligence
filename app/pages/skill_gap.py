"""Skill Gap Analyzer page backed by MySQL role_requirements and student_skills."""

from __future__ import annotations

import matplotlib.pyplot as plt
import streamlit as st

from skill_gap import analyze_skill_gap
from ui_theme import get_palette, render_page_header, style_axes


def render(get_table_fn) -> None:
    palette = get_palette()
    render_page_header(
        "Skill Gap Analyzer",
        "Compare a student's skill profile against role-specific requirements and importance weights.",
    )

    try:
        with st.spinner("Loading role requirements and student skills..."):
            requirements = get_table_fn("role_requirements")
            skills_data = get_table_fn("student_skills")
    except Exception:
        st.error(
            "Unable to load role requirements or student skills from MySQL. "
            "Please verify database connectivity."
        )
        return

    roles = sorted(requirements["role"].dropna().unique().tolist())
    if not roles:
        st.warning("No target roles were found in `role_requirements`.")
        return

    with st.container(border=True):
        c1, c2 = st.columns([1, 1.4])
        role = c1.selectbox("Select Target Job Role", roles)
        mode = c2.radio(
            "Skill Input Source",
            ["Existing Student (from MySQL)", "Custom Skill List"],
            horizontal=True,
        )

        if mode == "Existing Student (from MySQL)":
            available_students = sorted(
                skills_data["student_id"].dropna().astype(int).unique().tolist()
            )
            if not available_students:
                st.warning("No students found in `student_skills`.")
                return
            student_id = st.selectbox("Select Student ID", available_students)
            stu_rows = skills_data[skills_data["student_id"] == student_id]
            student_skills_map = {
                str(r["skill"]).strip(): str(r.get("proficiency", "Available")).strip()
                for _, r in stu_rows.iterrows()
                if str(r["skill"]).strip()
            }
            if student_skills_map:
                formatted = ", ".join(
                    f"{sk} ({prof})" for sk, prof in sorted(student_skills_map.items())
                )
                st.caption(f"**Recorded skills for Student #{student_id}:** {formatted}")
        else:
            skill_options = sorted(
                {
                    str(skill).strip()
                    for skills in (
                        requirements["skill"],
                        skills_data["skill"],
                    )
                    for skill in skills.dropna()
                    if str(skill).strip()
                },
                key=str.casefold,
            )
            selected_skills = st.multiselect(
                "Select skills",
                options=skill_options,
                default=[
                    skill for skill in ("Python", "SQL") if skill in skill_options
                ],
                help="Choose from the full set of skills in the project database.",
            )
            student_skills_map = selected_skills

    analysis = analyze_skill_gap(requirements, role, student_skills_map)
    table = analysis["table"]

    if table.empty:
        st.info("No skill requirements are defined for this role.")
        return

    k1, k2, k3 = st.columns(3)
    k1.metric("Weighted Skill Coverage", f"{analysis['weighted_coverage']:.1f}%")
    k2.metric("Skills Matched", f"{analysis['matched_count']} / {analysis['total_count']}")
    k3.metric("Missing Skills", f"{len(analysis['missing_skills'])}")

    st.divider()

    left, right = st.columns([1.15, 1])

    with left:
        with st.container(border=True):
            st.subheader(f"Required Skills vs. Match Status ({role})")
            plot_df = table.sort_values("Importance Weight", ascending=True)
            colors = [
                palette["teal"] if status == "Matched" else palette["amber"]
                for status in plot_df["Status"]
            ]

            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            bars = ax.barh(
                plot_df["Required Skill"],
                plot_df["Importance Weight"],
                color=colors,
                height=0.55,
            )
            for bar, (_, r) in zip(bars, plot_df.iterrows()):
                ax.text(
                    r["Importance Weight"] + 0.02,
                    bar.get_y() + bar.get_height() / 2,
                    f"{r['Importance Weight']:.2f} ({r['Status']})",
                    va="center",
                    fontsize=8.5,
                    color=palette["navy"],
                )
            ax.set_xlabel("Importance Weight")
            ax.set_xlim(0, max(plot_df["Importance Weight"]) * 1.38)
            style_axes(ax, grid_axis="x")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with right:
        with st.container(border=True):
            st.subheader("Skill Gap Details")
            st.dataframe(table, width="stretch", hide_index=True)

            if analysis["priority_skills"]:
                st.warning(
                    "**Priority Skills to Improve (highest importance first):**\n\n"
                    + "\n".join(f"- {item}" for item in analysis["priority_skills"])
                )
            else:
                st.success("All listed role requirements are matched.")

    st.caption(
        "Coverage weights reflect role requirements stored in MySQL `role_requirements` "
        "and serve as structured career-readiness guidance."
    )
