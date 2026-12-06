"""Student Analytics deep-dive page powered by live database queries."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ui_theme import get_palette, render_page_header, style_axes


def render(get_table_fn) -> None:
    palette = get_palette()
    render_page_header(
        "Student Analytics",
        "Explore how academics, internships, projects, and skill proficiency correlate with placement outcomes and salaries.",
    )

    try:
        with st.spinner("Loading student, experience, and skill tables..."):
            students = get_table_fn("students")
            placements = get_table_fn("placements")
            internships = get_table_fn("internships")
            projects = get_table_fn("projects")
            skills = get_table_fn("student_skills")
    except Exception:
        st.error(
            "Unable to load analytics tables from MySQL. "
            "Check database connectivity and try again."
        )
        return

    if students.empty or placements.empty:
        st.info("No student records available for analysis.")
        return

    # Build unified student analytics frame
    intern_agg = (
        internships.groupby("student_id")
        .agg(
            internship_count=("internship_id", "count"),
            total_internship_months=("duration_months", "sum"),
        )
        .reset_index()
        if not internships.empty
        else pd.DataFrame(columns=["student_id", "internship_count", "total_internship_months"])
    )

    proj_tmp = projects.copy()
    if not proj_tmp.empty:
        proj_tmp["is_advanced"] = (
            proj_tmp["complexity"].astype(str).str.strip().str.lower().eq("advanced").astype(int)
        )
        proj_agg = (
            proj_tmp.groupby("student_id")
            .agg(project_count=("project_id", "count"), advanced_projects=("is_advanced", "sum"))
            .reset_index()
        )
    else:
        proj_agg = pd.DataFrame(columns=["student_id", "project_count", "advanced_projects"])

    skill_agg = (
        skills.groupby("student_id").agg(skill_count=("skill", "nunique")).reset_index()
        if not skills.empty
        else pd.DataFrame(columns=["student_id", "skill_count"])
    )

    df = (
        students.merge(placements, on="student_id", how="inner")
        .merge(intern_agg, on="student_id", how="left")
        .merge(proj_agg, on="student_id", how="left")
        .merge(skill_agg, on="student_id", how="left")
    )
    for col in ("internship_count", "total_internship_months", "project_count", "advanced_projects", "skill_count"):
        df[col] = df[col].fillna(0).astype(int)

    # Interactive filters
    with st.container(border=True):
        f1, f2 = st.columns([1, 2])
        status_filter = f1.selectbox(
            "Placement Status Filter",
            ["All Students", "Placed", "Not Placed"],
        )
        min_cgpa, max_cgpa = float(df["cgpa"].min()), float(df["cgpa"].max())
        cgpa_range = f2.slider(
            "CGPA Range",
            min_value=round(min_cgpa, 2),
            max_value=round(max_cgpa, 2),
            value=(round(min_cgpa, 2), round(max_cgpa, 2)),
            step=0.1,
        )

    filtered = df[(df["cgpa"] >= cgpa_range[0]) & (df["cgpa"] <= cgpa_range[1])].copy()
    if status_filter != "All Students":
        filtered = filtered[filtered["placement_status"] == status_filter]

    if filtered.empty:
        st.warning("No students match the selected filters.")
        return

    st.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** students.")

    tab_acad, tab_exp, tab_skills = st.tabs(
        ["Academic Performance", "Internships & Projects", "Skills & Salary Breakdown"]
    )

    with tab_acad:
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.subheader("CGPA Distribution by Outcome")
                fig, ax = plt.subplots(figsize=(5.5, 3.6))
                for status, color in [("Placed", palette["primary"]), ("Not Placed", palette["amber"])]:
                    subset = filtered.loc[filtered["placement_status"] == status, "cgpa"].dropna()
                    if not subset.empty:
                        ax.hist(subset, bins=16, alpha=0.65, label=f"{status} (n={len(subset)})", color=color, edgecolor=palette["chart_edge"])
                ax.set_xlabel("CGPA")
                ax.set_ylabel("Students")
                ax.legend(fontsize=8.5)
                style_axes(ax, grid_axis="y")
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        with c2:
            with st.container(border=True):
                st.subheader("Backlogs vs. Placement Rate")
                backlog_df = (
                    filtered.groupby("backlogs")["placement_status"]
                    .agg(total="count", placed=lambda s: (s == "Placed").sum())
                    .reset_index()
                )
                backlog_df["rate"] = np.where(
                    backlog_df["total"] > 0,
                    backlog_df["placed"] / backlog_df["total"] * 100.0,
                    0.0,
                )
                fig, ax = plt.subplots(figsize=(5.5, 3.6))
                bars = ax.bar(
                    backlog_df["backlogs"].astype(str),
                    backlog_df["rate"],
                    color=palette["red"],
                    alpha=0.85,
                    width=0.5,
                )
                for bar, row in zip(bars, backlog_df.itertuples()):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        row.rate + 1.5,
                        f"{row.rate:.1f}%\n(n={row.total})",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color=palette["navy"],
                    )
                ax.set_xlabel("Number of Backlogs")
                ax.set_ylabel("Placement Rate (%)")
                ax.set_ylim(0, 108)
                style_axes(ax, grid_axis="y")
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        with st.container(border=True):
            st.subheader("Average Assessment Scores by Placement Status")
            score_summary = (
                filtered.groupby("placement_status")[["cgpa", "aptitude_score", "communication_score", "certification_count"]]
                .mean()
                .round(2)
                .reset_index()
                .rename(
                    columns={
                        "placement_status": "Placement Status",
                        "cgpa": "Avg CGPA",
                        "aptitude_score": "Avg Aptitude",
                        "communication_score": "Avg Communication",
                        "certification_count": "Avg Certifications",
                    }
                )
            )
            st.dataframe(score_summary, width="stretch", hide_index=True)

    with tab_exp:
        e1, e2 = st.columns(2)
        with e1:
            with st.container(border=True):
                st.subheader("Internship Count vs. Placement Rate")
                intern_df = (
                    filtered.groupby("internship_count")["placement_status"]
                    .agg(total="count", placed=lambda s: (s == "Placed").sum())
                    .reset_index()
                )
                intern_df["rate"] = intern_df["placed"] / intern_df["total"] * 100.0
                fig, ax = plt.subplots(figsize=(5.5, 3.6))
                bars = ax.bar(
                    intern_df["internship_count"].astype(str),
                    intern_df["rate"],
                    color=palette["primary"],
                    width=0.5,
                )
                for bar, row in zip(bars, intern_df.itertuples()):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        row.rate + 1.5,
                        f"{row.rate:.1f}% (n={row.total})",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        color=palette["navy"],
                    )
                ax.set_xlabel("Internship Count")
                ax.set_ylabel("Placement Rate (%)")
                ax.set_ylim(0, 105)
                style_axes(ax, grid_axis="y")
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        with e2:
            with st.container(border=True):
                st.subheader("Project Count vs. Placement Rate")
                proj_df = (
                    filtered.groupby("project_count")["placement_status"]
                    .agg(total="count", placed=lambda s: (s == "Placed").sum())
                    .reset_index()
                )
                proj_df["rate"] = proj_df["placed"] / proj_df["total"] * 100.0
                fig, ax = plt.subplots(figsize=(5.5, 3.6))
                bars = ax.bar(
                    proj_df["project_count"].astype(str),
                    proj_df["rate"],
                    color=palette["teal"],
                    width=0.55,
                )
                for bar, row in zip(bars, proj_df.itertuples()):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        row.rate + 1.5,
                        f"{row.rate:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        color=palette["navy"],
                    )
                ax.set_xlabel("Project Count")
                ax.set_ylabel("Placement Rate (%)")
                ax.set_ylim(0, 105)
                style_axes(ax, grid_axis="y")
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

    with tab_skills:
        s1, s2 = st.columns(2)
        filtered_ids = set(filtered["student_id"])
        filtered_skills = skills[skills["student_id"].isin(filtered_ids)].copy()

        with s1:
            with st.container(border=True):
                st.subheader("Skill Proficiency Distribution")
                if filtered_skills.empty:
                    st.info("No skill records match the selected filter.")
                else:
                    prof_counts = (
                        filtered_skills.groupby(["skill", "proficiency"])
                        .size()
                        .unstack(fill_value=0)
                    )
                    for lvl in ["Basic", "Intermediate", "Advanced"]:
                        if lvl not in prof_counts.columns:
                            prof_counts[lvl] = 0
                    prof_counts = prof_counts[["Basic", "Intermediate", "Advanced"]]
                    prof_counts["Total"] = prof_counts.sum(axis=1)
                    prof_counts = prof_counts.sort_values("Total", ascending=True).drop(columns="Total")

                    fig, ax = plt.subplots(figsize=(5.8, 4.2))
                    prof_counts.plot(
                        kind="barh",
                        stacked=True,
                        ax=ax,
                        color=[palette["slate"], palette["primary"], palette["teal"]],
                    )
                    ax.set_xlabel("Number of Students")
                    ax.set_ylabel("")
                    ax.legend(title="Proficiency", fontsize=8, title_fontsize=8)
                    style_axes(ax, grid_axis="x")
                    fig.tight_layout()
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

        with s2:
            with st.container(border=True):
                st.subheader("Average Salary by Job Role & Company")
                placed_filtered = filtered[
                    (filtered["placement_status"] == "Placed") & filtered["salary"].notna()
                ].copy()
                if placed_filtered.empty:
                    st.info("No placed student salary data under current filters.")
                else:
                    role_sal = (
                        placed_filtered.groupby("role")["salary"]
                        .agg(Students="count", Avg_Salary="mean", Median_Salary="median", Max_Salary="max")
                        .sort_values("Avg_Salary", ascending=False)
                        .reset_index()
                    )
                    st.dataframe(
                        role_sal.style.format(
                            {
                                "Avg_Salary": "₹{:,.0f}",
                                "Median_Salary": "₹{:,.0f}",
                                "Max_Salary": "₹{:,.0f}",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )

                    company_sal = (
                        placed_filtered.groupby("company")["salary"]
                        .agg(Students="count", Avg_Salary="mean")
                        .sort_values("Avg_Salary", ascending=False)
                        .reset_index()
                    )
                    st.markdown("**Company-wise Placement Breakdown**")
                    st.dataframe(
                        company_sal.style.format({"Avg_Salary": "₹{:,.0f}"}),
                        width="stretch",
                        hide_index=True,
                    )
