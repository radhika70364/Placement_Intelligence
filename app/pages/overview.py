"""Overview Dashboard page."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ui_theme import get_palette, render_page_header, style_axes


def render(get_table_fn) -> None:
    palette = get_palette()
    render_page_header(
        "Placement Overview",
        "Campus placement KPIs, salary benchmarks, and academic outcome trends from the database.",
    )

    try:
        with st.spinner("Loading placement records..."):
            students = get_table_fn("students")
            placements = get_table_fn("placements")
    except Exception:
        st.error(
            "Unable to load student and placement data from MySQL. "
            "Verify your database connection and environment settings."
        )
        return

    if students.empty or placements.empty:
        st.info("No student or placement records are currently available.")
        return

    merged = students.merge(placements, on="student_id", how="inner")
    total_students = len(merged)
    placed_mask = merged["placement_status"] == "Placed"
    placed_count = int(placed_mask.sum())
    unplaced_count = int(total_students - placed_count)
    placement_rate = (placed_count / total_students * 100.0) if total_students else 0.0

    salaries = pd.to_numeric(
        merged.loc[placed_mask, "salary"], errors="coerce"
    ).dropna()

    # KPI Row 1: Placement Volume
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students", f"{total_students:,}")
    c2.metric("Placed Students", f"{placed_count:,}")
    c3.metric("Unplaced Students", f"{unplaced_count:,}")
    c4.metric("Placement Rate", f"{placement_rate:.1f}%")

    # KPI Row 2: Compensation Benchmarks
    if not salaries.empty:
        s1, s2, s3 = st.columns(3)
        s1.metric("Average Salary", f"₹{salaries.mean():,.0f}")
        s2.metric("Median Salary", f"₹{salaries.median():,.0f}")
        s3.metric("Highest Salary", f"₹{salaries.max():,.0f}")

    st.divider()

    # Row 1 Charts: Placement Distribution + Salary Distribution
    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True):
            st.subheader("Placement Status Distribution")
            counts = merged["placement_status"].value_counts()
            labels = counts.index.tolist()
            values = counts.values.tolist()
            colors = [
                palette["primary"] if lbl == "Placed" else palette["amber"]
                for lbl in labels
            ]

            fig, ax = plt.subplots(figsize=(5.5, 3.4))
            bars = ax.bar(labels, values, color=colors, width=0.5)
            for bar, val in zip(bars, values):
                pct = (val / total_students * 100.0) if total_students else 0.0
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + max(values) * 0.02,
                    f"{val:,} ({pct:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color=palette["navy"],
                )
            ax.set_ylabel("Students")
            ax.set_ylim(0, max(values) * 1.18 if values else 1)
            style_axes(ax, grid_axis="y")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with col_right:
        with st.container(border=True):
            st.subheader("Salary Distribution (Placed Students)")
            if salaries.empty:
                st.info("No salary records available for placed students.")
            else:
                fig, ax = plt.subplots(figsize=(5.5, 3.4))
                ax.hist(
                    salaries / 100000.0,
                    bins=15,
                    color=palette["primary"],
                    edgecolor=palette["chart_edge"],
                    alpha=0.88,
                )
                mean_lpa = salaries.mean() / 100000.0
                median_lpa = salaries.median() / 100000.0
                ax.axvline(
                    mean_lpa,
                    color=palette["red"],
                    linestyle="--",
                    linewidth=1.5,
                    label=f"Mean: ₹{mean_lpa:.2f} LPA",
                )
                ax.axvline(
                    median_lpa,
                    color=palette["teal"],
                    linestyle="-.",
                    linewidth=1.5,
                    label=f"Median: ₹{median_lpa:.2f} LPA",
                )
                ax.set_xlabel("Annual Salary (LPA)")
                ax.set_ylabel("Placed Students")
                ax.legend(fontsize=8, frameon=True)
                style_axes(ax, grid_axis="y")
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

    # Row 2 Charts: Academic Performance Insights + Role Trends
    col_a, col_b = st.columns(2)

    with col_a:
        with st.container(border=True):
            st.subheader("Academic Performance vs. Placement Rate")
            cgpa_bins = [0.0, 7.0, 8.0, 9.0, 10.1]
            cgpa_labels = ["< 7.0", "7.0 – 7.99", "8.0 – 8.99", "9.0+"]
            temp = merged.copy()
            temp["cgpa_band"] = pd.cut(
                temp["cgpa"], bins=cgpa_bins, labels=cgpa_labels, right=False
            )
            cgpa_summary = (
                temp.groupby("cgpa_band", observed=False)["placement_status"]
                .agg(
                    total="count",
                    placed=lambda s: (s == "Placed").sum(),
                )
                .reset_index()
            )
            cgpa_summary["rate"] = np.where(
                cgpa_summary["total"] > 0,
                cgpa_summary["placed"] / cgpa_summary["total"] * 100.0,
                0.0,
            )

            fig, ax = plt.subplots(figsize=(5.5, 3.4))
            bars = ax.bar(
                cgpa_summary["cgpa_band"].astype(str),
                cgpa_summary["rate"],
                color=palette["teal"],
                width=0.55,
            )
            for bar, rate in zip(bars, cgpa_summary["rate"]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    rate + 1.5,
                    f"{rate:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color=palette["navy"],
                )
            ax.set_xlabel("CGPA Band")
            ax.set_ylabel("Placement Rate (%)")
            ax.set_ylim(0, 105)
            style_axes(ax, grid_axis="y")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with col_b:
        with st.container(border=True):
            st.subheader("Placement Trends by Target Role")
            role_df = merged[placed_mask & merged["role"].notna()].copy()
            if role_df.empty:
                st.info("No role-level placement data available.")
            else:
                role_summary = (
                    role_df.groupby("role")
                    .agg(
                        placed_count=("student_id", "count"),
                        avg_salary=("salary", "mean"),
                    )
                    .sort_values("placed_count", ascending=True)
                    .reset_index()
                )

                fig, ax = plt.subplots(figsize=(5.5, 3.4))
                bars = ax.barh(
                    role_summary["role"],
                    role_summary["placed_count"],
                    color=palette["primary"],
                    height=0.55,
                )
                for bar, (_, r) in zip(bars, role_summary.iterrows()):
                    ax.text(
                        r["placed_count"] + max(role_summary["placed_count"]) * 0.02,
                        bar.get_y() + bar.get_height() / 2,
                        f"{int(r['placed_count'])}  (₹{r['avg_salary']/1e5:.2f}L avg)",
                        va="center",
                        fontsize=8.5,
                        color=palette["navy"],
                    )
                ax.set_xlabel("Placed Students")
                ax.set_xlim(0, max(role_summary["placed_count"]) * 1.45)
                style_axes(ax, grid_axis="x")
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

    st.caption(
        "All dashboard metrics are computed directly from the MySQL `placement_intelligence` "
        "synthetic academic dataset."
    )
