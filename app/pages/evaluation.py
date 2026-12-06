"""Model Evaluation page displaying saved untouched-test metrics and comparisons."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from evaluation import (
    compute_evaluation_summary,
    extract_feature_importance,
    load_and_validate_evaluation,
    load_experiment_reports,
)
from ui_theme import get_palette, render_page_header, style_axes


def render() -> None:
    palette = get_palette()
    render_page_header(
        "Model Evaluation & Explainability",
        "Metrics computed from the saved model and its untouched 20% test-set evaluation artifact.",
    )

    try:
        artifact, evaluation = load_and_validate_evaluation()
    except Exception:
        st.error(
            "Unable to load or validate the saved model evaluation artifacts. "
            "Check `models/placement_model.joblib` and `models/model_evaluation.joblib`."
        )
        return

    summary = compute_evaluation_summary(artifact, evaluation)
    importance_df = extract_feature_importance(artifact)
    reports = load_experiment_reports()

    # Configuration & Split Summary
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Model", summary["model_name"])
    c2.metric("Decision Threshold", f"{summary['threshold']:.2f}")
    c3.metric("Features Used", f"{summary['feature_count']}")
    train_n = summary["train_size"] if summary["train_size"] is not None else "—"
    c4.metric("Train+Val / Test Split", f"{train_n} / {summary['test_size']}")

    # Primary Performance Metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{summary['accuracy']:.2%}")
    m2.metric("Macro F1", f"{summary['macro_f1']:.3f}")
    m3.metric("ROC-AUC", f"{summary['roc_auc']:.4f}")
    m4.metric("Balanced Accuracy", f"{summary['balanced_accuracy']:.2%}")
    m5.metric("Placed Recall", f"{summary['placed_recall']:.2%}")

    st.divider()

    # Confusion Matrix & ROC Curve
    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            st.subheader("Confusion Matrix (Test Set)")
            matrix = summary["confusion_matrix"]
            fig, ax = plt.subplots(figsize=(4.8, 3.6))
            image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Not Placed", "Placed"])
            ax.set_yticklabels(["Not Placed", "Placed"])
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("Actual Label")
            style_axes(ax, grid_axis=None)

            max_val = matrix.max() if matrix.size else 1
            for row in range(2):
                for col in range(2):
                    val = matrix[row, col]
                    txt_color = "white" if val > max_val * 0.6 else palette["navy"]
                    ax.text(
                        col,
                        row,
                        f"{val:,}",
                        ha="center",
                        va="center",
                        fontsize=12,
                        fontweight="bold",
                        color=txt_color,
                    )
            colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            colorbar.ax.tick_params(colors=palette["navy"])
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with right:
        with st.container(border=True):
            st.subheader("ROC Curve (Test Set)")
            fig, ax = plt.subplots(figsize=(4.8, 3.6))
            ax.plot(
                summary["fpr"],
                summary["tpr"],
                color=palette["primary"],
                linewidth=2.2,
                label=f"{summary['model_name']} (AUC = {summary['roc_auc']:.3f})",
            )
            ax.plot(
                [0, 1],
                [0, 1],
                linestyle="--",
                color=palette["slate"],
                linewidth=1.2,
                label="Random Baseline (AUC = 0.500)",
            )
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.legend(loc="lower right", fontsize=8.5)
            style_axes(ax, grid_axis="both")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    # Per-class Classification Table
    with st.container(border=True):
        st.subheader("Per-Class Classification Metrics")
        st.dataframe(
            summary["metrics_table"].style.format(
                {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}", "Support": "{:.0f}"}
            ),
            width="stretch",
            hide_index=True,
        )

    # Feature Importance & Permutation Importance
    imp_left, imp_right = st.columns(2)
    with imp_left:
        with st.container(border=True):
            st.subheader("Model Feature Importance")
            if importance_df.empty:
                st.info("Feature importance is unavailable for this estimator.")
            else:
                colors = [
                    palette["teal"] if val >= 0 else palette["red"]
                    for val in importance_df["importance"]
                ]
                fig, ax = plt.subplots(figsize=(5.5, 3.8))
                ax.barh(importance_df["label"], importance_df["importance"], color=colors)
                ax.axvline(0, color=palette["navy"], linewidth=1, linestyle="--")
                ax.set_xlabel(importance_df["kind"].iloc[0])
                style_axes(ax, grid_axis="x")
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

    with imp_right:
        with st.container(border=True):
            st.subheader("Permutation Importance (Macro F1)")
            perm_df = reports.get("permutation_importance")
            if perm_df is None or perm_df.empty:
                st.info("Run `src/experiments/analyze_permutation_importance.py` to generate permutation metrics.")
            else:
                perm_sorted = perm_df.sort_values("Importance Mean", ascending=True)
                colors = [
                    palette["primary"] if val >= 0 else palette["slate"]
                    for val in perm_sorted["Importance Mean"]
                ]
                fig, ax = plt.subplots(figsize=(5.5, 3.8))
                ax.barh(
                    perm_sorted["Feature"],
                    perm_sorted["Importance Mean"],
                    xerr=perm_sorted["Importance Std"],
                    color=colors,
                    alpha=0.9,
                )
                ax.axvline(0, color=palette["navy"], linewidth=1, linestyle="--")
                ax.set_xlabel("Mean Macro F1 Drop on Shuffling")
                style_axes(ax, grid_axis="x")
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

    # Validation & Cross-Validation Model Comparison
    st.subheader("Model Comparison")
    comp_left, comp_right = st.columns(2)

    with comp_left:
        with st.container(border=True):
            st.markdown("**Validation Split Selection (60/20/20 Pipeline)**")
            val_results = summary.get("validation_results") or []
            if val_results:
                val_df = pd.DataFrame(val_results).rename(
                    columns={
                        "model_name": "Model",
                        "threshold": "Selected Threshold",
                        "validation_macro_f1": "Val Macro F1",
                        "validation_roc_auc": "Val ROC-AUC",
                    }
                )
                st.dataframe(
                    val_df.style.format(
                        {"Selected Threshold": "{:.2f}", "Val Macro F1": "{:.4f}", "Val ROC-AUC": "{:.4f}"}
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("Validation comparison metadata is not recorded in this evaluation artifact.")

    with comp_right:
        with st.container(border=True):
            st.markdown("**5-Fold Stratified Cross-Validation Comparison**")
            cv_df = reports.get("cv_comparison")
            if cv_df is not None and not cv_df.empty:
                cols = [
                    "Model",
                    "macro_f1_mean",
                    "balanced_accuracy_mean",
                    "roc_auc_mean",
                    "accuracy_mean",
                ]
                available = [c for c in cols if c in cv_df.columns]
                st.dataframe(
                    cv_df[available].rename(
                        columns={
                            "macro_f1_mean": "Macro F1",
                            "balanced_accuracy_mean": "Balanced Acc",
                            "roc_auc_mean": "ROC-AUC",
                            "accuracy_mean": "Accuracy",
                        }
                    ).style.format(
                        {
                            "Macro F1": "{:.3f}",
                            "Balanced Acc": "{:.3f}",
                            "ROC-AUC": "{:.3f}",
                            "Accuracy": "{:.3f}",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("Cross-validation report CSV not found.")

    st.warning(
        "**Methodology & Synthetic Data Disclaimer:** This project evaluates models on a synthetic "
        "student dataset (`n=2,000`), so reported metrics do not establish real-world placement accuracy. "
        "Decision thresholds were selected strictly on validation data; the test set was reserved for final evaluation."
    )
