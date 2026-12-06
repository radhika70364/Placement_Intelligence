"""Main Streamlit entry point for the Placement Intelligence System."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_DIR = ROOT_DIR / "app"
SRC_DIR = ROOT_DIR / "src"

for path_item in (str(APP_DIR), str(SRC_DIR)):
    if path_item not in sys.path:
        sys.path.insert(0, path_item)

from data_loader import get_connection, load_table
from pages import analytics, evaluation, overview, predictor, skill_gap
from utils.config import setup_logging

logger = setup_logging()

st.set_page_config(
    page_title="Placement Intelligence System",
    page_icon="PI",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_data(ttl=60, show_spinner=False)
def get_table(table_name: str):
    """Load an approved MySQL table with short-lived caching."""
    return load_table(table_name)


@st.cache_data(ttl=30, show_spinner=False)
def check_database_status() -> bool:
    """Verify MySQL connectivity without exposing connection details."""
    try:
        conn = get_connection()
        is_ok = bool(conn.is_connected())
        conn.close()
        return is_ok
    except Exception as exc:
        logger.warning("Database health check failed: %s", type(exc).__name__)
        return False


def main() -> None:
    db_ok = check_database_status()

    with st.sidebar:
        st.markdown("## Placement Intelligence")
        st.caption("Academic Analytics & Career Readiness")
        st.divider()

        selected_page = st.radio(
            "Navigation",
            [
                "Overview Dashboard",
                "Student Analytics",
                "Placement Prediction",
                "Skill Gap Analyzer",
                "Model Evaluation",
            ],
            label_visibility="collapsed",
        )

    if selected_page == "Overview Dashboard":
        overview.render(get_table)
    elif selected_page == "Student Analytics":
        analytics.render(get_table)
    elif selected_page == "Placement Prediction":
        predictor.render(get_table, db_available=db_ok)
    elif selected_page == "Skill Gap Analyzer":
        skill_gap.render(get_table)
    elif selected_page == "Model Evaluation":
        evaluation.render()


if __name__ == "__main__":
    main()
