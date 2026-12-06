"""Read-only database access layer for the Placement Intelligence System."""

from __future__ import annotations

from pathlib import Path
import sys

import mysql.connector
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[0]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.config import get_db_config, setup_logging

logger = setup_logging()

# Tables that the project is allowed to load
ALLOWED_TABLES: set[str] = {
    "students",
    "placements",
    "student_skills",
    "internships",
    "projects",
    "role_requirements",
}


def get_connection():
    """Create and return a MySQL database connection."""
    db_config = get_db_config()
    if not db_config.get("password"):
        raise ValueError(
            "MYSQL_PASSWORD is not set. Configure it in .env or your environment."
        )

    return mysql.connector.connect(connection_timeout=5, **db_config)


def load_table(table_name: str) -> pd.DataFrame:
    """Load one approved database table into a pandas DataFrame."""
    if table_name not in ALLOWED_TABLES:
        raise ValueError(f"Table is not allowed: {table_name}")

    connection = get_connection()
    cursor = None

    try:
        cursor = connection.cursor()
        cursor.execute(f"SELECT * FROM `{table_name}`")

        rows = cursor.fetchall()
        columns = [column[0] for column in cursor.description]

        df = pd.DataFrame(rows, columns=columns)

        # Convert Decimal-based numeric columns to numeric types
        numeric_columns = [
            "cgpa",
            "aptitude_score",
            "communication_score",
            "importance",
            "salary",
        ]

        for column in numeric_columns:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        logger.debug("Loaded %d rows from table '%s'.", len(df), table_name)
        return df

    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


def load_all_data() -> dict[str, pd.DataFrame]:
    """Load all approved project tables into a dictionary of DataFrames."""
    return {
        table_name: load_table(table_name)
        for table_name in sorted(ALLOWED_TABLES)
    }
