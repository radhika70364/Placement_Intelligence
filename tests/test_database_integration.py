"""Read-only database integration tests (skipped when MySQL is unconfigured)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import mysql.connector  # noqa: F401
    import pandas  # noqa: F401

    from data_loader import ALLOWED_TABLES, get_connection, load_table
    from utils.config import get_db_config

    HAS_DB_DEPS = True
except ImportError:
    HAS_DB_DEPS = False


def _mysql_reachable() -> bool:
    if not HAS_DB_DEPS:
        return False
    cfg = get_db_config()
    if not cfg.get("password"):
        return False
    try:
        conn = get_connection()
        ok = bool(conn.is_connected())
        conn.close()
        return ok
    except Exception:
        return False


class TestDatabaseIntegration(unittest.TestCase):
    @unittest.skipUnless(HAS_DB_DEPS, "mysql-connector-python and pandas required")
    def test_disallowed_table_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_table("non_existent_or_unsafe_table")

    @unittest.skipUnless(_mysql_reachable(), "MySQL database not configured/reachable")
    def test_read_only_tables_load(self) -> None:
        for table_name in sorted(ALLOWED_TABLES):
            df = load_table(table_name)
            self.assertGreater(len(df), 0, f"Expected rows in {table_name}")


if __name__ == "__main__":
    unittest.main()
