"""Unit tests for centralized configuration and path resolution."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.config import (
    EVALUATION_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    ROOT_DIR as CONFIG_ROOT_DIR,
    get_db_config,
)


class TestConfig(unittest.TestCase):
    def test_project_paths_exist(self) -> None:
        self.assertEqual(CONFIG_ROOT_DIR, ROOT_DIR)
        self.assertTrue(MODEL_PATH.exists(), f"Missing model artifact: {MODEL_PATH}")
        self.assertTrue(
            EVALUATION_PATH.exists(), f"Missing evaluation artifact: {EVALUATION_PATH}"
        )

    def test_feature_columns_count_and_order(self) -> None:
        self.assertEqual(len(FEATURE_COLUMNS), 11)
        self.assertEqual(FEATURE_COLUMNS[0], "cgpa")
        self.assertEqual(FEATURE_COLUMNS[-1], "advanced_skill_count")

    def test_db_config_reads_env(self) -> None:
        env_vars = {
            "MYSQL_HOST": "127.0.0.1",
            "MYSQL_PORT": "3307",
            "MYSQL_USER": "tester",
            "MYSQL_PASSWORD": "secret",
            "MYSQL_DATABASE": "test_db",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            cfg = get_db_config()
        self.assertEqual(cfg["host"], "127.0.0.1")
        self.assertEqual(cfg["port"], 3307)
        self.assertEqual(cfg["user"], "tester")
        self.assertEqual(cfg["database"], "test_db")

    def test_invalid_port_raises(self) -> None:
        with patch.dict(os.environ, {"MYSQL_PORT": "not_a_number"}, clear=False):
            with self.assertRaises(ValueError):
                get_db_config()


if __name__ == "__main__":
    unittest.main()
