"""Centralized configuration and path definitions for Placement Intelligence System."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

# Project root directory
ROOT_DIR: Path = Path(__file__).resolve().parents[2]
SRC_DIR: Path = ROOT_DIR / "src"
APP_DIR: Path = ROOT_DIR / "app"
DATA_DIR: Path = ROOT_DIR / "data"
MODELS_DIR: Path = ROOT_DIR / "models"
REPORTS_DIR: Path = ROOT_DIR / "reports"
EXPERIMENTS_REPORT_DIR: Path = REPORTS_DIR / "experiments"
SQL_DIR: Path = ROOT_DIR / "sql"
ARCHIVE_DIR: Path = ROOT_DIR / "archive"

MODEL_PATH: Path = MODELS_DIR / "placement_model.joblib"
EVALUATION_PATH: Path = MODELS_DIR / "model_evaluation.joblib"
ENHANCED_DATA_PATH: Path = DATA_DIR / "enhanced_features_preview.csv"

RANDOM_STATE: int = 42

FEATURE_COLUMNS: list[str] = [
    "cgpa",
    "backlogs",
    "aptitude_score",
    "communication_score",
    "certification_count",
    "internship_count",
    "total_internship_months",
    "project_count",
    "advanced_project_count",
    "skill_count",
    "advanced_skill_count",
]


def _load_dotenv_if_present(env_path: Path) -> None:
    """Load key=value pairs from .env without requiring external packages."""
    try:
        from dotenv import load_dotenv  # type: ignore

        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv_if_present(ROOT_DIR / ".env")


def get_db_config() -> dict[str, Any]:
    """Return MySQL connection parameters from environment variables."""
    port_raw = os.getenv("MYSQL_PORT", "3306")
    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError(f"Invalid MYSQL_PORT value: {port_raw!r}") from exc

    return {
        "host": os.getenv("MYSQL_HOST", "localhost"),
        "user": os.getenv("MYSQL_USER", "root"),
        "password": os.getenv("MYSQL_PASSWORD", ""),
        "database": os.getenv("MYSQL_DATABASE", "placement_intelligence"),
        "port": port,
    }


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure application-wide structured logging."""
    logger = logging.getLogger("placement_intelligence")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
