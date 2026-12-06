"""Smoke check for MySQL database connectivity (read-only)."""

from pathlib import Path
import sys

import mysql.connector

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.config import get_db_config


def main() -> None:
    config = get_db_config()
    if not config["password"]:
        print("MYSQL_PASSWORD is not set; skipping live MySQL connection check.")
        return

    try:
        connection = mysql.connector.connect(**config)
        if connection.is_connected():
            print("MySQL connection successful!")
            cursor = connection.cursor()
            cursor.execute("SELECT COUNT(*) FROM students")
            result = cursor.fetchone()
            print("Total students:", result[0])
            cursor.close()
            connection.close()
    except mysql.connector.Error as error:
        print("Database connection failed:", error)


if __name__ == "__main__":
    main()
