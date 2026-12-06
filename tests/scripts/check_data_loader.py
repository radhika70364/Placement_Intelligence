
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_loader import load_table


def main():
    # Load student data from MySQL into pandas
    students = load_table("students")

    print("\n--- Student Data Loaded Successfully ---")
    print("Number of students:", len(students))

    print("\nColumn names:")
    print(students.columns.tolist())

    print("\nFirst 5 students:")
    print(students.head())

    print("\nData types:")
    print(students.dtypes)

    
    print("\n--- Inspecting Numeric Columns ---")

    numeric_columns = [
        "cgpa",
        "aptitude_score",
        "communication_score",
    ]

    print(students[numeric_columns].head(10))

    print("\nActual Python data types of first-row values:")
    for column in numeric_columns:
        value = students[column].iloc[0]
        print(f"{column}: {value!r} -> {type(value).__name__}")

    print("\nMissing values:")
    print(students[numeric_columns].isnull().sum())

    print("\n--- Inspecting Placement Data ---")

    placements = load_table("placements")

    print("Number of placement records:", len(placements))

    print("\nPlacement columns:")
    print(placements.columns.tolist())

    print("\nFirst 5 placement records:")
    print(placements.head())

    print("\nPlacement status distribution:")
    print(placements["placement_status"].value_counts(dropna=False))

    
    print("\n--- Inspecting Experience and Skills Tables ---")

    for table_name in ["internships", "projects", "student_skills"]:
        table = load_table(table_name)

        print(f"\nTable: {table_name}")
        print("Rows:", len(table))
        print("Columns:", table.columns.tolist())
        print(table.head(3).to_string(index=False))

if __name__ == "__main__":
    main()