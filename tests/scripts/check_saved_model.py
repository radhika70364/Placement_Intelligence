
from pathlib import Path
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
artifact = joblib.load(ROOT_DIR / "models" / "placement_model.joblib")

model = artifact["model"]
feature_columns = artifact["feature_columns"]
threshold = artifact["threshold"]

print("Model loaded successfully!")
print("Number of features:", len(feature_columns))
print("Threshold:", threshold)

# Example student profile for a prediction test
student = pd.DataFrame([{
    "cgpa": 8.2,
    "backlogs": 0,
    "aptitude_score": 75,
    "communication_score": 80,
    "certification_count": 3,
    "internship_count": 1,
    "total_internship_months": 3,
    "project_count": 3,
    "advanced_project_count": 1,
    "skill_count": 5,
    "advanced_skill_count": 2,
}])[feature_columns]

placed_probability = model.predict_proba(student)[0, 1]
prediction = (
    "Placed"
    if placed_probability >= threshold
    else "Needs Placement Support"
)

print(f"Estimated placement probability: {placed_probability:.1%}")
print("Prediction:", prediction)