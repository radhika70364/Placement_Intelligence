
import os
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from prepare_dataset import prepare_dataset


def main():
    # Load the prepared dataset from MySQL.
    df = prepare_dataset()

    feature_columns = [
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

    X = df[feature_columns]
    y = df["placed"].astype(int)

    # Reproduce the same train/test split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\n--- Dataset Split ---")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # Train the model.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced",
        ),
    )

    model.fit(X_train, y_train)

    threshold = 0.55

    # Predict probabilities on the held-out test set.
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # Calculate metrics using the actual test labels.
    accuracy = accuracy_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Not Placed", "Placed"],
        output_dict=True,
        zero_division=0,
    )

    print("\n--- Model Evaluation at Threshold 0.55 ---")
    print("Accuracy:", round(accuracy, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Not Placed", "Placed"],
            zero_division=0,
        )
    )
    print("Confusion Matrix (rows = actual, columns = predicted):")
    print(matrix)

    # Save the model and its configuration.
    os.makedirs("models", exist_ok=True)

    model_artifact = {
        "model": model,
        "feature_columns": feature_columns,
        "threshold": threshold,
    }

    joblib.dump(
        model_artifact,
        "models/placement_model.joblib",
    )

    # Save the real test results separately for the dashboard.
    evaluation_artifact = {
        "threshold": threshold,
        "y_true": np.asarray(y_test, dtype=int).tolist(),
        "probabilities": probabilities.tolist(),
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "test_size": int(len(y_test)),
        "train_size": int(len(y_train)),
    }

    joblib.dump(
        evaluation_artifact,
        "models/model_evaluation.joblib",
    )

    print("\nSaved model:")
    print("models/placement_model.joblib")
    print("\nSaved actual test evaluation:")
    print("models/model_evaluation.joblib")
    print("\nThreshold:", threshold)


if __name__ == "__main__":
    main()