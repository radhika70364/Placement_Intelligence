# Architecture & Viva Preparation Guide

This document summarizes the key engineering and machine learning decisions in the **Placement Intelligence System** for B.Tech final-year evaluation and technical interviews.

---

## 1. Why Prioritize Macro F1 Instead of Accuracy?

In our synthetic dataset (`n=2,000`), roughly ~72% of students are `Placed` and ~28% are `Not Placed`. A naive model that predicts `Placed` for most students can still score ~72% accuracy while failing to identify students who need placement support (`Not Placed`).

- **Macro F1** computes the unweighted arithmetic mean of F1-score for `Not Placed` (class 0) and F1-score for `Placed` (class 1).
- Pairing `class_weight="balanced"` with validation-only threshold tuning ensures balanced detection across both classes.

---

## 2. How Data Leakage Was Prevented

1. **Strict 60 / 20 / 20 Split**:
   - 20% (`400` rows) is locked away as an untouched final test set before any scaling, fitting, or threshold search.
   - The remaining 80% is split into 60% training (`1,200` rows) and 20% validation (`400` rows).
2. **Pipeline-Scoped Scaling**: `StandardScaler()` is wrapped inside a scikit-learn `Pipeline`, ensuring mean/standard deviation are fit **only** on training folds.
3. **Validation-Only Threshold Selection**: The decision threshold is chosen using `X_val, y_val` exclusively, never `X_test, y_test`.
4. **Exclusion of Post-Outcome Columns**: `salary`, `company`, `role`, and `placement_status` are never included in the predictor matrix `X`.

---

## 3. Why Keep the 11-Feature Model Over More Complex Feature Sets?

Ablation experiments in `src/experiments/compare_feature_groups_cv.py` and `src/experiments/final_model_comparison.py` tested adding role-matching scores (30 features) and reducing to 6 core features. Across repeated and stratified CV experiments (`reports/experiments/`), simpler linear models (Logistic Regression) generalized as well as or better than higher-variance tree models and 30-feature sets on this dataset, while remaining transparent and easy to explain per student.

---

## 4. Software Engineering Highlights

- **Centralized Configuration (`src/utils/config.py`)**: Environment-based MySQL credentials via `.env` / `os.getenv`, zero hardcoded secrets.
- **Read-Only Dashboard Access (`src/data_loader.py`)**: `ALLOWED_TABLES` allowlist prevents arbitrary table/SQL injection; `SELECT`-only queries.
- **Artifact Consistency Validation (`src/evaluation.py`)**: Verifies that `placement_model.joblib` and `model_evaluation.joblib` share identical thresholds and valid finite probabilities before rendering metrics.
- **Input Validation (`src/predict.py`)**: Enforces numeric bounds and cross-field domain rules (`advanced_project_count <= project_count`, `advanced_skill_count <= skill_count`, `internship_count == 0 => total_internship_months == 0`).
- **Model Backup Versioning (`src/train_model.py`)**: Automatically copies previous `.joblib` artifacts into `models/backups/` before saving new versions.
