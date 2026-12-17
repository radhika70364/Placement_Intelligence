# Placement Intelligence System

An end-to-end academic analytics, skill-gap diagnostics, and placement outcome prediction platform built with Python, MySQL, scikit-learn, and Streamlit.

> **Academic Project Disclaimer:** This project currently uses a synthetic dataset of 2,000 student profiles generated via `src/populate_db.py` for B.Tech final-year demonstration and software/ML engineering evaluation. Model metrics and probabilities reflect patterns learned from synthetic data and do **not** establish real-world hiring accuracy.

---

## 1. Project Overview

The **Placement Intelligence System** integrates a relational MySQL database, a reproducible scikit-learn machine learning pipeline, and a multi-page Streamlit dashboard to help academic placement cells and students:
- Monitor campus placement rates, compensation benchmarks, and academic trends.
- Estimate individual student placement probabilities with per-feature explainability.
- Identify role-specific skill gaps weighted by industry skill importance.
- Inspect unbiased test-set evaluation metrics, ROC curves, confusion matrices, and feature importance.

  
## Dashboard Overview
<img width="1285" height="722" alt="dashboard_preview" src="https://github.com/user-attachments/assets/bbe3d5bc-fc61-4b37-baed-b61d4c9eabde" />

---

## 2. Problem Statement

University placement cells often rely on static spreadsheets and manual heuristics to track student readiness, making it difficult to identify students who need early academic or technical intervention before campus recruitment drives. Meanwhile, students frequently lack structured visibility into which technical skills matter most for target software and data roles.

---

## 3. Motivation

- Provide data-driven early warning signals for students at risk of remaining unplaced (`Needs Placement Support`), rather than optimizing accuracy solely for the majority class.
- Bridge SQL data engineering, reproducible ML experimentation, and interactive product design in a clean, maintainable architecture.
- Replace ad-hoc scripts with a documented, modular system suitable for academic evaluation and technical interviews.

---

## 4. Objectives

1. Design a normalized MySQL schema storing student academics, internships, projects, skills, placement outcomes, and role skill requirements.
2. Build a leakage-free feature engineering and ML training pipeline prioritizing **Macro F1** and balanced performance across both `Placed` and `Not Placed` classes.
3. Implement per-student prediction validation and feature contribution explainability.
4. Build a weighted **Skill Gap Analyzer** backed by database role requirements (`Data Analyst`, `Data Scientist`, `Software Engineer`, `Web Developer`).
5. Deliver a clean, read-only, error-resilient Streamlit dashboard with environment-based configuration and automated unit tests.

---

## 5. Proposed Solution

The system separates concerns across four layers:
1. **Relational Storage (`sql/`, `src/data_loader.py`)**: Six normalized MySQL tables accessed through an allowlisted, read-only query interface for the dashboard.
2. **Feature Engineering & ML Pipeline (`src/prepare_dataset.py`, `src/train_model.py`, `src/predict.py`, `src/evaluation.py`)**: Aggregates student experience, project complexity, and skill proficiency into 11 validated features; compares Logistic Regression and Random Forest using a strict 60/20/20 train/validation/test split; tunes the decision threshold on validation data only; and evaluates once on an untouched test split.
3. **Interactive Analytics Application (`app/`)**: Five-page Streamlit SaaS-style dashboard (`Overview Dashboard`, `Student Analytics`, `Placement Prediction`, `Skill Gap Analyzer`, `Model Evaluation`).
4. **Experimentation & Testing (`src/experiments/`, `tests/`)**: Isolated cross-validation, ablation, threshold stability, and permutation importance scripts alongside an automated `pytest` suite.

---

## 6. Key Features

- **Overview Dashboard**: Live KPIs (Total, Placed, Unplaced, Placement Rate, Average/Median/Highest Salary) and trend charts for CGPA bands and target roles.
- **Student Analytics**: Interactive filtering by placement status and CGPA range across academic performance, internships, projects, skill proficiency stacks, and company/role salary breakdowns.
- **Placement Prediction**: Input form (with optional MySQL student pre-fill), strict domain validation (e.g., advanced projects <= total projects), probability & threshold classification, and per-feature contribution chart.
- **Skill Gap Analyzer**: Compares either a stored student profile or custom comma-separated skills against MySQL `role_requirements`, computing weighted skill coverage and ranked priority gaps.
- **Model Evaluation**: Displays model metadata, Accuracy, Macro F1, ROC-AUC, Balanced Accuracy, Confusion Matrix, ROC Curve, feature coefficients/importances, permutation importance, and cross-validation comparisons.

---

## 7. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python 3.12+ |
| **Database** | MySQL 8.x (`mysql-connector-python`) |
| **Data Processing** | `pandas`, `numpy` |
| **Machine Learning** | `scikit-learn`, `joblib` |
| **Frontend & Visualization** | `streamlit`, `matplotlib` |
| **Configuration & Testing** | `python-dotenv`, `pytest` |

---

## 8. System Architecture

```mermaid
flowchart LR
    DB[(MySQL: placement_intelligence)] --> DL[src/data_loader.py]
    DL --> PD[src/prepare_dataset.py]
    PD --> TM[src/train_model.py]
    TM --> ART[(models/*.joblib)]
    DL --> APP[app/streamlit_app.py]
    ART --> PR[src/predict.py]
    ART --> EV[src/evaluation.py]
    PR --> APP
    EV --> APP
    DL --> SG[src/skill_gap.py]
    SG --> APP
```

---

## 9. Database Schema and Relationships

The `placement_intelligence` database consists of 6 tables defined in [`sql/01_basic_analysis.sql`](sql/01_basic_analysis.sql):

| Table | Primary Key | Key Columns | Relationship |
| :--- | :--- | :--- | :--- |
| `students` | `student_id` | `gender`, `cgpa`, `backlogs`, `aptitude_score`, `communication_score`, `certification_count` | Master entity |
| `internships` | `internship_id` | `student_id` (FK), `company`, `duration_months`, `domain` | Many-to-one with `students` |
| `projects` | `project_id` | `student_id` (FK), `project_name`, `domain`, `technology`, `complexity` | Many-to-one with `students` |
| `student_skills` | `(student_id, skill)` | `proficiency` (`Basic`, `Intermediate`, `Advanced`) | Many-to-one with `students` |
| `placements` | `student_id` (PK & FK) | `placement_status` (`Placed`/`Not Placed`), `company`, `role`, `salary` | One-to-one with `students` |
| `role_requirements` | `(role, skill)` | `importance` (decimal weight) | Standalone lookup for role matching |

---

## 10. Feature Engineering Methodology

[`src/prepare_dataset.py`](src/prepare_dataset.py) merges student master records with grouped experience, project, and skill aggregations into **11 numeric predictor features**:

1. **Academic & Assessment Features (`students`)**: `cgpa`, `backlogs`, `aptitude_score`, `communication_score`, `certification_count`.
2. **Internship Features (`internships`)**: `internship_count`, `total_internship_months`.
3. **Project Features (`projects`)**: `project_count`, `advanced_project_count` (count where `complexity == 'Advanced'`).
4. **Skill Features (`student_skills`)**: `skill_count` (distinct skills), `advanced_skill_count` (count where `proficiency == 'Advanced'`).

Post-outcome columns (`salary`, `company`, `role`, `placement_status`) are strictly excluded from predictors to prevent target leakage. Students with zero internships or projects receive `0` via left joins.

---

## 11. Machine Learning Methodology

1. **Data Splitting**: Stratified **60% Training / 20% Validation / 20% Untouched Test** split (`random_state=42`).
2. **Candidate Models**:
   - **Logistic Regression**: `StandardScaler()` + `LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)`.
   - **Random Forest**: `RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced", random_state=42)`.
3. **Threshold Optimization**: Evaluated across `[0.30, 0.70]` (step `0.01`) **strictly on the validation split** to maximize **Macro F1** (preferring thresholds closer to `0.50` on ties).
4. **Final Training & Evaluation**: The validation-selected model is refitted on `train + val` (80%) and evaluated **once** on the untouched 20% test split (`400` students).
5. **Explainability**: [`src/predict.py`](src/predict.py) computes standardized log-odds contributions for Logistic Regression predictions (and falls back cleanly to global importances for tree ensembles).

---

## 12. Model Evaluation Methodology

- **Primary Metric**: **Macro F1**, ensuring equal weight on both `Placed` and `Not Placed` classes rather than letting majority-class accuracy mask missed at-risk students.
- **Supporting Metrics**: Accuracy, Balanced Accuracy, ROC-AUC, per-class Precision/Recall/F1, and Confusion Matrix.
- **Experimental Findings** (recorded in [`reports/experiments/`](reports/experiments/)):
  - In 5-fold stratified CV (`cross_validation_results.csv`, default threshold `0.50`), Logistic Regression achieved mean ROC-AUC `0.697` and Macro F1 `0.604`, while Random Forest achieved mean ROC-AUC `0.669` and Macro F1 `0.623`.
  - In the 60/20/20 threshold-tuned experiment (`final_model_comparison.csv`), 11-feature Logistic Regression at validation threshold `0.38` achieved test Macro F1 `0.6209`, test Accuracy `73.25%`, and test ROC-AUC `0.7135`.
  - Live metrics for the currently active saved model are loaded dynamically from `models/model_evaluation.joblib` on the **Model Evaluation** dashboard page.

---

## 13. Project Directory Structure

```text
Placement-Intelligence-System/
│
├── .streamlit/
│   └── config.toml                 # Dashboard theme & navigation settings
├── app/
│   ├── streamlit_app.py            # Main Streamlit shell & health indicators
│   ├── ui_theme.py                 # Shared CSS & Matplotlib styling helpers
│   └── pages/
│       ├── overview.py             # Overview Dashboard
│       ├── analytics.py            # Student Analytics deep-dive
│       ├── predictor.py            # Placement Prediction + explainability
│       ├── skill_gap.py            # Role Skill Gap Analyzer
│       └── evaluation.py           # Model Evaluation & comparison charts
├── src/
│   ├── utils/config.py             # Centralized paths, logging, env DB config
│   ├── data_loader.py              # Read-only allowlisted MySQL loader
│   ├── prepare_dataset.py          # Feature engineering & validation
│   ├── train_model.py              # 60/20/20 training & artifact versioning
│   ├── predict.py                  # Inference, validation & explanations
│   ├── evaluation.py               # Artifact validation & metrics computation
│   ├── skill_gap.py                # Weighted skill gap engine
│   ├── populate_db.py              # Synthetic MySQL dataset generator
│   └── experiments/                # CV, ablation, threshold & importance scripts
├── models/
│   ├── placement_model.joblib      # Active serialized prediction artifact
│   └── model_evaluation.joblib     # Saved untouched test-set evaluation artifact
├── reports/experiments/            # Exported CSV summaries from experiments
├── sql/                            # 01_basic .. 05_role MySQL analysis queries
├── tests/                          # Unit & database integration tests
├── docs/                           # Architecture & B.Tech viva guide
├── archive/                        # Recoverable backups of earlier versions
├── data/                           # Exported feature preview CSV
├── requirements.txt
├── .env.example
├── .gitignore
├── run.py                          # Application launcher
└── README.md
```

---

## 14. Installation Instructions

1. **Clone or open the project directory**:
   ```bash
   cd Placement-Intelligence-System
   ```
2. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 15. MySQL Database Setup

1. Ensure MySQL Server is running locally (`localhost:3306`).
2. Create the database and tables using [`sql/01_basic_analysis.sql`](sql/01_basic_analysis.sql) (Steps 1–7, plus `certification_count`).
3. *(Optional, only if initializing an empty database)* Populate synthetic student data:
   ```bash
   python src/populate_db.py
   ```
   > **Warning:** `populate_db.py` clears and regenerates records in `placement_intelligence`. Do not run it against data you wish to preserve.

---

## 16. Environment Variable Configuration

Copy `.env.example` to `.env` and fill in your MySQL credentials:

```env
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_actual_password
MYSQL_DATABASE=placement_intelligence
```

Never commit `.env` to version control (already excluded in `.gitignore`).

---

## 17. Application Execution Instructions

Start the dashboard from the project root using either command:

```bash
python run.py
```
or directly with Streamlit:
```bash
streamlit run app/streamlit_app.py
```

To run the automated unit test suite (DB-independent tests run without MySQL):
```bash
pytest -v
```

---

## 18. Dashboard Screenshots

> *Add screenshots captured from your local Streamlit session into `docs/images/` and link them below:*

- **Overview Dashboard**: `![Overview Dashboard](docs/images/overview.png)` *(placeholder)*
- **Student Analytics**: `![Student Analytics](docs/images/analytics.png)` *(placeholder)*
- **Placement Prediction & Explainability**: `![Placement Predictor](docs/images/predictor.png)` *(placeholder)*
- **Skill Gap Analyzer**: `![Skill Gap Analyzer](docs/images/skill_gap.png)` *(placeholder)*
- **Model Evaluation**: `![Model Evaluation](docs/images/evaluation.png)` *(placeholder)*

---

## 19. Limitations

- **Synthetic Data**: Student profiles, placements, and salaries were synthetically generated; model coefficients and accuracy reflect the generator's distributions rather than real campus hiring dynamics.
- **Static Skill Taxonomy**: `role_requirements` currently covers 4 core roles and 12 predefined skills.
- **Binary Placement Target**: Models predict placed vs. not placed overall, without predicting role-specific hiring probabilities or expected salary regression.
- **Database Schema Note**: [`src/experiments/prepare_enhanced_features.py`](src/experiments/prepare_enhanced_features.py) references `work_experience_months`, `proficiency_score`, and `minimum_proficiency` columns that are present in `data/enhanced_features_preview.csv` but not part of the base `sql/01_basic_analysis.sql` schema.

---

## 20. Future Scope

- Integrate anonymized historical campus placement records for real-world model validation and calibration.
- Add salary-band estimation (regression) and role recommendation ranking.
- Expand `role_requirements` with dynamic curriculum mapping and resume/skill extraction.
- Support batch CSV upload for placement officers to score an entire graduating cohort.
