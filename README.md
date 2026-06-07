# Student Performance Predictor & Early-Warning System

A end-to-end machine learning pipeline that predicts whether a student is at risk of failing their final exam — and estimates their exact grade — using demographic, behavioral, and academic features.

---

## Results

| Task | Model | Metric | Score |
|------|-------|--------|-------|
| Regression (predict G3) | Tuned XGBoost | RMSE | 1.374 / 20 |
| Regression (predict G3) | Tuned XGBoost | R² | 0.911 |
| Classification (at-risk flag) | Tuned XGBoost | ROC-AUC | 0.978 |
| Classification (at-risk flag) | Tuned XGBoost | F1 (at-risk class) | 0.880 |

---

## What This Project Does

Given a student's study habits, absences, parental background, and mid-term grades, the model:

1. **Predicts their final grade** (0–20 scale) using regression
2. **Flags them as at-risk** (final grade < 10) using binary classification
3. **Explains why** using SHAP values — identifying the top risk factors per student

---

## Dataset

[UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance) — 395 students, 33 features, Mathematics course.

Features include: study time, absences, past failures, parental education, internet access, alcohol consumption, extracurricular activities, and first two term grades (G1, G2).

---

## Pipeline Overview

```
Raw Data
   │
   ▼
Feature Engineering (8 derived features)
   │  grade_trajectory, study_efficiency, alcohol_total ...
   ▼
Preprocessing
   │  Label encoding, train/test split (stratified)
   ▼
┌──────────────────┬──────────────────┐
│   Regression     │  Classification  │
│                  │                  │
│  Linear          │  Logistic Reg.   │
│  Ridge / Lasso   │  Random Forest   │
│  Random Forest   │  SVM (RBF)       │
│  XGBoost         │  XGBoost         │
│                  │  + SMOTE         │
└────────┬─────────┴────────┬─────────┘
         │                  │
         ▼                  ▼
   Optuna Tuning      Optuna Tuning
   (60 trials)        (60 trials)
         │                  │
         └────────┬─────────┘
                  ▼
          SHAP Interpretability
          (feature importance,
           beeswarm, waterfall)
```

---

## Feature Engineering

Eight derived features created before model training:

| Feature | Description |
|---------|-------------|
| `grade_trajectory` | G2 − G1 (improving or declining?) |
| `g1_g2_mean` | Average of first two term grades |
| `study_efficiency` | G2 ÷ study time |
| `alcohol_total` | Weekday + weekend alcohol combined |
| `parent_edu_mean` | Average of mother's and father's education |
| `absenteeism_risk` | Binned absences (low / medium / high) |
| `has_support` | School or family support available (binary) |
| `failure_flag` | Any past failures (binary) |

---

## Key Findings (SHAP)

| Rank | Feature | Mean \|SHAP\| |
|------|---------|--------------|
| 1 | `g1_g2_mean` | 3.046 |
| 2 | `grade_trajectory` | 0.411 |
| 3 | `study_efficiency` | 0.289 |

> Past term average is **7.4× more predictive** than improvement trend — where a student currently stands matters far more than which direction they're heading.

---

## Tech Stack

| Purpose | Library |
|---------|---------|
| Core ML | scikit-learn, XGBoost |
| Hyperparameter tuning | Optuna (Bayesian, 60 trials) |
| Class imbalance | imbalanced-learn (SMOTE) |
| Interpretability | SHAP |
| EDA & visualization | pandas, matplotlib, seaborn |

---

## How to Run

**1. Clone the repo**
```bash
git clone https://github.com/YOUR_USERNAME/student-performance-predictor.git
cd student-performance-predictor
```

**2. Install dependencies**
```bash
pip install scikit-learn xgboost shap optuna imbalanced-learn pandas matplotlib seaborn notebook
```

**3. Launch the notebook**
```bash
jupyter notebook student_performance_predictor.ipynb
```

Run all cells top to bottom. The dataset is loaded automatically from a public URL — no manual download needed.

---

## Project Structure

```
student-performance-predictor/
│
├── student_performance_predictor.ipynb   # Main notebook (all code)
└── README.md
```

---

## References

- Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
- Lundberg, S. & Lee, S. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
- Akiba, T. et al. (2019). *Optuna: A Next-generation Hyperparameter Optimization Framework*. KDD.
