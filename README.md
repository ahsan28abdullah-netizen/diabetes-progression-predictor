# Diabetes Progression Predictor

A regression project that predicts disease progression in diabetes patients
one year after baseline, using 10 clinical measurements (age, sex, BMI,
blood pressure, and six blood serum values).

## Overview
This project demonstrates a complete supervised learning pipeline:
- Data loading and exploration
- Train/test split and feature scaling
- Training and comparing multiple regression models
- Hyperparameter tuning with GridSearchCV
- Model evaluation (RMSE, MAE, R²)
- Saving the best-performing model for reuse

## Dataset
The [Diabetes dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)
built into scikit-learn: 442 patient records, 10 baseline features, and a
quantitative measure of disease progression as the target.

## Models Compared
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | 53.85 | 42.79 | 0.453 |
| Ridge Regression (tuned) | 53.44 | 43.03 | 0.461 |
| **Random Forest (tuned)** | **52.66** | **42.71** | **0.477** |

The tuned Random Forest performed best and was saved as the final model.

## How to Run
```bash
pip install -r requirements.txt
python train_model.py
```

This will print model comparisons, save the best model (`best_model.pkl`),
the fitted scaler (`scaler.pkl`), and a results summary (`results_summary.csv`).

## Tech Stack
Python, scikit-learn, pandas, NumPy, joblib

## Possible Extensions
- Try gradient boosting models (XGBoost, LightGBM)
- Add feature importance visualization
- Deploy as a simple Flask/FastAPI prediction endpoint
