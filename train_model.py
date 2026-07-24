"""
Diabetes Progression Predictor
--------------------------------
A regression project that predicts disease progression in diabetes
patients one year after baseline, using clinical measurements.

Dataset: sklearn's built-in Diabetes dataset (442 patients, 10 features:
age, sex, BMI, blood pressure, and six blood serum measurements).

Pipeline: data loading -> train/test split -> feature scaling ->
model training (Linear Regression, Random Forest) -> evaluation ->
hyperparameter tuning -> save best model.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib


def load_data():
    """Load the diabetes dataset and return features/target as a DataFrame."""
    data = load_diabetes(as_frame=True)
    X = data.data
    y = data.target
    print(f"Loaded dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {list(X.columns)}")
    return X, y


def evaluate(model, X_test, y_test, name):
    """Print RMSE, MAE, and R^2 for a fitted model."""
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"\n--- {name} ---")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE:  {mae:.2f}")
    print(f"R^2:  {r2:.3f}")
    return {"model": name, "rmse": rmse, "mae": mae, "r2": r2}


def main():
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = []

    # Baseline: Linear Regression
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_scaled, y_train)
    results.append(evaluate(lin_reg, X_test_scaled, y_test, "Linear Regression"))

    # Ridge Regression with hyperparameter tuning
    ridge_params = {"alpha": [0.1, 1.0, 10.0, 50.0, 100.0]}
    ridge_grid = GridSearchCV(Ridge(), ridge_params, cv=5, scoring="r2")
    ridge_grid.fit(X_train_scaled, y_train)
    print(f"\nBest Ridge alpha: {ridge_grid.best_params_}")
    results.append(evaluate(ridge_grid.best_estimator_, X_test_scaled, y_test, "Ridge Regression (tuned)"))

    # Random Forest with hyperparameter tuning
    rf_params = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 10, None],
    }
    rf_grid = GridSearchCV(
        RandomForestRegressor(random_state=42), rf_params, cv=5, scoring="r2"
    )
    rf_grid.fit(X_train_scaled, y_train)
    print(f"\nBest RF params: {rf_grid.best_params_}")
    results.append(evaluate(rf_grid.best_estimator_, X_test_scaled, y_test, "Random Forest (tuned)"))

    # Pick best model by R^2 and save it
    best = max(results, key=lambda r: r["r2"])
    print(f"\n=== Best model: {best['model']} (R^2 = {best['r2']:.3f}) ===")

    best_model = {
        "Linear Regression": lin_reg,
        "Ridge Regression (tuned)": ridge_grid.best_estimator_,
        "Random Forest (tuned)": rf_grid.best_estimator_,
    }[best["model"]]

    joblib.dump(best_model, "best_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("Saved best model to best_model.pkl and scaler to scaler.pkl")

    # Save results summary
    pd.DataFrame(results).to_csv("results_summary.csv", index=False)
    print("Saved results_summary.csv")


if __name__ == "__main__":
    main()
