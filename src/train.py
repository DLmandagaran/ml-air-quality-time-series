import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from data_loader import load_and_preprocess_data

def train_time_series():
    print("Loading air quality time series data...")
    X_train, X_test, y_train, y_test, dates_test, scaler, feature_names = load_and_preprocess_data()
    
    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    best_model = None
    best_mae = float("inf")
    best_model_name = ""
    
    os.makedirs("models", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        
        print(f"\n--- {name} ---")
        print(f"R² Score: {r2:.4f}")
        print(f"MAE: {mae:.2f} µg/m³")
        print(f"RMSE: {rmse:.2f} µg/m³")
        
        if mae < best_mae:
            best_mae = mae
            best_model = model
            best_model_name = name
            
    print(f"\nBest Forecasting Model: {best_model_name} (MAE = {best_mae:.2f} µg/m³)")
    
    # Save Pipeline Bundle
    artifact = {
        "model": best_model,
        "scaler": scaler,
        "feature_names": feature_names,
        "model_name": best_model_name
    }
    joblib.dump(artifact, "models/air_quality_model.joblib")
    print("Time series model saved to models/air_quality_model.joblib")
    
    # Generate Plots
    best_preds = best_model.predict(X_test)
    
    # 1. Time Series Forecast Comparison Plot (Zoomed in on 150 hours)
    plt.figure(figsize=(12, 5))
    plt.plot(dates_test.values[:150], y_test.values[:150], label="Actual PM2.5", color="black", lw=1.5)
    plt.plot(dates_test.values[:150], best_preds[:150], label=f"Predicted ({best_model_name})", color="crimson", linestyle="--", lw=1.5)
    plt.title("Air Quality PM2.5 Hourly Forecast vs Actual")
    plt.xlabel("Datetime")
    plt.ylabel("PM2.5 (µg/m³)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/time_series_forecast.png", dpi=300)
    plt.close()
    
    # 2. Scatter Plot Actual vs Forecast
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_preds, alpha=0.5, color="dodgerblue")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
    plt.title("Actual vs Predicted PM2.5 Concentrations")
    plt.xlabel("Actual PM2.5 (µg/m³)")
    plt.ylabel("Forecasted PM2.5 (µg/m³)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/actual_vs_forecast.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    train_time_series()
