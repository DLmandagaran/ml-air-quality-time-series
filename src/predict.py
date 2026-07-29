import joblib
import pandas as pd

def predict_pm25(input_features_dict):
    """
    Predicts next-hour PM2.5 air pollution level given meteorological and lag features.
    """
    artifact = joblib.load("models/air_quality_model.joblib")
    model = artifact["model"]
    scaler = artifact["scaler"]
    feature_names = artifact["feature_names"]
    
    row = {feat: input_features_dict.get(feat, 0.0) for feat in feature_names}
    df = pd.DataFrame([row])
    
    df_scaled = scaler.transform(df)
    predicted_pm25 = model.predict(df_scaled)[0]
    
    return {
        "predicted_pm25_ug_m3": round(float(predicted_pm25), 2),
        "air_quality_category": "Good" if predicted_pm25 < 35 else ("Moderate" if predicted_pm25 < 75 else "Unhealthy")
    }

if __name__ == "__main__":
    sample_obs = {
        'temperature_c': 24.5,
        'humidity_pct': 55.0,
        'no2_ppb': 35.0,
        'co_ppm': 1.2,
        'hour': 14,
        'day_of_week': 2,
        'month': 5,
        'pm25_lag_1': 42.0,
        'pm25_lag_2': 40.5,
        'pm25_lag_3': 38.0
    }
    res = predict_pm25(sample_obs)
    print("Next-Hour PM2.5 Air Quality Forecast:", res)
