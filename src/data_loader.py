import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(data_path="data/raw/air_quality.csv", lag_hours=3):
    """
    Loads hourly air quality dataset, parses datetimes, constructs lag features,
    and returns temporal chronological train/test splits.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Air quality dataset not found at {data_path}")
        
    df = pd.read_csv(data_path)
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime').reset_index(drop=True)
    
    # Feature extraction from datetime
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    
    # Generate Lag Features for PM2.5
    for lag in range(1, lag_hours + 1):
        df[f'pm25_lag_{lag}'] = df['pm25'].shift(lag)
        
    # Drop NAs created by shift
    df = df.dropna().reset_index(drop=True)
    
    feature_cols = ['temperature_c', 'humidity_pct', 'no2_ppb', 'co_ppm',
                    'hour', 'day_of_week', 'month'] + [f'pm25_lag_{lag}' for lag in range(1, lag_hours + 1)]
                    
    X = df[feature_cols]
    y = df['pm25']
    
    # Temporal Train-Test Split (Last 20% for testing)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    dates_test = df['datetime'].iloc[split_idx:]
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_cols)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_cols)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, dates_test, scaler, feature_cols
