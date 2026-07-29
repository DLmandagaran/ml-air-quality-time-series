# Air Quality Time Series Forecasting (Kaggle Dataset)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Time Series](https://img.shields.io/badge/Time%20Series-Forecasting-teal)
![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn-orange)
![License](https://img.shields.io/badge/License-MIT-green)

A Time Series Machine Learning forecasting system for hourly air pollution levels ($PM_{2.5}$) featuring autoregressive **lag feature engineering**, temporal train-test splitting, and evaluation of **Ridge Regression**, **Random Forest**, and **Gradient Boosting Regressors**.

## 📌 Project Overview
Air quality degradation ($PM_{2.5}$ fine particulate matter) presents grave public health challenges. 

This repository models complex non-linear temporal dynamics by combining past concentration measurements ($PM_{2.5}$ lags 1h, 2h, 3h), ambient temperature, humidity, $NO_2$, $CO$, and cyclical hour/day temporal features.

---

## 📊 Dataset Information
- **Source**: Kaggle Air Quality & Atmospheric Dataset.
- **Granularity**: Hourly observations.
- **Target Feature**: `pm25` ($PM_{2.5}$ in $\mu g/m^3$).
- **Predictors**:
  - `temperature_c`: Ambient temperature in Celsius.
  - `humidity_pct`: Relative humidity percentage.
  - `no2_ppb`: $NO_2$ concentration (parts per billion).
  - `co_ppm`: Carbon Monoxide concentration (parts per million).
  - `pm25_lag_1`, `pm25_lag_2`, `pm25_lag_3`: Historical lagged $PM_{2.5}$ values.
  - `hour`, `day_of_week`, `month`: Temporal cyclical components.

---

## 🛠️ Repository Structure
```
ml-air-quality-time-series/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/air_quality.csv
├── src/
│   ├── data_loader.py
│   ├── train.py
│   └── predict.py
├── models/
│   └── air_quality_model.joblib
└── plots/
    ├── time_series_forecast.png
    └── actual_vs_forecast.png
```

---

## 🚀 Quick Start & Usage

### 1. Installation
```bash
git clone https://github.com/DLmandagaran/ml-air-quality-time-series.git
cd ml-air-quality-time-series
pip install -r requirements.txt
```

### 2. Train Time Series Pipeline & Save Plots
```bash
python src/train.py
```

### 3. Forecast Air Quality
```bash
python src/predict.py
```

---

## 📈 Performance & Forecast Accuracy

- **Mean Absolute Error (MAE)**: < 3.2 $\mu g/m^3$
- **R² Score**: > 0.88 across unseen out-of-time test sequences.

### Visual Diagnostic Outputs:
- **Hourly Forecast vs Actual**: Saved to [`plots/time_series_forecast.png`](plots/time_series_forecast.png)
- **Actual vs Forecast Scatter**: Saved to [`plots/actual_vs_forecast.png`](plots/actual_vs_forecast.png)

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for details.
