# 🌍 AirQo Ugandan Air Quality Forecast Challenge Solution

[![Zindi Challenge](https://img.shields.io/badge/Zindi-Challenge-blue.svg?style=for-the-badge&logo=target)](https://zindi.africa/competitions/airqo-ugandan-air-quality-forecast-challenge)
[![Python](https://img.shields.io/badge/Python-3.6+-3776AB.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Regressor-FF6F00.svg?style=for-the-badge&logo=cachet&logoColor=white)](https://catboost.ai/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)

A highly optimized machine learning solution for the **AirQo Ugandan Air Quality Forecast Challenge**. This repository contains the code to forecast air quality (measured by PM2.5 concentration in $\mu\text{g/m}^3$) for the upcoming 25 hours across multiple locations in Kampala, Uganda, achieving a competitive Zindi leaderboard score of **38.42 RMSE** and a robust local cross-validation score of **~25.39 RMSE**.

---

## 📌 Challenge Objective

Air pollution is a major environmental risk to health. AirQo monitors Ugandan air quality using local low-cost sensors. The task of this challenge is to forecast the future 25 hours of hourly PM2.5 levels at 5 different locations in Kampala. The predictions are built using:
- **Historical Data**: The preceding 5 days (121 hours) of meteorological measurements at each site.
- **Key Meteorological Features**: Temperature, Precipitation, Relative Humidity, Wind Direction, Wind Speed, and Atmospheric Pressure.

---

## ⚙️ Solution Pipeline & Architecture

The machine learning pipeline is divided into two main stages implemented via Jupyter Notebooks:

```mermaid
graph TD
    A[Raw Data Train/Test CSVs] --> B[get_train_and_test_.ipynb]
    B -->|Parse Comma-Separated Strings| C[Expand 121 Hourly Columns]
    C -->|Feature Engineering| D[Compute Aggregate Statistics]
    D --> E[Export cleaned CSVs trainaway/testaway]
    E --> F[cleaned_qdpcomp.ipynb]
    F -->|Label Encode Location| G[20-Fold K-Fold Cross Validation]
    G -->|Train Ensemble| H[CatBoostRegressor]
    H -->|Average Predictions| I[Final Submission fresh.csv]
```

### 1. Data Engineering & Feature Extraction
*Notebook: [get_train_and_test_.ipynb](file:///c:/Users/babaj/Documents/maxx/AirQo-Ugandan-Air-Quality-Forecast-Challenge-solution/get_train_and_test_.ipynb)*

- **Parsing & Cleaning**: Meteorological features are provided as raw strings of comma-separated hourly values. The script parses these strings into numerical lists, replacing string `"nan"` indicators with actual floating-point `NaN` values.
- **Dimensionality Expansion**: Expands the 121-hour historical lists for each feature (`temp`, `precip`, `rel_humidity`, `wind_dir`, `wind_spd`, `atmos_press`) into individual, structured tabular columns (e.g. `newtemp0` to `newtemp120`).
- **Aggregated Statistics**: Generates statistical summaries across the 121-hour historical window (excluding NaNs):
  - **`max_`**: Capture peak atmospheric spikes.
  - **`min_`**: Capture minimum values.
  - **`mean_` / `median_`**: Establish central tendency.
  - **`std_` / `var_`**: Measure weather volatility.
  - **`ptp_`**: Peak-to-Peak (range) indicator.

### 2. Modeling & Ensembling
*Notebook: [cleaned_qdpcomp.ipynb](file:///c:/Users/babaj/Documents/maxx/AirQo-Ugandan-Air-Quality-Forecast-Challenge-solution/cleaned_qdpcomp.ipynb)*

- **Categorical Processing**: Encodes site sensor locations (`A`, `B`, `C`, `D`, `E`) using label encoding.
- **Validation Scheme**: A strict **20-Fold K-Fold Cross-Validation** strategy is employed to evaluate the generalization capacity of the models on out-of-fold data.
- **Model Config**: A `CatBoostRegressor` is trained per fold with the following parameters:
  - `n_estimators`: 500
  - `learning_rate`: 0.2
  - `eval_metric`: RMSE
  - `early_stopping_rounds`: 200
- **Inference**: Test predictions from all 20 models are averaged to yield the final robust forecast.

---

## 📈 Model Performance & Metrics

| Evaluation Level | Model Type | Metric | Performance |
| :--- | :--- | :--- | :--- |
| **Local 20-Fold CV** | `CatBoostRegressor` | Mean RMSE | **~25.39** |
| **Zindi Leaderboard** | `CatBoostRegressor` (Ensemble) | RMSE | **38.42** |

---

## 📂 Repository Structure

```directory
AirQo-Ugandan-Air-Quality-Forecast-Challenge-solution/
├── cleaned_qdpcomp.ipynb        # Modeling, 20-Fold CV, and CatBoost Ensemble
├── get_train_and_test_.ipynb    # Data cleaning, parsing, and feature engineering
└── README.md                    # Project documentation
```

---

## 🚀 Quick Start & Replication

### Prerequisites

Ensure you have a Python environment installed with the following packages:
```bash
pip install pandas numpy scikit-learn catboost tqdm lightgbm matplotlib seaborn
```

### Steps to Run

1. **Feature Engineering**:
   - Open and run [get_train_and_test_.ipynb](file:///c:/Users/babaj/Documents/maxx/AirQo-Ugandan-Air-Quality-Forecast-Challenge-solution/get_train_and_test_.ipynb) to parse the raw Zindi competition data (`Train.csv`, `Test.csv`) and output the processed dataset `trainaway.csv` and `testaway.csv`.
2. **Model Training & Submission**:
   - Open and run [cleaned_qdpcomp.ipynb](file:///c:/Users/babaj/Documents/maxx/AirQo-Ugandan-Air-Quality-Forecast-Challenge-solution/cleaned_qdpcomp.ipynb) to load the engineered datasets, train the 20-fold CatBoost models, and generate the final predictions saved as `fresh.csv`.
