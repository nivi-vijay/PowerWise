# ⚡ PowerWise – Smart Electricity Consumption Forecasting & Anomaly Detection

PowerWise is a machine learning-based electricity monitoring application that analyzes historical electricity consumption, forecasts future energy usage, and identifies unusual consumption patterns.

Built using Python, Scikit-learn, and Streamlit, PowerWise provides an interactive dashboard to explore electricity consumption trends, view predictions, detect anomalies, and evaluate machine learning model performance.

## 🚀 Features

- **Electricity Consumption Analysis:** Explore historical electricity consumption patterns through interactive visualizations.
- **Energy Forecasting:** Predict upcoming electricity consumption using a Random Forest Regressor.
- **Anomaly Detection:** Identify unusual electricity consumption patterns using Isolation Forest.
- **Interactive Dashboard:** Visualize consumption trends, forecasts, anomalies, and model performance.
- **Model Evaluation:** Evaluate forecasting performance using MAE, RMSE, and R² metrics.
- **Data Visualization:** Analyze daily, hourly, and weekly electricity consumption patterns.

## 📸 Application Screenshots

### 1. Overview Dashboard

Explore electricity consumption trends and key consumption statistics.

![PowerWise Overview](outputs/overview.png)

### 2. Energy Forecasting

View electricity consumption predictions and compare actual versus predicted values.

![PowerWise Forecast](outputs/forecast.png)

### 3. Anomaly Detection

Identify unusual electricity consumption patterns using the Isolation Forest algorithm.

![PowerWise Anomaly Detection](outputs/anomaly.png)

### 4. Model Performance

Explore model evaluation metrics and forecasting performance.

![PowerWise Model Performance](outputs/modelperformance.png)

## 🧠 Machine Learning Models

### 1. Electricity Consumption Forecasting

- **Algorithm:** Random Forest Regressor
- **Approach:** Time-series feature engineering with chronological train-test splitting.
- **Target:** Predict hourly electricity consumption.

**Features Used:**

- Previous hour consumption (`lag_1`)
- Previous day consumption (`lag_24`)
- Previous week consumption (`lag_168`)
- 24-hour rolling average
- 168-hour rolling average
- Hour of the day
- Day of the week
- Weekend indicator
- Month

### 📈 Forecasting Model Performance

The Random Forest model was evaluated using a chronological train-test split to preserve the time-series order.

**Dataset Split:**

- Training observations: 29,360
- Testing observations: 7,340
- Total usable observations: 36,700

**Evaluation Metrics:**

| Metric | Random Forest | Previous-Hour Baseline |
|---|---:|---:|
| MAE | 2.3881 kW | 2.8673 kW |
| RMSE | 4.3314 | 5.2569 |
| R² Score | 0.9178 | 0.8789 |

The Random Forest model outperformed the previous-hour baseline across all three evaluation metrics, reducing MAE by approximately 16.7%.

**Metric Interpretation:**

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted consumption.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors more heavily.
- **R² Score:** Measures how much variation in the target variable is explained by the model.

### 2. Electricity Consumption Anomaly Detection

- **Algorithm:** Isolation Forest
- **Approach:** Unsupervised anomaly detection.
- **Features:** Electricity consumption and cyclical time features.
- **Purpose:** Identify potentially unusual electricity consumption patterns.

**Detection Results:**

| Category | Observations |
|---|---:|
| Total observations | 37,805 |
| Normal observations | 36,814 |
| Flagged observations | 991 |
| Flagged percentage | 2.62% |

The Isolation Forest model identifies unusual consumption patterns that may require further investigation.

*Note: Flagged observations are not necessarily confirmed electrical faults. Classification metrics such as accuracy, precision, and recall were not calculated because verified anomaly labels were unavailable.*

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data processing and manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning model development |
| Joblib | Model serialization and loading |
| Streamlit | Interactive web application |
| Plotly | Interactive data visualizations |
| Matplotlib | Exploratory data analysis |

## 📂 Project Structure

```text
PowerWise/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   └── processed/
│       └── academic_hourly.csv
│
├── models/
│   ├── anomaly_model.pkl
│   └── power_model_compressed.pkl
│
├── outputs/
│   ├── overview.png
│   ├── forecast.png
│   ├── anomaly.png
│   ├── modelperformance.png
│   ├── anomaly_results.csv
│   ├── detected_anomalies.csv
│   ├── daily_consumption.png
│   ├── hourly_pattern.png
│   ├── weekly_pattern.png
│   ├── feature_importance.csv
│   ├── model_metrics.csv
│   └── test_predictions.csv
│
├── app.py
├── style.css
├── prepare_data.py
├── analyze_data.py
├── train_model.py
├── train_anomaly.py
├── inspect_data.py
├── check_dataset.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

Follow these steps to run PowerWise locally.

### 1. Clone the Repository

```text
git clone https://github.com/nivi-vijay/PowerWise.git
cd PowerWise
```

### 2. Create a Virtual Environment

```text
python -m venv venv
```

### 3. Activate the Virtual Environment

For Windows:

```text
venv\Scripts\activate
```

### 4. Install Dependencies

```text
pip install -r requirements.txt
```

### 5. Run the Application

```text
streamlit run app.py
```

The PowerWise dashboard will open in your default web browser.

**Note:** The repository includes the processed dataset and trained model files required by the application. The original raw dataset is not included.

## 📊 Dataset

This project uses the **I-BLEND Indian Buildings Energy Consumption Dataset**.

The electricity consumption data was:

- Cleaned to handle missing values.
- Processed using timestamp information.
- Resampled into hourly observations.
- Prepared for time-series forecasting and anomaly detection.

The processed dataset is included in the repository, while the original raw dataset is excluded to reduce repository size.

## 🎯 Project Objective

The objective of PowerWise is to demonstrate how machine learning can be applied to electricity consumption analysis, forecasting, and anomaly detection.

By combining predictive modeling, unsupervised learning, and interactive visualization, the application provides an accessible way to explore electricity consumption behavior and identify potentially unusual patterns.

## ⚠️ Limitations

- Forecasting performance depends on historical consumption patterns.
- Anomaly detection identifies unusual patterns, not confirmed electrical faults.
- Model performance may vary across different buildings and consumption datasets.
- The anomaly detection results have not been validated against manually labeled anomalies.

## 👩‍💻 Author

**Nivitha Vijayakumar**

GitHub: [nivi-vijay](https://github.com/nivi-vijay)

---

*Built as a practical machine learning project exploring electricity consumption forecasting, anomaly detection, and interactive data visualization.*
