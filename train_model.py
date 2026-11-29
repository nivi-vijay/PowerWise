
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. LOAD PROCESSED DATA
# ==========================================

print("Loading processed electricity data...")

df = pd.read_csv("data/processed/academic_hourly.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.set_index("timestamp").sort_index()

power = df["power_kw"]

print("Total hourly records:", len(df))


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

print("\nCreating machine learning features...")

features = pd.DataFrame(index=df.index)

# Previous electricity consumption
features["lag_1"] = power.shift(1)
features["lag_24"] = power.shift(24)
features["lag_168"] = power.shift(168)

# Previous consumption averages
features["rolling_mean_24"] = (
    power.shift(1).rolling(24, min_periods=18).mean()
)

features["rolling_mean_168"] = (
    power.shift(1).rolling(168, min_periods=126).mean()
)

# Time-based features
features["hour"] = df.index.hour
features["day_of_week"] = df.index.day_of_week
features["is_weekend"] = (
    df.index.day_of_week >= 5
).astype(int)
features["month"] = df.index.month

# Target: power consumption for this hour
target = power.rename("target")

# Combine features and target
dataset = features.join(target)

# Remove rows with missing feature or target values
dataset = dataset.dropna()

X = dataset.drop(columns=["target"])
y = dataset["target"]

print("Usable training records:", len(dataset))
print("Number of features:", X.shape[1])


# ==========================================
# 3. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

print("\nSplitting data chronologically...")

split_index = int(len(dataset) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Training period:", X_train.index.min(), "to", X_train.index.max())
print("Testing period:", X_test.index.min(), "to", X_test.index.max())


# ==========================================
# 4. TRAIN RANDOM FOREST
# ==========================================

print("\nTraining Random Forest model...")

model = RandomForestRegressor(
    n_estimators=150,
    max_depth=18,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 5. MAKE TEST PREDICTIONS
# ==========================================

predictions = model.predict(X_test)

# Simple baseline:
# Predict that the next hour will equal
# the previous hour's power consumption.

baseline_predictions = X_test["lag_1"].values


# ==========================================
# 6. EVALUATE MODEL
# ==========================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


model_metrics = calculate_metrics(y_test, predictions)

baseline_metrics = calculate_metrics(
    y_test,
    baseline_predictions
)

print("\n========== MODEL PERFORMANCE ==========")

print("\nRandom Forest:")
for metric, value in model_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nPrevious-hour baseline:")
for metric, value in baseline_metrics.items():
    print(f"{metric}: {value:.4f}")


# ==========================================
# 7. SAVE MODEL AND RESULTS
# ==========================================

models_folder = Path("models")
models_folder.mkdir(exist_ok=True)

outputs_folder = Path("outputs")
outputs_folder.mkdir(exist_ok=True)

# Save trained model
joblib.dump(model, models_folder / "power_model.pkl")

# Save actual and predicted values
results = pd.DataFrame({
    "actual_power_kw": y_test,
    "predicted_power_kw": predictions,
    "baseline_power_kw": baseline_predictions
}, index=y_test.index)

results.to_csv(outputs_folder / "test_predictions.csv")

# Save model metrics
metrics = pd.DataFrame({
    "Random Forest": model_metrics,
    "Previous-hour baseline": baseline_metrics
})

metrics.to_csv(outputs_folder / "model_metrics.csv")

# Save feature importance
importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

importance.to_csv(
    outputs_folder / "feature_importance.csv",
    index=False
)

print("\n========================================")
print("POWERWISE MODEL TRAINING COMPLETED!")
print("========================================")

print("Saved model: models/power_model.pkl")
print("Saved predictions: outputs/test_predictions.csv")
print("Saved metrics: outputs/model_metrics.csv")
print("Saved feature importance: outputs/feature_importance.csv")

print("\nMost important features:")
print(importance.head(5).to_string(index=False))
