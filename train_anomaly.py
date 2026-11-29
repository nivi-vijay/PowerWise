
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest


# ==========================================
# 1. LOAD PROCESSED DATA
# ==========================================

print("Loading electricity data...")

df = pd.read_csv("data/processed/academic_hourly.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.set_index("timestamp").sort_index()

# Remove hours with insufficient readings
df = df.dropna(subset=["power_kw"])

print("Valid records:", len(df))


# ==========================================
# 2. CREATE ANOMALY DETECTION FEATURES
# ==========================================

print("\nCreating anomaly detection features...")

features = pd.DataFrame(index=df.index)

features["power_kw"] = df["power_kw"]

# Encode hour cyclically
hour = df.index.hour

features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
features["hour_cos"] = np.cos(2 * np.pi * hour / 24)

# Encode day of week cyclically
day = df.index.day_of_week

features["day_sin"] = np.sin(2 * np.pi * day / 7)
features["day_cos"] = np.cos(2 * np.pi * day / 7)

print("Features created:", list(features.columns))


# ==========================================
# 3. CHRONOLOGICAL TRAINING SPLIT
# ==========================================

print("\nPreparing training data...")

split_index = int(len(features) * 0.80)

X_train = features.iloc[:split_index]

print("Training records:", len(X_train))


# ==========================================
# 4. TRAIN ISOLATION FOREST
# ==========================================

print("\nTraining Isolation Forest...")

model = IsolationForest(
    n_estimators=200,
    contamination=0.01,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train)

print("Anomaly detection model trained!")


# ==========================================
# 5. DETECT ANOMALIES
# ==========================================

print("\nDetecting unusual consumption...")

# Predict on all valid observations
# 1 = normal
# -1 = anomaly

predictions = model.predict(features)

# Lower scores indicate more unusual observations
scores = model.decision_function(features)

results = pd.DataFrame({
    "power_kw": df["power_kw"],
    "anomaly_score": scores,
    "anomaly_label": predictions
}, index=df.index)

results["is_anomaly"] = (
    results["anomaly_label"] == -1
)

anomalies = results[results["is_anomaly"]]


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n========== ANOMALY RESULTS ==========")

print("Total observations:", len(results))
print("Normal observations:", (~results["is_anomaly"]).sum())
print("Detected anomalies:", len(anomalies))

print("\nPercentage of anomalies:")

percentage = (
    len(anomalies) / len(results)
) * 100

print(f"{percentage:.2f}%")


print("\nMost unusual observations:")

print(
    anomalies
    .sort_values("anomaly_score")
    .head(10)
    .to_string()
)


# ==========================================
# 7. SAVE MODEL AND RESULTS
# ==========================================

models_folder = Path("models")
models_folder.mkdir(exist_ok=True)

outputs_folder = Path("outputs")
outputs_folder.mkdir(exist_ok=True)

joblib.dump(
    model,
    models_folder / "anomaly_model.pkl"
)

results.to_csv(
    outputs_folder / "anomaly_results.csv"
)

anomalies.to_csv(
    outputs_folder / "detected_anomalies.csv"
)

print("\n========================================")
print("ANOMALY DETECTION COMPLETED!")
print("========================================")

print("Saved model: models/anomaly_model.pkl")
print("Saved results: outputs/anomaly_results.csv")
print("Saved anomalies: outputs/detected_anomalies.csv")
