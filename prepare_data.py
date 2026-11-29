
import pandas as pd
from pathlib import Path

# --------------------------------
# 1. Define file locations
# --------------------------------

input_file = Path(
    "data/raw/energy_dataset/energy_dataset/acad_build_mains.csv"
)

output_folder = Path("data/processed")
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "academic_hourly.csv"


# --------------------------------
# 2. Load the original dataset
# --------------------------------

print("Loading electricity dataset...")

df = pd.read_csv(input_file)

print("Original number of rows:", len(df))


# --------------------------------
# 3. Convert timestamps
# --------------------------------

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    unit="s",
    utc=True
)

# Convert UTC timestamps to Indian Standard Time
df["timestamp"] = df["timestamp"].dt.tz_convert(
    "Asia/Kolkata"
)


# --------------------------------
# 4. Clean the power column
# --------------------------------

df["power"] = pd.to_numeric(
    df["power"],
    errors="coerce"
)

# Remove rows where power is missing
df = df.dropna(subset=["power"])

# Sort records by time
df = df.sort_values("timestamp")

# Remove duplicate timestamps, if any
df = df.drop_duplicates(subset=["timestamp"])

# Convert watts into kilowatts
df["power_kw"] = df["power"] / 1000


# --------------------------------
# 5. Set timestamp as index
# --------------------------------

df = df.set_index("timestamp")


# --------------------------------
# 6. Aggregate minute readings
#    into hourly readings
# --------------------------------

hourly = df["power_kw"].resample("h").agg(
    ["mean", "count"]
)

hourly = hourly.rename(
    columns={
        "mean": "power_kw",
        "count": "readings"
    }
)

# Require at least 45 valid minute readings
# to accept an hourly average.
hourly.loc[
    hourly["readings"] < 45,
    "power_kw"
] = float("nan")


# --------------------------------
# 7. Save processed data
# --------------------------------

hourly.to_csv(output_file)

print("\nPreprocessing completed!")

print("Original rows:", len(df))
print("Hourly time slots:", len(hourly))
print("Valid hourly readings:", hourly["power_kw"].notna().sum())
print("Missing/insufficient hours:", hourly["power_kw"].isna().sum())

print("\nFirst five hourly records:")
print(hourly.head())

print("\nSaved file:", output_file)
