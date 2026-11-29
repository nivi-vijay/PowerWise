
import pandas as pd
from pathlib import Path

# Find the folder containing the downloaded CSV files
data_folder = Path("data/raw/energy_dataset/energy_dataset")

# Get all CSV files
csv_files = list(data_folder.glob("*.csv"))

print("=" * 65)
print("             POWERWISE - DATASET QUALITY CHECK")
print("=" * 65)

for file in csv_files:

    df = pd.read_csv(file)

    print("\nFile:", file.name)
    print("-" * 50)

    print("Total rows:", len(df))
    print("Total columns:", len(df.columns))

    # Convert timestamps into readable Indian date and time
    if "timestamp" in df.columns:

        if pd.api.types.is_numeric_dtype(df["timestamp"]):
            dates = pd.to_datetime(
                df["timestamp"],
                unit="s",
                utc=True
            ).dt.tz_convert("Asia/Kolkata")
        else:
            dates = pd.to_datetime(
                df["timestamp"],
                errors="coerce"
            )

        print("Start date:", dates.min())
        print("End date:", dates.max())

        print("Duplicate timestamps:", dates.duplicated().sum())

    # Display missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # Display power statistics, if available
    if "power" in df.columns:
        print("\nPower statistics:")
        print(df["power"].describe())

print("\n" + "=" * 65)
print("                 CHECK COMPLETED")
print("=" * 65)
