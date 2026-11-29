
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------
# 1. Load processed dataset
# --------------------------------

file_path = Path("data/processed/academic_hourly.csv")

df = pd.read_csv(file_path)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.set_index("timestamp")

# Use only valid power readings
df = df.dropna(subset=["power_kw"])

print("Dataset loaded successfully!")
print("\nDataset information:")
print(df.info())

print("\nPower consumption statistics:")
print(df["power_kw"].describe())


# --------------------------------
# 2. Create output folder
# --------------------------------

output_folder = Path("outputs")
output_folder.mkdir(exist_ok=True)


# --------------------------------
# 3. Graph 1: Daily consumption
# --------------------------------

daily = df["power_kw"].resample("D").mean()

plt.figure(figsize=(14, 5))

plt.plot(
    daily.index,
    daily.values,
    label="Daily average power",
    alpha=0.6
)

plt.plot(
    daily.rolling(7).mean().index,
    daily.rolling(7).mean().values,
    label="7-day rolling average",
    linewidth=2
)

plt.title("Academic Building - Daily Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Average Power (kW)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(output_folder / "daily_consumption.png")
plt.show()


# --------------------------------
# 4. Graph 2: Hourly consumption
# --------------------------------

hourly_pattern = df.groupby(df.index.hour)["power_kw"].mean()

plt.figure(figsize=(10, 5))

plt.plot(
    hourly_pattern.index,
    hourly_pattern.values,
    marker="o"
)

plt.title("Average Electricity Consumption by Hour")
plt.xlabel("Hour of the Day")
plt.ylabel("Average Power (kW)")
plt.xticks(range(0, 24))
plt.grid(True)
plt.tight_layout()

plt.savefig(output_folder / "hourly_pattern.png")
plt.show()


# --------------------------------
# 5. Graph 3: Weekly consumption
# --------------------------------

weekday_pattern = df.groupby(df.index.day_of_week)["power_kw"].mean()

weekday_names = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

plt.figure(figsize=(10, 5))

plt.bar(
    weekday_names,
    weekday_pattern.reindex(range(7)).values
)

plt.title("Average Electricity Consumption by Day")
plt.xlabel("Day of the Week")
plt.ylabel("Average Power (kW)")
plt.xticks(rotation=30)
plt.grid(axis="y")
plt.tight_layout()

plt.savefig(output_folder / "weekly_pattern.png")
plt.show()


# --------------------------------
# 6. Completion message
# --------------------------------

print("\nEDA completed successfully!")

print("Graphs saved inside the outputs folder:")
print("- daily_consumption.png")
print("- hourly_pattern.png")
print("- weekly_pattern.png")
