
from pathlib import Path
import pandas as pd

# Location of our downloaded dataset
data_folder = Path("data/raw")

# Find all CSV files, including files inside subfolders
csv_files = list(data_folder.rglob("*.csv"))

print("Number of CSV files found:", len(csv_files))

# Display the names of the CSV files
for file in csv_files:
    print("\nFile:", file)
    
    try:
        df = pd.read_csv(file, nrows=5)

        print("Columns:", list(df.columns))
        print("\nFirst five rows:")
        print(df.to_string(index=False))

    except Exception as error:
        print("Error reading file:", error)
