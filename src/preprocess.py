
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "raw" / "cs-training.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "cleaned_data.csv"

print("Loading dataset...")

# Load dataset
df = pd.read_csv(INPUT_PATH)

# Remove unnecessary index column
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

print("Original dataset shape:", df.shape)

# Remove duplicate records
df = df.drop_duplicates()
print("After removing duplicates:", df.shape)

# Handle invalid age values
df.loc[df["age"] <= 0, "age"] = np.nan

# Handle suspicious late-payment values
late_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse"
]

for col in late_columns:
    df.loc[df[col] >= 96, col] = np.nan

# Handle invalid financial values
df.loc[df["MonthlyIncome"] < 0, "MonthlyIncome"] = np.nan
df.loc[df["DebtRatio"] < 0, "DebtRatio"] = np.nan
df.loc[
    df["RevolvingUtilizationOfUnsecuredLines"] < 0,
    "RevolvingUtilizationOfUnsecuredLines"
] = np.nan

# Handle invalid dependent values
df.loc[df["NumberOfDependents"] < 0, "NumberOfDependents"] = np.nan

# Save cleaned dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("\n========== CLEANING SUMMARY ==========")
print("Final dataset shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nCleaned dataset saved at:")
print(OUTPUT_PATH)

print("\nData preprocessing completed successfully!")
