
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "cs-training.csv"
REPORT_PATH = ROOT / "reports"

REPORT_PATH.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

# Remove unnecessary index column
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

print("\n========== DATASET OVERVIEW ==========")
print("First 5 rows:")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:", df.duplicated().sum())

print("\nStatistical summary:")
print(df.describe().T)

print("\nDefault distribution:")
print(df["SeriousDlqin2yrs"].value_counts())

print("\nDefault percentage:")
print(df["SeriousDlqin2yrs"].value_counts(normalize=True) * 100)

# 1. Default distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="SeriousDlqin2yrs")
plt.title("Credit Default Distribution")
plt.savefig(REPORT_PATH / "default_distribution.png")
plt.close()

# 2. Monthly income distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["MonthlyIncome"].dropna(), bins=50, kde=True)
plt.title("Monthly Income Distribution")
plt.savefig(REPORT_PATH / "income_distribution.png")
plt.close()

# 3. Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(REPORT_PATH / "correlation_heatmap.png")
plt.close()

print("\nEDA completed successfully!")
print("Charts saved in the reports folder.")
