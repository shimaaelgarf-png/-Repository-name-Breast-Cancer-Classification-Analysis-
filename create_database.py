from pathlib import Path
import sqlite3
import pandas as pd

# Resolve paths from this script so it can be run from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "02_Data" / "Cleaned" / "breast_cancer_cleaned.csv"
DB_PATH = PROJECT_ROOT / "04_SQL" / "breast_cancer.db"

if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
if "diagnosis" not in df.columns:
    raise ValueError("The cleaned dataset must contain a diagnosis column.")
if len(df.columns) != 31:
    raise ValueError(f"Expected 31 columns (30 features + diagnosis); found {len(df.columns)}.")
if df.isna().any().any():
    raise ValueError("The cleaned dataset contains missing values.")

# Rebuild the breast_cancer table from the cleaned CSV. This replaces that table.
with sqlite3.connect(DB_PATH) as connection:
    df.to_sql("breast_cancer", connection, if_exists="replace", index=False)
    sql_count = pd.read_sql_query(
        "SELECT COUNT(*) AS n FROM breast_cancer", connection
    ).iloc[0, 0]

if sql_count != len(df):
    raise RuntimeError(f"SQL row count ({sql_count}) does not match CSV ({len(df)}).")

print(f"Database ready: {DB_PATH}")
print(f"Rows loaded: {sql_count}")
print(f"Columns loaded: {len(df.columns)}")
