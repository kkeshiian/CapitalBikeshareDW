# ml/build_dataset_daily.py

import os
import sqlite3
import pandas as pd

DB_PATH = "/opt/airflow/data/warehouse/dw_bikeshare.db"
OUTPUT = "/opt/airflow/ml/dataset_daily.parquet"

print("🔗 Connecting DB ...")
conn = sqlite3.connect(DB_PATH)

fact = pd.read_sql("SELECT date_id, duration FROM fact_rent", conn)
conn.close()

fact["date"] = pd.to_datetime(fact["date_id"]).dt.date
daily = (
    fact.groupby("date")
        .size()
        .reset_index(name="total_rentals")
)

daily["date"] = pd.to_datetime(daily["date"])
daily = daily.sort_values("date").reset_index(drop=True)

# Basic temporal features
daily["day"] = daily["date"].dt.day
daily["month"] = daily["date"].dt.month
daily["year"] = daily["date"].dt.year
daily["weekday"] = daily["date"].dt.weekday

# Lag features
daily["lag_1"] = daily["total_rentals"].shift(1)
daily["lag_7"] = daily["total_rentals"].shift(7)
daily["lag_14"] = daily["total_rentals"].shift(14)

# Rolling means
daily["roll_7"] = daily["total_rentals"].rolling(7).mean()
daily["roll_30"] = daily["total_rentals"].rolling(30).mean()

daily = daily.dropna()

print("💾 Saving dataset to:", OUTPUT)
daily.to_parquet(OUTPUT, index=False)

print("✅ Dataset daily created!")
