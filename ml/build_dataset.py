import os
import sqlite3
import pandas as pd

DB_PATH = "/opt/airflow/dw_bikeshare.db"
OUTPUT = "/opt/airflow/ml/dataset_daily.parquet"

conn = sqlite3.connect(DB_PATH)

fact = pd.read_sql("SELECT date_id FROM fact_rent", conn)
fact["date"] = pd.to_datetime(fact["date_id"]).dt.date

daily = (
    fact.groupby("date")
        .size()
        .reset_index(name="total_rentals")
)

daily["date"] = pd.to_datetime(daily["date"])

weather = pd.read_sql("""
    SELECT 
        date_id,
        weather_code,
        temperature_mean,
        rain_sum,
        precipitation_sum
    FROM dim_weather
""", conn)

conn.close()

weather["date"] = pd.to_datetime(weather["date_id"]).dt.date
weather["date"] = pd.to_datetime(weather["date"])

daily = daily.merge(weather, on="date", how="left")
daily["weather_code"] = daily["weather_code"].astype("category").cat.codes

daily["day"] = daily["date"].dt.day
daily["month"] = daily["date"].dt.month
daily["year"] = daily["date"].dt.year
daily["weekday"] = daily["date"].dt.weekday
daily["is_weekend"] = daily["weekday"].isin([5,6]).astype(int)

daily["lag_1"]  = daily["total_rentals"].shift(1)
daily["lag_7"]  = daily["total_rentals"].shift(7)
daily["lag_14"] = daily["total_rentals"].shift(14)
daily["lag_30"] = daily["total_rentals"].shift(30)

daily["roll_3"]  = daily["total_rentals"].rolling(3).mean()
daily["roll_7"]  = daily["total_rentals"].rolling(7).mean()
daily["roll_30"] = daily["total_rentals"].rolling(30).mean()
daily["roll_60"] = daily["total_rentals"].rolling(60).mean()

daily = daily.dropna()
daily.to_parquet(OUTPUT, index=False)

print("Dataset daily created")
