import os
import joblib
import pandas as pd
from datetime import timedelta

DATASET = "/opt/airflow/ml/dataset_daily.parquet"
MODEL = "/opt/airflow/ml/model_daily.pkl"
OUTPUT = "/opt/airflow/ml/forecast_next_7_days.parquet"

df = pd.read_parquet(DATASET).copy()
df = df.sort_values("date")
model = joblib.load(MODEL)

forecast_rows = []
hist = df.copy()

for step in range(7):
    last_row = hist.iloc[-1]
    last_date = last_row["date"]
    next_date = last_date + timedelta(days=1)

    temperature_mean = last_row["temperature_mean"]
    rain_sum = last_row["rain_sum"]
    precipitation_sum = last_row["precipitation_sum"]
    weather_code = last_row["weather_code"]

    new = {
        "date": next_date,
        "day": next_date.day,
        "month": next_date.month,
        "year": next_date.year,
        "weekday": next_date.weekday(),
        "is_weekend": 1 if next_date.weekday() >= 5 else 0,
        "temperature_mean": temperature_mean,
        "rain_sum": rain_sum,
        "precipitation_sum": precipitation_sum,
        "weather_code": weather_code,
        "lag_1": last_row["total_rentals"],
        "lag_7": hist.iloc[-7]["total_rentals"] if len(hist) >= 7 else last_row["total_rentals"],
        "lag_14": hist.iloc[-14]["total_rentals"] if len(hist) >= 14 else last_row["total_rentals"],
        "lag_30": hist.iloc[-30]["total_rentals"] if len(hist) >= 30 else last_row["total_rentals"],
        "roll_3":  hist["total_rentals"].tail(3).mean(),
        "roll_7":  hist["total_rentals"].tail(7).mean(),
        "roll_30": hist["total_rentals"].tail(30).mean(),
        "roll_60": hist["total_rentals"].tail(60).mean(),
    }
    X = pd.DataFrame([new]).drop(columns=["date"])
    y_hat = float(model.predict(X)[0])
    new["forecast_rentals"] = y_hat
    forecast_rows.append(new)

    hist = pd.concat([
        hist,
        pd.DataFrame([{
            "date": next_date,
            "total_rentals": y_hat,
            "temperature_mean": temperature_mean,
            "rain_sum": rain_sum,
            "precipitation_sum": precipitation_sum,
            "weather_code": weather_code
        }])
    ], ignore_index=True)

#hasil
forecast_df = pd.DataFrame(forecast_rows)
forecast_df.to_parquet(OUTPUT, index=False)

print("result:")
print(forecast_df)
print("Forecast done")
