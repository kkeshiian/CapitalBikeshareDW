# ml/forecast_next_7_days.py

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

for step in range(1, 8):
    last_date = hist["date"].max()
    next_date = last_date + timedelta(days=1)

    # Ambil row terakhir untuk referensi fitur
    row = hist.iloc[-1]

    new = {
        "date": next_date,
        "day": next_date.day,
        "month": next_date.month,
        "year": next_date.year,
        "weekday": next_date.weekday(),
        "lag_1": row["total_rentals"],
        "lag_7": hist.iloc[-7]["total_rentals"] if len(hist) >= 7 else row["total_rentals"],
        "lag_14": hist.iloc[-14]["total_rentals"] if len(hist) >= 14 else row["total_rentals"],
        "roll_7": hist["total_rentals"].tail(7).mean(),
        "roll_30": hist["total_rentals"].tail(30).mean(),
    }

    X = pd.DataFrame([new]).drop(columns=["date"])
    y_hat = float(model.predict(X)[0])

    new["forecast_rentals"] = y_hat

    forecast_rows.append(new)

    # Append to history
    hist = pd.concat([hist, pd.DataFrame([{"date": next_date, "total_rentals": y_hat}])], ignore_index=True)

forecast_df = pd.DataFrame(forecast_rows)

print("📊 Forecast:")
print(forecast_df)

forecast_df.to_parquet(OUTPUT, index=False)
print("💾 Saved:", OUTPUT)
print("✅ Forecast complete!")
