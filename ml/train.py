import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import json

DATASET = "/opt/airflow/ml/dataset_daily.parquet"
MODEL_OUT = "/opt/airflow/ml/model_daily.pkl"
METRIC_OUT = "/opt/airflow/ml/metrics_daily.json"
PLOT_OUT = "/opt/airflow/ml/daily_train_plot.png"
SCATTER_OUT = "/opt/airflow/ml/daily_scatter.png"

df = pd.read_parquet(DATASET)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")

FEATURES = [
    "day", "month", "year", "weekday", "is_weekend",
    "temperature_mean", "rain_sum", "precipitation_sum",
    "weather_code",
    "lag_1", "lag_7", "lag_14", "lag_30",
    "roll_3", "roll_7", "roll_30", "roll_60"
]

X = df[FEATURES]
y = df["total_rentals"]

#split 80 train 20 test
train_size = int(len(df) * 0.8)

X_train = X.iloc[:train_size]
y_train = y.iloc[:train_size]

X_test = X.iloc[train_size:]
y_test = y.iloc[train_size:]

print("Train size:", len(X_train))
print("Test size :", len(X_test))

start = time.time()
model = XGBRegressor(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
)
model.fit(X_train, y_train)
end = time.time()

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2 = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

metrics = {
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2),
    "MAPE": float(mape),
    "Train_Time": round(end - start, 2)
}

with open(METRIC_OUT, "w") as f:
    json.dump(metrics, f, indent=4)

with open(METRIC_OUT, "w") as f:
    json.dump(metrics, f, indent=4)

joblib.dump(model, MODEL_OUT)

plt.figure(figsize=(14, 6))
plt.plot(df["date"].iloc[train_size:], y_test, label="Real", linewidth=2)
plt.plot(df["date"].iloc[train_size:], y_pred, label="Predicted", linewidth=2)
plt.title("Real vs Predicted – Daily Rentals (Test Set Only)")
plt.xlabel("Date")
plt.ylabel("Total Rentals")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(PLOT_OUT)
plt.close()

plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.4)
plt.xlabel("Real Rentals")
plt.ylabel("Predicted Rentals")
plt.title("Scatter Plot – Real vs Predicted (Test Set)")
plt.grid(True)
plt.tight_layout()
plt.savefig(SCATTER_OUT)
plt.close()

print("training doneeeee")
