import os
import time
import joblib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from xgboost import XGBRegressor

# ==========================================
# ⚙️ CONFIGURATION & PATHS
# ==========================================
DATASET = "/opt/airflow/ml/dataset_daily.parquet"
MODEL_OUT = "/opt/airflow/ml/model_daily.pkl"
METRIC_OUT = "/opt/airflow/ml/metrics_daily.json"
PLOT_OUT = "/opt/airflow/ml/daily_test_plot.png"     # Renamed to reflect it shows Test data
SCATTER_OUT = "/opt/airflow/ml/daily_scatter.png"

FEATURES = [
    "day", "month", "year", "weekday",
    "lag_1", "lag_7", "lag_14",
    "roll_7", "roll_30"
]
TARGET = "total_rentals"

# ==========================================
# 📥 LOAD & PREPROCESS
# ==========================================
print("📥 Loading dataset...")
df = pd.read_parquet(DATASET)

# 1. Pastikan urut berdasarkan tanggal (Wajib untuk Time Series)
df = df.sort_values("date").reset_index(drop=True)

# 2. Hapus NaN yang muncul akibat Lag/Rolling (misal 30 hari pertama kosong krn roll_30)
initial_len = len(df)
df = df.dropna()
print(f"🧹 Dropped {initial_len - len(df)} rows due to NaN values (lag/rolling).")

# ==========================================
# ✂️ TIME SERIES SPLIT (80% Train, 20% Test)
# ==========================================
train_size = int(len(df) * 0.8)
train_df = df.iloc[:train_size]
test_df = df.iloc[train_size:]

print(f"📊 Data Split: Train={len(train_df)} rows, Test={len(test_df)} rows")

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]
test_dates = test_df["date"]

# ==========================================
# 🎯 TRAINING
# ==========================================
print("🎯 Training XGBoost model on Training set...")
start = time.time()

model = XGBRegressor(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    random_state=42
)

# Fit HANYA pada Training Data
model.fit(X_train, y_train)

end = time.time()

# ==========================================
# 🔮 PREDICTION & EVALUATION (ON TEST SET)
# ==========================================
print("🔮 Predicting on Test set...")
# Predict HANYA pada Test Data (Data yang belum pernah dilihat model)
y_pred = model.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2 = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

metrics = {
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2),
    "MAPE": float(mape),
    "Train_Time": round(end - start, 2),
    "Note": "Evaluated on Test Set (Last 20% of data)"
}

# Save Artifacts
with open(METRIC_OUT, "w") as f:
    json.dump(metrics, f, indent=4)

joblib.dump(model, MODEL_OUT)

print("📊 Test Metrics:", metrics)
print(f"💾 Model saved to: {MODEL_OUT}")

# ==========================================
# 🖼️ PLOTTING (FOCUS ON TEST PERIOD)
# ==========================================
print("📈 Generating plots...")

# Plot 1: Line Chart (Zoomed in on Test Data)
plt.figure(figsize=(14, 6))
plt.plot(test_dates, y_test, label="Real (Test Data)", color="tab:blue", linewidth=2)
plt.plot(test_dates, y_pred, label="Predicted (XGBoost)", color="tab:orange", linewidth=2, linestyle="--")
plt.title(f"Real vs Predicted (Test Set Only)\nR2 Score: {r2:.4f}")
plt.xlabel("Date")
plt.ylabel("Total Rentals")
plt.legend()
plt.grid(True, alpha=0.5)
plt.tight_layout()
plt.savefig(PLOT_OUT)
plt.close()

# Plot 2: Scatter Plot
plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_pred, alpha=0.5, color="tab:purple")
# Garis identitas (Perfect Prediction)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', label="Perfect Fit")

plt.xlabel("Real Rentals")
plt.ylabel("Predicted Rentals")
plt.title("Scatter Plot: Real vs Predicted (Test Set)")
plt.legend()
plt.grid(True, alpha=0.5)
plt.tight_layout()
plt.savefig(SCATTER_OUT)
plt.close()

print("✅ Done! Check the plots to see realistic performance.")