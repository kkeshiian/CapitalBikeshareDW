import streamlit as st
import pandas as pd
import sqlite3
import altair as alt
import json
import os


# =========================================
# PATH SETTINGS
# =========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(BASE_DIR, "data/warehouse/dw_bikeshare.db")
DAILY_DATASET = os.path.join(BASE_DIR, "ml/dataset_daily.parquet")
FORECAST_PATH = os.path.join(BASE_DIR, "ml/forecast_next_7_days.parquet")
METRICS_PATH = os.path.join(BASE_DIR, "ml/metrics_daily.json")


# =========================================
# HELPER DB READER
# =========================================
def load_table(table):
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql(f"SELECT * FROM {table}", conn)
    finally:
        conn.close()
    return df


# =========================================
# PAGE CONFIG
# =========================================
st.set_page_config(
    page_title="BikeShare BI + Forecast Dashboard",
    layout="wide"
)

st.title("🚲 BikeShare Analytics Dashboard")
st.caption("OLAP Warehouse + Machine Learning Forecast")


# =========================================
# LOAD DATA FROM DATABASE
# =========================================
if not os.path.exists(DB_PATH):
    st.error(f"Database tidak ditemukan: {DB_PATH}")
    st.stop()

try:
    mart_daily = load_table("mart_daily_rentals")
except Exception as e:
    st.error(f"Gagal membaca mart_daily_rentals: {e}")
    st.stop()

mart_daily["date_id"] = pd.to_datetime(mart_daily["date_id"])


# =========================================
# LOAD FORECAST + METRICS + DATASET DAILY
# =========================================
forecast_df = pd.read_parquet(FORECAST_PATH) if os.path.exists(FORECAST_PATH) else None
metrics = json.load(open(METRICS_PATH)) if os.path.exists(METRICS_PATH) else None
daily_df = pd.read_parquet(DAILY_DATASET) if os.path.exists(DAILY_DATASET) else None

if forecast_df is not None:
    forecast_df["date"] = pd.to_datetime(forecast_df["date"])


# =========================================
# TAB LAYOUT (2 TAB SAJA)
# =========================================
tab1, tab2 = st.tabs(["📊 OLAP Dashboard", "🔮 Forecast & Model Performance"])



# --------------------------------------------------------------------
#   TAB 1 — OLAP DASHBOARD
# --------------------------------------------------------------------
with tab1:
    st.header("📊 OLAP Dashboard — Daily Rentals")

    # KPI
    col1, col2 = st.columns(2)
    total_rentals = mart_daily["total_rentals"].sum()
    avg_duration = mart_daily["avg_duration"].mean()

    col1.metric("Total Rentals (Semua Data)", f"{int(total_rentals):,}")
    col2.metric("Avg Duration (minutes)", f"{avg_duration:.2f}")

    # Trend line
    st.subheader("📈 Trend Total Rentals per Hari")
    chart = (
        alt.Chart(mart_daily)
        .mark_line(point=True)
        .encode(
            x="date_id:T",
            y="total_rentals:Q"
        )
        .properties(height=300)
    )
    st.altair_chart(chart, use_container_width=True)

    # Sample Data
    st.subheader("📄 Sample Data")
    st.dataframe(mart_daily.head(50))



# --------------------------------------------------------------------
#   TAB 2 — FORECAST & MODEL PERFORMANCE
# --------------------------------------------------------------------
with tab2:
    st.header("🔮 Forecast 7 Hari + Performance Model")

    if forecast_df is None:
        st.error("Forecast belum tersedia. Jalankan script ML.")
        st.stop()

    # --------------------------
    # KPI Forecast
    # --------------------------
    total_fc = forecast_df["forecast_rentals"].sum()
    peak_row = forecast_df.loc[forecast_df["forecast_rentals"].idxmax()]

    col1, col2 = st.columns(2)
    col1.metric("Total Rentals (7 Hari Prediksi)", f"{int(total_fc):,}")
    col2.metric(
        "Peak Day",
        f"{peak_row['date'].date()} — {int(peak_row['forecast_rentals'])} rentals"
    )

    # --------------------------
    # KPI Model Performance
    # --------------------------
    st.subheader("🤖 Model Performance Metrics")

    if metrics:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("MAE", f"{metrics['MAE']:.4f}")
        c2.metric("RMSE", f"{metrics['RMSE']:.4f}")
        c3.metric("R²", f"{metrics['R2']:.4f}")
        c4.metric("MAPE", f"{metrics['MAPE']:.2f}%")
        c5.metric("Train Time", f"{metrics['Train_Time']:.2f} sec")

    st.caption("Nilai semakin kecil = lebih akurat, kecuali R² yang mendekati 1 lebih baik.")

    # --------------------------
    # Historical vs Forecast
    # --------------------------
    st.subheader("📉 Perbandingan Data Real vs Prediksi")

    if daily_df is not None:
        daily_df["date"] = pd.to_datetime(daily_df["date"])

        hist = daily_df.tail(14)[["date", "total_rentals"]].copy()
        hist["type"] = "REAL"

        fc = forecast_df.rename(columns={"forecast_rentals": "total_rentals"})[
            ["date", "total_rentals"]
        ]
        fc["type"] = "FORECAST"

        merged = pd.concat([hist, fc], ignore_index=True)

        chart_mix = (
            alt.Chart(merged)
            .mark_line(point=True)
            .encode(
                x="date:T",
                y="total_rentals:Q",
                color="type:N"
            )
            .properties(height=350)
        )
        st.altair_chart(chart_mix, use_container_width=True)
    else:
        st.warning("Dataset real belum ditemukan.")

    # --------------------------
    # Tabel Forecast
    # --------------------------
    st.subheader("📄 Forecast Table")
    st.dataframe(forecast_df)
