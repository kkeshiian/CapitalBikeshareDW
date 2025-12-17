import streamlit as st
import pandas as pd
import sqlite3
import altair as alt
import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(BASE_DIR, "data/warehouse/dw_bikeshare.db")
DAILY_DATASET = os.path.join(BASE_DIR, "ml/dataset_daily.parquet")
FORECAST_PATH = os.path.join(BASE_DIR, "ml/forecast_next_7_days.parquet")
METRICS_PATH = os.path.join(BASE_DIR, "ml/metrics_daily.json")

def load_table(table):
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql(f"SELECT * FROM {table}", conn)
    finally:
        conn.close()
    return df

st.set_page_config(
    page_title="BikeShare BI Dashboard",
    layout="wide"
)

st.title("Capital BikeShare BI Dashboard")

#ini load data
mart_daily = load_table("mart_daily_rentals")
mart_station = load_table("mart_station_usage")

mart_daily["date_id"] = pd.to_datetime(mart_daily["date_id"])
mart_station["date_id"] = pd.to_datetime(mart_station["date_id"])

daily_df = pd.read_parquet(DAILY_DATASET)
daily_df["date"] = pd.to_datetime(daily_df["date"])

forecast_df = pd.read_parquet(FORECAST_PATH) if os.path.exists(FORECAST_PATH) else None
metrics = json.load(open(METRICS_PATH)) if os.path.exists(METRICS_PATH) else None

st.sidebar.header("Filter Data")
min_date = mart_daily["date_id"].min()
max_date = mart_daily["date_id"].max()
start_filter = st.sidebar.date_input("Start Date", min_date)
end_filter = st.sidebar.date_input("End Date", max_date)

df_daily_f = mart_daily[
    (mart_daily["date_id"] >= pd.to_datetime(start_filter)) &
    (mart_daily["date_id"] <= pd.to_datetime(end_filter))
]

df_usage_f = mart_station[
    (mart_station["date_id"] >= pd.to_datetime(start_filter)) &
    (mart_station["date_id"] <= pd.to_datetime(end_filter))
]

df_ml_f = daily_df[
    (daily_df["date"] >= pd.to_datetime(start_filter)) &
    (daily_df["date"] <= pd.to_datetime(end_filter))
]

tab1, tab2 = st.tabs(["OLAP & Data Mart", "Forecasting"])

with tab1:

    st.subheader("Metrik Penyewaan Sepeda")
    colA, colB, colC = st.columns(3)
    colA.metric("Total Penyewaan", f"{df_daily_f['total_rentals'].sum():,}")
    colB.metric("Rata-rata Durasi Penyewaan", f"{df_daily_f['avg_duration'].mean():.2f} menit")
    colC.metric("Stasiun Aktif", df_usage_f["station_name"].nunique())

    # =====================================================
    # TREND LINE CHART
    # =====================================================
    st.subheader("Tren Penyewaan Sepeda per Hari")

    trend_chart = (
        alt.Chart(df_daily_f)
        .mark_line(point=True)
        .encode(
            x="date_id:T",
            y="total_rentals:Q",
            tooltip=["date_id:T", "total_rentals"]
        )
        .interactive()
        .properties(height=350)
    )
    st.altair_chart(trend_chart, use_container_width=True)

    st.subheader("Pengaruh Curah Hujan terhadap Jumlah Penyewaan")

    scatter_chart = (
        alt.Chart(df_ml_f)
        .mark_circle(size=60, opacity=0.5)
        .encode(
            x="rain_sum:Q",
            y="total_rentals:Q",
            color="rain_sum:Q",
            tooltip=["rain_sum", "total_rentals", "date"]
        )
        .interactive()
        .properties(height=350)
    )
    st.altair_chart(scatter_chart, use_container_width=True)

    st.subheader("Aktivitas Stasiun (Pickup & Dropoff)")

    top_station = (
        df_usage_f.groupby("station_name")[["pickup_counts", "dropoff_counts"]]
        .sum()
        .reset_index()
        .sort_values("pickup_counts", ascending=False)
        .head(10)
    )

    bar_chart = (
        alt.Chart(top_station)
        .mark_bar()
        .encode(
            x="pickup_counts:Q",
            y=alt.Y("station_name:N", sort="-x"),
            tooltip=["station_name", "pickup_counts", "dropoff_counts"]
        )
        .properties(height=400)
    )
    st.altair_chart(bar_chart, use_container_width=True)

    st.subheader("Heatmap Penyewaan Bulanan")

    df_daily_f["month"] = df_daily_f["date_id"].dt.month
    df_daily_f["day"] = df_daily_f["date_id"].dt.day

    heatmap = (
        alt.Chart(df_daily_f)
        .mark_rect()
        .encode(
            x="day:O",
            y="month:O",
            color="total_rentals:Q",
            tooltip=["date_id:T", "total_rentals"]
        )
        .properties(height=300)
    )

    st.altair_chart(heatmap, use_container_width=True)

with tab2:

    st.subheader("Forecast Penyewaan Sepeda (7 hari ke depan)")

    if forecast_df is None:
        st.error("Forecast belum tersedia.")
    else:
        if metrics:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("MAE", f"{metrics['MAE']:.2f}")
            col2.metric("RMSE", f"{metrics['RMSE']:.2f}")
            col3.metric("R²", f"{metrics['R2']:.3f}")
            col1.metric("MAPE", f"{metrics['MAPE']:.2f}%")

        st.subheader("Perbandingan Actual vs Forecast")

        real = daily_df.tail(14)[["date", "total_rentals"]].copy()
        real["type"] = "REAL"

        fc = forecast_df.rename(columns={"forecast_rentals": "total_rentals"})[
            ["date", "total_rentals"]
        ]
        fc["type"] = "FORECAST"

        merged = pd.concat([real, fc], ignore_index=True)

        mix_chart = (
            alt.Chart(merged)
            .mark_line(point=True)
            .encode(
                x="date:T",
                y="total_rentals:Q",
                color="type:N",
                tooltip=["date:T", "total_rentals", "type"]
            )
            .interactive()
            .properties(height=350)
        )

        st.altair_chart(mix_chart, use_container_width=True)