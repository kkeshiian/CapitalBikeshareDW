import pandas as pd
import numpy as np
import os

BASE_DIR = "/opt/airflow"
STAGING_PATH = f"{BASE_DIR}/data/staging/"
CLEAN_PATH = f"{BASE_DIR}/data/clean/"

os.makedirs(CLEAN_PATH, exist_ok=True)


# ======================================================
# =============== DIMENSION BUILDERS ===================
# ======================================================

def build_dim_station():
    df = pd.read_parquet(STAGING_PATH + "station_staging.parquet")
    df_dim = df[["station_id", "station_name"]].drop_duplicates()
    df_dim.to_parquet(CLEAN_PATH + "dim_station.parquet", index=False)
    print("✓ dim_station created")


def build_dim_date():
    # Ambil dari frequency (punya kolom date)
    df = pd.read_parquet(STAGING_PATH + "freq_staging.parquet")
    df["date"] = pd.to_datetime(df["date"])

    df_dim = pd.DataFrame({
        "date_id": df["date"],
        "day": df["date"].dt.day,
        "month": df["date"].dt.month,
        "year": df["date"].dt.year
    }).drop_duplicates()

    df_dim.to_parquet(CLEAN_PATH + "dim_date.parquet", index=False)
    print("✓ dim_date created")


def build_dim_user():
    df = pd.read_parquet(STAGING_PATH + "rent_staging.parquet")

    users = df["member_casual"].dropna().unique()

    df_dim = pd.DataFrame({
        "user_id": users,
        "user_type": users,
        "membership_status": ["member" if u == "member" else "casual"
                              for u in users]
    })

    df_dim.to_parquet(CLEAN_PATH + "dim_user.parquet", index=False)
    print("✓ dim_user created")


def build_dim_bike():
    df = pd.read_parquet(STAGING_PATH + "rent_staging.parquet")

    types = df["rideable_type"].dropna().unique()

    df_dim = pd.DataFrame({
        "bike_id": types,
        "bike_type": types,
        "brand": ["Bikeshare"] * len(types)
    })

    df_dim.to_parquet(CLEAN_PATH + "dim_bike.parquet", index=False)
    print("✓ dim_bike created")


def build_dim_weather():
    df = pd.read_parquet(STAGING_PATH + "weather_staging.parquet")

    # Konversi time → date
    df["date"] = pd.to_datetime(df["time"]).dt.date

    # Aggregate harian
    df_dim = df.groupby("date").agg({
        "temperature_2m": "mean",
        "rain": "sum",
        "precipitation": "sum"
    }).reset_index()

    # Rename kolom sesuai kebutuhan
    df_dim.rename(columns={
        "date": "date_id",
        "temperature_2m": "temperature_mean",
        "rain": "rain_sum",
        "precipitation": "precipitation_sum"
    }, inplace=True)

    # Determine weather category sederhana
    df_dim["weather_code"] = np.where(df_dim["rain_sum"] > 0, "rain", "clear")

    df_dim.to_parquet(CLEAN_PATH + "dim_weather.parquet", index=False)
    print("✓ dim_weather created (fixed)")


# ======================================================
# ================== FACT TABLES ========================
# ======================================================

def build_fact_usage():
    freq = pd.read_parquet(STAGING_PATH + "freq_staging.parquet")
    stations = pd.read_parquet(STAGING_PATH + "station_staging.parquet")

    # Join station
    freq = freq.merge(
        stations[["station_name", "station_id"]],
        on="station_name",
        how="left"
    )

    # Buat kolom date_id DULU (WAJIB!)
    freq["date_id"] = pd.to_datetime(freq["date"])

    # Weather_code = tanggal (untuk join ke dim_weather)
    freq["weather_code"] = freq["date_id"].dt.date

    # Primary key
    freq["usage_id"] = range(1, len(freq) + 1)

    df_fact = freq[[
        "usage_id",
        "station_id",
        "date_id",
        "weather_code",
        "pickup_counts",
        "dropoff_counts"
    ]]

    df_fact.to_parquet(CLEAN_PATH + "fact_usage.parquet", index=False)
    print("✓ fact_usage created")

def build_fact_rent():
    df = pd.read_parquet(STAGING_PATH + "rent_staging.parquet")

    df["started_at"] = pd.to_datetime(df["started_at"])
    df["ended_at"]   = pd.to_datetime(df["ended_at"])

    # Buat date_id DULU (WAJIB!)
    df["date_id"] = df["started_at"]

    # Weather_code = tanggal
    df["weather_code"] = df["date_id"].dt.date

    df["duration"] = (df["ended_at"] - df["started_at"]).dt.total_seconds() / 60

    df_fact = df.rename(columns={
        "ride_id": "rental_id",
        "member_casual": "user_id"
    })[[
        "rental_id",
        "start_station_id",
        "rideable_type",
        "user_id",
        "date_id",
        "weather_code",
        "duration"
    ]]

    df_fact.rename(columns={
        "start_station_id": "station_id",
        "rideable_type": "bike_id"
    }, inplace=True)

    df_fact.to_parquet(CLEAN_PATH + "fact_rent.parquet", index=False)
    print("✓ fact_rent created")

# ======================================================
# ===================== MAIN ===========================
# ======================================================

def run_transform():
    print("=== TRANSFORM START ===")

    build_dim_station()
    build_dim_date()
    build_dim_user()
    build_dim_bike()
    build_dim_weather()

    build_fact_usage()
    build_fact_rent()

    print("=== TRANSFORM COMPLETED ===")


if __name__ == "__main__":
    run_transform()
