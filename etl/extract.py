import pandas as pd
import requests
import os

# BASE DIR DI DALAM CONTAINER AIRFLOW
BASE_DIR = "/opt/airflow"
RAW_PATH = os.path.join(BASE_DIR, "data", "raw") + "/"
STAGING_PATH = os.path.join(BASE_DIR, "data", "staging") + "/"

# -----------------------------------------------------------
# 1. Extract CSV
# -----------------------------------------------------------

def extract_rent():
    df = pd.read_csv(RAW_PATH + "daily_rent_detail_2023.csv")
    df.to_parquet(STAGING_PATH + "rent_staging.parquet", index=False)

def extract_frequency():
    df = pd.read_csv(RAW_PATH + "daily_frequency_2023.csv")
    df.to_parquet(STAGING_PATH + "freq_staging.parquet", index=False)

def extract_station():
    df = pd.read_csv(RAW_PATH + "station_list.csv")
    df.to_parquet(STAGING_PATH + "station_staging.parquet", index=False)

def extract_weather():
    file_path = RAW_PATH + "weather.csv"

    # baca CSV sambil skip 2 baris metadata
    df = pd.read_csv(file_path, skiprows=2)

    # rename kolom
    df.columns = [
        "time",
        "temperature_2m",
        "rain",
        "precipitation_probability",
        "precipitation"
    ]

    # simpan ke staging
    df.to_parquet(
        STAGING_PATH + "weather_staging.parquet",
        index=False
    )

    print("✓ weather extracted")

# -----------------------------------------------------------
# MAIN
# -----------------------------------------------------------

if __name__ == "__main__":
    print("Running extract...")
    extract_rent()
    extract_frequency()
    extract_station()
    extract_weather()
    print("✓ Extract selesai — data masuk folder staging/")
