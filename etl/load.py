import pandas as pd
import sqlite3
import os
import shutil

# ================================
# PATH CONFIG (FIXED)
# ================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "clean") + os.sep

DB_PATH = "/opt/airflow/dw_bikeshare.db"   # Database internal di container
WINDOWS_DB_PATH = os.path.join(BASE_DIR, "data", "warehouse", "dw_bikeshare.db")  # Database utk Streamlit


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if "date" in col or "time" in col or df[col].dtype == "datetime64[ns]":
            df[col] = df[col].astype(str)
        if df[col].dtype == "object":
            df[col] = df[col].astype(str)
    return df


def load_table(df, table_name, conn):
    df_clean = clean_df(df)
    df_clean.to_sql(table_name, conn, if_exists="replace", index=False)
    print(f"✓ Loaded table: {table_name} ({len(df_clean)} rows)")


def run_load():
    print(f"→ Connecting to SQLite database at: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)

    print("\n📥 Loading clean parquet files...")

    dim_date     = pd.read_parquet(CLEAN_PATH + "dim_date.parquet")
    dim_station  = pd.read_parquet(CLEAN_PATH + "dim_station.parquet")
    dim_weather  = pd.read_parquet(CLEAN_PATH + "dim_weather.parquet")
    dim_bike     = pd.read_parquet(CLEAN_PATH + "dim_bike.parquet")
    dim_user     = pd.read_parquet(CLEAN_PATH + "dim_user.parquet")

    fact_rent    = pd.read_parquet(CLEAN_PATH + "fact_rent.parquet")
    fact_usage   = pd.read_parquet(CLEAN_PATH + "fact_usage.parquet")

    print("\n→ Inserting DIMENSION tables...")
    load_table(dim_date, "dim_date", conn)
    load_table(dim_station, "dim_station", conn)
    load_table(dim_weather, "dim_weather", conn)
    load_table(dim_bike, "dim_bike", conn)
    load_table(dim_user, "dim_user", conn)

    print("\n→ Inserting FACT tables...")
    load_table(fact_rent, "fact_rent", conn)
    load_table(fact_usage, "fact_usage", conn)

    conn.close()
    print(f"\n✓ Load completed — database stored at: {DB_PATH}")

    # ===============================================
    # COPY DATABASE AGAR BISA DIBACA STREAMLIT
    # ===============================================
    shutil.copy(DB_PATH, WINDOWS_DB_PATH)
    print(f"✓ Copied database to Windows path: {WINDOWS_DB_PATH}")


if __name__ == "__main__":
    run_load()
