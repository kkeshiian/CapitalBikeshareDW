from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import subprocess
import os
import logging

BASE_DIR = "/opt/airflow"
ETL_DIR = os.path.join(BASE_DIR, "etl")
ML_DIR = os.path.join(BASE_DIR, "ml")

def run_etl(script):
    path = os.path.join(ETL_DIR, script)
    logging.info(f"▶ Running {script} ...")
    subprocess.run(["python3", path], check=True)

def run_ml(script):
    path = os.path.join(ML_DIR, script)
    logging.info(f"▶ Running ML: {script} ...")
    subprocess.run(["python3", path], check=True)

default_args = {
    "owner": "rizky",
    "retries": 2,
    "retry_delay": timedelta(seconds=20)
}

with DAG(
    dag_id="bikeshare_daily",
    description="Daily ETL + Build Dataset Hourly + Forecast 7 Days",
    schedule_interval="0 2 * * *",
    start_date=datetime(2025, 12, 8),   # ← PENTING!!!
    catchup=False,
    max_active_runs=1,
    default_args=default_args
):

    # ============================
    # ETL PIPELINE
    # ============================
    extract_task = PythonOperator(
        task_id="extract",
        python_callable=lambda: run_etl("extract.py")
    )

    transform_task = PythonOperator(
        task_id="transform",
        python_callable=lambda: run_etl("transform.py")
    )

    load_task = PythonOperator(
        task_id="load",
        python_callable=lambda: run_etl("load.py")
    )

    build_marts_task = PythonOperator(
        task_id="build_olap_marts",
        python_callable=lambda: run_etl("build_olap_marts.py")
    )

    # ============================
    # ML PIPELINE (HARIAN)
    # ============================
    build_dataset_hourly = PythonOperator(
        task_id="build_dataset_hourly",
        python_callable=lambda: run_ml("build_dataset.py")
    )

    forecast_next_7 = PythonOperator(
        task_id="forecast_next_7_days",
        python_callable=lambda: run_ml("forecast.py")
    )

    # ETL → BUILD DATASET → FORECAST
    extract_task >> transform_task >> load_task >> build_marts_task >> build_dataset_hourly >> forecast_next_7
