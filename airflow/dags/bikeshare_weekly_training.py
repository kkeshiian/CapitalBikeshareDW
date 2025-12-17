from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import subprocess

BASE_PATH = "/opt/airflow/ml"

def run(file):
    """Helper menjalankan python script di folder ML"""
    subprocess.run(["python3", f"{BASE_PATH}/{file}"], check=True)

default_args = {
    "owner": "rizky",
    "retries": 3,
    "retry_delay": timedelta(seconds=20),
}

with DAG(
    dag_id="bikeshare_weekly_training",
    description="Weekly retraining of hourly RF model",
    start_date=datetime(2025, 12, 8),
    schedule_interval="0 2 * * MON",   # Senin, jam 3 pagi
    catchup=False,
    default_args=default_args
):

    train_model = PythonOperator(
        task_id="train_model_hourly",
        python_callable=lambda: run("train.py"),
    )

    train_model
