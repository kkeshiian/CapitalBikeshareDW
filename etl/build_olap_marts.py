import sqlite3
import logging

# ============================================
# Database Path
# ============================================

DB_PATH = "/opt/airflow/data/warehouse/dw_bikeshare.db"

# ============================================
# LOGGING
# ============================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# ============================================
# SQL MART: DAILY RENTALS
# ============================================
# FIX UTAMA:
# - Gunakan DATE(date_id) → bukan datetime full
# - Agregasi per hari
# - Jaga kestabilan OLAP

SQL_MART_DAILY_RENTALS = """
DROP TABLE IF EXISTS mart_daily_rentals;

CREATE TABLE mart_daily_rentals AS
SELECT
    DATE(date_id) AS date_id,
    COUNT(rental_id) AS total_rentals,
    AVG(duration) AS avg_duration
FROM fact_rent
GROUP BY DATE(date_id)
ORDER BY DATE(date_id);
"""

# ============================================
# SQL MART: STATION USAGE
# ============================================

SQL_MART_STATION_USAGE = """
DROP TABLE IF EXISTS mart_station_usage;

CREATE TABLE mart_station_usage AS
SELECT
    DATE(fu.date_id) AS date_id,
    ds.station_name,
    SUM(fu.pickup_counts) AS pickup_counts,
    SUM(fu.dropoff_counts) AS dropoff_counts
FROM fact_usage fu
LEFT JOIN dim_station ds ON fu.station_id = ds.station_id
GROUP BY DATE(fu.date_id), ds.station_name
ORDER BY DATE(fu.date_id), pickup_counts DESC;
"""

# ============================================
# MAIN EXECUTION
# ============================================

def build_marts():
    logging.info("🔗 Connect ke database...")

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    try:
        logging.info("▶ Membuat mart_daily_rentals ...")
        cur.executescript(SQL_MART_DAILY_RENTALS)
        logging.info("✅ mart_daily_rentals selesai")

        logging.info("▶ Membuat mart_station_usage ...")
        cur.executescript(SQL_MART_STATION_USAGE)
        logging.info("✅ mart_station_usage selesai")

        conn.commit()
        logging.info("🎉 Semua OLAP marts berhasil dibuat!")

    except Exception as e:
        logging.error(f"❌ ERROR saat membuat marts: {e}")
    finally:
        conn.close()
        logging.info("🔌 Koneksi ditutup.")


if __name__ == "__main__":
    build_marts()
