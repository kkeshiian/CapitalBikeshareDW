import pandas as pd

# Load dataset
df = pd.read_csv("usage_frequency.csv")   # ganti nama file sesuai file kamu

# Convert kolom date ke datetime
df['date'] = pd.to_datetime(df['date'], errors='coerce')

# Drop baris yang gagal parse (jika ada)
df = df.dropna(subset=['date'])

# Filter hanya tahun 2023
df_2023 = df[df['date'].dt.year == 2023]

# Simpan output
df_2023.to_csv("daily_frequency_2023.csv", index=False)

print("Berhasil! Data 2023 tersimpan di daily_station_summary_2023.csv")
