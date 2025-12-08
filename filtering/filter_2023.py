import pandas as pd

df = pd.read_csv("daily_rent_detail.csv", low_memory=False)

# Parse datetime campuran (ada yg punya .ms ada yg tidak)
df['started_at'] = pd.to_datetime(df['started_at'], errors='coerce', format='mixed')
df['ended_at']   = pd.to_datetime(df['ended_at'], errors='coerce', format='mixed')

# Drop data yang gagal parse
df = df.dropna(subset=['started_at'])

# Filter tahun 2023
df_2023 = df[df['started_at'].dt.year == 2023]

# Simpan
df_2023.to_csv("daily_rent_detail_2023.csv", index=False)

print("Berhasil! Data tahun 2023 sudah diekspor ke daily_rent_detail_2023.csv")
