import geopandas as gpd
from shapely.geometry import Point
import pandas as pd

# Load data RS
gdf = gpd.read_file("surabaya_health.geojson")

# Filter rumah sakit
rs = gdf[gdf["amenity"] == "hospital"].copy()

# Load data kelas RS
kelas_df = pd.read_csv("rs_surabaya_kelas.csv")

# 🔧 CLEANING NAMA (WAJIB)
rs["name"] = rs["name"].str.lower().str.strip()
rs = rs[rs["name"].notna() & (rs["name"] != "")]
kelas_df["nama_rs"] = kelas_df["nama_rs"].str.lower().str.strip()
kelas_df = kelas_df[kelas_df["nama_rs"].notna() & (kelas_df["nama_rs"] != "")]

# Merge
rs = rs.merge(
    kelas_df,
    left_on="name",
    right_on="nama_rs",
    how="left"
)

# Buat supplier
supplier_data = [
    {"name": "PT Enseval", "lon": 112.7800824241501, "lat": -7.22213272504444},
    {"name": "PT Mulya Husada Jaya", "lon": 112.7449283000018, "lat": -7.328056905572528},
]

supplier = gpd.GeoDataFrame(
    supplier_data,
    geometry=[Point(d["lon"], d["lat"]) for d in supplier_data],
    crs="EPSG:4326"
)

# 🔍 CEK HASIL
print("Jumlah RS:", len(rs))
print("Yang berhasil dapat kelas:", rs["kelas"].notna().sum())

print(rs[["name", "kelas"]].head(50))

rs.to_csv("rs_surabaya_final.csv", index=False)

