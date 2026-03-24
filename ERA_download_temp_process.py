import cdsapi
import os
import glob
import xarray as xr
import concurrent.futures

# ===== CONFIG =====
years = list(range(1998, 2001))#[2025]# Change your year range here (start, end+1), e.g. 1980 to 2025
variables = [
    "volumetric_soil_water_layer_1",#"2m_temperature",
    #"10m_u_component_of_wind",
    #"10m_v_component_of_wind",
    "instantaneous_10m_wind_gust"
]
stats = ["daily_mean"]#, "daily_min", "daily_max"]  # Mean, min, max 

monthly_dir = "/home/users/wlwc1989/GPML/ERA5_processing/monthly_downloads"
yearly_dir = "/home/users/wlwc1989/GPML/ERA5_processing/yearly_merges"
os.makedirs(monthly_dir, exist_ok=True)
os.makedirs(yearly_dir, exist_ok=True)

area = [65, -15, 45, 20]  # [North, West, South, East]
months = [f"{m:02d}" for m in range(1, 13)]
days = [f"{d:02d}" for d in range(1, 32)]  # request all days

client = cdsapi.Client()

# ===== DOWNLOAD FUNCTION =====
def download_data(var, stat, year, month):
    output_path = os.path.join(monthly_dir, f"era5_{var}_{stat}_{year}_{month}.nc")

    if os.path.exists(output_path):
        print(f"Skipping {var} {stat} {year}-{month} — already exists.")
        return

    request = {
        "product_type": "reanalysis",
        "variable": [var],
        "year": str(year),
        "month": [month],
        "day": days,
        "daily_statistic": stat,
        "area": area,
        "frequency": "1_hourly",
        "time_zone": "utc+00:00",
        "format": "netcdf",
    }

    try:
        print(f"⬇️ Starting download: {var} {stat} {year}-{month}")
        client.retrieve("derived-era5-single-levels-daily-statistics", request, output_path)
        print(f"✅ Finished: {var} {stat} {year}-{month} → {output_path}")
    except Exception as e:
        print(f"❌ Error downloading {var} {stat} {year}-{month}: {e}")

# ===== MERGE FUNCTION =====
def merge_yearly(var, stat, year):
    expected = [os.path.join(monthly_dir, f"era5_{var}_{stat}_{year}_{m:02d}.nc") for m in range(1, 13)]

    if not all(os.path.exists(f) for f in expected):
        print(f"⚠️ Skipping merge for {var} {stat} {year} — missing months")
        return None

    print(f"📦 Merging monthly files for {var} {stat} {year}")
    ds = xr.open_mfdataset(expected, combine="by_coords")
    if var == "volumetric_soil_water_layer_1":
        out_name = f"soil_moisture_layer_1_{year}.nc"
    elif var == "instantaneous_10m_wind_gust":
        out_name = f"gust_{year}.nc"
    elif var == "10m_v_component_of_wind":
        out_name = f"vwind_{year}.nc"
    elif var == "10m_u_component_of_wind":
        out_name = f"uwind_{year}.nc"
    elif stat == "daily_min":
        out_name = f"2m_temperature_min_{year}.nc"
    elif stat == "daily_max":
        out_name = f"2m_temperature_max_{year}.nc"
    elif stat == "daily_mean":
        out_name = f"2m_temperature_{year}.nc"
    else:
        out_name = f"{var}_{stat}_{year}.nc"

    out_path = os.path.join(yearly_dir, out_name)
    ds.to_netcdf(out_path)
    ds.close()

    print(f"💾 Saved yearly file: {out_path}")
    return out_path

# ===== PARALLEL DOWNLOAD =====
def parallel_download():
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = []
        for year in years:
            for var in variables:
                for stat in stats:
                    for month in months:
                        futures.append(executor.submit(download_data, var, stat, year, month))
        for future in concurrent.futures.as_completed(futures):
            future.result()

# ===== RUN EVERYTHING =====
if __name__ == "__main__":
    print(f"🔹 Starting ERA5 download for years: {list(years)}")
    parallel_download()

    # Merge yearly only if all months exist
    for year in years:#[2015] + 
        for var in variables:
            for stat in stats:
                merge_yearly(var, stat, year)

