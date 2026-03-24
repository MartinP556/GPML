import ee
import ee.batch
import eemont
#import geemap

import os
import pandas as pd
import numpy as np
import math
import csv

import matplotlib.pyplot as plt

from scipy.signal import savgol_filter

from config.config_file_hsc_data import forecast_day, emerg_day # SAJchange - added forecast_day, emerg_day variables from config file

def download_ndvi(year, grid_cell_lon, grid_cell_lat, args, filepath, crop_type='ww', N=10): # sajchange - added args
    ee.Initialize(opt_url='https://earthengine-highvolume.googleapis.com', project='hifi-stewart01') # SAJchange project was "ee-spiruel" - changed to be my gcloud project "hifi-stewart01"
    
    """given a grid of coordinates, download the ndvi data masked to crop type, 
    for a 'representative field' for each grid cell"""

    save_path = filepath #f'ndvi_download/{crop_type}_{year}_{grid_cell_lon:.4f}_{grid_cell_lat:.4f}_s2.csv'
    if os.path.exists(save_path):
        print(f'{crop_type}_{year}_{grid_cell_lon:.2f}_{grid_cell_lat:.2f} already downloaded')
        return
    else:
        #swap for engcrop when on gee
        uk_outline = ee.FeatureCollection('FAO/GAUL/2015/level0').filterMetadata('ADM0_CODE','equals',256)
        #cropland = ee.FeatureCollection("users/spiruel/crop_labels/CEH_cropmap2021") # sajchange to CEH
        #cropland = ee.FeatureCollection("users/hifi-stewart01/CEH/winter_wheat_2021") # sajchange to CEH 
        #crop = cropland.filterMetadata('crop_code', 'equals', crop_type) # sajchange to CEH
        world_cereals = ee.ImageCollection('ESA/WorldCereal/2021/MODELS/v100') # sajchange to worldcereal
        # Get a global mosaic for all agro-ecological zone (AEZ) of winter wheat
        crop = world_cereals.filter('product == "wintercereals"').mosaic().select('classification').gt(0) # sajchange to worldcereal - changed to gt(0) so not all crop areas included - before it was gte(0)

        # proj = ee.Projection('EPSG:27700')

        #for each grid cell, find the representative field
        #buffer each point by the scale of the GCM data
        # sajchange - added if statement to deal with different weather input data
        weather_inputs_path = args.weather_inputs_path
        if weather_inputs_path == "input_data/evaluation_data/":  # 12 km grid
            grid_cell = ee.Geometry.Point(grid_cell_lat, grid_cell_lon).buffer(12000//2).bounds()  # Fixed 6 km buffer
        elif weather_inputs_path == "/nfs/a101/earsj/input_data/wth_data/ERA5/UK_HiFi_data/" or weather_inputs_path == "/nfs/a101/earsj/input_data/wth_data/ERA5/uk_data/" or weather_inputs_path == "./input_data/era5_v3/":  # ERA5 (0.25degree grid)
            # Define the half grid spacing in degrees
            lat_half = 0.25 / 2  # Half of the latitude spacing (0.125 degrees)
            # Adjust for longitude shrinkage by latitude (degrees)
            lon_half = (0.25 / 2) * math.cos(math.radians(grid_cell_lat))  # Half of longitude spacing in degrees
            # Create the rectangle with the exact ERA5 grid cell in degrees
            grid_cell = ee.Geometry.Rectangle([
                grid_cell_lon - lon_half,  # Left
                grid_cell_lat - lat_half,  # Bottom
                grid_cell_lon + lon_half,  # Right
                grid_cell_lat + lat_half   # Top
            ])       
        else:
            raise SystemExit("Please specify valid input weather data path")

        def add_doy(image):
            doy = ee.Date(image.get('system:time_start')).getRelative('day', 'year')
            return image.set('doy', doy)

        # get sentinel 2 ndvi data
        csPlus = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
        s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        s2 = s2.spectralIndices(['NDVI'])

        # Link S2 and CS+ results.
        linkedCollection = s2.linkCollection(csPlus, ['cs', 'cs_cdf'])

        s2_filtered = linkedCollection.filterDate(f'{year-1}-10-01', f'{year}-10-01').filterBounds(uk_outline)\
                                    .filterMetadata('CLOUDY_PIXEL_PERCENTAGE','less_than',50)

        print(f'downloading ndvi for {crop_type}_{year}_{grid_cell_lon:.2f}_{grid_cell_lat:.2f}')
        #get the geometry of the field
        region = crop.clip(grid_cell).geometry()

        # optional code to only download ndvi in high wheat growing areas
        # sajchange - compute fraction of wheat pixels in the grid cell and save to csv
        # Create file path for this year's log
        #year_log = f"wheat_fraction_log_2020_2.csv"

        # If first time writing this year, create header
        #if not os.path.exists(year_log):
        #    with open(year_log, 'w', newline='') as f:
        #        writer = csv.writer(f)
        #        writer.writerow(['lon', 'lat', 'wheat_fraction', 'skipped'])

        # compute fraction of wheat pixels in the grid cell
        #wheat_fraction = crop.reduceRegion(
        #    reducer=ee.Reducer.mean(),
        #    geometry=grid_cell,
        #    scale=10,           # use same scale as crop classification layer
        #    maxPixels=1e13
        #).get('classification')

        #threshold = 0.4  # e.g., require at least x% of pixels to be winter cereals
        #wheat_fraction_val = wheat_fraction.getInfo()

        # Determine skip status
        #skipped = (wheat_fraction_val is None or wheat_fraction_val < threshold)

        # Append to this year's log
        #with open(year_log, 'a', newline='') as f:
        #    writer = csv.writer(f)
        #    writer.writerow([grid_cell_lon, grid_cell_lat, wheat_fraction_val, skipped])

        #if wheat_fraction_val is None or wheat_fraction_val < threshold:
        #    print(f"Skipping cell at {grid_cell_lon:.2f}, {grid_cell_lat:.2f}, wheat fraction={wheat_fraction_val}")
        #    return
        #else:
        #    print(f"Downloading cell at {grid_cell_lon:.2f}, {grid_cell_lat:.2f}, wheat fraction={wheat_fraction_val}")

        # stop here for ALL grid cells
        #return     # <--- this stops further execution for every grid cell

        vectors = crop.reduceToVectors(**{
            'geometry': region,
            'scale': 100,
            'maxPixels': 1e13,
            'bestEffort':True,
            'eightConnected': False,
            })#.map(lambda x: x.buffer(-20))

        random_points = ee.FeatureCollection.randomPoints(**{'region': vectors, 'points': N, 'seed': 42, 'maxError': 1})

        #get the data for the field by reducing the image collection to the field geometry
        #get NDVI and spectral bands from S2
        s2_bands = ['NDVI','cs','cs_cdf']
        ts_s2 = s2_filtered.select(s2_bands).getTimeSeriesByRegion(**{
          'reducer': ee.Reducer.mean(),
          'geometry': random_points,#.buffer(10),
          'scale': 10,
          'maxPixels': 1e9
        })
        
        task  = ee.batch.Export.table.toDrive(ts_s2, 
                                      description=f'{crop_type}_{year}_{grid_cell_lon:.2f}_{grid_cell_lat:.2f}_s2', 
                                      fileFormat='CSV', 
                                      #folder=f'ndvi_download_threshold/{year}') # folder for high wheat threshold option
                                      folder=f'ndvi_download/{year}')
        task.start()
  

def interpolate_ndvi(ndvi, doy):
    # Step 1: Interpolate the time series
    # Define baseline NDVI
    ndvi_base = np.min(ndvi[ndvi > 0])

    # Set NDVI values before DOY=137 to NDVI_base
    #ndvi[:137] = ndvi_base

    # Interpolate the time series using LOESS
    loess_interp = interp1d(doy, ndvi, kind='linear', fill_value="extrapolate", bounds_error=False)
    doy_interp = np.arange(min(doy), max(doy) + 1, 1)
    ndvi_interp = loess_interp(doy_interp)

    return doy_interp, ndvi_interp

def determine_phenological_stages(ndvi, doy, a=0.10):
    # Step 2: Determine start, end, and mid-point of the season

    # Determine NDVI threshold
    ndvi_max = np.max(ndvi)
    ndvi_base = np.min(ndvi[ndvi > 0])
    ndvi_threshold = a * (ndvi_max - ndvi_base) + ndvi_base

    # Determine start, end, and mid-point of the season
    doy_start = doy[np.argmax(ndvi > ndvi_threshold)]
    doy_end = doy[-(np.argmax(ndvi[::-1] > ndvi_threshold)+1)]  # Search in reverse for last occurrence
    doy_midpoint = int(0.5 * (doy_start + doy_end) + doy_start)

    return ndvi_threshold, doy_start, doy_end, doy_midpoint

def calculate_small_integral(ndvi, doy, doy_midpoint, n=100):
    # Step 3: Calculate the small integral (summed NDVI, sNDVI)
    # Determine crop greenup date
    doy_greenup = doy_midpoint - n

    # Calculate the small integral (sNDVI)
    #mask = (doy >= doy_greenup) & (ndvi > 0)
    #ndvi_base = np.quantile(ndvi[mask], 0.01) # not using smallest ndvi > 0 as percentile will be more stable spatially
    ndvi_base = np.min(ndvi[(doy >= doy_greenup) & (ndvi > 0)]) # sajchange - alter so that ndvi_base is calculated from the data after greenup day
    #ndvi_base = np.min(ndvi[ndvi > 0])
    s_ndvi = (ndvi[doy >= doy_greenup] - ndvi_base)

    return s_ndvi

def get_biomass(df_ndvi, year, plotting=False):
    # Convert date to datetime
    df_ndvi['date'] = pd.to_datetime(df_ndvi['date'])
    #sort by date
    df_ndvi = df_ndvi.sort_values('date')
    df_ndvi = df_ndvi.loc[df_ndvi['NDVI'] != -9999]

    #print(df_ndvi.groupby("date")[['NDVI']].agg(list))
    #print(df_ndvi.groupby("date")[['cs']].agg(list))

    #groupby day and mean
    df_ndvi = df_ndvi[['NDVI','date', 'cs', 'cs_cdf']].groupby('date').mean().reset_index()
    #mask out if cs>0.55
    df_ndvi = df_ndvi.loc[df_ndvi['cs'] > 0.55]

    #print(f'df_ndvi meaned {df_ndvi}')

    # if df_ndvi is empty, skip processing - sajchange
    if df_ndvi.empty:
        print("df_ndvi is empty, skipping processing.")
        s_ndvi_crop = date_range = np.nan # = start_day_season = ndvi_interp sajchange - addition of ndvi_interp here
        return np.cumsum(s_ndvi_crop), date_range #, start_day_season, ndvi_interp

    #get start and end date, truncate time
    start_year = df_ndvi['date'].dt.year.values[0]
    start_dt = df_ndvi['date'].dt.normalize().values[0]
    end_dt = df_ndvi['date'].dt.normalize().values[-1]
    #get daily timerange from start to end
    date_range = pd.date_range(start=start_dt, end=end_dt, freq='D')

    # Choose season start for counter
    season_start_month = 10
    season_start_day = 1

    # start_dt[0] is a pandas Timestamp
    #print(f'start_dt {start_dt}')
    ts = start_dt
    ts = pd.to_datetime(ts)

    # Determine which year the start dt is in
    if ts.month >= season_start_month:
        season_start = pd.Timestamp(year=ts.year, month=season_start_month, day=season_start_day)
    else:
        season_start = pd.Timestamp(year=ts.year - 1, month=season_start_month, day=season_start_day)

    # Days since Oct 1
    start_day_season = (ts - season_start).days

    #print(f'date_range {date_range}')

    #interpolate NDVI for every day
    df_ndvi = df_ndvi.set_index('date')
    df_ndvi = df_ndvi[['NDVI','cs', 'cs_cdf']].resample('D').mean()
    df_ndvi = df_ndvi.interpolate(method='linear')
    df_ndvi = df_ndvi.reset_index()

    doy = df_ndvi['date'].dt.dayofyear.values #np.array([i for i in range(1, 366)])
    first_doy = doy[0]
    days_elapsed = np.array(range(len(doy)))
    ndvi_values = df_ndvi['NDVI'].values.copy()
    cs_values = df_ndvi['cs'].values.copy()

    # Step 1: Interpolate the time series
    ndvi_interp = df_ndvi['NDVI'].values.copy()
    cs_interp = df_ndvi['cs'].values.copy()

    # Check for NaNs and negative numbers in NDVI time series and return nans if either condition is met - SAJchange
    has_nan = any(np.isnan(x) for x in ndvi_interp if isinstance(x, (int, float)))
    #has_negative = any(x < 0 for x in ndvi_interp if isinstance(x, (int, float)))
    #if has_nan or has_negative:
    if has_nan:
        print("Error: The list contains NaN values.")
        s_ndvi_crop = date_range = np.nan # = start_day_season = ndvi_interp sajchange - addition of ndvi_interp here
        return np.cumsum(s_ndvi_crop), date_range, #, start_day_season, ndvi_interp

    #interpolate_ndvi(ndvi_values, doy)
    # smooth the time series with savitzky-golay filter
    #print(f'ndvi_interp {ndvi_interp}')
    #ndvi_interp = savgol_filter(ndvi_interp, 51, 2) # older method of savitzky-golay filter (used days into future though so not true forecast)
    #ndvi_interp = pd.Series(ndvi_interp).rolling(window=21, min_periods=1).mean().values # use rolling trailing mean of last 21 days

    #print(f'df_ndvi smooth {ndvi_interp}')

    # Step 2: Determine start, end, and mid-point of the season
    ndvi_threshold, doy_start, doy_end, doy_midpoint = determine_phenological_stages(ndvi_interp, days_elapsed)

    doy_start = 0 # sajchange NO LONGER USED - fixing this so not dependent on ndvi data that might not exist if doing a true forecast
    doy_end = 330 # sajchange NO LONGER USED - fixing this so not dependent on ndvi data that might not exist if doing a true forecast
    doy_midpoint = 192 # fixing so not dependent on ndvi data that might not exist if forecast. NOTE 192 matches emergence day of 92, which is Jan 1st

    # Step 3: Calculate the small integral (summed NDVI, sNDVI)
    n = 100
    s_ndvi = calculate_small_integral(ndvi_interp, days_elapsed, doy_midpoint, n)

    #print(f's_ndvi {s_ndvi}')

    #print(f'start_dt {start_dt}')
    #print(f'end_dt {end_dt}')
    #print(f'doy_start {doy_start}')
    #print(f'doy_end {doy_end}')
    #print(f'doy_midpoint {doy_midpoint}')
    #print(f'pd.Timedelta(days=doy_midpoint) {pd.Timedelta(days=doy_midpoint)}')
    #print(f'pd.Timedelta(days=n) {pd.Timedelta(days=n)}')

    #set start_dt to be greenup which is midpoint-n days
    start_dt = start_dt + pd.Timedelta(days=doy_midpoint) - pd.Timedelta(days=n)

    #print(f'start_dt {start_dt}')
    #print(f'date_range[0] {date_range[0]}')

    #if start_dt earlier than start of date range, backfill sndvi
    if start_dt <= date_range[0]:
        s_ndvi_crop = np.zeros(len(pd.date_range(start=start_dt, end=end_dt, freq='D')))
        num_bfill_days = len(s_ndvi_crop) - len(s_ndvi)
        if len(pd.date_range(start=start_dt, end=end_dt, freq='D')) < len(date_range):
            s_ndvi_crop[num_bfill_days:] = s_ndvi[:len(pd.date_range(start=start_dt, end=end_dt, freq='D'))]
        s_ndvi_crop[num_bfill_days:] = s_ndvi
        date_range = pd.date_range(start=start_dt, end=end_dt, freq='D')
    else:
        s_ndvi_crop = s_ndvi
        date_range = pd.date_range(start=start_dt, end=end_dt, freq='D')

    # if start_dt >= end_dt, return NaNs - sajchange
    if  start_dt >= end_dt:
        print("Error: Grid cell has start_dt >= end_dt, possibly because doy_midpoint too large...")
        s_ndvi_crop = date_range = np.nan # = start_day_season = ndvi_interp sajchange - addition of ndvi_interp here
        return np.cumsum(s_ndvi_crop), date_range #, start_day_season, ndvi_interp

    # if start_dt >= forecast_day, we return NaNs - sajchange
    starting_sndvi_date = pd.to_datetime(f"{year-1}-10-01")
    forecast_sndvi_date = starting_sndvi_date + pd.Timedelta(days=emerg_day + forecast_day)
    #print(f'starting_sndvi_date {starting_sndvi_date}')
    #print(f'forecast_sndvi_date {forecast_sndvi_date}')
    if  start_dt >= forecast_sndvi_date:
        print("Error: Grid cell has start_dt >= forecast day so skipping - consider using later forecast day")
        s_ndvi_crop = date_range = np.nan # = start_day_season = ndvi_interp sajchange - addition of ndvi_interp here
        return np.cumsum(s_ndvi_crop), date_range #, start_day_season, ndvi_interp

    #1% chance of plotting == 1 else 0
    if plotting:
        plt.figure(figsize=(12,6))

        # Visualization (optional)
        plt.plot(days_elapsed+first_doy, ndvi_values, label='Original NDVI')
        plt.plot(days_elapsed+first_doy, ndvi_interp, label='Interpolated NDVI')
        plt.plot(days_elapsed+first_doy, cs_interp, 'r*', alpha=.25, label='Cloud Score')
        plt.axhline(y=ndvi_threshold, color='r', linestyle='--', label='NDVI Threshold')
        plt.axvline(x=doy_start+first_doy, color='g', linestyle='--', label='Start of Season')
        plt.axvline(x=doy_end+first_doy, color='b', linestyle='--', label='End of Season')
        plt.axvline(x=doy_midpoint+first_doy, color='m', linestyle='--', label='Midpoint of Season')
        plt.title('NDVI Time Series and Phenological Stages')
        plt.xlabel('Day of Year')
        plt.ylabel('NDVI')
        plt.legend()
        plt.show()

        # Print results
        print(f'NDVI Threshold: {ndvi_threshold}')
        print(f'Start of Season (DOY): {doy_start+first_doy}')
        print(f'End of Season (DOY): {doy_end+first_doy}')
        print(f'Midpoint of Season (DOY): {doy_midpoint+first_doy}')
        print(f'Small Integral (sNDVI): {np.sum(s_ndvi)}')


    assert len(date_range) == len(s_ndvi_crop), f'date range and s_ndvi length mismatch, {len(date_range)} != {len(s_ndvi_crop)}'
    return np.cumsum(s_ndvi_crop), date_range #, ndvi_interp # sajchange - addition of ndvi_interp here
