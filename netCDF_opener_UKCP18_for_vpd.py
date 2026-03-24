import os
import numpy as np
import math
import xarray as xr
from tqdm import tqdm
from rasterio.transform import from_origin
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio import Affine
from rasterio import crs
from rasterio.features import geometry_mask

# Load necessary packages
import netCDF4
from rasterio.transform import from_origin
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio import Affine
from rasterio import crs
from rasterio.features import geometry_mask

from config.config_file_hsc_data import get_decade

import math

def get_relative_humidity(T, T_d):
    """
    Calculate the Relative Humidity (RH) given temperature (T) and dew point temperature (T_d)
    using the Magnus-Tetens equation.
    :param T: Temperature in Celsius (°C)
    :param T_d: Dew point temperature in Celsius (°C)
    :return: Relative Humidity (RH) in percentage (%)
    """
    # Calculate the saturation vapor pressure for the temperature (T)
    E_s_T = 6.112 * np.exp((17.67 * T) / (T + 243.5))
    # Calculate the saturation vapor pressure for the dew point temperature (T_d)
    E_s_T_d = 6.112 * np.exp((17.67 * T_d) / (T_d + 243.5))
    # Calculate Relative Humidity (RH)
    RH = (E_s_T_d / E_s_T) * 100
    return RH


def net_cdf_opener(weather_inputs_path, variables, year, args):
    datasets = []
    for var_ in variables:
        if var_ == 'rh':
            var_ = 'hurs'
        elif var_ == 'srad':
            var_ = 'rss'
        elif var_ == 'tmin':
            var_ = 'tasmin'
        elif var_ == 'tmax':
            var_ = 'tasmax'
    
        decade_start, decade_end = get_decade(year)
        # nc file name - sajchange to intro ERA5 option
        if weather_inputs_path == "input_data/evaluation_data/":
            if year%10 <= 1:
                #ensure that the correct datasets to straddle the decade boundary are loaded
                nc_file1 = os.path.join(weather_inputs_path,f"{var_}_rcp85_land-rcm_uk_12km_01_day_{decade_start-10}1201-{decade_end-10}1130.nc")
                nc_file2 = os.path.join(weather_inputs_path,f"{var_}_rcp85_land-rcm_uk_12km_01_day_{decade_start}1201-{decade_end}1130.nc")
                ds_temp1 = xr.open_dataset(nc_file1)
                ds_temp2 = xr.open_dataset(nc_file2)
                ds_temp = xr.concat([ds_temp1, ds_temp2], dim='time')
            else:
            	nc_file = os.path.join(weather_inputs_path,f"{var_}_rcp85_land-rcm_uk_12km_01_day_{decade_start}1201-{decade_end}1130.nc")
            	ds_temp = xr.open_dataset(nc_file)
            datasets.append(ds_temp)
        elif weather_inputs_path == "/nfs/a322/earsj/input_data/wth_data/era5_data/ERA5/UK_HiFi_data/":
            if var_ == 'hurs': # read in tasdew in place of hurs if ERA5 - we calculate hurs from tasdew and tas below
                var_ = 'tasdew'
            #ensure that we are reading in the year and year before of data to contain full growing season
            nc_file1 = os.path.join(weather_inputs_path,f"{var_}_{year-1}.nc")
            nc_file2 = os.path.join(weather_inputs_path,f"{var_}_{year}.nc")
            ds_temp1 = xr.open_dataset(nc_file1)
            ds_temp2 = xr.open_dataset(nc_file2)
            ds_temp = xr.concat([ds_temp1, ds_temp2], dim='valid_time')
            datasets.append(ds_temp)
        elif weather_inputs_path == "./input_data/era5_v3/" or weather_inputs_path == "./input_data/era5_v3/uk_data/":
            if var_ == 'hurs': # read in tasdew in place of hurs if ERA5 - we calculate hurs from tasdew and tas below
                var_ = 'era5_2m_dewpoint_temperature'
            elif var_ == 'rss':
                var_ = 'era5_surface_solar_radiation_downwards'
            elif var_ == 'tasmin':
                #var_ = 'era5_minimum_2m_temperature_since_previous_post_processing'
                var_ = '2m_temperature_min'
            elif var_ == 'tasmax':
                #var_ = 'era5_maximum_2m_temperature_since_previous_post_processing'
                var_ = '2m_temperature_max'
            elif var_ == 'tas':
                var_ = 'era5_2m_temperature'
            elif var_ == 'tp':
                var_ = 'era5_total_precipitation'
            elif var_ == 'soil_moisture':
                var_ = 'soil_moisture_layer_1'
            #ensure that we are reading in the year and year before of data to contain full growing season
            nc_file1 = os.path.join(weather_inputs_path,f"{var_}_{year-1}.nc")
            nc_file2 = os.path.join(weather_inputs_path,f"{var_}_{year}.nc")
            ds_temp1 = xr.open_dataset(nc_file1)
            ds_temp2 = xr.open_dataset(nc_file2)
            ds_temp = xr.concat([ds_temp1, ds_temp2], dim='valid_time')
            datasets.append(ds_temp)
        else:
            raise SystemExit("Please specify valid input weather data path")

        #get variable of interest
        req_var = list(ds_temp.data_vars.keys())[0]
        # assert var_ == req_var, f"Variable {var_} not found in {nc_file}"

    # Merge the list of datasets into a single xarray dataset
    stacked_ds = xr.merge(datasets)

    # select lat lon range if specifying using args (otherwise no change)
    if args.bounds is not None:
        lon_start, lat_start, lon_end, lat_end = args.bounds
        #stacked_ds = stacked_ds.sel(projection_x_coordinate=slice(lon_start, lon_end), projection_y_coordinate=slice(lat_start, lat_end))
        stacked_ds = stacked_ds.sel(longitude=slice(lon_start, lon_end), latitude=slice(lat_start, lat_end))

    if weather_inputs_path == "/nfs/a322/earsj/input_data/wth_data/era5_data/ERA5/UK_HiFi_data/":
        # rename variables if using era5 data
        stacked_ds=stacked_ds.rename(name_dict={'msdwswrf':'rss'})
        stacked_ds=stacked_ds.rename(name_dict={'t2m':'tas'})
        stacked_ds=stacked_ds.rename(name_dict={'mx2t':'tasmax'})
        stacked_ds=stacked_ds.rename(name_dict={'mn2t':'tasmin'})
        stacked_ds=stacked_ds.rename(name_dict={'d2m':'tasdew'})
        stacked_ds=stacked_ds.rename(name_dict={'valid_time':'time'})
        stacked_ds['rss'] *= 0.0864     # change units from w/m2 to MJ/m2
        stacked_ds['tas'] -= 273.15     # change units from kelvin to degreesC 
        stacked_ds['tasmax'] -= 273.15     # change units from kelvin to degreesC 
        stacked_ds['tasmin'] -= 273.15     # change units from kelvin to degreesC
        stacked_ds['tasdew'] -= 273.15     # change units from kelvin to degreesC
        rh = get_relative_humidity(stacked_ds['tas'], stacked_ds['tasdew'])
        stacked_ds['hurs'] = rh
    elif weather_inputs_path == "input_data/evaluation_data/":
        stacked_ds['rss'] *= 0.0864     # change units from W/m2 to MJ/m2
    elif weather_inputs_path == "./input_data/era5_v3/" or weather_inputs_path == "./input_data/era5_v3/uk_data/":
        # rename variables if using era5 data
        stacked_ds=stacked_ds.rename(name_dict={'ssrd':'rss'})
        stacked_ds=stacked_ds.rename(name_dict={'t2m':'tas'})
        stacked_ds=stacked_ds.rename(name_dict={'mx2t':'tasmax'})
        stacked_ds=stacked_ds.rename(name_dict={'mn2t':'tasmin'})
        stacked_ds=stacked_ds.rename(name_dict={'d2m':'tasdew'})
        stacked_ds=stacked_ds.rename(name_dict={'valid_time':'time'})
        stacked_ds['rss'] *= 0.000001     # change units from J/m2 to MJ/m2
        stacked_ds['tas'] -= 273.15     # change units from kelvin to degreesC 
        stacked_ds['tasmax'] -= 273.15     # change units from kelvin to degreesC 
        stacked_ds['tasmin'] -= 273.15     # change units from kelvin to degreesC
        stacked_ds['tasdew'] -= 273.15     # change units from kelvin to degreesC
        rh = get_relative_humidity(stacked_ds['tas'], stacked_ds['tasdew'])
        stacked_ds['hurs'] = rh
    else:
        raise SystemExit("Please specify valid input weather data path")

    # changed function for vpd to use  more precise Alduchov and Eskridge (1996) equation to match the relative humidity function i introduced
    def get_vpd(b_tas, dew_point):
        """
        Calculate the Vapor Pressure Deficit (VPD) given temperature and dew point temperature
        using the Magnus-Tetens equation.
        
        :param T: Temperature in Celsius (°C)
        :param T_d: Dew point temperature in Celsius (°C)
        :return: Vapor Pressure Deficit (VPD) in hPa
        """
        # Saturation vapor pressure for the temperature (T)
        E_s_T = 6.112 * np.exp((17.67 * b_tas) / (b_tas + 243.5))
        # Saturation vapor pressure for the dew point temperature (T_d)
        E_s_T_d = 6.112 * np.exp((17.67 * dew_point) / (dew_point + 243.5))
        # Vapor Pressure Deficit (VPD) is the difference between the two saturation pressures
        vpd = E_s_T - E_s_T_d
        return vpd

    # old function that uses relative humidity
    def get_vpd_rh(b_rh, b_tas):
        ## calculate saturation vapour pressure
        es = 6.11 * np.exp((2.5e6 / 461) * (1 / 273 - 1 / (273 + b_tas)))
        ## calculate vapour pressure deficit
        vpd = ((100 - b_rh) / 100) * es
        return vpd

    if weather_inputs_path == "/nfs/a322/earsj/input_data/wth_data/era5_data/ERA5/UK_HiFi_data/" or weather_inputs_path == "./input_data/era5_v3/" or weather_inputs_path == "./input_data/era5_v3/uk_data/":
        vpd = get_vpd(stacked_ds['tas'], stacked_ds['tasdew'])
    elif weather_inputs_path == "input_data/evaluation_data/":
        vpd = get_vpd_rh(stacked_ds['hurs'], stacked_ds['tas'])
    else:
        raise SystemExit("Please specify valid input weather data path")

    stacked_ds['vpd'] = vpd
    stacked_ds['b_tas'] = stacked_ds['tas']

    #stacked_ds['vpd'], stacked_ds['b_tas'] = vpd, b_tas
    return stacked_ds
