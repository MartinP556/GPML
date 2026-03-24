import numpy as np
import pandas as pd
from scipy.optimize import newton, curve_fit # sajchange - added curve_fit
from tqdm import tqdm

import time
import xarray as xr
import os
import pyproj

import biomass_utils

from config.config_file_hsc_data import RUE_inputs, dhdt_inputs, iphen_inputs, kfac, SLA, h, g, func_test,\
      CO2_fertilization_factor, heat_stress_factor, biomass_cal_coefficients, forecast_day, maturity_day, emerg_day # SAJchange - added forecast_day, maturity_day, emerg_day variables from config file

#mfpchange if we want to examine all the model output in the jupyter script then we make sure to save all the model values over time, whereas if we want to analyse with Stewart's code then we make sure to save only at the end.
store_all_days = True
frankenstein = False
merge_day = 60#0 for emergence day, note good to have as same day as forecast day - then only using data up to that point
#mfpchange use smaller extinction coefficients to represent averaging over beta distribution. 1 for original model.
extinction_reduction = 1#0.85
waterlogging_reduction = 0#0.1

# sajchange - define logistic function for forecasting/observed mode
def sigmoid(x, L, x0, k):
    y = L / (1 + np.exp(-k*(x-x0)))
    return (y)

def initialise_results_dict():
    results = {'W_vec': [],
               'MP_vec': [],
               'MS_vec': [],
               'YIELD_vec': [],
               'RUE_vec': [],
               'HI_vec': [],
               'dhdt_vec': [],
               'Qo_vec': [],
               'co2_fert_vec': [],
               'heat_stress_vec': [],
               'lodging_vec': []}
    return results

def update_results_dict(results_dict, W, MP, MS, YIELD, HI, RUE, Qo, lodging_param, lodging):
    results_dict['W_vec'].append(W)
    results_dict['MP_vec'].append(MP)
    results_dict['MS_vec'].append(MS)
    results_dict['YIELD_vec'].append(YIELD)
    results_dict['HI_vec'].append(HI)
    results_dict['RUE_vec'].append(RUE)
    results_dict['Qo_vec'].append(Qo)
    results_dict['lodging_vec'].append( (1 - lodging_param * lodging) )
    return results_dict

def pad_results_dict(results_dict, Maturity_day):
    results_dict['W_vec'] = np.lib.pad(np.array(results_dict['W_vec']), ((0, 365 - Maturity_day)))
    results_dict['MP_vec'] = np.lib.pad(np.array(results_dict['MP_vec']), ((0, 365 - Maturity_day)))
    results_dict['MS_vec'] = np.lib.pad(np.array(results_dict['MS_vec']), ((0, 365 - Maturity_day)))
    results_dict['YIELD_vec'] = np.lib.pad(np.array(results_dict['YIELD_vec']), ((0, 365 - Maturity_day)))
    results_dict['HI_vec'] = np.lib.pad(np.array(results_dict['HI_vec']), ((0, 365 - Maturity_day)))
    results_dict['dhdt_vec'] = np.lib.pad(np.array(results_dict['dhdt_vec']), ((0, 365 - Maturity_day)))
    results_dict['RUE_vec'] = np.lib.pad(np.array(results_dict['RUE_vec']), ((0, 365 - Maturity_day)))
    results_dict['Qo_vec'] = np.lib.pad(np.array(results_dict['Qo_vec']), ((0, 365 - Maturity_day)))
    results_dict['heat_stress_vec'] = np.lib.pad(np.array(results_dict['heat_stress_vec']), ((0, 365 - Maturity_day)))
    results_dict['co2_fert_vec'] = np.lib.pad(np.array(results_dict['co2_fert_vec']), ((0, 365 - Maturity_day)))
    results_dict['lodging_vec'] = np.lib.pad(np.array(results_dict['lodging_vec']), ((0, 365 - Maturity_day)))
    #if icell == 1000:
    #    print(W_vec, W_vec.shape)
    #    print(MP_vec, MP_vec.shape)
    #    print(MS_vec, MS_vec.shape)
    #    print(YIELD_vec, YIELD_vec.shape)
    #    print(HI_vec, HI_vec.shape)
    #    print(RUE_vec, RUE_vec.shape)
    return results_dict

# Assuming you have the necessary functions and data loaded or defined previously

def run_GLAM_Parti_model_cell(icell, year, model, mask_cells, srad_domain, tmin_domain, tmax_domain, \
                              #tas_domain, vpd_domain, num_days, mode, biomass_data_ndviscurve=None):
                              tas_domain, vpd_domain, tp_domain, sm_domain, num_days, mode, matty_days, anth_days, biomass_data_ndviscurve=None,
                             lodging_param = 0): # sajchanges for ML phen mfpchange set lodging_param to 0 to ignore the effect of lodging
    # Start empty vectors of state and rate variables
    results_dict = initialise_results_dict()
    # print(icell)
    # print(cell_num)
    # Start with values of anthesis and maturity dates that are deliberately out of range (these will be updated later)
    Anthesis_day = int(anth_days[icell]) # sajchanges for ml phen
    Maturity_day = int(matty_days[icell]) - 1 # sajchanges for ml phen
    #if Anthesis_day != 0:
    #    print(Anthesis_day, Maturity_day)
    #Anthesis_day = maturity_day - 45 # sajchange for simple_mode (i.e. not ml phen)
    #Maturity_day = maturity_day - 1 # sajchange for simple_mode (i.e. not ml phen)
    emergence_day = emerg_day
    icounter = 0
    iday = 0
    lodging_count = 0
    if mask_cells[icell] == False:
        if store_all_days:
            results_dict = pad_results_dict(results_dict, 0)
            Anthesis_day = np.ones(365)*Anthesis_day
            Maturity_day = np.ones(365)*Maturity_day
            # biomass and yield divided by 100 to go from g/m2 to t/ha for predict (SEMAC) mode
            results = [results_dict['W_vec'] / 100, results_dict['YIELD_vec'] / 100,
                       results_dict['HI_vec'], results_dict['dhdt_vec'],
                       Anthesis_day, Maturity_day,
                       results_dict['MP_vec'] / 100, results_dict['MS_vec'] / 100,
                       results_dict['RUE_vec'], results_dict['Qo_vec'],
                       results_dict['co2_fert_vec'], results_dict['heat_stress_vec'],
                       results_dict['lodging_vec']] #mfpchange 
        else:
            print(f'skipping masked cell... {icell}')
            W = YIELD = HI = Anthesis_day = Maturity_day = np.nan
            results = [W, YIELD, HI, Anthesis_day, Maturity_day, lodging_count]
        #print([len(x) for x in results])
        return np.array(results).T
    else:
        if mode == 'predict':
            if icell % 100 == 0:
                print(f'running cell... {icell}')
        else:
            print(f'running cell... {icell}')
    # Input weather data for specific grid and year
    SRAD = srad_domain[emergence_day:num_days+1, icell].astype(float)
    TMIN = tmin_domain[emergence_day:num_days+1, icell].astype(float)
    TMAX = tmax_domain[emergence_day:num_days+1, icell].astype(float)
    TAS = tas_domain[emergence_day:num_days+1, icell].astype(float)
    VPD = vpd_domain[emergence_day:num_days+1, icell].astype(float)
    TP = tp_domain[emergence_day:num_days+1, icell].astype(float)
    SM = sm_domain[emergence_day:num_days+1, icell].astype(float)
    SRAD_ACCU = np.cumsum(SRAD)
    TACCU = np.cumsum((TMIN + TMAX) / 2)
    Cultivar = np.repeat(1, len(SRAD))

    # mfpchange indicative variables to correlate later with yield

    # Table with all input drivers for ML
    Input_weather_for_grid = pd.DataFrame({
        'Day': np.arange(emergence_day, num_days),
        'SRAD': SRAD,
        'TMIN': TMIN,
        'TMAX': TMAX,
        'VPD': VPD,
        'Cultivar': Cultivar,
        'SRAD_ACCU': SRAD_ACCU,
        'TACCU': TACCU,
        'SM': SM
    })

    if Input_weather_for_grid.isnull().values.any():# or Anthesis_day < 100 or Maturity_day < 120: #mfpchange if spurious values from phen ML
        if store_all_days:
            results_dict = pad_results_dict(results_dict, 0)
            Anthesis_day = np.ones(365)*Anthesis_day
            Maturity_day = np.ones(365)*Maturity_day
            # biomass and yield divided by 100 to go from g/m2 to t/ha for predict (SEMAC) mode
            results = [results_dict['W_vec'] / 100, results_dict['YIELD_vec'] / 100,
                       results_dict['HI_vec'], results_dict['dhdt_vec'],
                       Anthesis_day, Maturity_day,
                       results_dict['MP_vec'] / 100, results_dict['MS_vec'] / 100,
                       results_dict['RUE_vec'], results_dict['Qo_vec'],
                       results_dict['co2_fert_vec'], results_dict['heat_stress_vec'],
                       results_dict['lodging_vec']] #mfpchange 
        else:
            W = YIELD = HI = Anthesis_day = Maturity_day = np.nan
            results = [W, YIELD, HI, Anthesis_day, Maturity_day, lodging_count]
            #gparti_output[icell, :] = results
        #print([len(x) for x in results])
        return np.array(results).T
    else:
        # Initialise variables (used in the first day after emergence)
        if frankenstein:
            biomass_ts = biomass_data_ndviscurve[icell]
            W = biomass_ts[merge_day]*500
            if W <= 0:
                W = 1
            print(f'W INIT = {W}')
        else:
            W = 10 #mfp change was 0, now note that SEMAC breaks down close to 0 so start at 10
        HI = 0
        dhdt = 0
        MP_ratio_lag = 0
        #print(Maturity_day)
        tp_old = 0
        while iday < Maturity_day:
            # print('iday',iday)
            iday += 1

            # Import daily solar radiation
            Qo = Input_weather_for_grid['SRAD'].iloc[iday - 1] / 2
            #Qo = 8
            sm = Input_weather_for_grid['SM'].iloc[iday - 1]
            # Import precip for lodging
            tp = TP[iday - 1]
            
            # Predict RUE with ML or use fixed value
            #ML_table_for_RUE = Input_weather_for_grid[RUE_inputs[:-2]].iloc[iday,:]
            #ML_table_for_RUE['MP_ratio_lag'] = MP_ratio_lag
            #df = pd.DataFrame(ML_table_for_RUE).T
            fco2_F = CO2_fertilization_factor(year, TAS)
            results_dict['co2_fert_vec'].append(fco2_F)
            fheat_F = heat_stress_factor(year, Input_weather_for_grid, iday)
            results_dict['heat_stress_vec'].append(fheat_F)
            #RUE = fco2_F * fheat_F * float(model["RUE"].predict(df))
            #if icell == 1000:
            #    print(RUE)
            RUE = fco2_F * fheat_F * 4.5 # mfpchange for averaged extinction 2.5 # sajchange - manual fix of RUE rather than ML approach
            RUE = 2.5 * (1 - waterlogging_reduction * (sm > 0.45)) # mfp change for emergence nudge

            # Predict harvest index with ML, or simple linear accumulation
            # NOTE currently in observe mode 0.5 HI is hard coded below
            dhdt = 0
            if Anthesis_day == 0:
                HI = 0.5 # simple_mode as forecast_day beyond March 24th/23rd - fixing HI to be 0.5
            elif iday > Anthesis_day:
                #SRAD_ACCU_HI = Input_weather_for_grid['SRAD_ACCU'].iloc[iday] - \
                #            Input_weather_for_grid['SRAD_ACCU'].iloc[Anthesis_day]
                #TACCU_HI = Input_weather_for_grid['TACCU'].iloc[iday] - \
                #            Input_weather_for_grid['TACCU'].iloc[Anthesis_day]
                #ML_table_for_HI = Input_weather_for_grid[dhdt_inputs[:-2]].iloc[iday,:]
                #ML_table_for_HI['HI_lag'] = HI
                #df = pd.DataFrame(ML_table_for_HI).T
                #dhdt = float(model["dhdt"].predict(df))
                #if icell == 1000:
                #    print(dhdt)
                #HI += dhdt
                dhdt = 0.01  # sajchange - Predict harvest index with simple linear increase - sajchange
                HI += dhdt
                if HI > 0.6: # capping HI at sensible value (based on AHDB wheat growers guide potential yield HI value)
                    HI = 0.6
            # sajchanges for ml phen - this alternative HI approach
            
            #else: 
            #    if iday >= Anthesis_day:
            #        dhdt = 0.01
            #        HI += dhdt
            #        if HI > 0.6: # capping HI at sensible value (based on AHDB wheat growers guide potential yield HI value)
            #            HI = 0.6
            results_dict['dhdt_vec'].append(dhdt)
            # sajchanges for ml phen

            # Run GLAM-Parti to estimate variables
            # Use SEMAC to predict MP (Mass of photosynthetic organs)
            if mode == 'predict' or (frankenstein and (iday >= merge_day)):
                #if iday < Anthesis_day:
                #    MP = float(newton(func_test, np.array([400, 1000]), disp=True, args=(HI, RUE, Qo, W))[1])
                MP = float(newton(func_test, np.array([400, 1000]), disp=True, args=(HI, RUE, Qo, W))[1])
                #if np.abs(func_test(MP, HI, RUE, Qo, W)) > 1:
                #    print(icell, iday, func_test(MP, HI, RUE, Qo, W))
                #if newton fails, try again with higher iterations
                if np.isnan(MP):
                    MP = float(newton(func_test, np.array([400, 1000]), maxiter=99e9, disp=True, args=(HI, RUE, Qo, W))[1])
                    try: # sajchange - used this to identify problem grid cells
                        MP = float(newton(func_test, np.array([400, 1000]), maxiter=99e9, disp=True, args=(HI, RUE, Qo, W))[1])
                    except TypeError:
                        print(f'skipping cell... {icell} due to non-convergence of newton')
                        W = YIELD = HI = Anthesis_day = Maturity_day = np.nan
                        if store_all_days:
                            results_dict = pad_results_dict(results_dict, 0)
                            Anthesis_day = np.ones(365)*Anthesis_day
                            Maturity_day = np.ones(365)*Maturity_day
                            # biomass and yield divided by 100 to go from g/m2 to t/ha for predict (SEMAC) mode
                            results = [results_dict['W_vec'] / 100, results_dict['YIELD_vec'] / 100,
                                       results_dict['HI_vec'], results_dict['dhdt_vec'],
                                       Anthesis_day, Maturity_day,
                                       results_dict['MP_vec'] / 100, results_dict['MS_vec'] / 100,
                                       results_dict['RUE_vec'], results_dict['Qo_vec'],
                                       results_dict['co2_fert_vec'], results_dict['heat_stress_vec'],
                                       results_dict['lodging_vec']] #mfpchange 
                        else:
                            W = YIELD = HI = Anthesis_day = Maturity_day = np.nan
                            results = [W, YIELD, HI, Anthesis_day, Maturity_day, lodging_count]
                            #gparti_output[icell, :] = results
                        #print([len(x) for x in results])
                        return np.array(results).T
                #if netwon fails again, raise assert error
                assert ~np.isnan(MP), "MP is nan"

                # Update biomass growth (dW), total above-ground biomass (W), grain yield (YIELD),
                # Mass of Stems (MS), stem:biomass ratio (MS_ratio), photosynthetic mass:biomass ratio (MP_ratio)
                dW = RUE * Qo * ((kfac * SLA * 10 ** (-4) * MP)/(1 + (kfac * SLA * 10 ** (-4) * MP))) #(1 - np.exp(-kfac * SLA * extinction_reduction * 10 ** (-4) * MP))# * 0.85
                W += dW

            elif mode == 'observe':
                #take biomass data from the observations and scurve to finish season
                #MP is still predicted for phenology step in observe mode - this needs to be fixed
                HI = 0.5 #  fixing HI to be 0.5 in observed mode currently
                if biomass_data_ndviscurve is None: # sajchange - actual biomass not dW
                    raise ValueError("Biomass data is required for 'observe' mode")

                biomass_ts = biomass_data_ndviscurve[icell] # note previous code used dw, now this is actual biomass

                if iday >= len(biomass_ts):
                    print(f'skipping cell... {icell} due to insufficient biomass data from ndvi to finish growing season')
                    W = YIELD = HI = Anthesis_day = Maturity_day = np.nan
                    if store_all_days:
                        results_dict = pad_results_dict(results_dict, 0)
                        Anthesis_day = np.ones(365)*Anthesis_day
                        Maturity_day = np.ones(365)*Maturity_day
                        # biomass and yield divided by 100 to go from g/m2 to t/ha for predict (SEMAC) mode
                        results = [results_dict['W_vec'] / 100, results_dict['YIELD_vec'] / 100,
                                   results_dict['HI_vec'], results_dict['dhdt_vec'],
                                   Anthesis_day, Maturity_day,
                                   results_dict['MP_vec'] / 100, results_dict['MS_vec'] / 100,
                                   results_dict['RUE_vec'], results_dict['Qo_vec'],
                                   results_dict['co2_fert_vec'], results_dict['heat_stress_vec'],
                                   results_dict['lodging_vec']] #mfpchange 
                    else:
                        W = YIELD = HI = Anthesis_day = Maturity_day = np.nan
                        results = [W, YIELD, HI, Anthesis_day, Maturity_day, lodging_count]
                        #gparti_output[icell, :] = results
                    #print([len(x) for x in results])
                    return np.array(results).T
                else:
                    #dW = biomass_ts[iday] - biomass_ts[iday - 1]
                    if frankenstein:
                        W = biomass_ts[iday]*50 # sajchange - biomass calc now here and not below
                    else:
                        W = biomass_ts[iday]

            # update and save variables
            if mode == 'predict' or (frankenstein and (iday >= merge_day)):
                MS = h * (MP ** g)
                if W <= 0: # for early season according to ndvi biomass can be 0, or in rare cases negative, so need to avoid inf errors
                    W = 0 
                    MS_ratio = 0 
                    MP_ratio_lag = 0
                else:
                    MS_ratio = MS / W
                    MP_ratio_lag = MP / W
                lodging = (tp > 0.01) * (tp_old > 0.01)
                YIELD = HI * W * (1 - lodging_param * lodging)
                
                results_dict = update_results_dict(results_dict, W, MP, MS, YIELD, HI, RUE, Qo, lodging_param, lodging)
                lodging_count += (1 - lodging_param) * lodging
                tp_old = tp
            elif mode == 'observe':

                if W <= 0: # for early season according to ndvi biomass can be 0, or in rare cases negative, so need to avoid inf errors
                    W = 0 
                YIELD = HI * W
                results_dict = update_results_dict(results_dict, W, W, W, YIELD, HI, 1, Qo, 1, 1)
                lodging_count += 0


            # THIS THE OLD ML PHEN THAT HAS TOO SHORT A TIME BETWEEN ANTHESIS AND MATURITY... REPLACED BY NEW PHEN ML, OR JUST USE SIMPLE MODE AND HI 0.5
            # Predict crop phenology with ML (iphen = 0 (pre-anthesis), iphen = 1 (anthesis-maturity), iphen = 2 (harvest time))
            #ML_table_for_phenology = Input_weather_for_grid[iphen_inputs[:-2]].iloc[iday,:]
            #ML_table_for_phenology['MS_ratio'] = MS_ratio
            #df = pd.DataFrame(ML_table_for_phenology).T
            #'SRAD', 'TMIN', 'TMAX', 'SRAD_ACCU', 'TACCU', 'MS_ratio
            #phenol_day = model["Phenology"].predict(df)[0]
            #if phenol_day == 1 and icounter == 0:
            #    Anthesis_day = iday
            #    icounter = 1
            #elif phenol_day == 2:
            #    Maturity_day = iday

    # Save model output to matrix
    if mode == 'predict' or frankenstein:
        if store_all_days:
            results_dict = pad_results_dict(results_dict, Maturity_day)
            Anthesis_day = np.ones(365)*Anthesis_day
            Maturity_day = np.ones(365)*Maturity_day
            # biomass and yield divided by 100 to go from g/m2 to t/ha for predict (SEMAC) mode
            results = [results_dict['W_vec'] / 100, results_dict['YIELD_vec'] / 100,
                       results_dict['HI_vec'], results_dict['dhdt_vec'],
                       Anthesis_day, Maturity_day,
                       results_dict['MP_vec'] / 100, results_dict['MS_vec'] / 100,
                       results_dict['RUE_vec'], results_dict['Qo_vec'],
                       results_dict['co2_fert_vec'], results_dict['heat_stress_vec'],
                       results_dict['lodging_vec']] #mfpchange 
        else:
            # biomass and yield divided by 100 to go from g/m2 to t/ha for predict (SEMAC) mode
            results = [W / 100, YIELD / 100, HI, Anthesis_day, Maturity_day, lodging_count]
    elif mode == 'observe':
        #mfpchange add in option to store everything
        if store_all_days:
            results_dict = pad_results_dict(results_dict, Maturity_day)
            Anthesis_day = np.ones(365)*Anthesis_day
            Maturity_day = np.ones(365)*Maturity_day
            # biomass and yield divided by 100 to go from g/m2 to t/ha for predict (SEMAC) mode
            results = [results_dict['W_vec'] / 100, results_dict['YIELD_vec'] / 100,
                       results_dict['HI_vec'], results_dict['dhdt_vec'],
                       Anthesis_day, Maturity_day,
                       results_dict['MP_vec'] / 100, results_dict['MS_vec'] / 100,
                       results_dict['RUE_vec'], results_dict['Qo_vec'],
                       results_dict['co2_fert_vec'], results_dict['heat_stress_vec'],
                       results_dict['lodging_vec']] #mfpchange  
        else:
            # biomass and yield divided by 100 to go from g/m2 to t/ha for predict (SEMAC) mode
            results = [W, YIELD, HI, Anthesis_day, Maturity_day, lodging_count]
        # no longer having to go from g/m2 to t/ha as we calibrate after s curve below to t/ha
        #results = [W, YIELD, HI, Anthesis_day, Maturity_day]
    #print([len(x) for x in results])
    return np.array(results).T
        
#def run_GLAM_Parti_model(weather_data, mask_data, model, year, num_days, args):
def run_GLAM_Parti_model(weather_data, mask_data, model, year, num_days, df_phen_leading_year, simple_phen, args): # use this if wanting ML phen
    srad_domain = weather_data['rss'].to_numpy().reshape(num_days,-1)
    tmin_domain = weather_data['tasmin'].to_numpy().reshape(num_days,-1)
    tmax_domain = weather_data['tasmax'].to_numpy().reshape(num_days,-1)
    tas_domain = weather_data['tas'].to_numpy().reshape(num_days,-1)
    vpd_domain = weather_data['vpd'].to_numpy().reshape(num_days,-1)
    tp_domain = weather_data['tp'].to_numpy().reshape(num_days,-1)
    sm_domain = weather_data['tp'].to_numpy().reshape(num_days,-1)

    #get lon lat of each cell, reproj tas needed
    weather_data_reproj = weather_data#.tas.rio.write_crs('EPSG:27700').rio.reproject('EPSG:4326')
    # weather input dependent code for lat and lon read in - sajchange
    weather_inputs_path = args.weather_inputs_path
    if weather_inputs_path == "/nfs/a322/earsj/input_data/wth_data/era5_data/ERA5/UK_HiFi_data/" or weather_inputs_path == "./input_data/era5_v3/" or weather_inputs_path == "./input_data/era5_v3/uk_data/":
        lon = weather_data_reproj.coords['longitude'].data
        lat = weather_data_reproj.coords['latitude'].data
        #meshgrid
        lon, lat = np.meshgrid(lon, lat)
        # don't need to reproj in for ERA5
        lon_reproj = lon
        lat_reproj = lat
        #flatten to 1d
        lon_reproj = lon_reproj.flatten()
        lat_reproj = lat_reproj.flatten()
    elif weather_inputs_path == "input_data/evaluation_data/":
        lon = weather_data_reproj.coords['projection_x_coordinate'].data
        lat = weather_data_reproj.coords['projection_y_coordinate'].data
        lon, lat = np.meshgrid(lon, lat)
        #reproj lon lat to 4326
        proj = pyproj.Transformer.from_proj(
            pyproj.Proj('EPSG:27700'), # source coordinate system
            pyproj.Proj('EPSG:4326')) # destination coordinate system
        lon_reproj, lat_reproj = proj.transform(lon, lat)
        #flatten to 1d
        lon_reproj = lon_reproj.flatten()
        lat_reproj = lat_reproj.flatten()
    else:
        raise SystemExit("Please specify valid input weather data path")

    if mask_data is not None:
        mask_np = mask_data.band_data.to_numpy()
        mask_cells = mask_np.reshape(-1)
    else:
        mask_cells = srad_domain.shape[-1] * [True]
    
    if args.mode == "observe":
        print("Running GLAM-Parti model in 'observe' mode, preloading biomass data...")
        ndvi_path = f'./ndvi_download_era5grid/{year}' # era5 grid ndvi data saved here currently
        #ndvi_path = f'./ndvi_download_empty/{year}' # sajchange for ceh - this empty so prompts download of ndvi to kick in if selected that arg
        #ndvi_path = f'/nfs/a101/earsj/input_data/ndvi_data/hifi_uk/ndvi_download_era5grid/{year}' # sajchange - this now with era5 input data, as well as previous ukcp grid data - was just in github folder before
        #ndvi_path = f'/nfs/a101/earsj/input_data/ndvi_data/hifi_uk/ceh_mask_ndvi/{year}' # ceh crop mask ndvi data
        if not os.path.exists(ndvi_path):
            print(f'Cannot find ndvi data for {year}, please download first')
            if not args.download_ndvi:
                raise SystemExit("Please download NDVI data first")
    
        if args.download_ndvi:
            os.makedirs(os.path.dirname(ndvi_path), exist_ok=True)
            for cell_num, (lon, lat) in tqdm(enumerate(zip(lon_reproj, lat_reproj)), total=len(lon_reproj)):
                if mask_cells[cell_num] == True:
                    ndvi_file_path = os.path.join(ndvi_path, f'ww_{year}_{lon:.2f}_{lat:.2f}_s2.csv')
                    if not os.path.exists(ndvi_file_path):
                        biomass_utils.download_ndvi(year, lon, lat, args, filepath=ndvi_file_path, crop_type='ww', N=10)  # sajchange - added args
            raise SystemExit("Downloaded NDVI, please rerun the script after retrieving data from GDrive\nhttps://code.earthengine.google.com/tasks")
        
            # Load the historical Lmax map for the specific forecast year - used for s curve parameterisation (created in GPML_output_check.R using the L_max values saved from the model with all growing season data)
        # 1. Load historical daily baseline
        df_daily_hist = pd.read_csv(f'historical_daily_avg_for_{year}.csv')

        # 2. Load historical Lmax averages (the final yield baseline)
        df_lmax_hist = pd.read_csv(f'historical_lmax_for_predicting_{year}.csv')

        # 3. Create a fast lookup dictionary {(lat, lon): [array_of_213_days]}
        # round to 2 decimal places to ensure the keys match
        daily_lookup = {
            (round(r[0], 2), round(r[1], 2)): np.array(r[2:]) 
            for r in df_daily_hist.itertuples(index=False)
        }

        lmax_lookup = {
            (round(r.lat, 2), round(r.lon, 2)): r.avg_lmax 
            for r in df_lmax_hist.itertuples(index=False)
        }

        biomass_data_ndviscurve = [] # biomass data from ndvi-scurve
        lat_data = [] 
        lon_data = []
        #peak_saves = []
        #lmax_saves = []
        #sndvi_data = []
        matty_days = [] # maturity days as specified by ML or config file depending on lead time
        anth_days = [] # anthesis days as specified by ML or config file depending on lead time
        for cell_num, (lon, lat) in tqdm(enumerate(zip(lon_reproj, lat_reproj)), total=len(lon_reproj)):
            if mask_cells[cell_num] == True:
            # sajchanges for ml phen - read in maturity and anthesis dates for this cell and save to output variable
                if simple_phen == 1:
                    matty_day = maturity_day
                    anth_day = 0
                elif simple_phen == 0:
                    df_phen_leading_year_gridcell = df_phen_leading_year.query(f'lat == {lat} and lon == {lon}')
                    if df_phen_leading_year_gridcell.empty:
                        print('no ML dates')
                        matty_day = maturity_day
                        anth_day = 0
                    else:
                        matty_day = np.round(df_phen_leading_year_gridcell.maturity_day_pred) - emerg_day - 62 # converts to days after emergence (-62 as ML counts days from August 1st) mfpchange maturity_day_predicted in old table
                        anth_day = np.round(df_phen_leading_year_gridcell.anthesis_day_pred) - emerg_day - 62 + 5 # converts to days after emergence (-62 as ML counts days from August 1st). Adding 5 to go from inflor to anthesis mfpchange anthesis_day_predicted in old table
                        matty_day = matty_day.iloc[0]
                        anth_day = anth_day.iloc[0]
                        #if icell == 1000:
                        #print(anth_day, matty_day)
                matty_days.append(matty_day)
                anth_days.append(anth_day)
                #mfpchange added in later so that length of anthesis day vector correct
                ndvi_file_path = os.path.join(ndvi_path, f'ww_{year}_{lon:.2f}_{lat:.2f}_s2.csv')

                if not os.path.exists(ndvi_file_path):
                    print(f"Cannot find ndvi data for grid cell, {ndvi_file_path}")
                    print("Skipping cell for now, please ensure data is downloaded")
                    mask_cells[cell_num] = False
                    biomass_data_ndviscurve.append([])
                    lat_data.append(np.nan)
                    lon_data.append(np.nan)
                    #peak_saves.append(np.nan)
                    #lmax_saves.append(np.nan)
                    #sndvi_data.append([])
                    continue
                    
                df_ndvi = pd.read_csv(ndvi_file_path)
                print(ndvi_file_path)
                #print(f"cell_num {cell_num}")
                #print(f"lat {lat}")
                #print(f"lon {lon}")
                #print(f"matty_day {matty_day}")
                #print(f"anth_day {anth_day}")
                sndvi, sndvi_dt = biomass_utils.get_biomass(df_ndvi, year, False)
                # Check for NaNs in NDVI time series and skip cell if so - SAJchange
                has_nan_sndvi = any(np.isnan(x) for x in sndvi if isinstance(x, (int, float)))
                if has_nan_sndvi:
                    print(f"Interpolated NDVI has nans for grid cell {cell_num}, skipping grid cell")
                    mask_cells[cell_num] = False
                    biomass_data_ndviscurve.append([])
                    lat_data.append(np.nan)
                    lon_data.append(np.nan)
                    #peak_saves.append(np.nan)
                    #lmax_saves.append(np.nan)
                    #sndvi_data.append([])
                    continue
 
                start_sndvi_date = pd.to_datetime(f"{year-1}-10-01") # sajchange - changed to be oct. 1st, and not nov 1st
                #if biomass data starts after start_sndvi_date, backfill sndvi
                if start_sndvi_date < sndvi_dt[0]:
                    diff_days = (sndvi_dt[0] - start_sndvi_date).days
                    backfill = np.repeat(sndvi[0], diff_days)
                    sndvi = np.concatenate([backfill, sndvi])
                    start_sndvi = 0
                else:   
                    start_sndvi = np.where(sndvi_dt.where(pd.to_datetime(sndvi_dt) == start_sndvi_date).notna())[0][0]

                cal_biomass = sndvi[start_sndvi:] # cumulative sndvi as calculated in biomass_utils.py
                biomass_ts_forscurve = cal_biomass
                biomass_ts_forscurve = biomass_ts_forscurve[emerg_day:] # use sndvi after emergence day

                # define days used to create s curve
                last_ndvi_day = forecast_day # forecast_day is the first index where biomass is from s curve, rather than from ndvi... e.g. if 100, then day of year 101, index 100 (iday 100)
                biomass_ts_ndvi = biomass_ts_forscurve[:last_ndvi_day] # biomass_ts cut off at certain day - up to and including last_ndvi_day
                ndvi_days = np.arange(1, len(biomass_ts_ndvi) + 1) # days of year associated with the ndvi-based biomass time series
                season_days = np.arange(1, maturity_day + 1) # the full season length wanted

                # check if any biomass data has nans and skip if so - would cause problems with s curve parameterisation
                has_nan_biomass = any(np.isnan(x) for x in biomass_ts_forscurve if isinstance(x, (int, float)))
                if has_nan_biomass:
                    print(f"Biomass data has nans for grid cell {cell_num}, skipping grid cell")
                    mask_cells[cell_num] = False
                    biomass_data_ndviscurve.append([])
                    lat_data.append(np.nan)
                    lon_data.append(np.nan)
                    #peak_saves.append(np.nan)
                    #lmax_saves.append(np.nan)
                    #sndvi_data.append([])
                    continue
            
                #### define asymtote (L upper bound) for s curve for this grid cell using historical sNDVI data
                coord_key = (round(lat, 2), round(lon, 2))
                current_ndvi = biomass_ts_ndvi[-1] # Grab the very last observed sNDVI value before the cutoff

                if coord_key in daily_lookup and coord_key in lmax_lookup:
    
                    # Get the 213-day historical array
                    hist_series = daily_lookup[coord_key]
    
                    # Get the value for the specific day (X0 is index 0)
                    # Use forecast_day - 1 to align with 0-indexing
                    hist_val_today = hist_series[forecast_day - 1]
    
                    # Get the historical final yield baseline
                    h_lmax = lmax_lookup[coord_key]
    
                    # CALCULATE THE DYNAMIC L
                    # compare current performance to historical performance on this day
                    if hist_val_today > 0.01: # Avoid division by zero
                        performance_ratio = current_ndvi / hist_val_today
        
                        # Apply the ratio to the final Lmax baseline
                        dynamic_L = h_lmax * performance_ratio
                        #dynamic_L_upperroom = dynamic_L * 1.5
                    else:
                        dynamic_L = h_lmax # Fallback to mean if no early data
                        #dynamic_L_upperroom = dynamic_L * 1.5
                    #print(f"Dynamic L calculated: {dynamic_L:.4f}")
    
                else:
                    dynamic_L = 1000 # if no data then set this to a default upper value
                    #print("Coordinates not found in baseline files.")

                if dynamic_L < 0: # if it's gone negative then set to 0 to avoid s curve error
                    dynamic_L = 0
                
                #L_max = dynamic_L_upperroom
                L_max = dynamic_L + 1e-6
                L_min = 0
                #print(f"L_max {L_max}")

                # other parameters: x0 (inflection point) and k (growth rate)
                x0_min = 140 # 110 min(ndvi_days) sajtest
                x0_max = 170 # 170max(ndvi_days) sajtest
                k_min = 0.08 #0.02 0.001 sajtest 
                k_max = 0.2 #0.08, 10.0 sajtest

                # set mandatory initial parameter guess - params are in order of L, x0, k
                p0_L  = dynamic_L #np.clip(L_max + 1e-6, L_min, L_max + 2e-6)
                p0_x0 = 160 #np.clip(160, x0_min + 1, x0_max - 1)
                p0_k  = 0.1 #p0_k  = np.clip(1.0, k_min + 1, k_max - 1)
                p0 = [p0_L, p0_x0, p0_k]

                # obtain optimal parameters (popt) - try more iterations if no param convergence, and then raise error if still not converging
                try:
                    popt, pcov = curve_fit(sigmoid, ndvi_days, biomass_ts_ndvi, p0, maxfev=10000, method='trf', bounds=([L_min, x0_min, k_min], [L_max, x0_max, k_max]))
                    #popt, pcov = curve_fit(sigmoid, ndvi_days, biomass_ts_ndvi, p0, method = 'lm', maxfev = 10000)
                except RuntimeError:
                    try: # if 10k iterations not enough, try 100k. If still insufficient then raise error
                        popt, pcov = curve_fit(sigmoid, ndvi_days, biomass_ts_ndvi, p0, maxfev=100000, method='trf', bounds=([L_min, x0_min, k_min], [L_max, x0_max, k_max]))
                        #popt, pcov = curve_fit(sigmoid, ndvi_days, biomass_ts_ndvi, p0, method = 'lm', maxfev = 100000)
                    except RuntimeError:
                        try: # if 100k iterations not enough, try 1M. If still insufficient then raise error
                            popt, pcov = curve_fit(sigmoid, ndvi_days, biomass_ts_ndvi, p0, maxfev=1000000, method='trf', bounds=([L_min, x0_min, k_min], [L_max, x0_max, k_max]))
                            #popt, pcov = curve_fit(sigmoid, ndvi_days, biomass_ts_ndvi, p0, method = 'lm', maxfev = 1000000)
                        except RuntimeError:
                            try: # if 1M iterations not enough, try 10M. If still insufficient then raise error
                                popt, pcov = curve_fit(sigmoid, ndvi_days, biomass_ts_ndvi, p0, maxfev=10000000, method='trf', bounds=([L_min, x0_min, k_min], [L_max, x0_max, k_max]))
                                #popt, pcov = curve_fit(sigmoid, ndvi_days, biomass_ts_ndvi, p0, method = 'lm', maxfev = 10000000)
                            except RuntimeError:
                                print(f"RuntimeError for grid cell {cell_num}")
                                raise RuntimeError("RuntimeError - s curve parameters are not converging")

                # obtain biomass values for the whole season based on s curve
                biomass_s_curve = sigmoid(season_days, popt[0], popt[1], popt[2])
                # Check if there is not enough ndvi-biomass data for up until forecast day, and skip cell if not - SAJchange
                if len(biomass_ts_ndvi) < forecast_day:
                    print(f"Not enough biomass from NDVI to cover forecast_day for grid cell {cell_num}, skipping grid cell")
                    mask_cells[cell_num] = False
                    biomass_data_ndviscurve.append([])
                    lat_data.append(np.nan)
                    lon_data.append(np.nan)
                    #peak_saves.append(np.nan)
                    #lmax_saves.append(np.nan)
                    #sndvi_data.append([])
                    continue


                biomass_fin = np.array(biomass_s_curve) # raw outputs from s curve - use to calibrate above relationship 
                #biomass_fin = (biomass_fin**0.6) * 1.6908 # sajtest trying this - here is where we match mean biomass to match observations. 
                biomass_fin = (biomass_fin**0.7) * 1.0581
                #jan_zero = biomass_fin[0] # the calibrated target biomass
                #peak_saves.append(jan_zero)
                biomass_data_ndviscurve.append(biomass_fin)
                lat_data.append(lat)
                lon_data.append(lon)
                #lmax_saves.append(L_max)
                #sndvi_data.append(biomass_ts_ndvi_dat)

            else:
                biomass_data_ndviscurve.append([])
                lat_data.append(np.nan)
                lon_data.append(np.nan)
                #peak_saves.append(np.nan)
                #lmax_saves.append(np.nan)
                #sndvi_data.append([])
    else:
        biomass_data_ndviscurve = None
        lat_data = None
        lon_data = None
        #peak_saves = None
        #lmax_saves = None
        #sndvi_data = None

        # sajchanges for ML phen
        matty_days = [] # maturity days as specified by ML or config file depending on lead time
        anth_days = [] # anthesis days as specified by ML or config file depending on lead time
        lat_data = []
        lon_data = []
        for cell_num, (lon, lat) in tqdm(enumerate(zip(lon_reproj, lat_reproj)), total=len(lon_reproj)):
            if mask_cells[cell_num] == True:
            
                # read in maturity and anthesis dates for this cell and save to output variable
                if simple_phen == 1:
                    matty_day = maturity_day
                    anth_day = 0
                elif simple_phen == 0:
                    df_phen_leading_year_gridcell = df_phen_leading_year.query(f'lat == {lat} and lon == {lon}')
                    print(df_phen_leading_year_gridcell.empty)
                    if df_phen_leading_year_gridcell.empty:
                        matty_day = maturity_day
                        anth_day = 0
                    else:
                        matty_day = np.round(df_phen_leading_year_gridcell.maturity_day_pred) - emerg_day - 62 # converts to days after emergence (-62 as ML counts days from August 1st) mfpchange maturity_day_predicted in old table
                        anth_day = np.round(df_phen_leading_year_gridcell.anthesis_day_pred) - emerg_day - 62 + 5 # converts to days after emerge (-62 as ML counts days from August 1st). Adding 5 to go from inflor to anthesis mfpchange anthesis_day_predicted in old table
                        matty_day = matty_day.iloc[0]
                        anth_day = anth_day.iloc[0]
                if anth_day < 0:
                    print(anth_day, matty_day, df_phen_leading_year_gridcell, lat, lon)
                matty_days.append(matty_day)
                anth_days.append(anth_day)
                #print(f"cell_num {cell_num}")
                #print(f"lat {lat}")
                #print(f"lon {lon}")
                #print(f"matty_day {matty_day}")
                #print(f"anth_day {anth_day}")

    # sajchange - optional writing of biomass data, sndvi data etc to files
    #print("lat_data type:", type(lat_data))
    #print("lat_data:", lat_data)
    df_biomass_data_ndviscurve = pd.DataFrame(biomass_data_ndviscurve)
    df_biomass_data_ndviscurve.to_csv(f'./results/biomass_data_ndviscurve/biomassndviscurve_{forecast_day}_{year}.csv', index=False)
    df_lat = pd.DataFrame(lat_data)
    df_lat.to_csv(f'./results/biomass_data_ndviscurve/latdata_{forecast_day}_{year}.csv', index=False)
    df_lon = pd.DataFrame(lon_data)
    df_lon.to_csv(f'./results/biomass_data_ndviscurve/londata_{forecast_day}_{year}.csv', index=False)
    #df_peak_saves = pd.DataFrame(peak_saves)
    #df_peak_saves.to_csv(f'./results/biomass_data_ndviscurve/peakjan_{forecast_day}_{year}.csv', index=False)
    #df_lmax_saves = pd.DataFrame(lmax_saves)
    #df_lmax_saves.to_csv(f'./results/biomass_data_ndviscurve/lmax_{forecast_day}_{year}.csv', index=False)
    #df_sndvi_data_saves = pd.DataFrame(sndvi_data)
    #df_sndvi_data_saves.to_csv(f'./results/biomass_data_ndviscurve/sndvi_data_{forecast_day}_{year}.csv', index=False)

    domain_shape = weather_data['rss'].shape
    cell_num = srad_domain.shape[-1]
    cell_num_mask = np.sum(mask_cells)
    assert cell_num > 0, "No cells found in domain"
    if store_all_days:
        gparti_output = np.empty((cell_num, num_days, 9)) #MP edit, was 5
    else:
        gparti_output = np.empty((cell_num, 5))

    now = time.time()
    print(matty_days, anth_days)
    if args.multiprocessing:
        print('multiprocessing')
        from multiprocessing import Pool
        print(f"Using multiprocessing to run GLAM-Parti model over {cell_num} cells for the year {year} (multiprocessing) \n({cell_num_mask}/{cell_num} cells are not masked)")
        with Pool(processes=64) as pool:
            results = list(tqdm(pool.starmap(run_GLAM_Parti_model_cell, [(icell, year, model, mask_cells, srad_domain, tmin_domain, tmax_domain, tas_domain, vpd_domain, tp_domain, sm_domain, num_days, args.mode, matty_days, anth_days, biomass_data_ndviscurve, 0) for icell in range(0, cell_num)]), total=cell_num)) #mfpchange added in matty days and anth days to get ml version
            #print([len(x) for x in results])
            gparti_output = np.array(results)
    else:
        print(f"Running GLAM-Parti model over {cell_num} cells for the year {year} (no multiprocessing) \n({cell_num_mask}/{cell_num} cells are not masked)")
        for icell in tqdm(range(0, cell_num)):
            results = run_GLAM_Parti_model_cell(icell, year, model, mask_cells, srad_domain, tmin_domain, tmax_domain, tas_domain, vpd_domain, tp_domain, sm_domain, num_days, args.mode, matty_days, anth_days, biomass_data_ndviscurve, 0)#mfpchange added in matty days and anth days to get ml version, lodging_param = 0.1
            gparti_output[icell, :] = np.array(results).T
    print(np.array(results).shape)
    #print(gparti_output)
    print(gparti_output.shape)
    print(f"Finished running GLAM-Parti model in {(time.time() - now)/60} minutes")

    # Save GLAM-Parti output as csv - sajchange for ERA5 data
    if weather_inputs_path == "/nfs/a101/earsj/input_data/wth_data/ERA5/UK_HiFi_data/" or weather_inputs_path == "/nfs/a101/earsj/input_data/wth_data/ERA5/uk_data/" or weather_inputs_path == "./input_data/era5_v3/" or weather_inputs_path == "./input_data/era5_v3/uk_data/":
        if store_all_days:
            data = {
                'biomass': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 0].reshape(domain_shape[1], domain_shape[2], 365)),
                'yield': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 1].reshape(domain_shape[1], domain_shape[2], 365)),
                'hi': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 2].reshape(domain_shape[1], domain_shape[2], 365)),
                'dhdt': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 3].reshape(domain_shape[1], domain_shape[2], 365)),
                'anthesis': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 4].reshape(domain_shape[1], domain_shape[2], 365)),
                'maturity': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 5].reshape(domain_shape[1], domain_shape[2], 365)),
                'MP': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 6].reshape(domain_shape[1], domain_shape[2], 365)),
                'MS': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 7].reshape(domain_shape[1], domain_shape[2], 365)),
                'RUE': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 8].reshape(domain_shape[1], domain_shape[2], 365)),
                'Qo': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 9].reshape(domain_shape[1], domain_shape[2], 365)),
                'co2_fert': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 10].reshape(domain_shape[1], domain_shape[2], 365)),
                'heat_stress': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 11].reshape(domain_shape[1], domain_shape[2], 365)),
                'lodging': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 12].reshape(domain_shape[1], domain_shape[2], 365)),
            }
        else:
            data = {
                'biomass': (('latitude', 'longitude'), gparti_output[...,0].reshape(domain_shape[1], domain_shape[2])),
                'yield': (('latitude', 'longitude'), gparti_output[...,1].reshape(domain_shape[1], domain_shape[2])),
                'hi': (('latitude', 'longitude'), gparti_output[...,2].reshape(domain_shape[1], domain_shape[2])),
                'anthesis': (('latitude', 'longitude'), gparti_output[...,3].reshape(domain_shape[1], domain_shape[2])),
                'maturity': (('latitude', 'longitude'), gparti_output[...,4].reshape(domain_shape[1], domain_shape[2])),
                'lodging': (('latitude', 'longitude'), gparti_output[...,5].reshape(domain_shape[1], domain_shape[2])),
            }
    elif weather_inputs_path == "input_data/evaluation_data/":
        if store_all_days:
            data = {
                'biomass': (('latitude', 'longitude', 'DOS'), gparti_output[..., 0, :].reshape(domain_shape[1], domain_shape[2], 365)),
                'yield': (('latitude', 'longitude', 'DOS'), gparti_output[..., 1, :].reshape(domain_shape[1], domain_shape[2], 365)),
                'hi': (('latitude', 'longitude', 'DOS'), gparti_output[..., 2, :].reshape(domain_shape[1], domain_shape[2], 365)),
                'dhdt': (('latitude', 'longitude', 'DOS'), gparti_output[..., 3, :].reshape(domain_shape[1], domain_shape[2], 365)),
                'anthesis': (('latitude', 'longitude', 'DOS'), gparti_output[..., 4, :].reshape(domain_shape[1], domain_shape[2], 365)),
                'maturity': (('latitude', 'longitude', 'DOS'), gparti_output[..., 5, :].reshape(domain_shape[1], domain_shape[2], 365)),
                'MP': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 6].reshape(domain_shape[1], domain_shape[2], 365)),
                'MS': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 7].reshape(domain_shape[1], domain_shape[2], 365)),
                'RUE': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 8].reshape(domain_shape[1], domain_shape[2], 365)),
                'Qo': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 9].reshape(domain_shape[1], domain_shape[2], 365)),
                'co2_fert': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 10].reshape(domain_shape[1], domain_shape[2], 365)),
                'heat_stress': (('latitude', 'longitude', 'DOS'), gparti_output[..., :, 11].reshape(domain_shape[1], domain_shape[2], 365))
            }
        else:
            data = {
                'biomass': (('latitude', 'longitude'), gparti_output[...,0].reshape(domain_shape[2], domain_shape[3])),
                'yield': (('latitude', 'longitude'), gparti_output[...,1].reshape(domain_shape[2], domain_shape[3])),
                'hi': (('latitude', 'longitude'), gparti_output[...,2].reshape(domain_shape[2], domain_shape[3])),
                'anthesis': (('latitude', 'longitude'), gparti_output[...,3].reshape(domain_shape[2], domain_shape[3])),
                'maturity': (('latitude', 'longitude'), gparti_output[...,4].reshape(domain_shape[2], domain_shape[3])),
            }
    else:
        raise SystemExit("Please specify valid input weather data path")
    #print(data)

    df = pd.DataFrame(data)
    df.to_csv(f'./results/MP_Model_run_UK_{year}.csv', index=False)

    # weather input differences for lat and long definition - sajchange
    if weather_inputs_path == "/nfs/a101/earsj/input_data/wth_data/ERA5/UK_HiFi_data/" or weather_inputs_path == "/nfs/a101/earsj/input_data/wth_data/ERA5/uk_data/" or weather_inputs_path == "./input_data/era5_v3/" or weather_inputs_path == "./input_data/era5_v3/uk_data/":
        latitude = weather_data.coords['latitude'].data
        longitude = weather_data.coords['longitude'].data
    elif weather_inputs_path == "input_data/evaluation_data/":
        latitude = weather_data.coords['projection_y_coordinate'].data
        longitude = weather_data.coords['projection_x_coordinate'].data
    else:
        raise SystemExit("Please specify valid input weather data path")
    if store_all_days:
        gparti_output_ds = xr.Dataset(
            data,
            coords={'latitude': latitude, 'longitude': longitude, 'DOS': range(365)}
        )
    else:
        gparti_output_ds = xr.Dataset(
            data,
            coords={'latitude': latitude, 'longitude': longitude}
        )
    print(gparti_output_ds)
    nc_save_path = f"./results/TESTS/model_run_UK_{year}.nc"
    #if os.path.exists(nc_save_path): # removed this as caused inputOutput error when running bash wrapper
    #    resp = input("WARNING: overwriting existing file. Continue? Y/n ")
    #    if resp.lower() != "y":
    #        pass
    #    else:
    #        os.remove(nc_save_path)
    #        print(f'Saved run to {nc_save_path}')
    #        gparti_output_ds.to_netcdf(nc_save_path)
    #else:
    #    print(f'Saved run to {nc_save_path}')
    #    gparti_output_ds.to_netcdf(nc_save_path)
    print(f'Saved run to {nc_save_path}')
    gparti_output_ds.to_netcdf(nc_save_path)

    #gparti_output_ds = gparti_output_ds.rio.write_crs('EPSG:27700')
    #gparti_output_ds.rio.to_raster(f'./results/MP_model_run_UK_{year}.tif')
