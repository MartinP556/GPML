import pandas as pd
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error

# Script to fit s-curves to observed biomass and yield values during the training period

def fit_s_curves(Training_treat_f, Within_season_crop_data, End_of_season_crop_data):
    # For every experiment, the goal is to find the day of maximum crop growth (tm_opt) based on the s-curve and the observed data
    tm_opt_table = pd.DataFrame()
    biom_yield_opt_list = {}
    best_time_series_variable_dict = {}

    for iscurv in range(len(Training_treat_f)):
        itreat_scurv = Training_treat_f.iloc[iscurv]

        # Measurements for a specific treatment
        Within_season_crop_data_treatment = Within_season_crop_data[Within_season_crop_data['Treatment_number'] == itreat_scurv]
        End_of_season_crop_data_treatment = End_of_season_crop_data[End_of_season_crop_data['Treatment_number'] == itreat_scurv]

        # For biomass and yield s_curves
        variables_for_s_curve = ['biom', 'yield']
        for ivar in variables_for_s_curve:
            variable = f'max_{ivar}'
            variable_max = End_of_season_crop_data_treatment[variable].values[0] #mfp change needed the [0]
            te_treatment = (
                End_of_season_crop_data_treatment['Emer_Matur_days'].values[0]
                if ivar == 'biom'
                else End_of_season_crop_data_treatment['Emer_Matur_days'].values[0] - End_of_season_crop_data_treatment['Emer_Anth_days'].values[0]
            )
            t_var = np.arange(1, te_treatment + 1)

            # Iterate to find optimal tm for biomass and yield
            # Start with very high RMSE
            RMSE_opt_var = 1e6
            for istep_scurv in np.arange(0.05, 1.0, 0.05):

                # Biomass and yield time series with s-curve
                tm_var = istep_scurv * te_treatment
                time_series_variable = (
                    variable_max
                    * (1 + (te_treatment - t_var) / (te_treatment - tm_var))
                    * (t_var / te_treatment) ** (te_treatment / (te_treatment - tm_var))
                )

                # Make biomass table with time series values and days after emergence
                if ivar == 'yield':
                    time_series_variable = np.concatenate([np.zeros(End_of_season_crop_data_treatment['Emer_Anth_days'].values), time_series_variable])
                var_table = pd.DataFrame({'DAE': np.arange(1, End_of_season_crop_data_treatment['Emer_Matur_days'].values + 1), 'Variable_fitted': time_series_variable})

                # Merge tables of observed and fitted biomass
                Obs_fitted_var_table = pd.merge(Within_season_crop_data_treatment, var_table, on='DAE')

                # Find RMSE between biomass and yield observations and simulations
                obs_var = Obs_fitted_var_table[f'{ivar}_season']

                # The ISGHE experiments did not include within-season grain mass measurements,
                # and we use the biomass tm_opt for the yield s-curve too.
                if ivar == 'yield' and np.sum(~np.isnan(Within_season_crop_data_treatment['yield_season'])) <= 1:
                    tm_opt_yield = tm_opt_var
                    tm_var = tm_opt_yield * te_treatment
                    yield_opt = np.concatenate([np.zeros(End_of_season_crop_data_treatment['Emer_Anth_days'].values), variable_max * (1 + (te_treatment - t_var) / (te_treatment - tm_var)) * (t_var / te_treatment) ** (te_treatment / (te_treatment - tm_var))])

                else:
                    yield_opt = np.concatenate([np.zeros(End_of_season_crop_data_treatment['Emer_Anth_days'].values), variable_max * (1 + (te_treatment - t_var) / (te_treatment - tm_var)) * (t_var / te_treatment) ** (te_treatment / (te_treatment - tm_var))])
                    RMSE_istep_var = np.sqrt(mean_squared_error(Obs_fitted_var_table['Variable_fitted'], obs_var.fillna(0)))
                    # print(RMSE_istep_var)

                    # If RMSE lower than previous, replace optimal tm with new value
                    if RMSE_istep_var < RMSE_opt_var:
                        RMSE_opt_var = RMSE_istep_var
                        tm_opt_var = istep_scurv
                        best_time_series_variable = f'{ivar}_opt'
                        best_time_series_variable_dict[best_time_series_variable] = time_series_variable

            tm_opt_table = pd.concat([tm_opt_table, pd.DataFrame({'tm_opt_var': [tm_opt_var], 'RMSE_opt_var': [RMSE_opt_var], 'ivar': [ivar], 'itreat_scurv': [itreat_scurv]})], ignore_index=True)

        # Make a list with optimal biomass and yield time series
        treat_name = f'treat{itreat_scurv}'
        biom_yield_opt = [best_time_series_variable_dict['biom_opt'], yield_opt]
        biom_yield_opt_list[treat_name] = biom_yield_opt

    return biom_yield_opt_list, tm_opt_table
