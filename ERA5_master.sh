#!/bin/bash
# Performs ERA5 processing
#cd /nfs/see-fs-01_users/earsj/github/HiFi-Glam-Parti-ML-main/GLAM-Parti-ML-gridded-Sam-Python

module load jaspy
#source /apps/jasmin/jaspy/miniforge_envs/jaspy3.12/mf3-25.3.0-3/etc/profile.d/conda.sh
#conda activate glam_parti_hifi
python ERA_download_temp_process.py | tee err_ERA5_2015_17.txt
# any errors will be redirected to the files. If the file already exists, it gets overwritten
#python ERA5_interpolate.py 2>&1 | tee err_era_interp.txt
#python ERA5_UK_crop.py 2>&1 | tee err_ukcrop.txt
#python ERA5_download_save_multiprocess.py 2>&1 | tee err_era_download_min.txt
#python ERA5_download_save_multiprocess.py 2>&1 | tee err_era_download_max.txt
#python ERA_download_temp_process.py 2>&1 | tee err_era_download_temp.txt
#python ERA_download_temp_process.py 2>&1 | tee err_era_download_temp2.txt
#python ERA5_download_save_multiprocess_quarters.py 2>&1 | tee err_era_download_min.txt
#python ERA5_download_save_multiprocess_monthly.py 2>&1 | tee err_era_download_a.txt
#python ERA5_download_save_multiprocess_monthly.py 2>&1 | tee err_era_download_b.txt
#python ERA5_download_save_multiprocess_monthly.py 2>&1 | tee err_era_download_c.txt
#python ERA5_download_save.py 2>&1 | tee err_era_download2.txt
#python merge_monthly_era5.py 2>&1 | tee err_era_download2.txt
#python merge_quarterly_era5.py 2>&1 | tee err_era_download3.txt

