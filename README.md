# U.S. PM2.5 Air Quality Analysis

This Python project studies how daily fine particulate matter (PM2.5) varies over time and across U.S. monitoring locations, and explores short-term forecasts from historical PM2.5 observations.

## Data

The source is EPA AirData / Air Quality System (AQS), using daily PM2.5 observations from 2021–2024. Raw EPA archives are under `data/raw/`; cleaned data and sample forecast predictions are under `data/processed/`.

Download source: [EPA AirData files](https://aqs.epa.gov/aqsweb/airdata/download_files.html).

## Current analysis scope

The current pipeline uses daily PM2.5 observations, calendar and location features, and recent site-level readings to compare a station/season baseline, Ridge regression, and Random Forest.

## Working in this folder

The intended environment is Python 3.x with Jupyter notebooks or Google Colab. We also used pandas, NumPy, Matplotlib, Seaborn, Plotly, GeoPandas, scikit-learn, XGBoost, and statsmodels.

## Run the current pipeline

On Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\run_analysis.py
```

On Linux, macOS, or WSL, run the same pipeline from Bash with:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_analysis.py
```
