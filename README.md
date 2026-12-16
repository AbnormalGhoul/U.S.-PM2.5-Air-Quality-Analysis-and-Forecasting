# U.S. PM2.5 Air Quality Analysis

This Python project studies how daily fine particulate matter (PM2.5) varies over time and across U.S. monitoring locations, and explores short-term forecasts from historical PM2.5 observations. The project proposal is in [`docs/CPTS475 Project Proposal.md`](docs/CPTS475%20Project%20Proposal.md).

See the [project plan and progress](docs/PLAN.md) for completed work, current results, and remaining tasks.

## Data

The source is EPA AirData / Air Quality System (AQS), using daily PM2.5 observations from 2021–2024. Raw EPA archives are under `data/raw/`; cleaned data and sample forecast predictions are under `data/processed/`.

Download source: [EPA AirData files](https://aqs.epa.gov/aqsweb/airdata/download_files.html).

## Current analysis scope

The current pipeline uses daily PM2.5 observations, calendar and location features, and recent site-level readings to compare a station/season baseline, Ridge regression, and Random Forest. Data-quality and evaluation limitations, along with the next analysis steps, are tracked in [`docs/PLAN.md`](docs/PLAN.md).

## Working in this folder

The intended environment is Python 3.x with Jupyter notebooks or Google Colab. The proposal names pandas, NumPy, Matplotlib, Seaborn, Plotly, GeoPandas, scikit-learn, XGBoost, and statsmodels; TensorFlow/Keras is a candidate for LSTM work. Use only the libraries needed for the analysis being developed.

## Run the current pipeline

On Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\run_analysis.py
```

The script cleans PM2.5, creates next-calendar-day features, compares a station/season baseline with Ridge and Random Forest, and writes figures and metrics under `outputs/`. Meteorology and other pollutants are not yet joined. See [`docs/PLAN.md`](docs/PLAN.md) for current status and next steps.

## Build the final report

The template-aligned LaTeX source is [`docs/final_project_report.tex`](docs/final_project_report.tex). From the repository root, with a LaTeX distribution that includes the `tikz` and `siunitx` packages, run this command twice so the table of contents and references settle:

```powershell
New-Item -ItemType Directory -Force outputs\report | Out-Null
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=outputs/report docs/final_project_report.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=outputs/report docs/final_project_report.tex
```

The PDF will be written to `outputs/report/final_project_report.pdf`.
