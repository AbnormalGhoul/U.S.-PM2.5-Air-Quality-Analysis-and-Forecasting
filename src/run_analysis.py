"""Prepare EPA daily PM2.5 data, create figures, and compare forecast models."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
for folder in (PROCESSED, FIGURES, TABLES):
    folder.mkdir(parents=True, exist_ok=True)

USECOLS = ["State Code", "County Code", "Site Num", "POC", "Latitude", "Longitude",
           "Date Local", "Units of Measure", "Event Type", "Observation Count",
           "Observation Percent", "Arithmetic Mean", "AQI", "Method Code"]


def load_clean() -> tuple[pd.DataFrame, dict]:
    pieces = []
    raw_rows = 0
    for year in range(2021, 2025):
        path = RAW / f"daily_88101_{year}.zip"
        if not path.exists():
            raise FileNotFoundError(path)
        with zipfile.ZipFile(path) as archive:
            csv_name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        for chunk in pd.read_csv(path, compression="zip", usecols=USECOLS, chunksize=250_000,
                                 dtype={"State Code": str, "County Code": str, "Site Num": str,
                                        "POC": str, "Units of Measure": str, "Event Type": str,
                                        "Method Code": str}, low_memory=False):
            raw_rows += len(chunk)
            chunk = chunk.rename(columns={
                "State Code": "state", "County Code": "county", "Site Num": "site",
                "POC": "poc", "Latitude": "latitude", "Longitude": "longitude",
                "Date Local": "date", "Units of Measure": "units", "Event Type": "event_type",
                "Observation Count": "observation_count", "Observation Percent": "observation_percent",
                "Arithmetic Mean": "pm25", "AQI": "aqi", "Method Code": "method_code",
            })
            for col in ("latitude", "longitude", "observation_count", "observation_percent", "pm25", "aqi"):
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
            chunk["station_id"] = chunk["state"] + "-" + chunk["county"] + "-" + chunk["site"]
            chunk["source_year"] = year
            pieces.append(chunk)
    data = pd.concat(pieces, ignore_index=True)
    before_valid = len(data)
    data = data[data["date"].notna() & data["pm25"].notna() & (data["pm25"] >= 0)]
    valid_rows = len(data)
    # Daily files include only the requested PM2.5 parameter; keep extreme event values.
    # Where multiple POCs report a site-day, retain the best completeness/count record.
    data["poc_sort"] = pd.to_numeric(data["poc"], errors="coerce").fillna(9999)
    data = data.sort_values(
        ["station_id", "date", "observation_percent", "observation_count", "poc_sort"],
        ascending=[True, True, False, False, True], na_position="last",
    )
    before_dedup = len(data)
    data = data.drop_duplicates(["station_id", "date"], keep="first").drop(columns="poc_sort")
    duplicate_rows = before_dedup - len(data)
    data = data.sort_values(["station_id", "date"]).reset_index(drop=True)
    data["season"] = data["date"].dt.month.map({12: "Winter", 1: "Winter", 2: "Winter",
                                                   3: "Spring", 4: "Spring", 5: "Spring",
                                                   6: "Summer", 7: "Summer", 8: "Summer",
                                                   9: "Fall", 10: "Fall", 11: "Fall"})
    summary = {
        "source": "EPA AirData daily PM2.5 parameter 88101",
        "years": [2021, 2022, 2023, 2024], "raw_rows": raw_rows,
        "invalid_or_missing_date_or_value_removed": before_valid - valid_rows,
        "duplicate_station_date_rows_removed": duplicate_rows,
        "clean_rows": len(data), "stations": int(data.station_id.nunique()),
        "date_min": data.date.min().date().isoformat(), "date_max": data.date.max().date().isoformat(),
        "nonblank_event_rows": int(data.event_type.fillna("").str.strip().ne("").sum()),
        "data_note": "Daily pre-generated file has no row-level validity flag; nonnegative numeric means retained, event observations retained, duplicate station-days resolved by observation percent then count then lowest POC.",
    }
    data.to_csv(PROCESSED / "pm25_daily_clean.csv", index=False)
    (TABLES / "cleaning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return data, summary


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    grp = d.groupby("station_id", sort=False)
    d["lag1"] = grp["pm25"].shift(0)  # value observed at forecast origin t
    d["roll3"] = grp["pm25"].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    d["roll7"] = grp["pm25"].rolling(7, min_periods=1).mean().reset_index(level=0, drop=True)
    d["month"] = d.date.dt.month
    d["dow"] = d.date.dt.day_of_week
    doy = d.date.dt.day_of_year
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    # Shift within station, then retain only true next-calendar-day pairs.
    d["target_pm25"] = grp["pm25"].shift(-1)
    d["target_date"] = grp["date"].shift(-1)
    d = d[d.target_date.eq(d.date + pd.Timedelta(days=1))].copy()
    # Seasonal grouping is evaluated at target date.
    d["target_season"] = d.target_date.dt.month.map({12: "Winter", 1: "Winter", 2: "Winter",
                                                       3: "Spring", 4: "Spring", 5: "Spring",
                                                       6: "Summer", 7: "Summer", 8: "Summer",
                                                       9: "Fall", 10: "Fall", 11: "Fall"})
    return d


def make_figures(data: pd.DataFrame, scored: pd.DataFrame, metrics: pd.DataFrame) -> None:
    order = ["Winter", "Spring", "Summer", "Fall"]
    fig, ax = plt.subplots(figsize=(9, 5))
    data.boxplot(column="pm25", by="season", ax=ax, grid=False, showfliers=False,
                 positions=[order.index(x) + 1 for x in data.groupby("season").groups])
    ax.set_title("Daily PM2.5 by season (EPA monitoring sites)")
    ax.set_xlabel("Season"); ax.set_ylabel("PM2.5 (µg/m³)"); fig.suptitle("")
    fig.tight_layout(); fig.savefig(FIGURES / "seasonal_pm25.png", dpi=160); plt.close(fig)

    state = data.groupby("state").agg(median_pm25=("pm25", "median"), stations=("station_id", "nunique"), rows=("pm25", "size"))
    state = state[state.stations >= 5].sort_values("median_pm25")
    fig, ax = plt.subplots(figsize=(10, 8)); state.median_pm25.plot.barh(ax=ax, color="#2878a8")
    ax.set_xlabel("Median daily PM2.5 (µg/m³)"); ax.set_ylabel("State code")
    ax.set_title("State-level median PM2.5 (states with ≥5 reporting sites)")
    fig.tight_layout(); fig.savefig(FIGURES / "state_pm25.png", dpi=160); plt.close(fig)
    state.reset_index().to_csv(TABLES / "state_pm25_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    sample = scored.sort_values("target_date").groupby("target_date").agg(
        observed=("target_pm25", "mean"), ridge=("ridge_pred", "mean"), forest=("forest_pred", "mean"))
    sample.loc["2024-07-01":"2024-12-31"].plot(ax=ax)
    ax.set_ylabel("Mean PM2.5 (µg/m³)"); ax.set_title("Holdout daily mean: observed and model predictions")
    fig.tight_layout(); fig.savefig(FIGURES / "holdout_predictions.png", dpi=160); plt.close(fig)


def main() -> None:
    clean_path = PROCESSED / "pm25_daily_clean.csv"
    summary_path = TABLES / "cleaning_summary.json"
    data, summary = load_clean()
    print(f"Loaded {len(data):,} cleaned rows", flush=True)
    d = add_features(data)
    print(f"Created {len(d):,} next-day forecast rows", flush=True)
    # One-day-ahead rows require a valid observation on the next calendar day at the same site.
    d["year"] = d.target_date.dt.year
    train = d[d.target_date < "2024-01-01"]
    val = d[(d.target_date >= "2024-01-01") & (d.target_date < "2024-07-01")]
    test = d[(d.target_date >= "2024-07-01") & (d.target_date < "2025-01-01")]
    feature_cols = ["latitude", "longitude", "lag1", "roll3", "roll7", "month", "dow", "doy_sin", "doy_cos"]
    # Seasonal per-site mean baseline learned from training years only.
    seasonal = train.groupby(["station_id", "target_season"]).target_pm25.mean()
    global_season = train.groupby("target_season").target_pm25.mean()
    def baseline(frame):
        keys = pd.MultiIndex.from_frame(frame[["station_id", "target_season"]])
        values = seasonal.reindex(keys).to_numpy(dtype=float)
        fallback = global_season.reindex(frame.target_season).to_numpy(dtype=float)
        fallback = np.where(np.isfinite(fallback), fallback, train.target_pm25.mean())
        return np.where(np.isfinite(values), values, fallback)
    # Fit on a fixed, reproducible 100k sample to keep the all-US model run tractable.
    fit = train.sample(n=min(100_000, len(train)), random_state=475) if len(train) else train
    imputer = SimpleImputer(strategy="median")
    Xfit = imputer.fit_transform(fit[feature_cols])
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(Xfit, fit.target_pm25)
    forest = RandomForestRegressor(n_estimators=50, min_samples_leaf=5, max_features=0.8,
                                   n_jobs=-1, random_state=475)
    forest.fit(Xfit, fit.target_pm25)
    print(f"Fit models on {len(fit):,} rows; scoring validation/test", flush=True)
    scored_parts = []
    for frame in (val, test):
        if frame.empty: continue
        if len(frame) > 50_000:
            frame = frame.sample(n=50_000, random_state=475)
        x = imputer.transform(frame[feature_cols])
        scored_parts.append(frame[["station_id", "state", "target_date", "target_pm25", "target_season"]].assign(
            baseline_pred=baseline(frame), ridge_pred=ridge.predict(x), forest_pred=forest.predict(x)))
    scored = pd.concat(scored_parts, ignore_index=True)
    scored.to_csv(PROCESSED / "forecast_predictions_sample.csv", index=False)
    rows = []
    for split, frame in (("validation_2024H1", scored[scored.target_date < "2024-07-01"]),
                         ("test_2024H2", scored[scored.target_date >= "2024-07-01"])):
        for name, col in (("SeasonalStationMean", "baseline_pred"), ("Ridge", "ridge_pred"), ("RandomForest", "forest_pred")):
            if frame.empty: continue
            y, p = frame.target_pm25, frame[col]
            rows.append({"split": split, "model": name, "n": len(frame),
                         "MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
                         "R2": r2_score(y, p)})
    metrics = pd.DataFrame(rows)
    print("Metrics computed; writing figures", flush=True)
    metrics.to_csv(TABLES / "model_metrics.csv", index=False)
    make_figures(data, scored, metrics)
    summary.update({"forecast_rows": len(d), "train_rows": len(train), "validation_rows": len(val),
                    "test_rows": len(test), "fitted_rows": len(fit),
                    "scored_rows_per_split": int(scored.groupby(scored.target_date.dt.year).size().max()) if not scored.empty else 0,
                    "split": "train target dates <2024-01-01; validation 2024-01-01..2024-06-30; test 2024-07-01..2024-12-31",
                    "horizon": "next calendar day at same site; rows without consecutive-day observations omitted",
                    "models": ["station-season historical mean", "Ridge regression", "Random Forest"],
                    "feature_columns": feature_cols})
    (TABLES / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2)); print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
