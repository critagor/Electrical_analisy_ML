"""Task 3: reuse the shared preprocessing and build hourly forecast rows."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "all_data"
OUT = ROOT / "data" / "processed"
FILES = [RAW / f"cadaster_{town}.gml" for town in ("lleida", "alcarras", "alpicat")]
ZONES = RAW / "postal_codes_lleida.gpkg"
KEY = ["postalcode", "time"]
# The measured hourly consumption is the Task 3 target. The companion
# consumption_filtered column is the anomaly-flagged series used by Tasks 1/2.
TARGET = "consumption"

PROCESSED_FILES = {
    "consumption": "consumption_clean.parquet",
    "weather": "weather.parquet",
    "socioeconomic": "socioeconomic.parquet",
    "cadaster": "cadaster_agg.parquet",
}

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


def inspect_sources():
    """Read only a few records per layer. No processed files are required."""
    import geopandas as gpd
    import pyogrio

    for path in [ZONES, *FILES]:
        if not path.exists():
            continue
        print("\n", path.name)
        for layer, kind in pyogrio.list_layers(path):
            sample = gpd.read_file(path, layer=layer, rows=3)
            print(layer, kind, getattr(sample, "crs", None))
            print(sample.columns.tolist())
    print("Processed files:", sorted(p.name for p in OUT.glob("*.parquet")))


def ensure_processed():
    """Build the shared datasets once when any processed file is missing."""
    if all((OUT / name).exists() for name in PROCESSED_FILES.values()):
        return
    from preparaci_i_neteja_de_dades import build_and_save_datasets

    current = os.getcwd()
    os.chdir(ROOT)
    try:
        build_and_save_datasets()
    finally:
        os.chdir(current)


def postal(series):
    codes = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    if not codes.str.fullmatch(r"[0-9]{1,5}").fillna(False).all():
        raise ValueError("Invalid or missing postal code")
    return codes.str.zfill(5)


def load_clean(name, keys, filename=None):
    """Load one dataset produced by the shared preprocessing."""
    path = OUT / (filename or PROCESSED_FILES.get(name, f"{name}_clean.parquet"))
    df = pd.read_parquet(path)
    df["postalcode"] = postal(df["postalcode"])
    if "time" in keys:
        # Weather timestamps are naive UTC in the original Parquet file.
        df["time"] = pd.to_datetime(df["time"], utc=True)
    if "year" in keys:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        if df["year"].isna().any():
            raise ValueError(f"{name}: invalid year")
        df["year"] = df["year"].astype("int64")
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError(f"{name}: missing or duplicate keys {keys}")
    return df


def prepare_cadaster():
    """Compatibility wrapper: the cadaster is now aggregated by shared code."""
    ensure_processed()
    return load_clean("cadaster", ["postalcode"], PROCESSED_FILES["cadaster"])


def prepare_data():
    """Join hourly consumption, weather, cadaster and socioeconomic data."""
    ensure_processed()

    consumption = load_clean("consumption", KEY)
    weather = load_clean("weather", KEY)
    cadaster = load_clean("cadaster", ["postalcode"], PROCESSED_FILES["cadaster"])
    socio = load_clean("socioeconomic", ["postalcode", "year"],
                       PROCESSED_FILES["socioeconomic"])

    cadaster = cadaster.rename(
        columns={"builtarea": "total_floor_area", "households": "total_dwellings"}
    )
    for column in ("total_floor_area", "total_dwellings"):
        if column in cadaster.columns:
            cadaster[column] = pd.to_numeric(cadaster[column], errors="coerce")

    hourly = consumption.merge(weather, on=KEY, how="left", validate="1:1")
    hourly = hourly.merge(cadaster, on="postalcode", how="left", validate="m:1")

    # Derive calendar fields from the UTC timestamp used by the shared data.
    hourly["localtime"] = hourly["time"].dt.tz_convert("Europe/Madrid")
    hourly["hour"] = hourly["localtime"].dt.hour
    hourly["year"] = hourly["localtime"].dt.year.astype("int64")
    hourly = hourly.merge(socio, on=["postalcode", "year"], how="left", validate="m:1")

    # Rolling statistics and the anomaly-flagged series are derived from the
    # current consumption. They must not be used as predictors.
    hourly = hourly.drop(
        columns=["consumption_filtered", "localtime", "date", "rolling_mean",
                 "rolling_std", "rolling_q10", "z_norm"],
        errors="ignore",
    )

    return hourly.sort_values(["postalcode", "time"]).reset_index(drop=True)


def _finite_array(values):
    """Return a float array only when every value is present and finite."""
    array = np.asarray(pd.to_numeric(values, errors="coerce"), dtype=float)
    return array if np.isfinite(array).all() else None


def forecast_rows(hourly, origin, training=False):
    """Build the 96-hour table for one forecast origin.

    Origins with incomplete history or target windows are skipped instead of
    filling them with invented values.
    """
    start = pd.to_datetime(origin, utc=True)
    hour = pd.Timedelta(hours=1)
    history = hourly.loc[hourly["time"] < start]
    last = history.loc[history["time"] == start - hour].copy()
    if last.empty or len(last) != hourly["postalcode"].nunique():
        return None

    series = hourly.set_index(KEY)[TARGET]
    lag_1 = _finite_array(
        series.reindex(pd.MultiIndex.from_tuples(
            [(code, start - hour) for code in last["postalcode"]]
        ))
    )
    if lag_1 is None:
        return None

    last = last.drop(columns=[TARGET]).rename(columns={"time": "observed_at"})
    last["lag_1"] = lag_1

    for lag in (24, 168):
        keys = [(code, start - lag * hour) for code in last["postalcode"]]
        values = _finite_array(series.reindex(pd.MultiIndex.from_tuples(keys)))
        if values is None:
            return None
        last[f"lag_{lag}"] = values

    recent = history.loc[
        (history["time"] >= start - 24 * hour) & (history["time"] < start)
    ]
    stats = (recent.dropna(subset=[TARGET])
             .groupby("postalcode")[TARGET]
             .agg(["mean", "count"]))
    mean_24 = last["postalcode"].map(stats["mean"].where(stats["count"] == 24))
    if mean_24.isna().any():
        return None
    last["mean_24"] = mean_24.to_numpy(dtype=float)

    rows = last.merge(pd.DataFrame({"horizon": range(1, 97)}), how="cross")
    rows["origin"] = start
    rows["time"] = start + pd.to_timedelta(rows["horizon"] - 1, unit="h")
    local = rows["time"].dt.tz_convert("Europe/Madrid")
    rows["year"] = local.dt.year.astype("int64")
    rows["hour"] = local.dt.hour
    rows["day_of_week"] = local.dt.dayofweek
    rows["month"] = local.dt.month
    rows["is_weekend"] = (local.dt.dayofweek >= 5).astype(int)

    # The previous week's target hour is known for all 96 horizons.
    past = pd.MultiIndex.from_arrays([rows["postalcode"], rows["time"] - 168 * hour])
    same_hour = _finite_array(series.reindex(past))
    if same_hour is None:
        return None
    rows["same_hour_last_week"] = same_hour

    if training:
        target = _finite_array(series.reindex(pd.MultiIndex.from_frame(rows[KEY])))
        if target is None:
            return None
        rows["target"] = target

    return rows


def create_date_splits(df):
    """Split the dataset into chronological periods."""
    start_date = df["time"].min()
    end_date = df["time"].max()

    # Reserve the first 7 days for historical features.
    history_start = start_date
    history_end = start_date + pd.Timedelta(days=7)

    total_days = (end_date + pd.Timedelta(hours=1) - history_end).days
    train_days = int(total_days * 0.75)
    validation_days = int(total_days * 0.17)
    test_days = total_days - train_days - validation_days

    train_start = history_end
    train_end = train_start + pd.Timedelta(days=train_days)
    validation_start = train_end
    validation_end = validation_start + pd.Timedelta(days=validation_days)
    test_start = validation_end
    test_end = end_date + pd.Timedelta(hours=1)

    if min(train_days, validation_days, test_days) < 4:
        raise ValueError("Insufficient data for 96-hour forecasting")

    train_origins = pd.date_range(
        start=train_start, end=train_end - pd.Timedelta(hours=96), freq="D"
    )
    validation_origins = pd.date_range(
        start=validation_start, end=validation_end - pd.Timedelta(hours=96), freq="D"
    )
    test_origins = pd.date_range(
        start=test_start, end=test_end - pd.Timedelta(hours=96), freq="D"
    )

    return train_origins, validation_origins, test_origins


def create_training_dataset(df, origins):
    """Generate training examples for multiple forecast origins."""
    datasets = []
    for origin in origins:
        rows = forecast_rows(df, origin, training=True)
        if rows is not None:
            datasets.append(rows)
    if not datasets:
        raise ValueError("No complete 96-hour windows for the requested origins")
    return pd.concat(datasets, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", nargs="?", default="inspect",
                        choices=["inspect", "cadaster", "merge"])
    step = parser.parse_args().step
    if step == "inspect":
        inspect_sources()
    elif step == "cadaster":
        print(prepare_cadaster().head())
    else:
        merged = prepare_data()
        print(merged.head())
        future = forecast_rows(
            merged, merged["time"].max() + pd.Timedelta(hours=1)
        )
        print(future.head() if future is not None else "No complete future origin")
