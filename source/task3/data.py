"""Task 3: inspect inputs, aggregate buildings and prepare hourly forecasts."""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "all_data"
OUT = ROOT / "data" / "processed"
FILES = [RAW / f"cadaster_{town}.gml" for town in ("lleida", "alcarras", "alpicat")]
ZONES = RAW / "postal_codes_lleida.gpkg"
KEY = ["postalcode", "time"]


def inspect_sources():
    """Read only a few records per layer. No processed files are required."""
    import geopandas as gpd
    import pyogrio

    for path in [ZONES, *FILES]:
        print("\n", path.name)
        for layer, kind in pyogrio.list_layers(path):
            sample = gpd.read_file(path, layer=layer, rows=3)
            print(layer, kind, getattr(sample, "crs", None))
            print(sample.columns.tolist())
    print("Processed files:", [p.name for p in OUT.glob("*.parquet")])


def postal(series):
    codes = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    if not codes.str.fullmatch(r"[0-9]{1,5}").fillna(False).all():
        raise ValueError("Invalid or missing postal code")
    return codes.str.zfill(5)


def read_layer(path, fields):
    """Select a layer by its columns instead of relying on layer order."""
    import geopandas as gpd
    import pyogrio

    matches = []
    for layer, _ in pyogrio.list_layers(path):
        names = pyogrio.read_info(path, layer=layer)["fields"]
        mapping = {str(n).lower(): n for n in names}
        if all(f.lower() in mapping for f in fields):
            matches.append((layer, {mapping[f.lower()]: f for f in fields}))
    if len(matches) != 1:
        raise ValueError(f"{path.name}: expected one layer with {fields}. Run inspect.")
    layer, rename = matches[0]
    frame = gpd.read_file(path, layer=layer, engine="pyogrio").rename(columns=rename)
    if frame.crs is None:
        raise ValueError(f"Missing CRS: {path.name}")
    return frame[[*fields, "geometry"]].to_crs(25831)


def prepare_cadaster():
    import geopandas as gpd

    zones = read_layer(ZONES, ["CODPOS"])
    zones["postalcode"] = postal(zones.pop("CODPOS"))
    if not zones.is_valid.all() or zones.is_empty.any():
        raise ValueError("Check invalid postal boundaries")
    zones = zones.dissolve(by="postalcode", as_index=False)
    fields = ["reference", "beginning", "value", "numberOfDwellings"]
    buildings = pd.concat([read_layer(p, fields) for p in FILES], ignore_index=True)
    if buildings.reference.isna().any() or buildings.reference.duplicated().any():
        raise ValueError("Check missing or repeated cadastral references")
    valid = buildings.is_valid & ~buildings.is_empty
    print("Invalid or empty geometries:", (~valid).sum())
    buildings = buildings.loc[valid].copy()
    buildings.geometry = buildings.representative_point()
    joined = gpd.sjoin(buildings, zones, how="left", predicate="within")
    if joined.index.has_duplicates:
        raise ValueError("A building matches multiple postal zones")
    print("Buildings outside postal boundaries:", joined.postalcode.isna().sum())
    matched = joined.dropna(subset=["postalcode"]).copy()
    if matched.empty:
        raise ValueError("No matching buildings. Check coordinates and boundaries.")
    year = matched.beginning.astype("string").str.extract(r"^(\d{4})", expand=False)
    matched["year_built"] = pd.to_numeric(year, errors="coerce")
    for col in ["value", "numberOfDwellings"]:
        values = pd.to_numeric(matched[col], errors="coerce")
        matched[col] = values.where(values >= 0)
    print("Missing building attributes:")
    print(matched[["year_built", "value", "numberOfDwellings"]].isna().sum())
    result = matched.groupby("postalcode").agg(
        building_count=("reference", "size"),
        total_floor_area=("value", lambda x: x.sum(min_count=1)),
        total_dwellings=("numberOfDwellings", lambda x: x.sum(min_count=1)),
        mean_construction_year=("year_built", "mean"),
    ).reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUT / "cadaster_clean.parquet", index=False)
    print(result.to_string(index=False))
    return result


def load_clean(name, keys):
    df = pd.read_parquet(OUT / f"{name}_clean.parquet")
    df["postalcode"] = postal(df["postalcode"])
    if "time" in keys:
        df["time"] = pd.to_datetime(df["time"], utc=True)
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError(f"{name}: missing or duplicate keys {keys}")
    return df


def prepare_data():
    """Keep the original hourly consumption and join observed weather."""
    consumption = load_clean("consumption", KEY)
    weather = load_clean("weather", KEY)
    cadaster = load_clean("cadaster", ["postalcode"])
    socio = load_clean("socioeconomic", ["postalcode", "year"])
    hourly = consumption.merge(weather, on=KEY, how="left", validate="1:1")
    hourly = hourly.merge(cadaster, on="postalcode", how="left", validate="m:1")
    # Use actual publication dates. A reference year alone is not a release date.
    if "available_from" not in socio:
        dates = OUT / "socioeconomic_dates.csv"
        if not dates.exists():
            raise ValueError(f"Provide verified year,available_from dates in {dates}")
        releases = pd.read_csv(dates, dtype={"year": str})
        socio["year"] = socio["year"].astype(str)
        socio = socio.merge(releases, on="year", how="left", validate="m:1")
    socio["available_from"] = pd.to_datetime(socio["available_from"], utc=True)
    if socio.duplicated(["postalcode", "available_from"]).any():
        raise ValueError("Resolve simultaneous socioeconomic releases first")
    hourly = pd.merge_asof(
        hourly.sort_values("time"), socio.sort_values("available_from"),
        by="postalcode", left_on="time", right_on="available_from", direction="backward"
    )
    print("Missing values after merging:")
    print(hourly.isna().sum())
    return hourly


def forecast_rows(hourly, origin, training=False):
    """Origin is the first hour to predict. Use completed observations only."""
    start = pd.to_datetime(origin, utc=True)
    hour = pd.Timedelta(hours=1)
    history = hourly.loc[hourly.time < start]
    last = history.loc[history.time == start - hour].copy()
    if last.empty or len(last) != hourly.postalcode.nunique():
        raise ValueError("Missing postal codes in the last observed hour")
    series = hourly.set_index(KEY)["consumption"]
    last = last.rename(columns={"consumption": "lag_1", "time": "observed_at"})
    for lag in (24, 168):
        keys = [(code, start - lag * hour) for code in last.postalcode]
        last[f"lag_{lag}"] = series.reindex(keys).to_numpy()
    recent = history.loc[history.time >= start - 24 * hour]
    grouped = recent.groupby("postalcode").consumption
    last["mean_24"] = last.postalcode.map(grouped.mean().where(grouped.count() == 24))
    rows = last.merge(pd.DataFrame({"horizon": range(1, 97)}), how="cross")
    rows["origin"] = start
    rows["time"] = start + pd.to_timedelta(rows.horizon - 1, unit="h")
    local = rows.time.dt.tz_convert("Europe/Madrid")
    rows["hour"] = local.dt.hour
    rows["day_of_week"] = local.dt.dayofweek
    rows["month"] = local.dt.month
    rows["is_weekend"] = (local.dt.dayofweek >= 5).astype(int)
    # The previous week's target hour is known for all 96 horizons.
    past = pd.MultiIndex.from_arrays([rows.postalcode, rows.time - 168 * hour])
    rows["same_hour_last_week"] = series.reindex(past).to_numpy()
    if training:
        rows["target"] = series.reindex(pd.MultiIndex.from_frame(rows[KEY])).to_numpy()
        if rows.target.isna().any():
            raise ValueError("Incomplete 96-hour target window")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", nargs="?", default="inspect",
                        choices=["inspect", "cadaster", "merge"])
    step = parser.parse_args().step
    if step == "inspect":
        inspect_sources()
    elif step == "cadaster":
        prepare_cadaster()
    else:
        data = prepare_data()
        print(forecast_rows(data, data.time.max() + pd.Timedelta(hours=1)).head())


def create_date_splits(df):
    """Split the dataset into chronological periods."""

    # Get the temporal boundaries
    start_date = df["time"].min()
    end_date = df["time"].max()

    # Reserve the first 7 days for historical features
    history_start = start_date
    history_end = start_date + pd.Timedelta(days=7)

    # Calculate the remaining complete days
    total_days = (
        end_date + pd.Timedelta(hours=1) - history_end
    ).days

    # Calculate the number of days for each period
    train_days = int(total_days * 0.75)
    validation_days = int(total_days * 0.17)
    test_days = total_days - train_days - validation_days

    # Define training boundaries
    train_start = history_end
    train_end = train_start + pd.Timedelta(days=train_days)

    # Define validation boundaries
    validation_start = train_end
    validation_end = validation_start + pd.Timedelta(
        days=validation_days
    )

    # Define final test boundaries
    test_start = validation_end
    test_end = end_date + pd.Timedelta(hours=1)

    # Check that every period supports a 96-hour forecast
    if min(train_days, validation_days, test_days) < 4:
        raise ValueError("Insufficient data for 96-hour forecasting")

    # Generate daily forecast origins
    train_origins = pd.date_range(
        start=train_start,
        end=train_end - pd.Timedelta(hours=96),
        freq="D"
    )

    validation_origins = pd.date_range(
        start=validation_start,
        end=validation_end - pd.Timedelta(hours=96),
        freq="D"
    )

    test_origins = pd.date_range(
        start=test_start,
        end=test_end - pd.Timedelta(hours=96),
        freq="D"
    )

    return train_origins, validation_origins, test_origins

def create_training_dataset(df, origins):
    """Generate training examples for multiple forecast origins."""

    datasets = []

    for origin in origins:

        rows = forecast_rows(df, origin, training=True)

        datasets.append(rows)

    return pd.concat(datasets, ignore_index=True)