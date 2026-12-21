"""
data_prep.py
Mòdul de càrrega, integració espacial i neteja base dels datasets de la Pràctica 2.
Guarda els resultats en format Parquet dins de data/processed/ per evitar
reprocessar els fitxers GML del cadastre a cada execució.
"""

import os
import warnings
import numpy as np
import pandas as pd
import polars as pl
import geopandas as gpd

warnings.filterwarnings("ignore")

RAW_DIR = "data/all_data" if os.path.isdir("data/all_data") else "data"
PROCESSED_DIR = os.path.join("data", "processed")


def _rolling_basic(expr, method, window):
    """Support both the min_samples and min_periods Polars APIs."""
    try:
        return getattr(expr, method)(window, min_samples=1, center=False)
    except TypeError:
        return getattr(expr, method)(window, min_periods=1, center=False)


def _rolling_quantile(expr, quantile, window):
    """Support both the min_samples and min_periods Polars APIs."""
    try:
        return expr.rolling_quantile(
            quantile=quantile, window_size=window,
            min_samples=1, center=False, interpolation="nearest"
        )
    except TypeError:
        return expr.rolling_quantile(
            quantile=quantile, window_size=window,
            min_periods=1, center=False, interpolation="nearest"
        )


def build_and_save_datasets() -> None:
    """Llegeix els datasets originals, aplica la neteja base i els desa a disc."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    print(f"[1/4] Llegint datasets originals des de '{RAW_DIR}'...")
    consumption = pl.read_parquet(f"{RAW_DIR}/electricity_consumption.parquet")
    weather = pl.read_parquet(f"{RAW_DIR}/weather.parquet")
    socioeconomic = pl.read_parquet(f"{RAW_DIR}/socioeconomic.parquet")

    cadaster = pd.concat(
        [
            gpd.read_file(f"{RAW_DIR}/cadaster_lleida.gml"),
            gpd.read_file(f"{RAW_DIR}/cadaster_alcarras.gml"),
            gpd.read_file(f"{RAW_DIR}/cadaster_alpicat.gml"),
        ],
        ignore_index=True,
    )
    postalcodes = gpd.read_file(f"{RAW_DIR}/postal_codes_lleida.gpkg")

    print("[2/4] Integrant cadastre amb límits de codis postals...")
    postalcodes.rename({"PROV": "provincecode", "CODPOS": "postalcode"}, axis=1, inplace=True)
    cadaster["centroid"] = cadaster.geometry.centroid
    postalcodes = postalcodes.to_crs(cadaster.crs)
    cadaster.geometry = cadaster["centroid"]

    cadaster = gpd.sjoin(
        cadaster,
        postalcodes[["postalcode", "geometry"]],
        how="left",
        predicate="within",
    )

    cols_to_keep = [
        "postalcode",
        "currentUse",
        "conditionOfConstruction",
        "numberOfDwellings",
        "reference",
        "value",
    ]
    if "beginning" in cadaster.columns:
        cols_to_keep.append("beginning")

    cadaster = cadaster[cols_to_keep].rename(
        {
            "numberOfDwellings": "households",
            "reference": "cadastralref",
            "value": "builtarea",
            "currentUse": "currentuse",
            "conditionOfConstruction": "condition",
        },
        axis=1,
    )

    cadaster_res = cadaster[
        ~pd.isna(cadaster["postalcode"])
        & (cadaster["currentuse"] == "1_residential")
        & (cadaster["condition"] == "functional")
    ].copy()

    cadaster_agg = pl.DataFrame(
        cadaster_res.groupby("postalcode")[["builtarea", "households"]].sum().reset_index()
    )

    print("[3/4] Convertint fus horari a Europe/Madrid i filtrant outliers...")
    consumption = (
        consumption.with_columns(
            pl.col("time").dt.convert_time_zone("Europe/Madrid").alias("localtime")
        )
        .with_columns(
            pl.col("localtime").dt.hour().alias("hour"),
            pl.col("localtime").dt.date().alias("date"),
        )
        .sort([pl.col("postalcode"), pl.col("localtime")])
    )

    # Rolling windows used to detect anomalies.
    rolling_results = consumption.group_by("postalcode", maintain_order=True).agg(
        [
            _rolling_basic(pl.col("consumption"), "rolling_mean", 48)
            .alias("rolling_mean"),
            _rolling_basic(pl.col("consumption"), "rolling_std", 48)
            .alias("rolling_std"),
            _rolling_quantile(pl.col("consumption"), 0.1, 168)
            .alias("rolling_q10"),
        ]
    )

    consumption = pl.concat(
        [
            consumption,
            rolling_results.explode(["rolling_mean", "rolling_std", "rolling_q10"]).select(
                pl.all().exclude("postalcode")
            ),
        ],
        how="horizontal",
    )

    consumption = consumption.with_columns(
        ((pl.col("consumption") - pl.col("rolling_mean")) / pl.col("rolling_std")).alias("z_norm")
    )

    max_threshold = 4.0
    min_threshold = -2.0
    consumption = consumption.with_columns(
        pl.when(
            (pl.col("z_norm") < max_threshold)
            & (pl.col("z_norm") > min_threshold)
            & (pl.col("consumption") > (pl.col("rolling_q10") * 0.7))
        )
        .then(pl.col("consumption"))
        .otherwise(np.nan)
        .alias("consumption_filtered")
    )

    # Estadístiques de qualitat del filtratge per documentar a la memòria
    total_rows = consumption.height
    nan_rows = consumption.select(pl.col("consumption_filtered").is_nan().sum()).item()
    pct_filtered = (nan_rows / total_rows) * 100

    print(f"[4/4] Desant fitxers processats a '{PROCESSED_DIR}'...")
    consumption.write_parquet(f"{PROCESSED_DIR}/consumption_clean.parquet")
    cadaster_agg.write_parquet(f"{PROCESSED_DIR}/cadaster_agg.parquet")
    weather.write_parquet(f"{PROCESSED_DIR}/weather.parquet")
    socioeconomic.write_parquet(f"{PROCESSED_DIR}/socioeconomic.parquet")

    print("Procés completat!")
    print(f" - Registres totals de consum: {total_rows:,}")
    print(f" - Outliers filtrats (NaN):    {nan_rows:,} ({pct_filtered:.2f}%)")
    print(f" - Codis postals únics:        {consumption['postalcode'].n_unique()}")


def load_processed_data() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Carrega els datasets processats; si no existeixen, els genera primer."""
    required = [
        f"{PROCESSED_DIR}/consumption_clean.parquet",
        f"{PROCESSED_DIR}/cadaster_agg.parquet",
        f"{PROCESSED_DIR}/weather.parquet",
        f"{PROCESSED_DIR}/socioeconomic.parquet",
    ]
    if not all(os.path.exists(p) for p in required):
        build_and_save_datasets()

    consumption = pl.read_parquet(required[0])
    cadaster = pl.read_parquet(required[1])
    weather = pl.read_parquet(required[2])
    socioeconomic = pl.read_parquet(required[3])
    return consumption, cadaster, weather, socioeconomic


if __name__ == "__main__":
    build_and_save_datasets()