"""
classification.py
Tasca 2: predicció de la probabilitat del tipus de corba de càrrega diària
per a l'endemà, a partir de dades climàtiques, de calendari, estructurals i
de l'historial recent de consum/clúster.

Apartat 1 (aquest fitxer): construcció del dataset i feature engineering
sense data leakage. Els apartats 2-5 (models, mètriques, anàlisi temporal i
documentació) s'afegiran a continuació.

Regla d'or: per predir el clúster del dia t només es fa servir informació
coneguda abans que comenci el dia t. El consum i el clúster del propi dia t
no entren mai com a variable; només els lags desplaçats (t-1, t-7) i la
mitjana mòbil dels 7 dies previs (shift(1)).
"""

import os
import warnings

import numpy as np
import pandas as pd
import polars as pl

from preparaci_i_neteja_de_dades import load_processed_data, PROCESSED_DIR

warnings.filterwarnings("ignore")


def rolling_mean_compat(expr, window):
    """Support both the min_samples and min_periods Polars APIs."""
    try:
        return expr.rolling_mean(window, min_samples=window)
    except TypeError:
        return expr.rolling_mean(window_size=window, min_periods=window)

RESULTS_DIR = "results/task2"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

TARGET = "cluster"
# Frontalera cronològica: última any complet de dades per a test (4 estacions).
# Rang total: 2021-07-02 -> 2024-09-17.
TEST_START = "2023-09-18"


# ---------------------------------------------------------------------------
# 1. Bloc meteorològic del dia t (assumim previsió a 24 h)
# ---------------------------------------------------------------------------
def build_weather_features(weather: pl.DataFrame) -> pl.DataFrame:
    """Agrega la meteorologia horària a un registre per (postalcode, date).

    A més de les mitjanes del codi base, afegeix extremes tèrmics
    (temp_min, temp_max, temp_range) i velocitat del vent.
    """
    return (
        weather.with_columns(
            pl.col("time")
            .dt.convert_time_zone("Europe/Madrid")
            .alias("localtime")
        )
        .with_columns(pl.col("localtime").dt.date().alias("date"))
        .group_by(["postalcode", "date"])
        .agg(
            pl.col("airtemperature").drop_nans().mean().round(2).alias("airtemperature"),
            pl.col("airtemperature").drop_nans().min().round(2).alias("temp_min"),
            pl.col("airtemperature").drop_nans().max().round(2).alias("temp_max"),
            (pl.col("airtemperature").drop_nans().max()
             - pl.col("airtemperature").drop_nans().min()).round(2).alias("temp_range"),
            pl.col("relativehumidity").drop_nans().mean().round(2).alias("relativehumidity"),
            (pl.col("totalprecipitation").drop_nans().mean() * 24).round(2)
            .alias("totalprecipitation"),
            pl.col("ghi").drop_nans().mean().round(2).alias("ghi"),
            pl.col("sunelevation").drop_nans().mean().round(2).alias("sunelevation"),
            pl.col("windspeed").drop_nans().mean().round(2).alias("windspeed"),
        )
    )


# ---------------------------------------------------------------------------
# 2. Bloc de calendari del dia t
# ---------------------------------------------------------------------------
def build_calendar_features(dates: pl.DataFrame) -> pl.DataFrame:
    """Afegeix mes, dia de la setmana, indicador de cap de setmana i
    codificació cíclica (sin/cos) de mes i setmana per a models lineals."""
    return dates.with_columns(
        pl.col("date").dt.year().cast(pl.Int64).alias("year"),
        pl.col("date").dt.month().cast(pl.Int64).alias("month"),
        pl.col("date").dt.weekday().cast(pl.Int64).alias("weekday"),
        (pl.col("date").dt.weekday() >= 6).cast(pl.Int8).alias("is_weekend"),
        (2 * np.pi * pl.col("date").dt.month() / 12).sin().alias("month_sin"),
        (2 * np.pi * pl.col("date").dt.month() / 12).cos().alias("month_cos"),
        (2 * np.pi * pl.col("date").dt.weekday() / 7).sin().alias("weekday_sin"),
        (2 * np.pi * pl.col("date").dt.weekday() / 7).cos().alias("weekday_cos"),
    )


# ---------------------------------------------------------------------------
# 3. Bloc d'historial recent (lags estrictament desplaçats per codi postal)
# ---------------------------------------------------------------------------
def build_lag_features(consumption: pl.DataFrame, clusters: pl.DataFrame) -> pl.DataFrame:
    """Construeix els lags del clúster i del consum, sempre desplaçats.

    - cluster_lag_1 / cluster_lag_7: clúster d'ahir i del mateix dia fa 7 dies,
      convertits a Utf8 per tractar-los com a categòrics a l'OneHotEncoder.
    - consumption_lag_1: consum total (kWh) del dia anterior.
    - consumption_rolling_7d: mitjana del consum dels 7 dies previs,
      calculada amb shift(1) per no incloure el dia t.
    - gap_days / gap_days_lag7: dies des de la fila anterior i des de la fila
      de fa 7 posicions, per detectar talls llargs (els segons cauen en el
      punt cec de gap_days després d'un tall d'un mes).

    El consum diari es calcula amb consumption_filtered (mateix criteri que
    la Tasca 1) i s'ordena per (postalcode, date) abans de desplaçar.
    """
    daily_consumption = (
        consumption.group_by(["postalcode", "date"])
        .agg(
            (pl.col("consumption_filtered").drop_nans().mean() * 24)
            .round(2)
            .alias("consumption_daily")
        )
    )

    # Clúster del dia t+1 (variable objectiu) i lags del clúster, per codi postal.
    clustered = clusters.sort(["postalcode", "date"]).with_columns(
        pl.col(TARGET).shift(1).over("postalcode").alias("cluster_lag_1"),
        pl.col(TARGET).shift(7).over("postalcode").alias("cluster_lag_7"),
    )

    daily_lags = (
        daily_consumption.sort(["postalcode", "date"])
        .with_columns(
            pl.col("consumption_daily").shift(1).over("postalcode")
            .alias("consumption_lag_1"),
            rolling_mean_compat(
                pl.col("consumption_daily").shift(1).over("postalcode"), 7
            ).alias("consumption_rolling_7d"),
        )
    )

    return (
        clustered.join(
            daily_lags.select(
                ["postalcode", "date", "consumption_lag_1", "consumption_rolling_7d"]
            ),
            on=["postalcode", "date"],
            how="left",
        )
        .sort(["postalcode", "date"])
        .with_columns(
            # gap_days: dies des de la fila anterior (marca 31 només el primer dia)
            (pl.col("date") - pl.col("date").shift(1).over("postalcode"))
            .dt.total_days()
            .alias("gap_days"),
            # gap_days_lag7: dies des de la fila de fa 7 posicions. Detecta el
            # punt cec dels saltos llargs: durant 6 dies el lag_7 i la rolling
            # segueixen mirant un mes enrere tot i que gap_days ja val 1.
            (pl.col("date") - pl.col("date").shift(7).over("postalcode"))
            .dt.total_days()
            .alias("gap_days_lag7"),
        )
        # Els lags del clúster són etiquetes sense ordre aritmètic: a Utf8 per
        # evitar TypeError en barrejar-los amb postalcode (String) a l'OHE.
        .with_columns(
            pl.col("cluster_lag_1").cast(pl.Utf8),
            pl.col("cluster_lag_7").cast(pl.Utf8),
        )
    )


# ---------------------------------------------------------------------------
# 4. Assemblatge i partició cronològica
# ---------------------------------------------------------------------------
def build_dataset() -> pl.DataFrame:
    """Uneix tots els blocs en una fila per (postalcode, date)."""
    consumption, cadaster, weather, socioeconomic = load_processed_data()
    clusters = pl.read_parquet(f"{PROCESSED_DIR}/clustering_results.parquet")

    weather_feat = build_weather_features(weather)
    calendar_feat = build_calendar_features(
        clusters.select(["postalcode", "date"]).unique()
    )
    lag_feat = build_lag_features(consumption, clusters)

    # Estructura del territori: socioeconòmic per any i cadastre per codi postal.
    socio = socioeconomic.drop("year") if "year" in socioeconomic.columns else socioeconomic
    socio = socioeconomic.rename({"year": "socio_year"}) if "year" in socioeconomic.columns else socioeconomic

    df = (
        lag_feat.join(calendar_feat, on=["postalcode", "date"], how="left")
        .join(weather_feat, on=["postalcode", "date"], how="left")
        .join(
            socio.with_columns(pl.col("socio_year").cast(pl.Int64)),
            left_on=["postalcode", "year"],
            right_on=["postalcode", "socio_year"],
            how="left",
        )
        .join(cadaster, on="postalcode", how="left")
        .sort(["date", "postalcode"])
    )

    # Les files sense historial (primers 7 dies de cada codi postal) no són
    # predictibles amb lags; es descarten de manera explícita.
    n_before = df.height
    df = df.drop_nulls(
        subset=["cluster_lag_1", "cluster_lag_7",
                "consumption_lag_1", "consumption_rolling_7d"]
    )
    print(f"[dataset] Files descartades sense historial complet: {n_before - df.height:,}")

    # 'year' s'exclou de les features a l'apartat 2: la estacionalitat ja la
    # capturen month, les variables cícliques i la meteorologia, i un tall per
    # any no generalitzaria al test de 2024.
    # Els nuls de les 9 columnes meteorològiques s'imputaran amb mediana dins
    # del Pipeline (sense leakage), no aquí.

    # El codi postal es manté com a string per a codificació OneHot posterior.
    return df


def chronological_split(df: pl.DataFrame, test_start: str = TEST_START):
    """Partició cronològica per dates senceres (mai barreja un mateix dia)."""
    train = df.filter(pl.col("date") < pl.date(*map(int, test_start.split("-"))))
    test = df.filter(pl.col("date") >= pl.date(*map(int, test_start.split("-"))))
    return train, test


# ===========================================================================
# APARTAT 2 — Models, pipelines i validació temporal
# ===========================================================================
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
EXCLUDE_COLS = {"date", "cluster", "year"}
# Opció B: month i weekday a l'OneHotEncoder, igual que postalcode i els lags
# de clúster. Les versions sin/cos es mantenen com a numèriques.
CAT_COLS = ["postalcode", "cluster_lag_1", "cluster_lag_7", "month", "weekday"]

# Notes acordades per als apartats següents (no requereixen reentrenar):
# - Apartat 3: el 90,5% d'accuracy s'ha de contrastar amb els baselines de
#   persistència (cluster_t = cluster_{t-1}) i majoritari. Sense aquest
#   contrast no es pot afirmar que el model aporta quelcom més que la inèrcia
#   d'un dia per l'altre o l'estacionalitat bàsica.
# - Apartat 5: a la permutation_importance, les variables redundants reparteixen
#   la importància entre elles i poden semblar menys importants individualment:
#   (a) month/weekday (OHE) vs month_sin/cos i weekday_sin/cos;
#   (b) airtemperature vs temp_min/temp_max/temp_range.
#   Interpretar la importància per blocs, no variable a variable.


class DateBlockTimeSeriesSplit:
    """TimeSeriesSplit sobre dates senceres.

    L'standard de sklearn talla per posició de fila; com que cada data té 21
    codis postals, un tall podria posar codis del mateix dia a train i a
    validació (filtrant informació de la meteorologia d'aquell dia). Aquest
    splitter agrupa les dates úniques en blocs i sempre talla entre dies.
    """

    def __init__(self, n_splits: int = 5):
        self.n_splits = n_splits

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("Cal passar les dates com a 'groups' a GridSearchCV.fit")
        dates = np.asarray(groups)
        unique_dates = np.unique(dates)
        blocks = np.array_split(unique_dates, self.n_splits + 1)
        for i in range(self.n_splits):
            train_dates = np.concatenate(blocks[: i + 1])
            val_dates = blocks[i + 1]
            train_idx = np.flatnonzero(np.isin(dates, train_dates))
            val_idx = np.flatnonzero(np.isin(dates, val_dates))
            yield train_idx, val_idx


def verify_time_splits(X, y, dates, n_splits: int = 5) -> None:
    """Comprova que train i validació contenen les 3 classes a cada fold.

    GridSearchCV(scoring='neg_log_loss') alinea les columnes de predict_proba
    amb classes_ del train de cada fold; si hi falta una classe, el càlcul dóna
    NaN o falla directament.
    """
    splitter = DateBlockTimeSeriesSplit(n_splits=n_splits)
    print("[apartat 2] Comprovació de classes per fold (dates senceres):")
    ok = True
    for i, (tr, va) in enumerate(splitter.split(X, y, dates)):
        ctr = sorted(np.unique(y[tr]).tolist())
        cva = sorted(np.unique(y[va]).tolist())
        good = len(ctr) == 3 and len(cva) == 3
        ok &= good
        print(f"    fold {i}: train {len(tr):,} classes={ctr} | "
              f"val {len(va):,} classes={cva} -> {'OK' if good else 'FALTA CLASSE'}")
    if not ok:
        raise ValueError("Algun fold no conté les 3 classes; reduïu n_splits")


def build_preprocessor(feature_cols):
    """ColumnTransformer amb imputació per mediana + escalat (numèriques) i
    OneHotEncoder (categòriques). La mediana s'ajusta només amb el train."""
    cat = [c for c in CAT_COLS if c in feature_cols]
    num = [c for c in feature_cols if c not in cat]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer(
        [("num", numeric_pipe, num), ("cat", categorical_pipe, cat)],
        remainder="drop",
    )
    return preprocessor, cat, num


def model_specs():
    """Quatre famílies de models, sense class_weight (cal probabilitats reals)."""
    return {
        "DecisionTree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"clf__max_depth": [None, 8, 16],
             "clf__min_samples_leaf": [1, 10, 30]},
        ),
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1),
            {"clf__max_depth": [None, 12, 24],
             "clf__min_samples_leaf": [1, 5]},
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            {"clf__learning_rate": [0.05, 0.1],
             "clf__max_iter": [100, 200],
             "clf__max_leaf_nodes": [15, 31]},
        ),
    }


def brier_multiclass(proba, y):
    """Brier multiclasse amb SUMA sobre les 3 classes (rang 0..2).

    Mateixa convenció que l'apartat 2 (HistGradientBoosting -> 0,1383).
    No dividir per K=3: els baselines i els models s'han de comparar amb
    exactament la mateixa funció.
    """
    y_onehot = np.eye(3)[np.asarray(y, dtype=int)]
    return float(np.mean(np.sum((proba - y_onehot) ** 2, axis=1)))


def normalize_counts(counts, name):
    """Normalitza per fila, amb suavitzat de Laplace només si hi ha un zero.

    Un zero faria que log_loss apliqués clipping (1e-15) i inflés la mitjana
    del baseline de forma artificial. Aquí no n'hi ha cap, però el guard
    deixa la funció segura si canvia el tall cronològic.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.min() == 0:
        print(f"    [avís] {name} té cel·les a 0 -> suavitzat de Laplace (+1)")
        counts = counts + 1
    else:
        print(f"    [ok] {name} sense zeros (mín={counts.min():.0f})")
    return counts / counts.sum(axis=1, keepdims=True)


def persistence_probabilities(train, test):
    """P(C_t | C_{t-1}) estimada només amb train i aplicada al test.

    Funció compartida pels apartats 3 i 4: evita duplicar la matriu i garanteix
    que la persistència mensual sigui coherent amb el baseline global.
    Retorna (probabilitats del test, matriu 3x3, diagonal_es_max).
    """
    y_train = train[TARGET].cast(pl.Int32).to_numpy().astype(int)
    lag_train = train["cluster_lag_1"].cast(pl.Int32).to_numpy().astype(int)
    counts = np.zeros((3, 3), dtype=float)
    np.add.at(counts, (lag_train, y_train), 1)
    P = normalize_counts(counts, "P(cluster | cluster_lag_1)")
    diag_ok = bool(np.all(P.argmax(axis=1) == np.arange(3)))
    lag_test = test["cluster_lag_1"].cast(pl.Int32).to_numpy().astype(int)
    return P[lag_test], P, diag_ok


def run_models() -> None:
    """Apartat 2: ajusta els models amb GridSearchCV i desa les probabilitats
    del test perquè l'apartat 3 calculi la taula comparativa i els gràfics."""
    from sklearn.metrics import (accuracy_score, f1_score, log_loss,
                                 roc_auc_score)

    print("\n=== APARTAT 2: models, pipelines i validació temporal ===")
    df = pl.read_parquet(f"{PROCESSED_DIR}/task2_dataset.parquet")

    # month i weekday a Utf8 perquè l'OneHotEncoder rebi el mateix tipus que
    # postalcode i els lags de clúster (evita TypeError en barrejar tipus).
    df = df.with_columns([pl.col(c).cast(pl.Utf8) for c in CAT_COLS if c in df.columns])
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]

    preprocessor, cat_cols, num_cols = build_preprocessor(feature_cols)
    print(f"    Features: {len(feature_cols)} "
          f"({len(cat_cols)} categòriques, {len(num_cols)} numèriques)")
    print(f"    Exclòs de X: {sorted(EXCLUDE_COLS)}")
    print(f"    Categòriques (OHE): {cat_cols}")

    train_df, test_df = chronological_split(df)
    X_train = train_df.select(feature_cols).to_pandas()
    y_train = train_df[TARGET].to_numpy()
    train_dates = train_df["date"].to_numpy()
    X_test = test_df.select(feature_cols).to_pandas()
    y_test = test_df[TARGET].to_numpy()

    verify_time_splits(X_train, y_train, train_dates, n_splits=5)

    splitter = DateBlockTimeSeriesSplit(n_splits=5)
    rows, probas = [], {}
    from math import prod

    for name, (clf, grid) in model_specs().items():
        n_configs = prod(len(v) for v in grid.values())
        print(f"\n  -> {name} ({n_configs} configuracions x 5 folds) ...")
        pipeline = Pipeline([("prep", preprocessor), ("clf", clf)])
        gs = GridSearchCV(
            pipeline, grid, scoring="neg_log_loss", cv=splitter,
            refit=True, n_jobs=-1, return_train_score=False,
        )
        gs.fit(X_train, y_train, groups=train_dates)

        best = gs.best_estimator_
        classes = best.named_steps["clf"].classes_
        order = [list(classes).index(c) for c in [0, 1, 2]]
        proba = best.predict_proba(X_test)[:, order]
        pred = np.array([0, 1, 2])[proba.argmax(axis=1)]

        ll = log_loss(y_test, proba, labels=[0, 1, 2])
        brier = brier_multiclass(proba, y_test)
        auc = roc_auc_score(y_test, proba, multi_class="ovr",
                            average="macro", labels=[0, 1, 2])
        f1 = f1_score(y_test, pred, average="macro", labels=[0, 1, 2])
        acc = accuracy_score(y_test, pred)
        print(f"     CV neg_log_loss={-gs.best_score_:.4f} | "
              f"test logloss={ll:.4f}, brier={brier:.4f}, auc={auc:.4f}, "
              f"f1={f1:.4f}, acc={acc:.4f}")
        print(f"     millors hiperparàmetres: {gs.best_params_}")

        rows.append({
            "model": name,
            "cv_neg_log_loss": gs.best_score_,
            "cv_log_loss": -gs.best_score_,
            "best_params": str(gs.best_params_),
            "test_log_loss": ll,
            "test_brier": brier,
            "test_roc_auc_ovr": auc,
            "test_f1_macro": f1,
            "test_accuracy": acc,
        })
        probas[name] = proba

    selection = pd.DataFrame(rows)
    selection.to_csv(f"{RESULTS_DIR}/model_selection.csv", index=False)

    out_df = test_df.select(["postalcode", "date", TARGET]).to_pandas().reset_index(drop=True)
    for name, p in probas.items():
        for k in [0, 1, 2]:
            out_df[f"proba_{name}_{k}"] = p[:, k]
    out_df.to_parquet(f"{RESULTS_DIR}/test_probabilities.parquet", index=False)

    print(f"\n    Desat: {RESULTS_DIR}/model_selection.csv")
    print(f"    Desat: {RESULTS_DIR}/test_probabilities.parquet")
    print("Apartat 2 completat. A continuació: apartat 3 (mètriques i baselines).")


def run_comparison() -> None:
    """Apartat 3: taula comparativa, 3 baselines i matriu de confusió.

    No reentrena cap model: només llegeix les probabilitats desades i estima
    els baselines amb dades de train (cap fila del test).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score, log_loss,
                                 roc_auc_score)

    print("\n=== APARTAT 3: comparativa, baselines i matriu de confusió ===")
    os.makedirs("plots/task2", exist_ok=True)

    proba_df = pd.read_parquet(f"{RESULTS_DIR}/test_probabilities.parquet")
    ds = pl.read_parquet(f"{PROCESSED_DIR}/task2_dataset.parquet")
    cut = pl.date(*map(int, TEST_START.split("-")))
    train = ds.filter(pl.col("date") < cut)
    test = ds.filter(pl.col("date") >= cut)

    # Comprovació d'alineació abans de qualsevol mètrica.
    t_pd = test.select(["postalcode", "date", TARGET]).to_pandas()
    assert len(proba_df) == len(t_pd), "El parquet de probabilitats i el test tenen mides diferents"
    assert np.array_equal(proba_df["postalcode"].astype(str).to_numpy(),
                          t_pd["postalcode"].astype(str).to_numpy()), "postalcode desalineat"
    assert np.array_equal(pd.to_datetime(proba_df["date"]).to_numpy(),
                          pd.to_datetime(t_pd["date"]).to_numpy()), "date desalineat"
    assert np.array_equal(proba_df[TARGET].to_numpy(), t_pd[TARGET].to_numpy()), "cluster desalineat"
    print(f"    Alineació verificada: {len(proba_df):,} files del test")

    y = proba_df[TARGET].to_numpy(dtype=int)  # pandas sí accepta dtype
    y_train = train[TARGET].cast(pl.Int32).to_numpy().astype(int)

    # --- Baselines, tots estimats només amb train ---------------------------
    prior_counts = np.bincount(y_train, minlength=3).astype(float)
    prior = normalize_counts(prior_counts[None, :], "prior de classe")[0]
    p_prior = np.tile(prior, (len(y), 1))

    p_persist, P_trans, diag_ok = persistence_probabilities(train, test)
    print(f"    Diagonal és el màxim a cada fila de la transició: {diag_ok} "
          f"(diag={np.diag(P_trans).round(4).tolist()})")

    month_train = train["month"].cast(pl.Int32).to_numpy().astype(int) - 1
    month_counts = np.zeros((12, 3), dtype=float)
    np.add.at(month_counts, (month_train, y_train), 1)
    P_month = normalize_counts(month_counts, "P(cluster | month)")
    month_test = test["month"].cast(pl.Int32).to_numpy().astype(int) - 1
    p_season = P_month[month_test]

    def metrics(name, p, tipus):
        pred = p.argmax(axis=1)
        return {
            "tipus": tipus,
            "model": name,
            "log_loss": log_loss(y, p, labels=[0, 1, 2]),
            "brier": brier_multiclass(p, y),
            "roc_auc_ovr": roc_auc_score(y, p, multi_class="ovr",
                                         average="macro", labels=[0, 1, 2]),
            "f1_macro": f1_score(y, pred, average="macro", labels=[0, 1, 2]),
            "accuracy": accuracy_score(y, pred),
        }

    baseline_rows = [
        metrics("majoritari_prior", p_prior, "baseline"),
        metrics("persistencia", p_persist, "baseline"),
        metrics("estacionalitat_month", p_season, "baseline"),
    ]

    # --- Models ja ajustats a l'apartat 2 ----------------------------------
    ms = pd.read_csv(f"{RESULTS_DIR}/model_selection.csv")
    model_rows = [{
        "tipus": "model",
        "model": r["model"],
        "log_loss": r["test_log_loss"],
        "brier": r["test_brier"],
        "roc_auc_ovr": r["test_roc_auc_ovr"],
        "f1_macro": r["test_f1_macro"],
        "accuracy": r["test_accuracy"],
    } for _, r in ms.iterrows()]

    # 3 baselines a dalt, 4 models a sota, cadascun ordenat per Log-Loss.
    cols = ["tipus", "model", "log_loss", "brier", "roc_auc_ovr", "f1_macro", "accuracy"]
    comparison = pd.DataFrame(
        sorted(baseline_rows, key=lambda r: r["log_loss"])
        + sorted(model_rows, key=lambda r: r["log_loss"]),
        columns=cols,
    )
    comparison.to_csv(f"{RESULTS_DIR}/metrics_comparison.csv", index=False)
    print("\n    Taula comparativa (baselines primer, models ordenats per Log-Loss):")
    print(comparison.round(4).to_string(index=False))

    pers = next(r for r in baseline_rows if r["model"] == "persistencia")
    best = next(r for r in model_rows if r["model"] == "HistGradientBoosting")
    print(f"\n    Guany del millor model vs persistència: "
          f"accuracy {best['accuracy'] - pers['accuracy']:+.4f}, "
          f"log_loss {best['log_loss'] - pers['log_loss']:+.4f} (negatiu = millor)")

    # --- Matriu de confusió i informe per classe del millor model ----------
    best_name = best["model"]
    p_best = proba_df[[f"proba_{best_name}_{k}" for k in [0, 1, 2]]].to_numpy()
    pred_best = p_best.argmax(axis=1)
    cm = confusion_matrix(y, pred_best, labels=[0, 1, 2])
    cmn = confusion_matrix(y, pred_best, labels=[0, 1, 2], normalize="true")
    pd.DataFrame(cm,
                 index=[f"real_{k}" for k in [0, 1, 2]],
                 columns=[f"predit_{k}" for k in [0, 1, 2]]).to_csv(
        f"{RESULTS_DIR}/confusion_matrix_best.csv")

    report = classification_report(y, pred_best, labels=[0, 1, 2], zero_division=0)
    with open(f"{RESULTS_DIR}/classification_report_best.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n    classification_report — {best_name}:\n{report}")

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j] * 100:.1f}% ({cm[i, j]})",
                    ha="center", va="center", fontsize=11,
                    color="white" if cmn[i, j] > 0.55 else "black")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xlabel("Clúster predit")
    ax.set_ylabel("Clúster real")
    ax.set_title(f"Matriu de confusió — {best_name}")
    fig.colorbar(im, ax=ax, label="Recall")
    fig.tight_layout()
    fig.savefig("plots/task2/confusion_matrix_best.pdf")
    fig.savefig("plots/task2/confusion_matrix_best.png", dpi=120)
    plt.close(fig)

    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    print(f"    Confusió més gran: real {i} -> predit {j}: "
          f"{cm[i, j]} dies ({cmn[i, j] * 100:.1f}% de la classe {i})")
    print(f"\n    Desat: {RESULTS_DIR}/metrics_comparison.csv")
    print(f"    Desat: {RESULTS_DIR}/confusion_matrix_best.csv")
    print(f"    Desat: {RESULTS_DIR}/classification_report_best.txt")
    print(f"    Desat: plots/task2/confusion_matrix_best.pdf")


def run_analysis() -> None:
    """Apartat 4: anàlisi temporal, per codi postal i diagnòstic de 2 -> 1.

    Només llegeix task2_dataset.parquet i test_probabilities.parquet.
    No reentrena res: la persistència ve de la matriu empírica compartida.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from sklearn.metrics import f1_score

    print("\n=== APARTAT 4: anàlisi temporal i per codi postal ===")
    os.makedirs("plots/task2", exist_ok=True)

    proba_df = pd.read_parquet(f"{RESULTS_DIR}/test_probabilities.parquet")
    ds = pl.read_parquet(f"{PROCESSED_DIR}/task2_dataset.parquet")
    cut = pl.date(*map(int, TEST_START.split("-")))
    train = ds.filter(pl.col("date") < cut)
    test = ds.filter(pl.col("date") >= cut)

    t_pd = test.select(["postalcode", "date", TARGET]).to_pandas()
    assert len(proba_df) == len(t_pd), "Mides diferents entre probabilitats i test"
    assert np.array_equal(pd.to_datetime(proba_df["date"]).to_numpy(),
                          pd.to_datetime(t_pd["date"]).to_numpy()), "date desalineat"
    assert np.array_equal(proba_df[TARGET].to_numpy(), t_pd[TARGET].to_numpy()), "cluster desalineat"

    y = proba_df[TARGET].to_numpy(dtype=int)
    postal = proba_df["postalcode"].astype(str).to_numpy()
    dates = pd.to_datetime(proba_df["date"])
    ym = dates.dt.to_period("M").astype(str).to_numpy()
    best_name = "HistGradientBoosting"
    pcols = [f"proba_{best_name}_{k}" for k in [0, 1, 2]]
    p_best = proba_df[pcols].to_numpy()
    pred_best = p_best.argmax(axis=1)
    p_persist, _, _ = persistence_probabilities(train, test)
    pred_persist = p_persist.argmax(axis=1)

    def sample_log_loss(p):
        """Log-loss per fila: exactament el que sklearn mitjana."""
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1))

    ll_best = sample_log_loss(p_best)
    ll_pers = sample_log_loss(p_persist)
    print(f"    Log-loss global verificat: model {ll_best.mean():.4f} | "
          f"persistència {ll_pers.mean():.4f}")

    # --- 1) Evolució mensual ------------------------------------------------
    monthly = pd.DataFrame({
        "year_month": ym,
        "model_ll": ll_best,
        "persist_ll": ll_pers,
        "model_acc": (pred_best == y).astype(float),
        "persist_acc": (pred_persist == y).astype(float),
    }).groupby("year_month").agg(
        n_rows=("model_ll", "size"),
        model_log_loss=("model_ll", "mean"),
        persistence_log_loss=("persist_ll", "mean"),
        model_accuracy=("model_acc", "mean"),
        persistence_accuracy=("persist_acc", "mean"),
    ).reset_index()
    # Cobertura esperada = dies del mes dins del tall x 21 codis postals.
    # No n'hi ha prou amb marcar només el primer i l'últim mes: 2024-07 té un
    # buit gran a les dades i cal assenyalar-lo també.
    first_day, last_day = pd.Timestamp(dates.min()).normalize(), pd.Timestamp(dates.max()).normalize()
    expected = []
    for m in monthly.year_month:
        per = pd.Period(m, freq="M")
        start = max(per.start_time, first_day)
        end = min(per.end_time.normalize(), last_day)
        expected.append(((end - start).days + 1) * 21)
    monthly["expected_rows"] = expected
    monthly["coverage"] = monthly["n_rows"] / monthly["expected_rows"]
    edges = [ym.min(), ym.max()]
    low_cov = monthly.loc[monthly.coverage < 0.9, "year_month"].tolist()
    monthly["is_partial"] = monthly["year_month"].isin(edges + low_cov)
    monthly.to_csv(f"{RESULTS_DIR}/metrics_by_month.csv", index=False)
    print(f"\n    Mensual: {len(monthly)} mesos ({monthly.year_month.iloc[0]} -> "
          f"{monthly.year_month.iloc[-1]}); parcials "
          f"{monthly.loc[monthly.is_partial, 'year_month'].tolist()}")
    if low_cov:
        print(f"    [avís] Cobertura <90% per buits de dades: {low_cov}")

    xm = np.arange(len(monthly))
    labels_m = [f"{v}*" if p else v for v, p in
                zip(monthly.year_month, monthly.is_partial)]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(xm, monthly.model_log_loss, "o-", label=best_name, color="#1f77b4")
    axes[0].plot(xm, monthly.persistence_log_loss, "s--", label="persistència", color="#ff7f0e")
    axes[0].set_ylabel("Log-Loss (més baix = millor)")
    axes[0].set_title("Evolució mensual: model vs persistència")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(xm, monthly.model_accuracy, "o-", label=best_name, color="#1f77b4")
    axes[1].plot(xm, monthly.persistence_accuracy, "s--", label="persistència", color="#ff7f0e")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(labels_m, rotation=60, ha="right", fontsize=8)
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    partial_txt = ", ".join(
        f"{r.year_month} ({int(r.n_rows)} files, {r.coverage:.0%} cobertura)"
        for r in monthly[monthly.is_partial].itertuples()
    )
    fig.text(0.5, 0.01, f"* Mesos parcials (tall o buits): {partial_txt}. "
             "n_rows = files; cobertura = files / (dies x 21 codis).", ha="center", fontsize=8)
    fig.tight_layout(rect=[0, 0.045, 1, 1])
    fig.savefig("plots/task2/temporal_performance.pdf")
    fig.savefig("plots/task2/temporal_performance.png", dpi=110)
    plt.close(fig)

    # --- 2) Rendiment per codi postal --------------------------------------
    lag_test = test["cluster_lag_1"].cast(pl.Int32).to_numpy().astype(int)
    gaps_lag7 = test["gap_days_lag7"].cast(pl.Float64).to_numpy()

    postal_rows = []
    for cp in sorted(set(postal)):
        m = postal == cp
        yc, predc = y[m], pred_best[m]
        err21 = int(((yc == 2) & (predc == 1)).sum())
        n_true2 = int((yc == 2).sum())
        g = gaps_lag7[m]
        gv = g[~np.isnan(g)]
        postal_rows.append({
            "postalcode": cp,
            "n_rows": int(m.sum()),
            "log_loss": float(ll_best[m].mean()),
            "accuracy": float((predc == yc).mean()),
            "f1_macro": f1_score(yc, predc, labels=[0, 1, 2],
                                 average="macro", zero_division=0),
            "err_2_to_1": err21,
            "err_2_to_1_pct_of_true2": 100 * err21 / n_true2 if n_true2 else np.nan,
            "transition_rate": float((yc != lag_test[m]).mean()),
            "pct_gap_days_lag7_gt7": 100 * float(np.mean(gv > 7)) if len(gv) else np.nan,
        })
    postal_df = pd.DataFrame(postal_rows).sort_values("log_loss", ascending=False)
    postal_df.to_csv(f"{RESULTS_DIR}/metrics_by_postalcode.csv", index=False)
    print(f"    Codi postal amb pitjor Log-Loss: {postal_df.iloc[0].postalcode} "
          f"({postal_df.iloc[0].log_loss:.4f})")

    plot_df = postal_df.sort_values("log_loss")  # barh: el pitjor queda a dalt
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    ax = axes[0]
    bars = ax.barh(plot_df.postalcode, plot_df.log_loss, color="#4c72b0")
    ax.set_xlabel("Log-Loss")
    ax.set_title("Log-Loss per codi postal (pitjor -> millor)")
    for bar, tr in zip(bars, plot_df.transition_rate):
        ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2,
                f"trans {tr:.0%}", va="center", fontsize=8)
    ax.grid(alpha=0.3, axis="x")

    ax = axes[1]
    sc = ax.scatter(postal_df.transition_rate, postal_df.log_loss,
                    s=45, c=postal_df.pct_gap_days_lag7_gt7,
                    cmap="YlOrRd", edgecolors="k", linewidths=0.4)
    for _, r in postal_df.head(3).iterrows():
        ax.annotate(r.postalcode, (r.transition_rate, r.log_loss),
                    textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.set_xlabel("Taxa de transició (cluster_t != cluster_{t-1})")
    ax.set_ylabel("Log-Loss")
    ax.set_title("Difficultat vs inèrcia (color = % talls llargs)")
    fig.colorbar(sc, ax=ax, label="% gap_days_lag7 > 7")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("plots/task2/postalcode_performance.pdf")
    fig.savefig("plots/task2/postalcode_performance.png", dpi=110)
    plt.close(fig)

    # --- 3) Probabilitats apilades, mateixa finestra per a fàcil i difícil --
    difficult = postal_df.iloc[0].postalcode
    easy = postal_df.iloc[-1].postalcode
    sub_d = proba_df[postal == difficult].reset_index(drop=True)
    dates_d = pd.to_datetime(sub_d["date"]).to_numpy()
    trans_d = (sub_d[TARGET].to_numpy(dtype=int) !=
               lag_test[postal == difficult]).astype(int)
    best_n, best_i = -1, 0
    for i in range(len(dates_d)):
        hi = dates_d[i] + np.timedelta64(30, "D")
        n = int(trans_d[(dates_d >= dates_d[i]) & (dates_d < hi)].sum())
        if n > best_n:
            best_n, best_i = n, i
    lo, hi = dates_d[best_i], dates_d[best_i] + np.timedelta64(30, "D")
    print(f"    Finestra comuna: {str(lo)[:10]} -> {str(hi)[:10]} "
          f"({best_n} transicions a {difficult}) | contrast amb {easy}")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    for ax, cp, tag in zip(axes, [difficult, easy], ["pitjor", "millor"]):
        s = proba_df[postal == cp].reset_index(drop=True)
        s_dates = pd.to_datetime(s["date"]).to_numpy()
        s = s[(s_dates >= lo) & (s_dates < hi)].reset_index(drop=True)
        pp = s[pcols].to_numpy()
        yc = s[TARGET].to_numpy(dtype=int)
        pr = pp.argmax(axis=1)
        xx = np.arange(len(s))
        ax.bar(xx, pp[:, 0], color="#8dd3c7", label="C0")
        ax.bar(xx, pp[:, 1], bottom=pp[:, 0], color="#80b1d3", label="C1")
        ax.bar(xx, pp[:, 2], bottom=pp[:, 0] + pp[:, 1], color="#fdb462", label="C2")
        cc = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        ax.scatter(xx, np.full(len(s), 1.04), c=[cc[k] for k in yc], s=30, zorder=5)
        err = pr != yc
        ax.scatter(xx[err], np.full(int(err.sum()), 1.04), s=130,
                   facecolors="none", edgecolors="red", linewidths=1.8, zorder=6)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("P(clúster)")
        ax.set_title(f"{cp} ({tag}) — errors {int(err.sum())}/{len(s)}")
        ax.set_xticks(xx[::4])
        ax.set_xticklabels([str(d)[:10] for d in s["date"].iloc[::4]],
                           rotation=45, ha="right", fontsize=8)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                      markersize=8, label=f"real C{k}") for k, c in enumerate(cc)]
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
                          markeredgecolor="red", markersize=10, label="error"))
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig("plots/task2/daily_probabilities_example.pdf")
    fig.savefig("plots/task2/daily_probabilities_example.png", dpi=110)
    plt.close(fig)

    # --- 4) Diagnòstic ràpid de la confusió 2 -> 1 -------------------------
    e21 = (y == 2) & (pred_best == 1)
    ok2 = (y == 2) & (pred_best == 2)
    lines = []
    lines.append(f"Errors 2 -> 1: {int(e21.sum())} dies")
    lines.append("\nMesos amb més errors 2 -> 1:")
    for m, n in pd.Series(ym[e21]).value_counts().head(5).items():
        lines.append(f"  {m}: {n}")
    lines.append("\nCodis postals amb més errors 2 -> 1:")
    for cp, n in pd.Series(postal[e21]).value_counts().head(3).items():
        lines.append(f"  {cp}: {n}")
    p2_err = float(p_best[e21, 2].mean())
    p2_ok = float(p_best[ok2, 2].mean())
    # NO comparar P(C1) >= P(C2): en un error 2->1 l'argmax és 1, això és una
    # tautologia (100% per definició). El que demostra incertesa és que la
    # pròpia classe guanyadora té una probabilitat baixa.
    p1_err = float(p_best[e21, 1].mean())
    p1_low = int((p_best[e21, 1] < 0.80).sum())
    lines.append(f"\nP(C2) mitjana en errors 2->1: {p2_err:.4f}")
    lines.append(f"P(C2) mitjana en dies C2 encertats: {p2_ok:.4f}")
    lines.append(f"P(C1) mitjana en errors 2->1: {p1_err:.4f}")
    lines.append(f"Errors amb P(C1) < 0.80 (incertesa): {p1_low} "
                 f"({100 * p1_low / e21.sum():.1f}%)")
    lines.append("Lectura: el model baixa P(C2) de 0,91 a 0,29 i la classe "
                 "guanyadora només arriba a 0,70 de mitjana; són errors "
                 "d'incertesa, no d'excés de confiança.")
    text = "\n".join(lines) + "\n"
    with open(f"{RESULTS_DIR}/confusion_2_to_1_diagnostic.txt", "w", encoding="utf-8") as f:
        f.write(text)
    print("\n    Diagnòstic 2 -> 1:\n" + text)
    for name in ["metrics_by_month.csv", "metrics_by_postalcode.csv"]:
        print(f"    Desat: {RESULTS_DIR}/{name}")
    for name in ["temporal_performance.pdf", "postalcode_performance.pdf",
                 "daily_probabilities_example.pdf"]:
        print(f"    Desat: plots/task2/{name}")


def run_interpret() -> None:
    """Apartat 5: calibratge i importància de variables, sense GridSearchCV.

    Refà el HistGradientBoosting guanyador amb els seus millors paràmetres i
    compara calibratge temporal (CV per dates i holdout) amb el model base.
    Després calcula importància per permutació individual i per blocs.
    """
    import ast
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import CalibratedClassifierCV, calibration_curve
    try:
        from sklearn.frozen import FrozenEstimator
    except ImportError:
        FrozenEstimator = None  # scikit-learn < 1.6 uses cv="prefit"
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import log_loss

    print("\n=== APARTAT 5: calibratge i importància ===")
    os.makedirs("plots/task2", exist_ok=True)

    proba_df = pd.read_parquet(f"{RESULTS_DIR}/test_probabilities.parquet")
    ds = pl.read_parquet(f"{PROCESSED_DIR}/task2_dataset.parquet")
    cut = pl.date(*map(int, TEST_START.split("-")))
    train = ds.filter(pl.col("date") < cut)
    test = ds.filter(pl.col("date") >= cut)

    t_pd = test.select(["postalcode", "date", TARGET]).to_pandas()
    assert np.array_equal(pd.to_datetime(proba_df["date"]).to_numpy(),
                          pd.to_datetime(t_pd["date"]).to_numpy()), "date desalineat"
    assert np.array_equal(proba_df[TARGET].to_numpy(), t_pd[TARGET].to_numpy()), "cluster desalineat"

    y_test = proba_df[TARGET].to_numpy(dtype=int)
    feature_cols = [c for c in ds.columns if c not in EXCLUDE_COLS]
    df = ds.with_columns([pl.col(c).cast(pl.Utf8) for c in CAT_COLS if c in ds.columns])
    X_train = df.filter(pl.col("date") < cut).select(feature_cols).to_pandas()
    X_test = df.filter(pl.col("date") >= cut).select(feature_cols).to_pandas()
    y_train = train[TARGET].cast(pl.Int32).to_numpy().astype(int)
    train_dates = train["date"].to_numpy()

    # --- Refit net amb best_params ------------------------------------------
    ms = pd.read_csv(f"{RESULTS_DIR}/model_selection.csv")
    raw_params = ast.literal_eval(
        ms.loc[ms["model"] == "HistGradientBoosting", "best_params"].iloc[0])
    params = {(k[7:] if k.startswith("model__") else k): v for k, v in raw_params.items()}
    preprocessor, _, _ = build_preprocessor(feature_cols)
    pipeline = Pipeline([("prep", preprocessor),
                         ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE))])
    pipeline.set_params(**params)
    pipeline.fit(X_train, y_train)
    classes = pipeline.named_steps["clf"].classes_
    order = [list(classes).index(c) for c in [0, 1, 2]]

    def proba_of(est, X):
        return est.predict_proba(X)[:, order]

    def ll_of(est):
        return float(log_loss(y_test, proba_of(est, X_test), labels=[0, 1, 2]))

    ll_base = ll_of(pipeline)
    expected_ll = float(
        ms.loc[ms["model"] == "HistGradientBoosting", "test_log_loss"].iloc[0]
    )
    print(f"    Refit amb {params} -> Log-Loss test {ll_base:.6f} "
          f"(esperat {expected_ll:.6f} segons apartat 2)")
    assert abs(ll_base - expected_ll) < 1e-3, "El refit no reprodueix el model de l'apartat 2"

    def ece_multiclass(y, P, n_bins=10):
        """ECE OvR macro. Cada bin es pondera amb la seva fracció real n_b/N,
        no amb una mitjana simple (els bins quantílics no són iguals)."""
        per_class = []
        for k in range(3):
            p = P[:, k]
            yb = (y == k).astype(int)
            edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))[1:-1]
            binned = np.digitize(p, edges)
            err = 0.0
            for j in np.unique(binned):
                m = binned == j
                err += m.mean() * abs(yb[m].mean() - p[m].mean())
            per_class.append(float(err))
        return float(np.mean(per_class)), per_class

    # --- Calibratge ---------------------------------------------------------
    splits = list(DateBlockTimeSeriesSplit(5).split(X_train, y_train, groups=train_dates))
    variants = {"base": pipeline}
    for method in ["sigmoid", "isotonic"]:
        # cv = llista d'índexs per dates senceres; ensemble=True (defecte)
        # entrena un model per fold i en fa la mitjana, sense leakage.
        cal = CalibratedClassifierCV(estimator=pipeline, method=method,
                                     cv=splits, ensemble=True)
        cal.fit(X_train, y_train)
        variants[f"cv_{method}"] = cal

    # Holdout temporal: train fins a 2023-03, calibratge 2023-03 -> 2023-09.
    pre_cut = pl.date(2023, 3, 18)
    X_pre = df.filter(pl.col("date") < pre_cut).select(feature_cols).to_pandas()
    y_pre = train.filter(pl.col("date") < pre_cut)[TARGET].cast(pl.Int32).to_numpy().astype(int)
    X_cal = df.filter((pl.col("date") >= pre_cut) & (pl.col("date") < cut)) \
               .select(feature_cols).to_pandas()
    y_cal = train.filter((pl.col("date") >= pre_cut) & (pl.col("date") < cut)) \
                 [TARGET].cast(pl.Int32).to_numpy().astype(int)
    base_pre = Pipeline([("prep", build_preprocessor(feature_cols)[0]),
                         ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE))])
    base_pre.set_params(**params)
    base_pre.fit(X_pre, y_pre)
    variants["base_holdout"] = base_pre
    # sklearn 1.10 ja no accepta cv="prefit": amb FrozenEstimator cal passar un
    # splitter sobre les dades de calibratge. FrozenEstimator ignora el train
    # del split, així que train i calib poden ser els mateixos índexs.
    holdout_split = [(np.arange(len(X_cal)), np.arange(len(X_cal)))]
    for method in ["sigmoid", "isotonic"]:
        if FrozenEstimator is not None:
            cal_h = CalibratedClassifierCV(estimator=FrozenEstimator(base_pre),
                                           method=method, cv=holdout_split)
        else:
            # scikit-learn < 1.6 calibrates a pre-fitted estimator with cv="prefit".
            cal_h = CalibratedClassifierCV(estimator=base_pre,
                                           method=method, cv="prefit")
        cal_h.fit(X_cal, y_cal)
        variants[f"holdout_{method}"] = cal_h

    cal_rows, cal_probas = [], {}
    for name, est in variants.items():
        P = proba_of(est, X_test)
        ll = float(log_loss(y_test, P, labels=[0, 1, 2]))
        brier = brier_multiclass(P, y_test)
        ece, ece_k = ece_multiclass(y_test, P)
        cal_rows.append({"variant": name, "log_loss": ll, "brier": brier,
                         "ece_ovr_macro": ece,
                         "ece_c0": ece_k[0], "ece_c1": ece_k[1], "ece_c2": ece_k[2]})
        cal_probas[name] = P
        print(f"    {name:16} Log-Loss={ll:.4f}  Brier={brier:.4f}  ECE={ece:.4f}")
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(f"{RESULTS_DIR}/calibration_metrics.csv", index=False)
    best_cal = cal_df.loc[cal_df.log_loss.idxmin(), "variant"]
    print(f"    Millor variant: {best_cal} "
          f"({'es manté el model base' if best_cal == 'base' else 'calibratge post-hoc'})")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for k, ax in enumerate(axes):
        ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="perfecte")
        for name, color in [("base", "#1f77b4"), ("cv_sigmoid", "#ff7f0e"),
                            ("holdout_sigmoid", "#2ca02c")]:
            pt, pp = calibration_curve((y_test == k).astype(int),
                                       cal_probas[name][:, k],
                                       n_bins=10, strategy="quantile")
            ece_k = cal_df.loc[cal_df.variant == name, f"ece_c{k}"].iloc[0]
            ax.plot(pp, pt, "o-", color=color, label=f"{name} (ECE {ece_k:.3f})")
        ax.set_xlabel("Probabilitat predita")
        ax.set_ylabel("Fracció real")
        ax.set_title(f"Clúster {k}")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Diagrama de fiabilitat (One-vs-Rest)")
    fig.tight_layout()
    fig.savefig("plots/task2/calibration_curves.pdf")
    fig.savefig("plots/task2/calibration_curves.png", dpi=110)
    plt.close(fig)

    # --- Importància per permutació ----------------------------------------
    perm = permutation_importance(pipeline, X_test, y_test,
                                  scoring="neg_log_loss", n_repeats=10,
                                  random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.DataFrame({"feature": feature_cols,
                        "importance": perm.importances_mean,
                        "std": perm.importances_std}) \
              .sort_values("importance", ascending=False)
    imp.to_csv(f"{RESULTS_DIR}/permutation_importance.csv", index=False)
    print("\n    Top 10 variables individuals (augment de Log-Loss):")
    print(imp.head(10).round(4).to_string(index=False))

    clim = ["airtemperature", "temp_min", "temp_max", "temp_range",
            "relativehumidity", "totalprecipitation", "ghi", "sunelevation", "windspeed"]
    calblocks = ["month", "weekday", "is_weekend", "month_sin", "month_cos",
                 "weekday_sin", "weekday_cos"]
    lags = ["cluster_lag_1", "cluster_lag_7", "consumption_lag_1",
            "consumption_rolling_7d", "gap_days", "gap_days_lag7"]
    structure = [c for c in feature_cols if c not in clim + calblocks + lags]
    blocks = {"Historial/Lags": lags, "Clima": clim,
              "Calendari": calblocks, "Estructura/Codi postal": structure}
    flat = [c for cols in blocks.values() for c in cols]
    assert len(flat) == len(set(flat)) == len(feature_cols), "Els blocs no cobreixen les 43 features"
    assert set(flat) == set(feature_cols), "Hi ha variables fora dels blocs"
    print(f"    Blocs verificats: {len(blocks)} blocs cobreixen {len(flat)} columnes")

    base_score = float(log_loss(y_test, proba_of(pipeline, X_test), labels=[0, 1, 2]))
    rng = np.random.default_rng(RANDOM_STATE)
    block_rows = []
    for name, cols in blocks.items():
        scores = []
        for _ in range(10):
            Xp = X_test.copy()
            idx = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].iloc[idx].to_numpy()
            scores.append(float(log_loss(y_test, proba_of(pipeline, Xp),
                                         labels=[0, 1, 2])) - base_score)
        block_rows.append({"block": name, "n_features": len(cols),
                           "importance": float(np.mean(scores)),
                           "std": float(np.std(scores))})
    block_df = pd.DataFrame(block_rows).sort_values("importance", ascending=False)
    block_df.to_csv(f"{RESULTS_DIR}/permutation_importance_blocks.csv", index=False)
    print("\n    Importància per blocs (augment de Log-Loss):")
    print(block_df.round(4).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    top = imp.head(15).iloc[::-1]
    axes[0].barh(top.feature, top.importance, xerr=top["std"], color="#4c72b0", alpha=0.85)
    axes[0].set_title("Importància individual (top 15, ΔLog-Loss)")
    axes[0].grid(alpha=0.3, axis="x")
    bb = block_df.iloc[::-1]
    axes[1].barh(bb.block, bb.importance, xerr=bb["std"], color="#c44e52", alpha=0.85)
    axes[1].set_title("Importància per blocs (ΔLog-Loss)")
    axes[1].grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig("plots/task2/permutation_importance.pdf")
    fig.savefig("plots/task2/permutation_importance.png", dpi=110)
    plt.close(fig)
    for name in ["calibration_metrics.csv", "permutation_importance.csv",
                 "permutation_importance_blocks.csv"]:
        print(f"    Desat: {RESULTS_DIR}/{name}")
    print("    Desat: plots/task2/calibration_curves.pdf")
    print("    Desat: plots/task2/permutation_importance.pdf")


def main() -> None:
    print("[1/3] Construïnt el dataset de la Tasca 2 ...")
    df = build_dataset()
    print(f"    Shape final: {df.shape[0]:,} files x {df.shape[1]} columnes")
    print(f"    Dates: {df['date'].min()} -> {df['date'].max()}")
    print(f"    Codis postals: {df['postalcode'].n_unique()}")
    print(f"    Columnes: {df.columns}")
    print(f"    Tipus lags clúster: {df.schema['cluster_lag_1']}, {df.schema['cluster_lag_7']}")
    print(f"    gap_days > 1: {df.filter(pl.col('gap_days') > 1).height:,} files")
    print(f"    gap_days_lag7 > 7: {df.filter(pl.col('gap_days_lag7') > 7).height:,} files "
          "(punt cec que gap_days no veu)")

    print("\n[2/3] Partició cronològica ...")
    train, test = chronological_split(df)
    print(f"    Train: {train.height:,} files | {train['date'].min()} -> {train['date'].max()}")
    print(f"    Test : {test.height:,} files | {test['date'].min()} -> {test['date'].max()}")
    print("    Distribució de classes (train):")
    print(train[TARGET].value_counts().sort("cluster").to_pandas().to_string())
    print("    Distribució de classes (test):")
    print(test[TARGET].value_counts().sort("cluster").to_pandas().to_string())

    # Comprovació explícita: cap dia del train apareix al test.
    train_dates = set(train["date"].to_list())
    test_dates = set(test["date"].to_list())
    assert not (train_dates & test_dates), "Hi ha dates compartides entre train i test!"

    print("\n[3/3] Desant el dataset ...")
    out = f"{PROCESSED_DIR}/task2_dataset.parquet"
    df.write_parquet(out)
    print(f"    Desat a: {out}")
    print("Apartat 1 completat. A continuació: pipelines, models i validació temporal.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "models":
        # Saltem la reconstrucció del dataset i llegim el parquet de l'apartat 1.
        run_models()
    elif len(sys.argv) > 1 and sys.argv[1] == "compare":
        run_comparison()
    elif len(sys.argv) > 1 and sys.argv[1] == "analyze":
        run_analysis()
    elif len(sys.argv) > 1 and sys.argv[1] == "interpret":
        run_interpret()
    else:
        main()
        run_models()
        run_comparison()
        run_analysis()
        run_interpret()
