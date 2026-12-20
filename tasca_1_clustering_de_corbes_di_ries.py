"""
clustering.py
Tasca 1: Identificació de corbes de càrrega diàries comunes a Lleida.

Inclou:
1. Comparativa de representacions: consum percentual vs. absolut i agregació horària (1h vs. 3h).
2. Comparativa d'escalats: NoScaling, MinMaxScaler i StandardScaler.
3. Comparativa d'algorismes: AgglomerativeClustering (ward, complete, average) i KMeans.
4. Avaluació multimètrica: Silhouette, Davies-Bouldin, Calinski-Harabasz i Inèrcia (colze).
5. Reducció de dimensionalitat amb PCA (projecció 2D + anàlisi de càrregues/loadings).
6. Interpretació temporal (mes, dia de la setmana) i espacial (codi postal) dels clústers.
7. Exportació de les etiquetes definitives per a la Tasca 2.
"""

import os
import warnings
import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

from preparaci_i_neteja_de_dades import load_processed_data, PROCESSED_DIR
from utils import plot_dendrogram, plot_daily_load_curves_with_centroids_to_pdf

warnings.filterwarnings("ignore")

PLOTS_DIR = os.path.join("plots", "task1")
RESULTS_DIR = "results"
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

RANDOM_STATE = 42
# La graella d'experiments avalua desenes de models. Amb 22.114 dies,
# AgglomerativeClustering construeix una matriu de distancies completa per
# cada ajust i el procés es allarga massa. Per a la comparativa fem servir
# una mostra fixa i reproducible; el model final, el PCA i la interpretació
# es calculen amb tots els dies.
EXPERIMENT_SAMPLE_SIZE = 2500


def build_daily_matrix(
    consumption: pl.DataFrame,
    n_hours: int = 3,
    mode: str = "percentage",
) -> pd.DataFrame:
    """
    Construeix la matriu ampla (postalcode, date) x franges horàries.

    Parameters
    ----------
    consumption : pl.DataFrame
        Dataset net de consum horari.
    n_hours : int
        Mida del bloc horari (1 = 24 columnes horàries, 3 = 8 blocs de 3 hores).
    mode : str
        'percentage' (% del consum diari) o 'absolute' (consum en kWh per bloc).
    """
    if mode == "percentage":
        daily_tot = consumption.group_by(["postalcode", "date"]).agg(
            (pl.col("consumption_filtered").mean() * 24).alias("daily_consumption")
        )
        consumption_long = (
            consumption.join(daily_tot, on=["postalcode", "date"])
            .with_columns(
                (((pl.col("localtime").dt.hour() / n_hours).floor()) * n_hours)
                .cast(pl.Int32)
                .alias("hour_block")
            )
            .group_by(["postalcode", "hour_block", "date", "daily_consumption"])
            .agg((pl.col("consumption_filtered").mean() * n_hours).alias("block_kwh"))
            .with_columns(
                (pl.col("block_kwh") * 100.0 / pl.col("daily_consumption")).alias("value")
            )
        )
    elif mode == "absolute":
        consumption_long = (
            consumption.with_columns(
                (((pl.col("localtime").dt.hour() / n_hours).floor()) * n_hours)
                .cast(pl.Int32)
                .alias("hour_block")
            )
            .group_by(["postalcode", "hour_block", "date"])
            .agg((pl.col("consumption_filtered").mean() * n_hours).alias("value"))
        )
    else:
        raise ValueError("mode ha de ser 'percentage' o 'absolute'")

    wide = (
        consumption_long.sort(["postalcode", "date", "hour_block"])
        .select(["postalcode", "date", "hour_block", "value"])
        .pivot(index=["postalcode", "date"], on="hour_block", values="value")
        .to_pandas()
    )
    wide.set_index(["postalcode", "date"], inplace=True)
    # Ordenem les columnes numèricament (0, 3, 6, ..., 21)
    wide = wide[sorted(wide.columns, key=lambda c: int(c))]
    # Eliminem dies incomplets o amb NaN (fruit d'outliers filtrats)
    wide = wide.dropna(axis=0)
    return wide


def scale_matrix(df_wide: pd.DataFrame, scaling: str) -> pd.DataFrame:
    """Aplica l'escalat seleccionat conservant índexs i noms de columnes."""
    if scaling == "NoScaling":
        return df_wide.copy()
    if scaling == "MinMax":
        scaler = MinMaxScaler()
    elif scaling == "Standard":
        scaler = StandardScaler()
    else:
        raise ValueError(f"Escalat desconegut: {scaling}")

    scaled_values = scaler.fit_transform(df_wide.values)
    return pd.DataFrame(scaled_values, columns=df_wide.columns, index=df_wide.index)


def run_experiments(
    consumption: pl.DataFrame,
    k_range: list[int] = list(range(2, 10)),
) -> pd.DataFrame:
    """
    Executa una graella sistemàtica d'experiments comparant:
    - Representació (percentage vs absolute, n_hours=3 vs n_hours=1)
    - Escalat (NoScaling, MinMax, Standard)
    - Algorisme (KMeans, Hierarchical Ward, Complete, Average)
    """
    records = []

    representations = [
        ("percentage", 3),
        ("percentage", 1),
        ("absolute", 3),
    ]
    scalings = ["NoScaling", "MinMax", "Standard"]

    for mode, n_hours in representations:
        print(f"\n--- Preparant matriu: mode={mode}, n_hours={n_hours} ---")
        base_wide = build_daily_matrix(consumption, n_hours=n_hours, mode=mode)
        print(f"    Dies vàlids sense NaN: {len(base_wide):,} | Columnes: {base_wide.shape[1]}")

        for scaling in scalings:
            X_df = scale_matrix(base_wide, scaling)
            if len(X_df) > EXPERIMENT_SAMPLE_SIZE:
                X_exp = X_df.sample(n=EXPERIMENT_SAMPLE_SIZE, random_state=RANDOM_STATE)
            else:
                X_exp = X_df
            X = X_exp.values

            # Per accelerar la comparativa en representacions secundàries,
            # executem tots els algorismes a la principal (percentage, 3h)
            # i KMeans + Ward a les secundàries.
            algorithms = [
                ("KMeans", None),
                ("Hierarchical_Ward", "ward"),
            ]
            if mode == "percentage" and n_hours == 3:
                algorithms.extend(
                    [
                        ("Hierarchical_Complete", "complete"),
                        ("Hierarchical_Average", "average"),
                    ]
                )

            for alg_name, linkage in algorithms:
                for k in k_range:
                    if alg_name == "KMeans":
                        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
                        labels = model.fit_predict(X)
                        inertia = float(model.inertia_)
                    else:
                        model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
                        labels = model.fit_predict(X)
                        inertia = np.nan

                    sil = silhouette_score(X, labels)
                    db = davies_bouldin_score(X, labels)
                    ch = calinski_harabasz_score(X, labels)

                    # Mida mínima de clúster (per detectar clústers residuals d'outliers)
                    _, counts = np.unique(labels, return_counts=True)
                    min_cluster_pct = (counts.min() / len(labels)) * 100.0

                    records.append(
                        {
                            "mode": mode,
                            "n_hours": n_hours,
                            "scaling": scaling,
                            "algorithm": alg_name,
                            "k": k,
                            "silhouette": round(sil, 4),
                            "davies_bouldin": round(db, 4),
                            "calinski_harabasz": round(ch, 2),
                            "inertia": round(inertia, 2) if not np.isnan(inertia) else np.nan,
                            "min_cluster_pct": round(min_cluster_pct, 2),
                        }
                    )

    results_df = pd.DataFrame(records)
    csv_path = os.path.join(RESULTS_DIR, "task1_clustering_metrics.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\nTaula d'experiments desada a: {csv_path}")
    return results_df


def plot_metric_comparisons(results_df: pd.DataFrame) -> None:
    """Genera gràfiques comparatives de Silhouette, Davies-Bouldin i mètode del colze."""
    sub = results_df[(results_df["mode"] == "percentage") & (results_df["n_hours"] == 3)]

    # 1. Comparativa d'algorismes amb MinMaxScaling
    sub_mm = sub[sub["scaling"] == "MinMax"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for alg in sub_mm["algorithm"].unique():
        df_a = sub_mm[sub_mm["algorithm"] == alg]
        axes[0].plot(df_a["k"], df_a["silhouette"], marker="o", label=alg)
        axes[1].plot(df_a["k"], df_a["davies_bouldin"], marker="s", label=alg)

    axes[0].set_title("Silhouette Score vs. k (Percentage 3h, MinMax)")
    axes[0].set_xlabel("Nombre de clústers (k)")
    axes[0].set_ylabel("Silhouette Score (més alt = millor)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Davies-Bouldin Index vs. k (Percentage 3h, MinMax)")
    axes[1].set_xlabel("Nombre de clústers (k)")
    axes[1].set_ylabel("Davies-Bouldin (més baix = millor)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "comparison_algorithms_minmax.pdf"))
    plt.close()

    # 2. Comparativa d'escalats per KMeans + mètode del colze
    sub_km = sub[sub["algorithm"] == "KMeans"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for sc in sub_km["scaling"].unique():
        df_s = sub_km[sub_km["scaling"] == sc]
        axes[0].plot(df_s["k"], df_s["silhouette"], marker="o", label=sc)
        if sc == "MinMax":
            axes[1].plot(df_s["k"], df_s["inertia"], marker="o", color="tab:blue", label="MinMax")

    axes[0].set_title("Impacte de l'escalat en KMeans (Percentage 3h)")
    axes[0].set_xlabel("Nombre de clústers (k)")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Mètode del colze — Inèrcia KMeans (MinMax)")
    axes[1].set_xlabel("Nombre de clústers (k)")
    axes[1].set_ylabel("Inèrcia (SSE)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "comparison_scaling_and_elbow.pdf"))
    plt.close()


def run_pca_analysis(
    X_df: pd.DataFrame,
    labels: np.ndarray,
    title_suffix: str,
) -> None:
    """
    Aplica PCA a 2 components per visualitzar la separació dels clústers
    i interpretar quines franges horàries expliquen cada component.
    """
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_df.values)
    var_exp = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Gràfic 1: Projecció 2D dels clústers
    unique_clusters = np.unique(labels)
    cmap = plt.colormaps["tab10"]
    for c in unique_clusters:
        mask = labels == c
        axes[0].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=10,
            alpha=0.45,
            color=cmap(c / max(len(unique_clusters), 1)),
            label=f"Cluster {c} (n={mask.sum():,})",
        )
    axes[0].set_title(f"Projecció PCA 2D dels clústers ({title_suffix})")
    axes[0].set_xlabel(f"PC1 ({var_exp[0]:.1f}% variància explicada)")
    axes[0].set_ylabel(f"PC2 ({var_exp[1]:.1f}% variància explicada)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(markerscale=2)

    # Gràfic 2: Loadings (pes de cada franja horària a PC1 i PC2)
    feature_names = [f"{col}h" for col in X_df.columns]
    x_pos = np.arange(len(feature_names))
    width = 0.35
    axes[1].bar(x_pos - width / 2, pca.components_[0], width, label=f"PC1 ({var_exp[0]:.1f}%)")
    axes[1].bar(x_pos + width / 2, pca.components_[1], width, label=f"PC2 ({var_exp[1]:.1f}%)")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(feature_names)
    axes[1].set_title("Càrregues (Loadings) de les franges horàries a PC1 i PC2")
    axes[1].set_xlabel("Franja horària")
    axes[1].set_ylabel("Pes del component")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pca_clusters_and_loadings.pdf"))
    plt.close()

    print(
        f"\n[PCA] Variància explicada -> PC1: {var_exp[0]:.2f}%, "
        f"PC2: {var_exp[1]:.2f}% (Total 2D: {var_exp.sum():.2f}%)"
    )


def interpret_clusters(clustering_results: pl.DataFrame) -> None:
    """
    Analitza la distribució dels clústers per mes, dia de la setmana i codi postal
    per donar significat físic i temporal a cada grup.
    """
    df = (
        clustering_results.with_columns(
            pl.col("date").dt.month().alias("month"),
            pl.col("date").dt.weekday().alias("weekday"),  # 1=Dl ... 7=Dg en Polars
        )
        .to_pandas()
    )

    weekday_map = {1: "Dl", 2: "Dt", 3: "Dc", 4: "Dj", 5: "Dv", 6: "Ds", 7: "Dg"}
    df["weekday_name"] = df["weekday"].map(weekday_map)

    ct_month = pd.crosstab(df["month"], df["cluster"], normalize="index") * 100
    ct_weekday = (
        pd.crosstab(df["weekday"], df["cluster"], normalize="index") * 100
    )
    ct_weekday.index = [weekday_map[i] for i in ct_weekday.index]
    ct_postal = pd.crosstab(df["postalcode"], df["cluster"], normalize="index") * 100

    with PdfPages(os.path.join(PLOTS_DIR, "cluster_interpretation.pdf")) as pdf:
        # 1. Distribució per mes
        ax = ct_month.plot(kind="bar", stacked=True, figsize=(11, 5), colormap="tab10")
        ax.set_title("Distribució percentual de clústers per mes de l'any")
        ax.set_xlabel("Mes")
        ax.set_ylabel("Percentatge de dies (%)")
        ax.legend(title="Clúster", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        pdf.savefig()
        plt.close()

        # 2. Distribució per dia de la setmana
        ax = ct_weekday.plot(kind="bar", stacked=True, figsize=(10, 5), colormap="tab10")
        ax.set_title("Distribució percentual de clústers per dia de la setmana")
        ax.set_xlabel("Dia de la setmana")
        ax.set_ylabel("Percentatge de dies (%)")
        ax.legend(title="Clúster", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        pdf.savefig()
        plt.close()

        # 3. Distribució per codi postal
        ax = ct_postal.plot(kind="bar", stacked=True, figsize=(12, 5.5), colormap="tab10")
        ax.set_title("Distribució percentual de clústers per codi postal")
        ax.set_xlabel("Codi postal")
        ax.set_ylabel("Percentatge de dies (%)")
        ax.legend(title="Clúster", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        pdf.savefig()
        plt.close()

    print("\n[Interpretació] Resum de dies per clúster:")
    print(df["cluster"].value_counts().sort_index().to_string())


def main() -> None:
    consumption, _, _, _ = load_processed_data()

    # 1. Executar tots els experiments i guardar la taula comparativa
    results_df = run_experiments(consumption, k_range=list(range(2, 10)))
    plot_metric_comparisons(results_df)

    # Mostrar el Top 10 configuracions amb millor Silhouette (mode percentual 3h)
    top_configs = (
        results_df[
            (results_df["mode"] == "percentage")
            & (results_df["n_hours"] == 3)
            & (results_df["min_cluster_pct"] >= 5.0)
        ]
        .sort_values("silhouette", ascending=False)
        .head(10)
    )
    print("\nTop 10 configuracions (Percentage 3h, sense clústers residuals <5%):")
    print(top_configs.to_string(index=False))

    # 2. Model final seleccionat (ajustable un cop reviseu la taula CSV i els gràfics)
    # Per defecte fem servir percentage + 3h + MinMax + KMeans (k=3) o Hierarchical Ward (k=3)
    BEST_K = 3
    BEST_SCALING = "MinMax"
    BEST_ALG = "KMeans"  # Podeu canviar a "Hierarchical_Ward" si dona millor interpretabilitat

    print(f"\nEntrenant model final: {BEST_ALG} | k={BEST_K} | scaling={BEST_SCALING} (percentage, 3h)")
    wide_df = build_daily_matrix(consumption, n_hours=3, mode="percentage")
    X_scaled_df = scale_matrix(wide_df, BEST_SCALING)

    if BEST_ALG == "KMeans":
        final_model = KMeans(n_clusters=BEST_K, n_init=20, random_state=RANDOM_STATE)
        final_labels = final_model.fit_predict(X_scaled_df.values)
    else:
        final_model = AgglomerativeClustering(
            n_clusters=BEST_K, compute_distances=True, linkage="ward"
        )
        final_labels = final_model.fit_predict(X_scaled_df.values)

        # Dendrograma només si el model final és jeràrquic
        plt.figure(figsize=(14, 7))
        plt.title(f"Dendrograma — Hierarchical Ward ({BEST_SCALING}, k={BEST_K})")
        plot_dendrogram(final_model, truncate_mode="lastp", p=BEST_K)
        plt.xlabel("Nombre de punts al node (o índex)")
        plt.ylabel("Distància Ward")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, f"final_dendrogram_k{BEST_K}.pdf"))
        plt.close()

    # 3. Anàlisi PCA sobre el model final
    run_pca_analysis(X_scaled_df, final_labels, title_suffix=f"{BEST_ALG}, k={BEST_K}, {BEST_SCALING}")

    # 4. Construir taula definitiva (postalcode, date, cluster) i desar-la per a la Tasca 2
    index_df = X_scaled_df.index.to_frame(index=False)
    clustering_results = pl.DataFrame(
        {
            "postalcode": index_df["postalcode"].astype(str),
            "date": index_df["date"],
            "cluster": final_labels,
        }
    ).with_columns(pl.col("date").cast(pl.Date))

    out_path = os.path.join(PROCESSED_DIR, "clustering_results.parquet")
    clustering_results.write_parquet(out_path)
    print(f"\nResultats del clustering desats a: {out_path}")

    # 5. Dibuixar les corbes diàries amb els centroides finals
    daily_tot = consumption.group_by(["postalcode", "date"]).agg(
        (pl.col("consumption_filtered").mean() * 24).alias("daily_consumption")
    )
    df_for_plot = (
        consumption.join(daily_tot, on=["postalcode", "date"])
        .with_columns(
            (pl.col("consumption_filtered") * 100.0 / pl.col("daily_consumption")).alias(
                "consumption_filtered"
            )
        )
        .join(clustering_results, on=["postalcode", "date"])
    )
    plot_daily_load_curves_with_centroids_to_pdf(
        df=df_for_plot,
        pdf_path=os.path.join(PLOTS_DIR, f"final_daily_load_curves_{BEST_ALG}_k{BEST_K}.pdf"),
        add_in_title=f"{BEST_ALG} ({BEST_SCALING}, k={BEST_K})",
    )

    # 6. Interpretació temporal i espacial
    interpret_clusters(clustering_results)
    print(f"\nTasca 1 finalitzada! Revisa tots els gràfics a '{PLOTS_DIR}/' i la taula a '{RESULTS_DIR}/'.")


if __name__ == "__main__":
    main()