"""Plot the municipal forecasts and validation scores from comparator.py."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "task3"
PLOTS = ROOT / "plots" / "task3"

BLUE = "#214D76"
ORANGE = "#C4541A"


def load_results():
    """Load the three CSV files without training the models again."""
    folds = pd.read_csv(RESULTS / "validation_folds.csv")
    ranking = pd.read_csv(RESULTS / "model_comparison.csv")
    test = pd.read_csv(RESULTS / "test_predictions.csv")

    test["origin"] = pd.to_datetime(test["origin"], utc=True)
    test["time"] = pd.to_datetime(test["time"], utc=True)

    # Each origin must contain the 96 municipal predictions exactly once.
    if test.empty or test[["origin", "time", "actual", "prediction"]].isna().any().any():
        raise ValueError("Check missing values in test_predictions.csv")

    for origin, rows in test.groupby("origin"):
        if sorted(rows["horizon"]) != list(range(1, 97)):
            raise ValueError(f"Expected horizons 1 to 96 for {origin}")

    return folds, ranking, test.sort_values(["origin", "horizon"])


def save_plot(fig, filename):
    """Save a high-resolution image for the report."""
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(ranking):
    """Compare mean validation errors. Lower values are better."""
    ranking = ranking.sort_values("MAE", ascending=False)
    scores = ranking.set_index("model")[["MAE", "RMSE"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    scores.plot.barh(ax=ax, color=[BLUE, ORANGE], width=0.75)
    ax.set_title("Error mitjà de validació per model", pad=14)
    ax.set_xlabel("Error (kWh)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    save_plot(fig, "model_comparison.png")


def plot_validation_folds(folds):
    """Show whether each model performs consistently over time."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for model, rows in folds.groupby("model"):
        rows = rows.sort_values("fold")
        ax.plot(rows["fold"], rows["MAE"], marker="o", label=model)

    ax.set_title("Evolució del MAE durant la validació temporal", pad=14)
    ax.set_xticks(sorted(folds["fold"].unique()))
    ax.set_xlabel("Partició temporal")
    ax.set_ylabel("MAE municipal (kWh)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    save_plot(fig, "validation_folds.png")


def plot_forecast(test, origin=None):
    """Use one origin to avoid mixing overlapping forecasts."""
    if origin is None:
        origin = test["origin"].min()
    else:
        origin = pd.to_datetime(origin, utc=True)

    rows = test[test["origin"] == origin].sort_values("time")
    if rows.empty:
        raise ValueError(f"No forecast for {origin}")

    model = rows["model"].iloc[0]
    start = origin.strftime("%d/%m/%Y %H:%M UTC")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(rows["horizon"], rows["actual"], color=BLUE, label="Consum real")
    ax.plot(rows["horizon"], rows["prediction"], "--", color=ORANGE,
            label="Predicció", linewidth=2)
    ax.set_title(f"Consum de Lleida durant 96 hores\n{model} · Inici {start}", pad=12)
    ax.set_xlabel("Horitzó de predicció (hores)")
    ax.set_ylabel("Consum municipal (kWh)")
    ax.set_xticks([1, 12, 24, 36, 48, 60, 72, 84, 96])
    ax.set_xlim(1, 96)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    save_plot(fig, "forecast_96h.png")


def plot_error_by_horizon(test):
    """Average absolute errors across all test origins at each horizon."""
    errors = (test["actual"] - test["prediction"]).abs()
    mae = errors.groupby(test["horizon"]).mean()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(mae.index, mae.values, color=BLUE)
    ax.fill_between(mae.index, mae.values, color=BLUE, alpha=0.1)
    ax.set_title("Error mitjà per horitzó de predicció · Conjunt de test", pad=14)
    ax.set_xlabel("Horitzó de predicció (hores)")
    ax.set_ylabel("MAE municipal (kWh)")
    ax.set_xticks([1, 12, 24, 36, 48, 60, 72, 84, 96])
    ax.set_xlim(1, 96)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    save_plot(fig, "error_by_horizon.png")


def main():
    folds, ranking, test = load_results()
    plot_model_comparison(ranking)
    plot_validation_folds(folds)
    plot_forecast(test)
    plot_error_by_horizon(test)
    print("Plots saved in", PLOTS)


if __name__ == "__main__":
    main()
