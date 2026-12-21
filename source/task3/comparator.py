"""Compare 96-hour electricity forecasts for Lleida."""

from pathlib import Path

import numpy as np
import pandas as pd

import regression


# Limit the origins used to FIT the supervised models. Every origin still
# contributes all 21 postal codes and 96 horizons; validation and test
# periods are evaluated in full.
MAX_TRAIN_ORIGINS = 100


def limit_training_origins(mask, origins):
    """Keep at most MAX_TRAIN_ORIGINS evenly spaced origins in a train mask."""
    available = pd.Index(origins[mask].unique()).sort_values()
    if len(available) <= MAX_TRAIN_ORIGINS:
        return mask
    positions = np.linspace(0, len(available) - 1, MAX_TRAIN_ORIGINS).astype(int)
    return mask & origins.isin(available[positions])


def calculate_mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def calculate_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def calculate_metrics(y_true, y_pred):
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Check the number of predictions and actual values")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Missing or infinite consumption values")

    return {
        "MAE": calculate_mae(actual, predicted),
        "RMSE": calculate_rmse(actual, predicted)
    }


def create_temporal_splits(metadata, validation_origins, n_splits=3):
    """Expand training history before each validation block."""
    origins = sorted(validation_origins.unique())
    if len(origins) < n_splits:
        raise ValueError("Not enough validation origins. Reduce n_splits.")

    splits = []
    for block in np.array_split(np.arange(len(origins)), n_splits):
        start = origins[block[0]]
        end = origins[block[-1]]

        # All 96 targets of a training example must already be known.
        train = metadata["origin"] + pd.Timedelta(hours=96) <= start
        validation = metadata["origin"].between(start, end)
        if not train.any():
            raise ValueError("Not enough history before validation")
        splits.append((train, validation))

    return splits


def municipal_results(metadata, y_true, predictions):
    """Sum postal codes before calculating the error for each forecast hour."""
    rows = metadata.copy()
    rows["prediction"] = np.asarray(predictions)
    totals = regression.aggregate_predictions(rows)

    rows["prediction"] = np.asarray(y_true)
    actual = regression.aggregate_predictions(rows)
    actual = actual.rename(columns={"prediction": "actual"})

    return totals.merge(actual, on=["origin", "time", "horizon"], validate="1:1")


def evaluate_model(model, x_train, y_train, x_eval, y_eval, metadata):
    # The weekly baseline does not need training.
    if model is None:
        predictions = regression.seasonal_naive(x_eval)
    else:
        # Learn missing-value replacements from the training period only.
        medians = x_train.median()
        if medians.isna().any():
            missing = medians[medians.isna()].index.tolist()
            raise ValueError(f"No training data for columns: {missing}")

        regression.train_model(model, x_train.fillna(medians), y_train)
        predictions = regression.predict(model, x_eval.fillna(medians))

    return municipal_results(metadata, y_eval, predictions)


def compare_models(n_splits=3, final_test=False):
    (x_train, y_train, x_val, y_val, x_test, y_test,
     meta_train, meta_val, meta_test) = regression.prepare_features(
        include_metadata=True
    )

    # Keep the final test period separate while choosing the model.
    x = pd.concat([x_train, x_val], ignore_index=True)
    y = pd.concat([y_train, y_val], ignore_index=True)
    metadata = pd.concat([meta_train, meta_val], ignore_index=True)
    if metadata["time"].max() >= meta_test["origin"].min():
        raise ValueError("Development targets overlap the test period")

    splits = create_temporal_splits(metadata, meta_val["origin"], n_splits)

    # Change one parameter at a time within each model family.
    models = {
        "Seasonal Naive": None,
        "Linear Regression": regression.create_linear_regression(),
        "Random Forest depth 5": regression.create_random_forest(max_depth=5),
        "Random Forest depth 10": regression.create_random_forest(max_depth=10),
        "Gradient Boosting rate 0.05": regression.create_gradient_boosting(learning_rate=0.05),
        "Gradient Boosting rate 0.1": regression.create_gradient_boosting(learning_rate=0.1)
    }

    scores = []
    for name, model in models.items():
        print("Evaluating", name, flush=True)
        for fold, (train, val) in enumerate(splits, start=1):
            train = limit_training_origins(train, metadata["origin"])
            results = evaluate_model(
                model, x[train], y[train], x[val], y[val], metadata[val]
            )
            metrics = calculate_metrics(results["actual"], results["prediction"])
            scores.append({
                "model": name,
                "fold": fold,
                "start": results["origin"].min(),
                "end": results["origin"].max(),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"]
            })

    folds = pd.DataFrame(scores)
    ranking = folds.groupby("model")[["MAE", "RMSE"]].mean()
    ranking = ranking.sort_values(["MAE", "RMSE"])

    if not final_test:
        print(ranking.round(2))
        return folds, ranking, None

    # Refit the best supervised model even if the baseline ranks first.
    best = ranking.drop(index="Seasonal Naive").index[0]
    fit_mask = limit_training_origins(
        pd.Series(True, index=metadata.index), metadata["origin"]
    )
    test = evaluate_model(models[best], x[fit_mask], y[fit_mask], x_test, y_test, meta_test)
    test["model"] = best
    test_scores = calculate_metrics(test["actual"], test["prediction"])

    print("\nMean validation errors (kWh)")
    print(ranking.round(2))
    print("\nSelected regression model:", best)
    print("Final test errors (kWh):", test_scores)

    return folds, ranking, test


if __name__ == "__main__":
    folds, ranking, test = compare_models(n_splits=3, final_test=True)

    output = Path(__file__).resolve().parents[2] / "results" / "task3"
    output.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output / "validation_folds.csv", index=False)
    ranking.to_csv(output / "model_comparison.csv")
    if test is not None:
        test.to_csv(output / "test_predictions.csv", index=False)
