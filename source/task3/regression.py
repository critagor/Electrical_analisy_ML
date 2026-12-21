# 3. Train different regression models
from sklearn import linear_model
from sklearn import ensemble

import data


def prepare_features(include_metadata=False):
    df = data.prepare_data()

    train_origins, validation_origins, test_origins = (
        data.create_date_splits(df)
    )

    train_dataset = data.create_training_dataset(df, train_origins)
    validation_dataset = data.create_training_dataset(df, validation_origins)
    test_dataset = data.create_training_dataset(df, test_origins)

    columns_to_drop = [
        "target", "time", "origin", "observed_at", "postalcode",
        "localtime", "date", "consumption"
    ]

    # Older socioeconomic versions used a release date instead of a year.
    if "available_from" in train_dataset.columns:
        columns_to_drop.append("available_from")

    x_train = train_dataset.drop(columns=columns_to_drop, errors="ignore")
    y_train = train_dataset["target"]

    x_val = validation_dataset.drop(columns=columns_to_drop, errors="ignore")
    y_val = validation_dataset["target"]

    x_test = test_dataset.drop(columns=columns_to_drop, errors="ignore")
    y_test = test_dataset["target"]

    # Keep identifiers for municipal evaluation only when requested.
    if include_metadata:
        identifiers = ["postalcode", "origin", "time", "horizon"]
        metadata_train = train_dataset[identifiers].copy()
        metadata_val = validation_dataset[identifiers].copy()
        metadata_test = test_dataset[identifiers].copy()

        return (x_train, y_train, x_val, y_val, x_test, y_test,
                metadata_train, metadata_val, metadata_test)

    return x_train, y_train, x_val, y_val, x_test, y_test


def seasonal_naive(x):
    return x["same_hour_last_week"]


def create_linear_regression():
    return linear_model.LinearRegression()


def train_model(model, x_train, y_train):
    model.fit(x_train, y_train)
    return model


def create_random_forest(n_estimators=100, max_depth=None,
                         min_samples_leaf=1, random_state=42):
    """Create a Random Forest regression model."""
    model = ensemble.RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1
    )
    return model


def create_gradient_boosting(n_estimators=100, learning_rate=0.1,
                             max_depth=3, random_state=42):
    model = ensemble.GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state
    )
    return model


def predict(model, x):
    return model.predict(x)


def forecast_96_hours(model, df, origin):
    future_data = data.forecast_rows(df, origin, training=False)
    if future_data is None:
        raise ValueError(f"Incomplete history for forecast origin {origin}")

    results = future_data[
        ["postalcode", "time", "origin", "horizon"]
    ].copy()

    x_future = future_data[model.feature_names_in_]
    predictions = predict(model, x_future)
    results["prediction"] = predictions

    return results


def aggregate_predictions(predictions):
    # Check that every postal code has one prediction per hour.
    if predictions.empty or predictions.isna().any().any():
        raise ValueError("Empty or missing predictions")

    if predictions.duplicated(["origin", "time", "postalcode"]).any():
        raise ValueError("Duplicate postal code predictions")

    groups = predictions.groupby(["origin", "time", "horizon"])
    if (groups.size() != predictions["postalcode"].nunique()).any():
        raise ValueError("Missing postal codes for some hours")

    municipal_predictions = (
        groups["prediction"]
        .sum()
        .reset_index()
        .sort_values(["origin", "time"])
    )

    if (municipal_predictions.groupby("origin").size() != 96).any():
        raise ValueError("Expected 96 hours per forecast")

    return municipal_predictions
