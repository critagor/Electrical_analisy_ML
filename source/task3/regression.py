#3. Entrenar diferents models de regressió.

import data

def prepare_features():
    df = data.prepare_data()

    train_origins, validation_origins, test_origins = (
        data.create_date_splits(df)
    )

    train_dataset = data.create_training_dataset(
        df, train_origins
    )

    validation_dataset = data.create_training_dataset(
        df, validation_origins
    )

    test_dataset = data.create_training_dataset(
        df, test_origins
    )

    columns_to_drop = [
        "target",
        "time",
        "origin",
        "observed_at",
        "postalcode",
        "available_from"
    ]

    x_train = train_dataset.drop(columns_to_drop)
    y_train = train_dataset["target"]


    x_val = validation_dataset.drop(columns_to_drop)
    y_val = validation_dataset["target"]


    x_test = test_dataset.drop(columns_to_drop)
    y_test = test_dataset["target"]

    return x_train, y_train, x_val, y_val, x_test, y_test