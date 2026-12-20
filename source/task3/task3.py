"""Run Task 3 from the project root or directly from PyCharm."""

import argparse
from pathlib import Path

import comparator
import data
import visualization


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "task3"


def main(final_test=False):

    # Reuse the processed cadaster if it already exists
    if not (PROCESSED / "cadaster_clean.parquet").exists():
        print("Preparing cadastral data...")
        data.prepare_cadaster()

    # Check that all processed datasets are available
    for name in ["consumption", "weather", "socioeconomic"]:
        path = PROCESSED / f"{name}_clean.parquet"

        if not path.exists():
            raise FileNotFoundError(
                f"Missing processed file: {path}"
            )

    # Compare regression models
    print("Comparing models with three temporal splits...")

    folds, ranking, test = comparator.compare_models(
        n_splits=3,
        final_test=final_test
    )

    # Save validation results
    RESULTS.mkdir(parents=True, exist_ok=True)

    folds.to_csv(
        RESULTS / "validation_folds.csv",
        index=False
    )

    ranking.to_csv(
        RESULTS / "model_comparison.csv"
    )

    # Generate validation plots
    visualization.plot_model_comparison(
        ranking.reset_index()
    )

    visualization.plot_validation_folds(folds)

    # Evaluate the final test period
    if final_test:

        test.to_csv(
            RESULTS / "test_predictions.csv",
            index=False
        )

        visualization.plot_forecast(test)
        visualization.plot_error_by_horizon(test)

    print("Results:", RESULTS)
    print("Plots:", visualization.PLOTS)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--final",
        action="store_true",
        help="Include the final test"
    )

    args = parser.parse_args()

    main(final_test=args.final)